# SRkit

无图形界面的 Python 超分服务。uv 管理依赖，FastAPI 提供 HTTP/HTTPS 接口，PyInstaller 打包。支持 **Real-HAT GAN**（PyTorch）和 **Real-ESRGAN ncnn Vulkan**。

## 本地启动（ncnn）

```sh
uv sync --locked --group dev
uv run python tools/install_engine.py
uv run srkit --config config.example.toml
```

Windows 使用示例配置时，将引擎路径改为 `runtime/realesrgan-ncnn-vulkan.exe`。

默认监听 `127.0.0.1:8443`，本机调试使用 HTTP。访问 `http://127.0.0.1:8443/health` 查看运行文件是否齐全。`ready` 仅表示引擎和模型文件存在，实际 GPU 可用性须用一次超分请求验证。

安装工具下载官方 20220424 发布包，也可以提前下载后执行 `uv run python tools/install_engine.py --archive /path/to/official.zip`。`runtime/` 应包含可执行文件、`models/realesrgan-x4plus.param`、`models/realesrgan-x4plus.bin` 以及发行包附带的动态库。保留原发行包许可证。Windows 使用 `.exe`。安装工具不会覆盖已有 runtime。

**架构要匹配**：Windows AMD/NVIDIA 使用 Vulkan 驱动；macOS 使用发行包提供的 MoltenVK（Vulkan 映射至 Metal）。当前安装工具使用的官方 macOS 引擎为 Intel / ARM64 通用二进制，已在本机 Apple Silicon 上运行。Python 服务与原生引擎为独立进程；若自行替换引擎，须同时匹配其动态库架构。

## 配置与 HTTPS

复制 `config.example.toml` 为 `config.local.toml`，修改引擎路径、GPU 编号、分块大小及限制，然后：

```sh
uv run srkit --config config.local.toml
```

相对路径以配置文件所在目录为基准；不传配置时以源码根目录或打包后的可执行文件目录为基准。GPU 编号从 0 开始，只允许 Vulkan GPU，不提供 CPU/CUDA 回退。显存不足时可将 tile 从 256 降为 128 或 64。

对外服务使用 HTTPS，可通过反向代理终止 TLS，或提供证书直接启动：

```sh
# 先在环境变量 SRKIT_TOKEN 中设置访问令牌
uv run srkit --host 0.0.0.0 --port 8443 --ssl-certfile /path/fullchain.pem --ssl-keyfile /path/private.key
```

非本机监听必须设置令牌。Windows PowerShell 用 `$env:SRKIT_TOKEN='...'`，macOS 用 `export SRKIT_TOKEN='...'`。密钥和令牌不要加入仓库或分发包。

## 接口

`POST /v1/upscale`，`multipart/form-data`：

| 字段 | 内容 |
| --- | --- |
| image | 单张 PNG / JPEG / WebP，支持透明通道与 EXIF 方向 |

查询参数 `scale` 支持 `2` 和 `3`，省略时默认为 `2`。

配置令牌后请求头为 `Authorization: Bearer <token>`。成功返回 `200 image/png`，失败返回 `{"error":{"code":413,"message":"..."}}`。不保存上传文件和结果；临时文件在任务结束后删除。

```sh
curl --fail-with-body 'http://127.0.0.1:8443/v1/upscale?scale=3' \
  -F image=@input.jpg -o enhanced.png
```

两个后端均以 4 倍推理，然后用 Lanczos 缩至请求的倍率。透明通道单独插值，不交给模型生成。默认上传上限为 20 MiB，输入上限为 400 万像素，**4 倍中间结果**不得超过 6400 万像素及单边 8192。

GPU 推理串行执行，最多 4 个进行中/等待任务，排队 30 秒，ncnn 推理 180 秒，Real-HAT 推理 600 秒。队列满返回 429，未安装引擎返回 503，引擎执行失败返回 502，超时返回 504。客户端断开时停止原生工作进程。请保持一个服务进程，避免多进程竞争同一张 GPU。

## 接入封面制作器

Darkeye 封面编辑器的图片属性提供“2× 增强”和“3× 增强”按钮。可在“设置 → 外部超分服务”配置完整 URL（例如 `https://your-host:8443/v1/upscale`）与令牌。本机可填 `http://127.0.0.1:8443/v1/upscale`。URL 保存到应用设置，令牌仅在当前会话保留。

也可在启动 demo 前设置 `DARKEYE_SR_URL` / `DARKEYE_SR_TOKEN`。自建 CA 用 `DARKEYE_SR_CA_FILE=/path/ca.pem` 配置信任；客户端始终校验证书。增强仅替换原图，保留位置和裁剪，支持取消和撤销。处理中若修改文档，返回结果会被丢弃，避免覆盖新编辑内容。

## 打包

先准备所选后端的模型和运行文件，然后在 SRkit 目录执行：

```sh
# Real-HAT GAN
uv run --locked --extra hat python tools/package_service.py

# Real-ESRGAN ncnn Vulkan
uv run --locked python tools/package_service.py --backend ncnn
```

脚本从 `runtime/` 复制所需模型及原生引擎文件，可用 `--runtime /path/to/runtime` 指定其他来源。Real-HAT 版本自带 PyTorch 及 Spandrel，并以 `config.hat.toml` 作为包内默认配置。部署设置可通过 `--config` 指定，令牌通过 `SRKIT_TOKEN` 设置。

产物位于 `dist/SRkit-hat/` 或 `dist/SRkit-ncnn/`。运行目录里的 `SRkit`（Windows 为 `SRkit.exe`），也可以在 Darkeye 的外部超分服务设置中选择该文件。分发时保留完整目录和引擎、模型与依赖的许可证。目标机器不需要安装 Python 或 uv。启动后访问 `http://127.0.0.1:8443/health` 查看后端和模型状态。

在目标操作系统和架构上构建。ncnn 需要兼容的 Vulkan 运行环境。HAT 的 CUDA 支持取决于构建环境中的 PyTorch 发行版及目标机器驱动，`device=auto` 会根据运行时能力选择设备。

## 验证

```sh
uv run pytest -q
uv run ruff check src tests tools
```

测试覆盖接口、鉴权、尺寸与上传限制、透明度、队列与取消、工作进程超时/失败/输出验证。测试中的引擎为受控替身，不代表实际 GPU 推理通过；真实 GPU 需安装对应 runtime 后另外验证。

本机 macOS ARM64 验证通过 15 项 Python 测试。Real-HAT 和 ncnn 两个包均通过真实 HTTP 超分请求，返回 2 倍 PNG 并保留透明通道。Real-HAT 另验证了 Apple MPS 推理。Windows 打包和 GPU 推理需在目标机器验证。

## VS Code 断点调试

1. 用 VS Code 打开 **SRkit 文件夹**，安装推荐的 Python / Python Debugger 扩展，并确保终端可以运行 `uv`。
2. 在 `src/srkit/app.py` 的 `upscale` 或 `src/srkit/engine.py` 中设置断点。
3. 按 F5，选择 **SRkit: FastAPI 本地调试**。启动前自动执行 `uv sync --locked --group dev`，使用本项目 `.venv`，Windows 自动切换到 `Scripts/python.exe`。
4. 在 darkeye 的另一个 VS Code 窗口启动 **Cover Maker Demo macOS Debug**，导入并选中图片，点击“2× 增强”或“3× 增强”提交图片。Demo 调试配置已连接 `http://127.0.0.1:8443/v1/upscale`，请求会触发服务断点。

调试默认仅监听本机 HTTP；正式部署仍支持 HTTPS。若服务配置了 `SRKIT_TOKEN`，合成器的“服务设置…”填写相同令牌。原生 ncnn 工作进程不支持 Python 断点；预处理、请求和结果处理可正常断点调试。暂停时间过长会触发客户端超时。

命令面板“运行任务”提供 `SRkit: tests` 和 `SRkit: PyInstaller`。后者默认构建 Real-HAT 版本。


## Real-HAT GAN（图文混合封面）

源码服务支持 PyTorch + Spandrel 后端，采用普通版 `Real_HAT_GAN_SRx4.pth`。
模型来自 [HAT 官方模型目录](https://drive.google.com/drive/folders/1HpmReFfoUqUbnAOQ7rvOeNU3uf_m69w0)，放入 `runtime/models/`。

```sh
uv sync --extra hat
uv run --extra hat srkit --config config.hat.toml
```

`device=auto` 优先 CUDA，其次 Apple MPS，否则 CPU。使用 128 像素分块并保留周围上下文。
原生模型输出 4×，请求 2× 时用 Lanczos 缩小，保留透明通道。
可将配置复制为 `config.toml`，不带 `--config` 启动时自动读取。
旧 ncnn 后端仍可用 `--config config.example.toml` 启动。
HTTP 接口保持兼容，`/health` 返回实际后端和模型名。

