# SRkit

基于 Real-HAT GAN 的无图形界面超分服务，通过 FastAPI 提供 HTTP 和 HTTPS 接口。

## 从源码启动

### 1. 准备 Python 和 uv

项目默认使用 Python 3.12。按 [uv 官方安装指南](https://docs.astral.sh/uv/getting-started/installation/) 安装 uv，打开终端并进入包含 `pyproject.toml` 和 `run_service.py` 的 SRkit 项目根目录。

```sh
uv --version
uv python install 3.12
```

### 2. 下载模型权重

打开 [HAT 官方模型目录（Google Drive）](https://drive.google.com/drive/folders/1HpmReFfoUqUbnAOQ7rvOeNU3uf_m69w0)，找到并下载普通版 **`Real_HAT_GAN_SRx4.pth`**。如果 Google Drive 提示文件太大、无法扫描，点击“仍要下载”。在项目根目录下创建 `runtime/models/`（如果还没有），将下载的文件保留原名放进去。

```text
SRkit/
├── run_service.py
├── config.example.toml
└── runtime/
    └── models/
        └── Real_HAT_GAN_SRx4.pth
```

### 3. 启动服务

在项目根目录执行以下命令。Windows PowerShell 和 macOS 终端使用同一条命令。首次运行时，uv 会创建 `.venv`，按 `uv.lock` 安装依赖，并通过 `--extra hat` 安装 PyTorch 和 Spandrel 等推理依赖。Windows x64 使用 CUDA 12.8 版 PyTorch。

```sh
uv run --locked --extra hat python run_service.py --config config.example.toml
```

也可以先用 `uv sync --locked --extra hat` 安装依赖，然后直接调用虚拟环境中的 Python。

Windows PowerShell

```powershell
.\.venv\Scripts\python.exe run_service.py --config config.example.toml
```

macOS

```sh
./.venv/bin/python run_service.py --config config.example.toml
```

### 4. 检查服务

保持启动终端运行，在浏览器打开 [http://127.0.0.1:8443/health](http://127.0.0.1:8443/health)。返回 `"status":"ready"` 表示服务找到了模型文件和推理依赖，可以提交下文的超分请求。若返回 `"status":"not_ready"`，检查权重文件名和路径，并确认安装依赖时带了 `--extra hat`。按 Ctrl+C 停止服务。

### 配置

默认以 HTTP 监听 `127.0.0.1:8443`。用 `--host` 和 `--port` 覆盖监听地址和端口，或用 `--config` 指向自己的 TOML 配置。

`device = "auto"` 优先使用 CUDA，其次是 Apple MPS，最后是 CPU。默认分块大小为 128 像素，可通过配置文件的 `[engine]` 调整。源码运行时可在 `[engine]` 中设置 `models` 指定模型目录，相对路径以配置文件所在目录为基准。

## Windows 与 macOS 单文件打包

按上文下载模型权重后，在项目根目录执行以下命令。

```sh
uv run --locked --extra hat python tools/package_service.py
```

在目标操作系统和 CPU 架构上构建。Windows 产物为 `dist/SRkit.exe`，macOS 产物为 `dist/SRkit`。产物内置 Real-HAT 权重、Python、PyTorch 和 Spandrel，可直接复制到目标机器运行。

Windows x64 使用 PyTorch 官方 CUDA 12.8 依赖。使用 PowerShell 启动打包产物：

~~~powershell
.\dist\SRkit.exe
~~~

macOS 启动命令：

```sh
./dist/SRkit
```

默认监听 `127.0.0.1:8443`。访问 `http://127.0.0.1:8443/health` 检查服务状态。可用 `--host`、`--port` 或 `--config` 覆盖配置。

## HTTPS

可在反向代理上终止 TLS，或提供证书直接启动 HTTPS：

```sh
./dist/SRkit --host 0.0.0.0 --port 8443 --ssl-certfile /path/fullchain.pem --ssl-keyfile /path/private.key
```

## 接口

`POST /v1/upscale`，`multipart/form-data`：

| 字段 | 内容 |
| --- | --- |
| image | 单张 PNG / JPEG / WebP，支持透明通道与 EXIF 方向 |

查询参数 `scale` 支持 `2` 和 `3`，省略时默认为 `2`。

请求无需令牌。成功返回 `200 image/png`，失败返回 `{"error":{"code":413,"message":"..."}}`。不保存上传文件和结果；临时文件在任务结束后删除。

```sh
curl --fail-with-body 'http://127.0.0.1:8443/v1/upscale?scale=3' \
  -F image=@input.jpg -o enhanced.png
```

Real-HAT 以 4 倍推理，然后用 Lanczos 缩至请求的倍率。透明通道单独插值，不交给模型生成。默认上传上限为 20 MiB，输入上限为 400 万像素，**4 倍中间结果**不得超过 6400 万像素及单边 8192。

GPU 推理串行执行，最多 4 个进行中/等待任务，排队 30 秒，推理超时 600 秒。队列满返回 429，未安装引擎返回 503，引擎执行失败返回 502，超时返回 504。客户端断开时停止推理工作进程。请保持一个服务进程，避免多进程竞争同一张 GPU。

## 接入封面制作器

Darkeye 封面编辑器的图片属性提供“2× 增强”和“3× 增强”按钮。可在“设置 → 外部超分服务”配置完整 URL（例如 `https://your-host:8443/v1/upscale`）。本机可填 `http://127.0.0.1:8443/v1/upscale`。URL 保存到应用设置。

也可在启动 demo 前设置 `DARKEYE_SR_URL`。自建 CA 用 `DARKEYE_SR_CA_FILE=/path/ca.pem` 配置信任；客户端始终校验证书。增强仅替换原图，保留位置和裁剪，支持取消和撤销。处理中若修改文档，返回结果会被丢弃，避免覆盖新编辑内容。

## 验证

```sh
uv run --locked --extra hat pytest -q
uv run --locked --extra hat ruff check src tests tools
```

## VS Code 断点调试

1. 用 VS Code 打开 **SRkit 文件夹**，安装推荐的 Python / Python Debugger 扩展，并确保终端可以运行 `uv`。
2. 在 `src/srkit/app.py` 的 `upscale` 或 `src/srkit/engine.py` 中设置断点。
3. 按 F5，选择 **SRkit: Real-HAT 本机及局域网调试**。启动前自动同步锁定的 HAT 和开发依赖，使用项目的 `.venv`。把模型放到 `runtime/models/Real_HAT_GAN_SRx4.pth`。
4. 在 darkeye 的另一个 VS Code 窗口启动 **Cover Maker Demo macOS Debug**，导入并选中图片，点击“2× 增强”或“3× 增强”提交图片。Demo 调试配置已连接 `http://127.0.0.1:8443/v1/upscale`，请求会触发服务断点。

F5 调试监听所有网络接口。本机通过 `http://127.0.0.1:8443/v1/upscale` 访问，同一局域网的设备改用服务端的局域网 IPv4 地址。断点暂停过久会触发客户端超时。

命令面板“运行任务”提供 `SRkit: tests` 和 `SRkit: PyInstaller`。后者生成单文件可执行程序。
