"""Isolated, cancellable HAT x4 worker; runs outside the HTTP event loop."""

import argparse


def main():
    import numpy as np
    import torch
    from PIL import Image
    from spandrel import ImageModelDescriptor, ModelLoader

    parser = argparse.ArgumentParser()
    for name in ("input", "output", "model"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--tile", type=int, default=128)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    model = ModelLoader().load_from_file(args.model)
    if not isinstance(model, ImageModelDescriptor) or model.scale != 4:
        raise ValueError("Expected an image-to-image x4 model")
    model = model.eval().to(device)
    with Image.open(args.input) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
    _, _, height, width = tensor.shape
    output = torch.empty((height * 4, width * 4, 3), dtype=torch.uint8)
    # Context around each tile reduces seams; keep only each tile's center.
    pad = 32
    with torch.inference_mode():
        for y in range(0, height, args.tile):
            for x in range(0, width, args.tile):
                bottom, right = min(y + args.tile, height), min(x + args.tile, width)
                top0, left0 = max(0, y - pad), max(0, x - pad)
                patch = tensor[
                    :,
                    :,
                    top0 : min(bottom + pad, height),
                    left0 : min(right + pad, width),
                ].to(device)
                result = model(patch).clamp_(0, 1)
                dy, dx = (y - top0) * 4, (x - left0) * 4
                center = result[
                    0, :, dy : dy + (bottom - y) * 4, dx : dx + (right - x) * 4
                ].to("cpu", copy=True)
                # Quantize each tile before stitching so the full image stays 8-bit.
                pixels = center.mul_(255).round_().byte().permute(1, 2, 0)
                output[y * 4 : bottom * 4, x * 4 : right * 4] = pixels
    Image.fromarray(output.numpy()).save(args.output, compress_level=1)


if __name__ == "__main__":
    main()
