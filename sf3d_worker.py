import argparse
import json
import os
import sys
from contextlib import nullcontext

import torch
from PIL import Image

SF3D_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "stable-fast-3d"))
sys.path.insert(0, SF3D_REPO)

from sf3d.system import SF3D


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", type=str)
    parser.add_argument("--output-glb", type=str, required=True)
    parser.add_argument("--output-meta", type=str, default="")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--texture-resolution", type=int, default=1024)
    parser.add_argument("--remesh", type=str, default="none", choices=["none", "triangle", "quad"])
    parser.add_argument("--vertex-count", type=int, default=-1)
    args = parser.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.output_glb))
    os.makedirs(out_dir, exist_ok=True)

    model = SF3D.from_pretrained(
        "stabilityai/stable-fast-3d",
        config_name="config.yaml",
        weight_name="model.safetensors",
    )
    model.to(args.device)
    model.eval()

    image = Image.open(args.image_path).convert("RGBA")

    # Auto-remove background if alpha is fully opaque (SF3D needs proper alpha mask)
    import numpy as np
    arr = np.array(image)
    if arr[:, :, 3].min() == 255:
        rgb = arr[:, :, :3].astype(np.float32)
        corners = np.concatenate([
            rgb[0, :5], rgb[-1, :5], rgb[:5, 0], rgb[:5, -1],
        ])
        bg_color = np.median(corners, axis=0)
        dist = np.sqrt(((rgb.astype(np.float32) - bg_color[None, None, :]) ** 2).sum(axis=-1))
        threshold = 30.0
        mask = dist > threshold
        arr[:, :, 3] = np.where(mask, 255, 0).astype(np.uint8)
        image = Image.fromarray(arr)
        # Reset fully-transparent images to fully opaque (safety guard)
        if arr[:, :, 3].max() == 0:
            arr[:, :, 3] = 255
            image = Image.fromarray(arr)

    autocast_ctx = (
        torch.autocast(device_type=args.device, dtype=torch.bfloat16)
        if args.device == "cuda"
        else nullcontext()
    )

    with torch.no_grad():
        with autocast_ctx:
            mesh, glob_dict = model.run_image(
                image,
                bake_resolution=args.texture_resolution,
                remesh=args.remesh,
                vertex_count=args.vertex_count,
            )

    if mesh.vertices.shape[0] == 0:
        raise RuntimeError("No subject detected in the image")

    mesh.export(args.output_glb, include_normals=True)

    if args.output_meta:
        meta = {
            "num_verts": len(mesh.vertices),
            "num_faces": len(mesh.faces),
        }
        with open(args.output_meta, "w") as f:
            json.dump(meta, f)

    print(json.dumps({
        "status": "ok",
        "glb_path": args.output_glb,
        "num_verts": len(mesh.vertices),
        "num_faces": len(mesh.faces),
    }))


if __name__ == "__main__":
    main()
