import argparse
import json
import os
import sys
from contextlib import nullcontext

import numpy as np
import torch
from PIL import Image

SF3D_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "stable-fast-3d"))
sys.path.insert(0, SF3D_REPO)

from sf3d.system import SF3D


def _compute_foreground_mask(rgb: "np.ndarray") -> "np.ndarray":
    """Return a boolean foreground mask (True = subject) for an RGB image.

    Uses `rembg` when available for crisp subject matting; otherwise falls back
    to a chroma-distance estimator that tolerates the prior corner-sampling but
    is more robust to images with large uniform backgrounds.
    """
    # Try rembg first (best silhouette -> best SF3D mesh).
    try:
        from rembg import remove
        from PIL import Image
        img = Image.fromarray(rgb.astype(np.uint8)).convert("RGB")
        out = remove(img)
        out_arr = np.array(out)
        alpha = out_arr[:, :, 3]
        return alpha > 127
    except Exception:
        pass

    # Fallback: distance from a background-colour estimate (corner median).
    corners = np.concatenate([
        rgb[0, :5], rgb[-1, :5], rgb[:5, 0], rgb[:5, -1],
    ])
    bg_color = np.median(corners, axis=0)
    dist = np.sqrt(((rgb - bg_color[None, None, :]) ** 2).sum(axis=-1))
    threshold = 30.0
    return dist > threshold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", type=str)
    parser.add_argument("--output-glb", type=str, required=True)
    parser.add_argument("--output-mesh", type=str, default="")
    parser.add_argument("--output-tex", type=str, default="")
    parser.add_argument("--output-normal", type=str, default="")
    parser.add_argument("--output-material", type=str, default="")
    parser.add_argument("--output-meta", type=str, default="")
    parser.add_argument("--estimate-illumination", action="store_true", default=True,
                        help="Estimate per-pixel illumination for better material (default: on)")
    parser.add_argument("--no-estimate-illumination", dest="estimate_illumination",
                        action="store_false")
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

    # Auto-remove background if alpha is fully opaque (SF3D uses the alpha
    # channel as the foreground mask; a poor silhouette degrades the mesh).
    arr = np.array(image)
    if arr[:, :, 3].min() == 255:
        rgb = arr[:, :, :3].astype(np.float32)
        mask = _compute_foreground_mask(rgb)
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
                estimate_illumination=args.estimate_illumination,
            )

    if mesh.vertices.shape[0] == 0:
        raise RuntimeError("No subject detected in the image")

    # Save texture, normal map and mesh data BEFORE GLB export to capture
    # original quality. SF3D produces a PBR material: baseColor + normal (bump)
    # + scalar metallic/roughness. Keeping the normal map is the single biggest
    # visual-quality win for Unity import (otherwise the surface looks flat).
    material_info: dict[str, Any] = {"roughness": 1.0, "metallic": 0.0, "has_normal_map": False}
    if args.output_tex or args.output_normal or args.output_material:
        try:
            if hasattr(mesh, "visual") and mesh.visual is not None:
                mat = getattr(mesh.visual, "material", None)
                if mat is not None:
                    tex = getattr(mat, "baseColorTexture", None)
                    if tex is not None and args.output_tex:
                        tex.save(args.output_tex)
                    nrm = getattr(mat, "normalTexture", None)
                    if nrm is not None and args.output_normal:
                        nrm.save(args.output_normal)
                        material_info["has_normal_map"] = True
                    rf = getattr(mat, "roughnessFactor", None)
                    mf = getattr(mat, "metallicFactor", None)
                    if rf is not None:
                        material_info["roughness"] = float(rf)
                    if mf is not None:
                        material_info["metallic"] = float(mf)
        except Exception:
            pass
        if args.output_material:
            with open(args.output_material, "w") as f:
                json.dump(material_info, f)

    if args.output_mesh:
        mesh_json: dict[str, list[float]] = {}
        if mesh.vertices is not None:
            mesh_json["positions"] = mesh.vertices.flatten().tolist()
        if hasattr(mesh, "vertex_normals") and mesh.vertex_normals is not None:
            mesh_json["normals"] = mesh.vertex_normals.flatten().tolist()
        if mesh.faces is not None:
            mesh_json["indices"] = mesh.faces.flatten().tolist()
        if hasattr(mesh.visual, "uv") and mesh.visual.uv is not None:
            mesh_json["uvs"] = mesh.visual.uv.flatten().tolist()
        with open(args.output_mesh, "w") as f:
            json.dump(mesh_json, f)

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
