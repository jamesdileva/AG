from __future__ import annotations
import os
from typing import Any
import numpy as np


def generate_weapon(
    image_path: str,
    output_path: str,
    backend: str = "sf3d",
    device: str = "auto",
    remesh: str = "quad",
    vertex_count: int = 50000,
    texture_resolution: int = 2048,
) -> dict[str, Any]:
    """Generate a standalone mesh from a 2D image.

    Runs the LRM/SF3D backend on the image and exports the raw mesh
    (no skeleton, no skinning) to OBJ/ZIP with texture.
    """
    from .lrm_bridge import get_backend, resolve_device, check_vram_mb
    import numpy as np

    image_path = str(image_path)
    output_path = str(output_path)

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Source image not found: {image_path}")

    resolved_device = resolve_device(device)
    final_device = device if device != "auto" else resolved_device

    backend_inst = get_backend(backend)
    required_vram = backend_inst.estimate_vram_mb()
    free_mb = check_vram_mb(final_device)
    if free_mb > 0 and free_mb < required_vram:
        final_device = "cpu"

    result = backend_inst.generate(
        image_path, device=final_device,
        remesh=remesh, vertex_count=vertex_count,
        texture_resolution=texture_resolution,
    )

    ext = os.path.splitext(output_path)[1].lower()
    exported = []

    uvs_list = result.uvs.flatten().tolist() if result.uvs is not None and result.uvs.size > 0 else None
    tex_list = result.textures or None
    verts = result.positions.flatten().tolist()
    nrms = result.normals.flatten().tolist()
    idxs = list(result.indices)

    # Primary export: OBJ or ZIP
    if ext == ".obj":
        from .obj_exporter import export_obj_file
        export_obj_file(verts, nrms, idxs, output_path, uvs=uvs_list)
        exported.append(output_path)
    elif ext == ".zip":
        from .obj_exporter import export_obj_zip
        export_obj_zip(verts, nrms, idxs, output_path, uvs=uvs_list, textures=tex_list)
        exported.append(output_path)
    else:
        if not ext:
            output_path += ".zip"
        from .obj_exporter import export_obj_zip
        export_obj_zip(verts, nrms, idxs, output_path, uvs=uvs_list, textures=tex_list)
        exported.append(output_path)

    return {
        "output_path": exported[0] if exported else "",
        "exported": exported,
        "num_verts": result.num_verts,
        "num_tris": result.num_tris,
        "backend_used": backend_inst.__class__.name,
        "device_used": final_device,
    }
