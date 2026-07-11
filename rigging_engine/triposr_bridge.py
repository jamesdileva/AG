from .lrm_bridge import (
    distance_to_segment as _distance_to_segment,
    auto_skin_mesh,
    retarget_skeleton,
    load_mesh_from_glb as load_triposr_mesh,
    build_lrm_mesh_data as build_triposr_mesh_data,
    TripoSRBackend,
)

__all__ = [
    "_distance_to_segment",
    "auto_skin_mesh",
    "retarget_skeleton",
    "load_triposr_mesh",
    "build_triposr_mesh_data",
    "run_triposr",
]


def run_triposr(
    image_path: str,
    output_dir: str | None = None,
    device: str = "cpu",
    mc_resolution: int = 256,
) -> str | None:
    backend = TripoSRBackend()
    if not backend.is_available():
        return None
    try:
        result = backend.generate(image_path, device=device)
        return result.glb_path
    except Exception:
        return None
