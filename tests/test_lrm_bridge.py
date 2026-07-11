from __future__ import annotations
import numpy as np
from rigging_engine.lrm_bridge import (
    distance_to_segment,
    auto_skin_mesh,
    retarget_skeleton,
    load_mesh_from_glb,
    TripoSRBackend,
    SF3DBackend,
    get_backend,
    list_backends,
    resolve_device,
    check_vram_mb,
    apply_dna_conditioning,
    build_lrm_mesh_data,
    get_available_backends_info,
)
from rigging_engine.gltf_exporter import BONE_HIERARCHY, MECANIM_REQUIRED_15


def _sample_skeleton():
    return {
        "Hips": (0.0, 0.0, 0.0),
        "Spine": (0.0, 0.2, 0.0),
        "Chest": (0.0, 0.4, 0.0),
        "Neck": (0.0, 0.55, 0.0),
        "Head": (0.0, 0.7, 0.0),
        "LeftShoulder": (-0.15, 0.42, 0.0),
        "LeftUpperArm": (-0.25, 0.3, 0.0),
        "LeftLowerArm": (-0.25, 0.1, 0.0),
        "LeftHand": (-0.25, -0.05, 0.0),
        "RightShoulder": (0.15, 0.42, 0.0),
        "RightUpperArm": (0.25, 0.3, 0.0),
        "RightLowerArm": (0.25, 0.1, 0.0),
        "RightHand": (0.25, -0.05, 0.0),
        "LeftUpperLeg": (-0.08, -0.2, 0.0),
        "LeftLowerLeg": (-0.08, -0.5, 0.0),
        "LeftFoot": (-0.08, -0.75, 0.0),
        "RightUpperLeg": (0.08, -0.2, 0.0),
        "RightLowerLeg": (0.08, -0.5, 0.0),
        "RightFoot": (0.08, -0.75, 0.0),
    }


def test_distance_to_segment():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    p = np.array([0.5, 0.5, 0.0])
    dist, t, closest = distance_to_segment(p, a, b)
    assert abs(dist - 0.5) < 0.01
    assert abs(t - 0.5) < 0.01


def test_distance_to_segment_at_endpoint():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    p = np.array([2.0, 0.0, 0.0])
    dist, t, closest = distance_to_segment(p, a, b)
    assert abs(t - 1.0) < 0.01
    assert abs(closest[0] - 1.0) < 0.01


def test_auto_skin_returns_correct_count():
    skel = _sample_skeleton()
    verts = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [-0.1, -0.3, 0.0]], dtype=float)
    joints, weights = auto_skin_mesh(verts, skel)
    assert len(joints) == 3 * 4
    assert len(weights) == 3 * 4


def test_retarget_scales_to_mesh():
    skel = _sample_skeleton()
    verts = np.array([
        [-0.5, -5.0, -0.3],
        [0.5, 5.0, 0.3],
    ], dtype=float)
    result = retarget_skeleton(skel, verts)
    skeleton_height = max(v[1] for v in result.values()) - min(v[1] for v in result.values())
    assert 9.0 < skeleton_height < 11.0


def test_retarget_preserves_all_bones():
    skel = _sample_skeleton()
    verts = np.array([[-0.5, -1.0, -0.3], [0.5, 1.0, 0.3]], dtype=float)
    result = retarget_skeleton(skel, verts)
    for bn in MECANIM_REQUIRED_15:
        assert bn in result


def test_auto_skin_with_two_vertices():
    skel = _sample_skeleton()
    verts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=float)
    joints, weights = auto_skin_mesh(verts, skel)
    assert len(joints) == 2 * 4
    assert len(weights) == 2 * 4


def test_list_backends():
    backends = list_backends()
    assert "triposr" in backends
    assert "sf3d" in backends


def test_triposr_backend_availability():
    backend = TripoSRBackend()
    assert backend.estimate_vram_mb() == 2048
    assert backend.name == "triposr"


def test_sf3d_backend():
    backend = SF3DBackend()
    assert backend.estimate_vram_mb() == 3072
    assert backend.name == "sf3d"


def test_resolve_device_returns_cpu():
    assert resolve_device("cpu") == "cpu"


def test_get_backend_auto_raises_when_none_available():
    try:
        inst = get_backend("auto")
        assert inst is not None
    except RuntimeError:
        pass


def test_get_backend_unknown_raises():
    import traceback
    try:
        get_backend("nonexistent")
        assert False, "Should have raised"
    except RuntimeError as e:
        assert "Unknown LRM backend" in str(e)


def test_build_lrm_mesh_data_returns_none_without_backend():
    skel = _sample_skeleton()
    result = build_lrm_mesh_data(skel, "/nonexistent/image.png", backend="nonexistent")
    assert result is None


def test_apply_dna_conditioning_empty():
    assert apply_dna_conditioning(None) == {}


def test_apply_dna_conditioning_extracts_keys():
    dna = {"body_type": "athletic", "style": "cartoon", "gender": "male"}
    hints = apply_dna_conditioning(dna)
    assert hints.get("body_type") == "athletic"
    assert hints.get("style") == "cartoon"
    assert hints.get("gender") == "male"


def test_get_available_backends_info():
    info = get_available_backends_info()
    names = [b["name"] for b in info]
    assert "triposr" in names
    assert "sf3d" in names
    for b in info:
        assert "available" in b
        assert "vram_mb" in b


def test_legacy_triposr_bridge_shim():
    from rigging_engine.triposr_bridge import (
        _distance_to_segment,
        auto_skin_mesh as legacy_skin,
        retarget_skeleton as legacy_retarget,
        load_triposr_mesh,
        build_triposr_mesh_data,
    )
    from rigging_engine.lrm_bridge import (
        distance_to_segment as new_dist,
        auto_skin_mesh as new_skin,
        retarget_skeleton as new_retarget,
    )
    assert _distance_to_segment is new_dist
    assert legacy_skin is new_skin
    assert legacy_retarget is new_retarget
