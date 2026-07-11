from __future__ import annotations
from rigging_engine.ai_refiner import refine_body_proportions, refine_shoulder_width, _compute_proportion_ratios


def _sample_2d():
    return {
        "Hips": (0.5, 0.6), "Spine": (0.5, 0.5), "Chest": (0.5, 0.4),
        "Neck": (0.5, 0.35), "Head": (0.5, 0.1),
        "LeftShoulder": (0.3, 0.35), "LeftUpperArm": (0.25, 0.45),
        "LeftLowerArm": (0.2, 0.6), "LeftHand": (0.15, 0.75),
        "RightShoulder": (0.7, 0.35), "RightUpperArm": (0.75, 0.45),
        "RightLowerArm": (0.8, 0.6), "RightHand": (0.85, 0.75),
        "LeftUpperLeg": (0.4, 0.75), "LeftLowerLeg": (0.4, 0.88),
        "LeftFoot": (0.4, 0.98),
        "RightUpperLeg": (0.6, 0.75), "RightLowerLeg": (0.6, 0.88),
        "RightFoot": (0.6, 0.98),
    }


def _sample_3d():
    return {k: (v[0] - 0.5, 0.5 - v[1], 0.0) for k, v in _sample_2d().items()}


def test_refine_no_2d_returns_original():
    skel = _sample_3d()
    result = refine_body_proportions(skel, None)
    assert result == skel


def test_refine_preserves_bone_count():
    skel = _sample_3d()
    result = refine_body_proportions(skel, _sample_2d())
    assert len(result) == len(skel)
    for k in skel:
        assert k in result


def test_refine_shoulder_width():
    skel = _sample_3d()
    result = refine_shoulder_width(skel, _sample_2d())
    assert len(result) == len(skel)


def test_proportion_ratios():
    r = _compute_proportion_ratios(_sample_2d())
    assert abs(r["torso"] - 0.25) < 0.01
    assert abs(r["shoulder_w"] - 0.4) < 0.01
