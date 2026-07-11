from __future__ import annotations
from rigging_engine.topology_validator import (
    classify_joints,
    validate_symmetry,
    count_bones_per_group,
)


def _symmetric_skeleton() -> dict:
    return {
        "Hips": (0.0, 0.0, 0.0),
        "Spine": (0.0, 0.3, 0.0),
        "Chest": (0.0, 0.6, 0.0),
        "Neck": (0.0, 0.9, 0.0),
        "Head": (0.0, 1.1, 0.0),
        "LeftUpperArm": (-0.3, 0.7, 0.0),
        "RightUpperArm": (0.3, 0.7, 0.0),
        "LeftLowerArm": (-0.5, 0.5, 0.0),
        "RightLowerArm": (0.5, 0.5, 0.0),
        "LeftHand": (-0.6, 0.3, 0.0),
        "RightHand": (0.6, 0.3, 0.0),
    }


def test_classify_joints_middle():
    points = {"Hips": (0.0, 0.0, 0.0), "Spine": (0.0, 0.3, 0.0)}
    result = classify_joints(points)
    assert "Hips" in result["middle"]
    assert "Spine" in result["middle"]
    assert len(result["left"]) == 0
    assert len(result["right"]) == 0


def test_classify_joints_left_right():
    points = {"LeftArm": (-0.5, 0.0, 0.0), "RightArm": (0.5, 0.0, 0.0), "Head": (0.0, 1.0, 0.0)}
    result = classify_joints(points)
    assert "LeftArm" in result["left"]
    assert "RightArm" in result["right"]
    assert "Head" in result["middle"]


def test_classify_joints_epsilon():
    points = {"Center": (0.002, 0.0, 0.0)}  # within default epsilon 0.005
    result = classify_joints(points, epsilon=0.005)
    assert "Center" in result["middle"]


def test_classify_joints_epsilon_outside():
    points = {"OffCenter": (0.01, 0.0, 0.0)}
    result = classify_joints(points, epsilon=0.005)
    assert "OffCenter" in result["right"]


def test_validate_symmetry_passes():
    points = _symmetric_skeleton()
    report = validate_symmetry(points)
    assert report["status"] == "PASSED"
    assert len(report["errors"]) == 0


def test_validate_symmetry_missing_right():
    points = _symmetric_skeleton()
    del points["RightUpperArm"]
    report = validate_symmetry(points)
    assert report["status"] == "FAILED"
    assert any("LeftUpperArm" in e for e in report["errors"])


def test_validate_symmetry_asymmetric_y():
    points = _symmetric_skeleton()
    points["RightUpperArm"] = (0.3, 0.8, 0.0)
    report = validate_symmetry(points)
    assert report["status"] == "WARNING"
    assert len(report["errors"]) > 0


def test_count_bones_per_group():
    points = _symmetric_skeleton()
    groups = count_bones_per_group(points)
    assert "spine" in groups
    assert groups["spine"] >= 2  # Hips, Spine
    assert "head" in groups
    assert groups["head"] >= 2  # Neck, Head
    assert groups.get("left_upper_arm", 0) >= 1
    assert groups.get("right_upper_arm", 0) >= 1


def test_count_bones_empty():
    groups = count_bones_per_group({})
    assert groups == {}


def test_validate_symmetry_empty():
    report = validate_symmetry({})
    assert report["status"] == "PASSED"
    assert report["left_count"] == 0
    assert report["right_count"] == 0
    assert report["middle_count"] == 0
