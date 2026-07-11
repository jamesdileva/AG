import pytest
import numpy as np
from rigging_engine.keypoint_extractor import (
    extract_2d_landmarks,
    extract_mecanim_2d,
    _mediapipe_to_mecanim,
    _yolo_to_mecanim,
    _get_fallback_2d,
)


def _make_synthetic_humanoid(h=200, w=100):
    img = np.ones((h, w, 3), dtype=np.uint8) * 200
    cv2 = pytest.importorskip("cv2")
    cv2.rectangle(img, (30, 20), (70, 180), (100, 100, 100), -1)
    return img


def test_extract_fallback_on_empty():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    result = extract_2d_landmarks(img, preferred="mediapipe")
    assert "landmarks" in result
    assert "engine" in result


def test_mediapipe_to_mecanim_empty():
    result = _mediapipe_to_mecanim([])
    assert isinstance(result, dict)


def test_mediapipe_to_mecanim_partial():
    landmarks = [
        (11, 0.4, 0.3, 0.9),
        (12, 0.6, 0.3, 0.9),
        (23, 0.4, 0.6, 0.9),
        (24, 0.6, 0.6, 0.9),
        (0, 0.5, 0.15, 0.9),
    ]
    result = _mediapipe_to_mecanim(landmarks)
    assert "Hips" in result
    assert "LeftShoulder" in result
    assert "RightShoulder" in result
    assert "Neck" in result
    assert "Head" in result
    assert result["Hips"] == (0.5, 0.6)


def test_yolo_to_mecanim_partial():
    landmarks = [
        (5, 0.4, 0.3, 0.9),
        (6, 0.6, 0.3, 0.9),
        (11, 0.4, 0.6, 0.9),
        (12, 0.6, 0.6, 0.9),
        (0, 0.5, 0.15, 0.9),
    ]
    result = _yolo_to_mecanim(landmarks)
    assert "Hips" in result
    assert "LeftShoulder" in result
    assert "RightShoulder" in result


def test_extract_mecanim_2d_both_views():
    front = np.ones((200, 100, 3), dtype=np.uint8) * 200
    side = np.ones((200, 100, 3), dtype=np.uint8) * 200
    result = extract_mecanim_2d(front, side)
    assert "front" in result
    assert "side" in result
    for bone in ["Hips", "Spine", "Chest", "LeftShoulder", "RightShoulder"]:
        assert bone in result["front"]
        assert bone in result["side"]


def test_extract_mecanim_2d_manual_adjustments():
    front = np.ones((200, 100, 3), dtype=np.uint8) * 200
    adjustments = {"LeftShoulder": (0.5, 0.4)}
    result = extract_mecanim_2d(front, None, user_adjustments=adjustments)
    assert result["front"]["LeftShoulder"] == (0.5, 0.4)


def test_fallback_2d_all_bones_present():
    fallback = _get_fallback_2d()
    from rigging_engine.config import MECANIM_BONES
    for bone in MECANIM_BONES:
        assert bone in fallback, f"Missing fallback bone: {bone}"
    for bone, (x, y) in fallback.items():
        assert 0.0 <= x <= 1.0, f"{bone} x out of range: {x}"
        assert 0.0 <= y <= 1.0, f"{bone} y out of range: {y}"
