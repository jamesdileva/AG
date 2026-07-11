import pytest
import numpy as np
import cv2
from rigging_engine.image_processor import (
    load_image,
    split_combined_sheet,
    auto_detect_and_split,
)


def test_load_image_nonexistent():
    with pytest.raises(FileNotFoundError):
        load_image("nonexistent.png")


def test_split_combined_sheet_horizontal():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    img[:, :100] = (255, 0, 0)
    img[:, 100:] = (0, 255, 0)
    left, right = split_combined_sheet(img, split_ratio=0.5, orientation="horizontal")
    assert left.shape == (100, 100, 3)
    assert right.shape == (100, 100, 3)
    assert left[0, 0].tolist() == [255, 0, 0]
    assert right[0, 0].tolist() == [0, 255, 0]


def test_split_combined_sheet_vertical():
    img = np.zeros((200, 100, 3), dtype=np.uint8)
    img[:100, :] = (255, 0, 0)
    img[100:, :] = (0, 255, 0)
    top, bottom = split_combined_sheet(img, split_ratio=0.5, orientation="vertical")
    assert top.shape == (100, 100, 3)
    assert bottom.shape == (100, 100, 3)


def test_split_invalid_ratio():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        split_combined_sheet(img, split_ratio=1.0, orientation="horizontal")


def test_split_invalid_orientation():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        split_combined_sheet(img, split_ratio=0.5, orientation="diagonal")


def test_auto_detect_horizontal():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    left, right = auto_detect_and_split(img)
    assert left.shape[1] == 100
    assert right.shape[1] == 100


def test_auto_detect_unsplittable():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        auto_detect_and_split(img)
