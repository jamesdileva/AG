import json
import copy
import numpy as np
from pathlib import Path
from rigging_engine.character_analyzer import (
    analyze_character,
    CHARACTER_DNA_DEFAULTS,
    load_character_dna,
    character_dna_to_json,
    _analyze_image,
    _dominant_color,
    _rgb_to_hex,
    _detect_style,
    _classify_garment,
)


def _fresh_dna() -> dict:
    return copy.deepcopy(CHARACTER_DNA_DEFAULTS)


def _save_img(img: np.ndarray) -> str:
    import cv2, tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        cv2.imwrite(f.name, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        return f.name


def test_defaults():
    dna = analyze_character()
    assert dna["hair"]["style"] == "short"
    assert dna["clothing"]["shirt"] is None
    assert dna["body"]["build"] == "average"
    assert dna["style"] == "generic"


def test_overrides_shallow():
    dna = analyze_character(overrides={"style": "anime"})
    assert dna["style"] == "anime"
    assert dna["hair"]["style"] == "short"


def test_overrides_deep():
    dna = analyze_character(overrides={"hair": {"style": "ponytail", "length": "long"}})
    assert dna["hair"]["style"] == "ponytail"
    assert dna["hair"]["length"] == "long"
    assert dna["hair"]["color"] is None


def test_overrides_clothing():
    dna = analyze_character(overrides={
        "clothing": {"shirt": "hoodie", "pants": "jeans", "shoes": "boots"}
    })
    assert dna["clothing"]["shirt"] == "hoodie"
    assert dna["clothing"]["pants"] == "jeans"
    assert dna["clothing"]["shoes"] == "boots"


def test_skeleton_body_height():
    skeleton = {
        "Hips": (0.0, 0.0, 0.0),
        "Chest": (0.0, 0.35, 0.0),
        "Head": (0.0, 0.75, 0.0),
        "LeftUpperArm": (0.15, 0.3, 0.0),
        "LeftLowerArm": (0.15, 0.05, 0.0),
    }
    dna = analyze_character(skeleton_3d=skeleton)
    assert dna["body"]["height"] == 0.75
    arm_len = 0.25
    torso_len = 0.35
    assert 0.6 < arm_len / torso_len < 0.9
    assert dna["body"]["build"] == "average"


def test_skeleton_lean_build():
    skeleton = {
        "Hips": (0.0, 0.0, 0.0),
        "Chest": (0.0, 0.3, 0.0),
        "Head": (0.0, 0.7, 0.0),
        "LeftUpperArm": (0.15, 0.3, 0.0),
        "LeftLowerArm": (0.15, -0.1, 0.0),
    }
    dna = analyze_character(skeleton_3d=skeleton)
    arm_len = 0.4
    torso_len = 0.3
    assert arm_len / torso_len > 0.9
    assert dna["body"]["build"] == "lean"


def test_skeleton_stocky_build():
    skeleton = {
        "Hips": (0.0, 0.0, 0.0),
        "Chest": (0.0, 0.5, 0.0),
        "Head": (0.0, 0.8, 0.0),
        "LeftUpperArm": (0.15, 0.43, 0.0),
        "LeftLowerArm": (0.15, 0.38, 0.0),
    }
    dna = analyze_character(skeleton_3d=skeleton)
    assert dna["body"]["build"] == "stocky"


def test_save_and_load(tmp_path):
    out = tmp_path / "dna.json"
    dna = analyze_character(overrides={"style": "cartoon"}, save_path=str(out))
    assert out.exists()
    loaded = load_character_dna(str(out))
    assert loaded["style"] == "cartoon"
    assert loaded["hair"]["style"] == "short"


def test_to_json():
    dna = analyze_character(overrides={"hair": {"style": "spikes"}})
    text = character_dna_to_json(dna)
    parsed = json.loads(text)
    assert parsed["hair"]["style"] == "spikes"


def test_analyze_image_populates_hair():
    dna = _fresh_dna()
    img = np.zeros((200, 100, 3), dtype=np.uint8)
    img[:20, :, :] = (50, 30, 20)
    path = _save_img(img)
    try:
        _analyze_image(dna, path)
        assert dna["hair"]["color"] is not None
        assert isinstance(dna["hair"]["color"], str)
        assert dna["hair"]["color"].startswith("#")
    finally:
        import os
        os.unlink(path)


def test_analyze_image_populates_style():
    dna = _fresh_dna()
    img = np.full((100, 100, 3), (200, 200, 200), dtype=np.uint8)
    path = _save_img(img)
    try:
        _analyze_image(dna, path)
        assert dna["style"] in ("anime", "cartoon", "realistic")
    finally:
        import os
        os.unlink(path)


def test_analyze_image_with_landmarks():
    dna = _fresh_dna()
    img = np.full((300, 200, 3), (80, 120, 160), dtype=np.uint8)
    img[10:50, 50:150, :] = (50, 30, 20)
    path = _save_img(img)
    try:
        _analyze_image(dna, path)
        assert dna["style"] is not None
    finally:
        import os
        os.unlink(path)


def test_dominant_color_solid():
    img = np.full((10, 10, 3), (100, 150, 200), dtype=np.uint8)
    assert _dominant_color(img) == (100, 150, 200)


def test_dominant_color_mixed():
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img[:5, :, :] = (200, 50, 50)
    img[5:, :, :] = (50, 200, 50)
    color = _dominant_color(img, k=2)
    assert color[0] > 100 or color[1] > 100


def test_rgb_to_hex():
    assert _rgb_to_hex((255, 0, 0)) == "#ff0000"
    assert _rgb_to_hex((0, 255, 0)) == "#00ff00"
    assert _rgb_to_hex((0, 0, 255)) == "#0000ff"


def test_detect_style_solid():
    img = np.full((50, 50, 3), (200, 200, 200), dtype=np.uint8)
    assert _detect_style(img) == "anime"


def test_detect_style_noisy():
    img = np.random.RandomState(42).randint(0, 256, (50, 50, 3)).astype(np.uint8)
    assert _detect_style(img) == "realistic"


def test_classify_garment_default_shirt():
    result = _classify_garment(None, (120, 120, 120), "shirt")
    assert result == "shirt"


def test_classify_garment_jeans():
    result = _classify_garment(None, (30, 50, 150), "pants")
    assert result == "jeans"
