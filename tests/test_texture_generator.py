from __future__ import annotations
import struct
import numpy as np
from rigging_engine.texture_generator import (
    compute_vertex_colors,
    generate_uv_coordinates,
    generate_texture_map,
    _synthesize_back_palette,
    _average_image_color,
    _hex_to_rgb,
)
from rigging_engine.gltf_exporter import build_gltf_with_mesh


def test_compute_vertex_colors_default():
    positions = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    colors = compute_vertex_colors(positions, source_image_path=None, default_color=(0.5, 0.3, 0.1))
    assert len(colors) == 6
    assert colors == [0.5, 0.3, 0.1, 0.5, 0.3, 0.1]


def test_compute_vertex_colors_from_image(tmp_path):
    img_path = tmp_path / "test.png"
    try:
        from PIL import Image
    except ImportError:
        return
    img = Image.new("RGB", (4, 4), (255, 0, 0))
    img.putpixel((2, 2), (0, 255, 0))
    img.save(str(img_path))

    positions = [0.0, 0.0, 0.0]
    colors = compute_vertex_colors(positions, source_image_path=str(img_path))
    assert len(colors) == 3
    r, g, b = colors
    assert 0.0 <= r <= 1.0
    assert 0.0 <= g <= 1.0
    assert 0.0 <= b <= 1.0


def test_generate_uv_coordinates():
    positions = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0]
    uvs = generate_uv_coordinates(positions)
    assert len(uvs) == 4
    assert 0.0 <= uvs[0] <= 1.0
    assert 0.0 <= uvs[1] <= 1.0


def _synthetic_points():
    return {
        "Hips": (0.0, 0.0, 0.0),
        "Spine": (0.0, 0.3, 0.0),
        "Chest": (0.0, 0.6, 0.0),
        "Neck": (0.0, 0.9, 0.0),
        "Head": (0.0, 1.1, 0.0),
        "LeftShoulder": (-0.2, 0.6, 0.0),
        "LeftUpperArm": (-0.35, 0.55, 0.0),
        "LeftLowerArm": (-0.5, 0.35, 0.0),
        "LeftHand": (-0.6, 0.15, 0.0),
        "RightShoulder": (0.2, 0.6, 0.0),
        "RightUpperArm": (0.35, 0.55, 0.0),
        "RightLowerArm": (0.5, 0.35, 0.0),
        "RightHand": (0.6, 0.15, 0.0),
        "LeftUpperLeg": (-0.15, -0.3, 0.0),
        "LeftLowerLeg": (-0.15, -0.7, 0.0),
        "LeftFoot": (-0.15, -1.0, 0.0),
        "RightUpperLeg": (0.15, -0.3, 0.0),
        "RightLowerLeg": (0.15, -0.7, 0.0),
        "RightFoot": (0.15, -1.0, 0.0),
    }


def test_build_gltf_with_texture(tmp_path):
    points = _synthetic_points()
    gltf, binary = build_gltf_with_mesh(
        points, y_up=True, global_scale=1.0, thickness_ratio=0.08,
        source_image_path=None,
    )
    names = [a.get("name", "") for a in gltf.get("accessors", [])]
    assert any(a.get("type") == "VEC3" for a in gltf.get("accessors", []))
    accessors = gltf["accessors"]
    assert accessors[0]["type"] == "VEC3"


def test_compute_vertex_colors_with_normals_backface():
    positions = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    normals = [0.0, 0.0, -1.0, 0.0, 0.0, 1.0]
    colors = compute_vertex_colors(
        positions, source_image_path=None,
        normals=normals, default_color=(0.7, 0.3, 0.1),
    )
    assert len(colors) == 6
    assert colors[:3] == [0.7, 0.3, 0.1]
    assert colors[3:] == [0.7, 0.3, 0.1]


def test_compute_vertex_colors_backface_masked(tmp_path):
    from PIL import Image
    img_path = tmp_path / "test_back.png"
    img = Image.new("RGB", (4, 4), (200, 100, 50))
    img.save(str(img_path))

    positions = [0.0, 0.0, 0.0]
    normals = [0.0, 0.0, 1.0]
    colors = compute_vertex_colors(
        positions, source_image_path=str(img_path),
        normals=normals,
    )
    assert len(colors) == 3
    r, g, b = colors
    assert 0.0 <= r <= 1.0
    assert 0.0 <= g <= 1.0
    assert 0.0 <= b <= 1.0


def test_synthesize_back_color_from_dna():
    img_data = (4, 4, [100] * (4 * 4 * 3))
    palette = _synthesize_back_palette(img_data, character_dna={"skin_color": "#ff8800"})
    color = palette["default"]
    assert len(color) == 3
    assert abs(color[0] - 1.0) < 0.01
    assert abs(color[1] - 0.53) < 0.02
    assert abs(color[2] - 0.0) < 0.01


def test_synthesize_back_color_fallback():
    img_data = (2, 2, [255, 0, 0, 0, 255, 0, 0, 0, 255, 128, 128, 128])
    palette = _synthesize_back_palette(img_data)
    color = palette["default"]
    assert len(color) == 3
    assert 0.0 <= color[0] <= 1.0
    assert 0.0 <= color[1] <= 1.0
    assert 0.0 <= color[2] <= 1.0


def test_hex_to_rgb():
    assert _hex_to_rgb("#ff0000") == [1.0, 0.0, 0.0]
    assert _hex_to_rgb("#00ff00") == [0.0, 1.0, 0.0]
    assert _hex_to_rgb("#0000ff") == [0.0, 0.0, 1.0]
    assert _hex_to_rgb("#ffffff") == [1.0, 1.0, 1.0]


def test_hex_to_rgb_invalid():
    assert _hex_to_rgb("abc") == [0.5, 0.5, 0.5]


def test_average_image_color():
    pixels = [255, 0, 0, 0, 255, 0, 0, 0, 255]
    img_data = (1, 3, pixels)
    avg = _average_image_color(img_data)
    assert len(avg) == 3
    assert abs(avg[0] - 85/255) < 0.01
    assert abs(avg[1] - 85/255) < 0.01
    assert abs(avg[2] - 85/255) < 0.01


def test_generate_texture_map_no_source():
    result = generate_texture_map([0.0, 0.0, 0.0], source_image_path=None)
    assert result is None


def test_generate_texture_map_with_source(tmp_path):
    from PIL import Image
    img_path = tmp_path / "tex_src.png"
    img = Image.new("RGB", (8, 8), (100, 150, 200))
    img.save(str(img_path))

    result = generate_texture_map(
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        source_image_path=str(img_path),
        resolution=16,
    )
    assert result is not None
    assert isinstance(result, bytes)


def test_build_gltf_with_texture_includes_color_accessor(tmp_path):
    img_path = tmp_path / "tex.png"
    try:
        from PIL import Image
    except ImportError:
        return
    img = Image.new("RGB", (8, 8), (100, 150, 200))
    img.save(str(img_path))

    points = _synthetic_points()
    gltf, binary = build_gltf_with_mesh(
        points, y_up=True, global_scale=1.0, thickness_ratio=0.08,
        source_image_path=str(img_path),
    )
    accessors = gltf["accessors"]
    vec3_count = sum(1 for a in accessors if a["type"] == "VEC3")
    assert vec3_count >= 2
    assert gltf["meshes"][0]["primitives"][0]["attributes"].get("COLOR_0") is not None
