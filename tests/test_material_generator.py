import json
import struct
import io
import tempfile
import os
from PIL import Image
from rigging_engine.material_generator import (
    make_material,
    embed_image_as_texture,
    generate_normal_map,
    generate_metallic_roughness_map,
    MATERIAL_PRESETS,
)


def test_make_material_skin():
    mat = make_material("skin")
    pbr = mat["pbrMetallicRoughness"]
    assert pbr["metallicFactor"] == 0.0
    assert pbr["roughnessFactor"] == 0.8
    assert pbr["baseColorFactor"] == [0.8, 0.7, 0.6, 1.0]


def test_make_material_metal():
    mat = make_material("metal")
    pbr = mat["pbrMetallicRoughness"]
    assert pbr["metallicFactor"] == 0.9
    assert pbr["roughnessFactor"] == 0.2


def test_make_material_with_base_color():
    mat = make_material(base_color=[1.0, 0.0, 0.0])
    assert mat["pbrMetallicRoughness"]["baseColorFactor"] == [1.0, 0.0, 0.0, 1.0]


def test_make_material_with_texture():
    mat = make_material(base_color_texture_idx=1)
    assert mat["pbrMetallicRoughness"]["baseColorTexture"]["index"] == 1


def test_make_material_with_normal():
    mat = make_material(normal_texture_idx=2)
    assert mat["normalTexture"]["index"] == 2


def test_embed_image_as_texture():
    gltf: dict = {}
    buf = bytearray()
    png_data = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    tex_idx = embed_image_as_texture(png_data, "image/png", gltf, buf)
    assert tex_idx == 0
    assert "images" in gltf
    assert "textures" in gltf
    assert "bufferViews" in gltf
    assert gltf["images"][0]["mimeType"] == "image/png"
    assert gltf["images"][0]["bufferView"] == 0
    assert gltf["textures"][0]["source"] == 0
    assert len(buf) == len(png_data) + (4 - len(png_data) % 4) % 4


def test_embed_multiple_textures_sequential():
    gltf: dict = {}
    buf = bytearray()
    tex1 = embed_image_as_texture(b"\x00" * 10, "image/png", gltf, buf)
    tex2 = embed_image_as_texture(b"\x00" * 10, "image/png", gltf, buf)
    assert tex1 == 0
    assert tex2 == 1
    assert len(gltf["images"]) == 2
    assert len(gltf["textures"]) == 2


def test_all_presets_have_required_keys():
    for name, preset in MATERIAL_PRESETS.items():
        assert "baseColorFactor" in preset, f"{name} missing baseColorFactor"
        assert "metallicFactor" in preset, f"{name} missing metallicFactor"
        assert "roughnessFactor" in preset, f"{name} missing roughnessFactor"
        assert len(preset["baseColorFactor"]) == 4, f"{name} baseColorFactor must be 4 floats"


def _make_test_image() -> str:
    img = Image.new("RGB", (64, 64), (128, 128, 128))
    for x in range(64):
        for y in range(64):
            c = int(128 + 64 * ((x + y) % 2))
            img.putpixel((x, y), (c, c, c))
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        img.save(f.name)
        return f.name


def test_generate_normal_map_returns_png():
    path = _make_test_image()
    try:
        data = generate_normal_map(path, width=16, height=16)
        assert len(data) > 0
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_generate_normal_map_size():
    path = _make_test_image()
    try:
        data = generate_normal_map(path, width=32, height=32)
        img = Image.open(io.BytesIO(data))
        assert img.size == (32, 32)
        assert img.mode == "RGB"
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_generate_normal_map_strength():
    path = _make_test_image()
    try:
        weak = generate_normal_map(path, width=32, height=32, strength=0.1)
        strong = generate_normal_map(path, width=32, height=32, strength=5.0)
        assert len(weak) > 0
        assert len(strong) > 0
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_generate_metallic_roughness_map_returns_png():
    path = _make_test_image()
    try:
        data = generate_metallic_roughness_map(path, width=16, height=16)
        assert len(data) > 0
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_generate_metallic_roughness_map_size():
    path = _make_test_image()
    try:
        data = generate_metallic_roughness_map(path, width=32, height=32)
        img = Image.open(io.BytesIO(data))
        assert img.size == (32, 32)
        assert img.mode == "RGB"
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_generate_metallic_roughness_map_with_dna():
    path = _make_test_image()
    dna = {"accessories": [{"type": "belt", "color": [0.2, 0.2, 0.2]}]}
    try:
        data = generate_metallic_roughness_map(path, width=32, height=32, character_dna=dna)
        assert len(data) > 0
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_generate_metallic_roughness_map_defaults():
    path = _make_test_image()
    try:
        data = generate_metallic_roughness_map(path, width=32, height=32, default_metalness=0.5, default_roughness=0.5)
        assert len(data) > 0
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_material_in_glb_context():
    from rigging_engine.gltf_exporter import build_gltf, write_glb
    from rigging_engine.config import MECANIM_BONES
    import tempfile, os
    skel = {}
    for i, bone in enumerate(MECANIM_BONES):
        skel[bone] = (0.0, i * 0.05, 0.0)
    gltf = build_gltf(skel)
    gltf["materials"] = [make_material("skin"), make_material("cloth")]
    gltf["meshes"] = [{"primitives": [{"attributes": {}, "material": 0}]}]
    gltf["materials"] = [make_material("skin"), make_material("cloth")]
    gltf["meshes"] = [{"primitives": [{"attributes": {}, "material": 0}]}]
    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
        path = f.name
    try:
        result = write_glb(gltf, b"", path)
        assert os.path.exists(result)
    finally:
        if os.path.exists(path):
            os.unlink(path)
