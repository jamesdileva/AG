import os
import tarfile
import tempfile
from io import BytesIO
from rigging_engine.unity_package_builder import build_unitypackage
from rigging_engine.unity_material import make_urp_lit_material, _compose_material_specs


def test_build_unitypackage_creates_file():
    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
        f.write(b"mock glb content")
        glb_path = f.name
    try:
        upkg_path = build_unitypackage(glb_path)
        assert upkg_path.endswith(".unitypackage")
        assert os.path.exists(upkg_path)
        assert os.path.getsize(upkg_path) > 0
    finally:
        for p in [glb_path, glb_path + ".meta",
                  glb_path.replace(".glb", ".prefab"),
                  glb_path.replace(".glb", ".prefab") + ".meta",
                  glb_path.replace(".glb", ".controller"),
                  glb_path.replace(".glb", ".controller") + ".meta",
                  glb_path.replace(".glb", ".unitypackage")]:
            if os.path.exists(p):
                os.unlink(p)


def test_build_unitypackage_contains_entries():
    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
        f.write(b"mock glb content")
        glb_path = f.name
    try:
        upkg_path = build_unitypackage(glb_path)
        with tarfile.open(upkg_path, "r:gz") as tar:
            names = tar.getnames()
        glb_entry = any(n.endswith("/asset") and not n.endswith(".meta/asset") for n in names)
        assert glb_entry, f"No glb asset entry found in {names}"
        has_pathname = any(n.endswith("/pathname") for n in names)
        assert has_pathname, f"No pathname found in {names}"
        has_meta = any(n.endswith("/asset.meta") for n in names)
        assert has_meta, f"No asset.meta found in {names}"
    finally:
        for p in [glb_path, glb_path + ".meta",
                  glb_path.replace(".glb", ".prefab"),
                  glb_path.replace(".glb", ".prefab") + ".meta",
                  glb_path.replace(".glb", ".controller"),
                  glb_path.replace(".glb", ".controller") + ".meta",
                  glb_path.replace(".glb", ".unitypackage")]:
            if os.path.exists(p):
                os.unlink(p)


def test_build_unitypackage_uses_custom_output():
    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
        f.write(b"mock")
        glb_path = f.name
    custom_out = glb_path.replace(".glb", "_custom.unitypackage")
    try:
        result = build_unitypackage(glb_path, output_path=custom_out)
        assert result == custom_out
        assert os.path.exists(custom_out)
    finally:
        for p in [glb_path, glb_path + ".meta",
                  glb_path.replace(".glb", ".prefab"),
                  glb_path.replace(".glb", ".prefab") + ".meta",
                  glb_path.replace(".glb", ".controller"),
                  glb_path.replace(".glb", ".controller") + ".meta",
                  custom_out]:
            if os.path.exists(p):
                os.unlink(p)


def test_build_unitypackage_custom_asset_folder():
    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
        f.write(b"mock")
        glb_path = f.name
    try:
        upkg_path = build_unitypackage(glb_path, asset_folder="Assets/CustomCharacters")
        with tarfile.open(upkg_path, "r:gz") as tar:
            pathnames = []
            for m in tar.getmembers():
                if m.name.endswith("/pathname"):
                    f = tar.extractfile(m)
                    if f:
                        pathnames.append(f.read().decode("utf-8"))
        assert any("Assets/CustomCharacters" in p for p in pathnames)
    finally:
        for p in [glb_path, glb_path + ".meta",
                  glb_path.replace(".glb", ".prefab"),
                  glb_path.replace(".glb", ".prefab") + ".meta",
                  glb_path.replace(".glb", ".controller"),
                  glb_path.replace(".glb", ".controller") + ".meta",
                  glb_path.replace(".glb", ".unitypackage")]:
            if os.path.exists(p):
                os.unlink(p)


def _write_tmp_png():
    p = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
    with open(p, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
    return p


def test_unity_material_yaml_is_urp_lit():
    mat, meta, guid = make_urp_lit_material(
        "SkinMat", base_color=(0.86, 0.72, 0.62, 1.0), smoothness=0.55,
        emission_color=(1.0, 0.0, 0.0), emissive_intensity=1.0,
    )
    assert "f5f1f6a38e13c8f4ea5f66c9aba2a2f1" in mat  # URP Lit shader GUID
    assert "m_Name: SkinMat" in mat
    assert "_EmissionColor" in mat
    assert "MaterialImporter" in meta or "guid:" in meta


def test_build_unitypackage_includes_materials():
    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
        f.write(b"mock glb content")
        glb_path = f.name
    png = _write_tmp_png()
    try:
        upkg_path = build_unitypackage(
            glb_path,
            materials=[
                {"name": "SkinMat", "base_color": (0.86, 0.72, 0.62, 1.0),
                 "smoothness": 0.55, "textures": {"albedo": png, "normal": png}},
                {"name": "ShirtMat", "base_color": (0.2, 0.4, 0.8, 1.0)},
            ],
        )
        with tarfile.open(upkg_path, "r:gz") as tar:
            pathnames = []
            from collections import defaultdict
            pathname_by_guid: dict[str, str] = {}
            mat_count = 0
            for m in tar.getmembers():
                if m.name.endswith("/pathname"):
                    f = tar.extractfile(m)
                    if f:
                        val = f.read().decode("utf-8")
                        pathnames.append(val)
                        guid_dir = m.name.split("/")[0]
                        pathname_by_guid[guid_dir] = val
            for m in tar.getmembers():
                if not m.name.endswith("/pathname"):
                    continue
                guid_dir = m.name.split("/")[0]
                f = tar.extractfile(m)
                if f:
                    pathname_by_guid[guid_dir] = f.read().decode("utf-8")
            for m in tar.getmembers():
                if not m.name.endswith("/asset") or m.name.endswith(".meta/asset"):
                    continue
                guid_dir = m.name.split("/")[0]
                pn = pathname_by_guid.get(guid_dir, "")
                if pn.endswith(".mat"):
                    mat_count += 1
            assert mat_count == 2, f"expected 2 mat assets"
            assert any(p.replace("\\", "/").endswith("Materials/SkinMat.mat") for p in pathnames)
            assert any(p.replace("\\", "/").endswith("Materials/ShirtMat.mat") for p in pathnames)
            assert any("Textures" in p.replace("\\", "/") for p in pathnames)
    finally:
        for p in [glb_path, glb_path + ".meta",
                  glb_path.replace(".glb", ".prefab"),
                  glb_path.replace(".glb", ".prefab") + ".meta",
                  glb_path.replace(".glb", ".controller"),
                  glb_path.replace(".glb", ".controller") + ".meta",
                  glb_path.replace(".glb", ".unitypackage"), png]:
            if os.path.exists(p):
                os.unlink(p)


def test_compose_material_specs_one_per_slot():
    parts = [
        {"name": "body", "material": "skin", "is_skin": True},
        {"name": "Shirt", "material": "cloth", "color": (0.2, 0.4, 0.8, 1.0)},
        {"name": "EyeGlow", "material": "eye", "emissive": (1.0, 0.0, 0.0)},
        {"name": "Shirt2", "material": "cloth", "color": (0.2, 0.4, 0.8, 1.0)},
    ]
    specs = _compose_material_specs(parts)
    slots = {s["name"] for s in specs}
    assert "skinMat" in slots
    assert "clothMat" in slots
    assert "eyeMat" in slots
    assert len(specs) == 3  # cloth deduplicated
