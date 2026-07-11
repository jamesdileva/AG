import os
import tarfile
import tempfile
from io import BytesIO
from rigging_engine.unity_package_builder import build_unitypackage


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
