import os
import tempfile
from rigging_engine.unity_prefab import write_prefab_file


def test_write_prefab_file():
    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
        path = f.name
    try:
        prefab_path = write_prefab_file(path)
        assert prefab_path == path.rsplit(".", 1)[0] + ".prefab"
        assert os.path.exists(prefab_path)
        with open(prefab_path) as f:
            content = f.read()
        assert "MonoBehaviour" in content
        assert "Transform" in content
        assert "GameObject" in content
        assert "guid:" in content
    finally:
        if os.path.exists(path):
            os.unlink(path)
        prefab = path.rsplit(".", 1)[0] + ".prefab"
        if os.path.exists(prefab):
            os.unlink(prefab)


def test_prefab_with_meta():
    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
        glb_path = f.name
    meta_path = glb_path + ".meta"
    test_guid = "abcdef1234567890abcdef1234567890"
    try:
        with open(meta_path, "w") as f:
            f.write(f"fileFormatVersion: 2\nguid: {test_guid}\n")
        prefab_path = write_prefab_file(glb_path)
        with open(prefab_path) as f:
            content = f.read()
        assert test_guid in content
    finally:
        if os.path.exists(glb_path):
            os.unlink(glb_path)
        if os.path.exists(meta_path):
            os.unlink(meta_path)
        prefab = glb_path.rsplit(".", 1)[0] + ".prefab"
        if os.path.exists(prefab):
            os.unlink(prefab)


def test_prefab_idempotent():
    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
        path = f.name
    try:
        prefab1 = write_prefab_file(path)
        prefab2 = write_prefab_file(path)
        assert prefab1 == prefab2
    finally:
        if os.path.exists(path):
            os.unlink(path)
        prefab = path.rsplit(".", 1)[0] + ".prefab"
        if os.path.exists(prefab):
            os.unlink(prefab)
