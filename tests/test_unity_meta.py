import os
import tempfile
from rigging_engine.unity_meta import (
    write_meta_file, write_prefab_meta_file, read_guid_from_meta,
    _generate_guid, _build_human_bones_json, _build_skeleton_json,
)


def test_generate_guid():
    g = _generate_guid()
    assert len(g) == 32
    assert all(c in "0123456789abcdef" for c in g)


def test_build_human_bones_json():
    j = _build_human_bones_json()
    assert "Hips" in j
    assert "Left Foot" in j
    assert "Right Hand" in j
    assert j.startswith("[")
    assert j.endswith("]")


def test_write_meta_file():
    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
        path = f.name
    try:
        meta_path = write_meta_file(path)
        assert meta_path == path + ".meta"
        assert os.path.exists(meta_path)
        with open(meta_path) as f:
            content = f.read()
        assert "guid:" in content
        assert "animationType: 2" in content  # Humanoid
        assert "Hips" in content
        assert "skeleton:" in content
        assert "LeftUpperArmTwist" in content
    finally:
        if os.path.exists(path):
            os.unlink(path)
        if os.path.exists(path + ".meta"):
            os.unlink(path + ".meta")


def test_meta_idempotent():
    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
        path = f.name
    try:
        meta1 = write_meta_file(path)
        meta2 = write_meta_file(path)
        assert meta1 == meta2  # shouldn't overwrite
    finally:
        if os.path.exists(path):
            os.unlink(path)
        if os.path.exists(path + ".meta"):
            os.unlink(path + ".meta")


def test_build_skeleton_json():
    j = _build_skeleton_json()
    assert "Hips" in j
    assert "Spine" in j
    assert '"parent":"Hips"' in j
    assert j.startswith("[")
    assert j.endswith("]")


def test_write_prefab_meta_file():
    with tempfile.NamedTemporaryFile(suffix=".prefab", delete=False) as f:
        path = f.name
    try:
        meta_path = write_prefab_meta_file(path)
        assert meta_path == path + ".meta"
        assert os.path.exists(meta_path)
        with open(meta_path) as f:
            content = f.read()
        assert "guid:" in content
        assert "PrefabImporter" in content
    finally:
        if os.path.exists(path):
            os.unlink(path)
        if os.path.exists(path + ".meta"):
            os.unlink(path + ".meta")


def test_write_prefab_meta_file_with_guid():
    with tempfile.NamedTemporaryFile(suffix=".prefab", delete=False) as f:
        path = f.name
    guid = "aabbccdd11223344aabbccdd11223344"
    try:
        meta_path = write_prefab_meta_file(path, guid=guid)
        with open(meta_path) as f:
            content = f.read()
        assert guid in content
    finally:
        if os.path.exists(path):
            os.unlink(path)
        if os.path.exists(path + ".meta"):
            os.unlink(path + ".meta")


def test_read_guid_from_meta():
    with tempfile.NamedTemporaryFile(suffix=".meta", mode="w", delete=False) as f:
        f.write("fileFormatVersion: 2\nguid: abc1234567890abcdef1234567890ab\n")
        path = f.name
    try:
        guid = read_guid_from_meta(path)
        assert guid == "abc1234567890abcdef1234567890ab"
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_read_guid_from_missing_file():
    guid = read_guid_from_meta("nonexistent.meta")
    assert len(guid) == 32
    assert all(c in "0123456789abcdef" for c in guid)
