from __future__ import annotations
import numpy as np
from rigging_engine.blendshape_rig import (
    Blendshape,
    BlendshapeRig,
    validate_blendshape_rig,
    make_default_face_shapes,
    STANDARD_FACE_SHAPES,
)


def test_blendshape_creation():
    deltas = np.zeros((100, 3), dtype=np.float32)
    bs = Blendshape(name="Blink_L", vertex_deltas=deltas)
    assert bs.name == "Blink_L"
    assert bs.vertex_deltas.shape == (100, 3)


def test_blendshape_wrong_shape():
    import pytest
    with pytest.raises(ValueError):
        Blendshape(name="bad", vertex_deltas=np.zeros((100,), dtype=np.float32))


def test_rig_add_blendshape():
    rig = BlendshapeRig(base_vertex_count=50)
    deltas = np.random.randn(50, 3).astype(np.float32)
    bs = rig.add_blendshape("JawOpen", deltas)
    assert bs.name == "JawOpen"
    assert len(rig.blendshapes) == 1


def test_rig_add_blendshape_wrong_count():
    import pytest
    rig = BlendshapeRig(base_vertex_count=50)
    with pytest.raises(ValueError):
        rig.add_blendshape("bad", np.zeros((30, 3), dtype=np.float32))


def test_rig_get_blendshape():
    rig = BlendshapeRig(base_vertex_count=10)
    rig.add_blendshape("Blink_L", np.zeros((10, 3), dtype=np.float32))
    bs = rig.get_blendshape("Blink_L")
    assert bs is not None
    assert bs.name == "Blink_L"


def test_rig_get_blendshape_missing():
    rig = BlendshapeRig(base_vertex_count=10)
    assert rig.get_blendshape("nonexistent") is None


def test_rig_remove_blendshape():
    rig = BlendshapeRig(base_vertex_count=10)
    rig.add_blendshape("Blink_L", np.zeros((10, 3), dtype=np.float32))
    rig.remove_blendshape("Blink_L")
    assert rig.get_blendshape("Blink_L") is None


def test_rig_to_dict_roundtrip():
    rig = BlendshapeRig(base_vertex_count=10)
    rig.add_blendshape("Blink_L", np.ones((10, 3), dtype=np.float32))
    rig.metadata["author"] = "test"
    data = rig.to_dict()
    rig2 = BlendshapeRig.from_dict(data)
    assert rig2.base_vertex_count == 10
    assert rig2.get_blendshape("Blink_L") is not None
    assert rig2.metadata["author"] == "test"


def test_validate_rig_clean():
    rig = BlendshapeRig(base_vertex_count=10)
    rig.add_blendshape("Blink_L", np.zeros((10, 3), dtype=np.float32))
    errors = validate_blendshape_rig(rig)
    assert len(errors) == 0


def test_validate_rig_wrong_delta_count():
    rig = BlendshapeRig(base_vertex_count=10)
    rig.blendshapes.append(Blendshape("bad", np.zeros((5, 3), dtype=np.float32)))
    errors = validate_blendshape_rig(rig)
    assert len(errors) == 1
    assert "bad" in errors[0]


def test_validate_rig_duplicate_names():
    rig = BlendshapeRig(base_vertex_count=10)
    rig.add_blendshape("Blink_L", np.zeros((10, 3), dtype=np.float32))
    rig.add_blendshape("Blink_L", np.zeros((10, 3), dtype=np.float32))
    errors = validate_blendshape_rig(rig)
    assert any("duplicate" in e.lower() for e in errors)


def test_make_default_face_shapes():
    rig = make_default_face_shapes(200)
    assert rig.base_vertex_count == 200
    assert len(rig.blendshapes) == len(STANDARD_FACE_SHAPES)
    for name in STANDARD_FACE_SHAPES:
        assert rig.get_blendshape(name) is not None


def test_make_default_face_shapes_validation():
    rig = make_default_face_shapes(200)
    errors = validate_blendshape_rig(rig)
    assert len(errors) == 0


def test_rig_empty():
    rig = BlendshapeRig(base_vertex_count=0)
    errors = validate_blendshape_rig(rig)
    assert len(errors) > 0
