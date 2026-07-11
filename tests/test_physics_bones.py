from rigging_engine.physics_bones import build_physics_bones, get_physics_hierarchy


def test_no_hair_no_clothing_returns_empty():
    points = {"Head": (0.0, 1.0, 0.0), "Chest": (0.0, 0.5, 0.0)}
    result = build_physics_bones(points)
    assert result == {}


def test_short_hair_no_bones():
    points = {"Head": (0.0, 1.0, 0.0)}
    hair = [{"positions": [0.0, 0.95, 0.0]}]  # short, within 0.08 threshold
    result = build_physics_bones(points, hair_meshes=hair)
    assert result == {}


def test_long_hair_generates_bones():
    points = {"Head": (0.0, 1.0, 0.0)}
    hair = [{"positions": [0.0, 0.5, 0.0] * 10}]  # extends 0.5 below head
    result = build_physics_bones(points, hair_meshes=hair)
    assert len(result) > 0
    assert any(k.startswith("Hair_Strand_") for k in result)
    for name, pos in result.items():
        assert pos[1] < 1.0  # below head


def test_hair_bones_named_correctly():
    points = {"Head": (0.0, 1.0, 0.0)}
    hair = [{"positions": [0.0, 0.3, 0.0] * 10}]
    result = build_physics_bones(points, hair_meshes=hair)
    keys = sorted(result.keys())
    for i, name in enumerate(keys):
        assert name == f"Hair_Strand_{i}"


def test_hair_hierarchy():
    points = {"Head": (0.0, 1.0, 0.0)}
    hair = [{"positions": [0.0, 0.3, 0.0] * 10}]
    extra = build_physics_bones(points, hair_meshes=hair)
    hierarchy = get_physics_hierarchy(extra, points)
    assert len(hierarchy) == len(extra)
    for i, (child, parent) in enumerate(hierarchy):
        if i == 0:
            assert parent == "Head"
        else:
            assert parent == f"Hair_Strand_{i-1}"


def test_clothing_cape_no_bones_short():
    points = {"Chest": (0.0, 0.5, 0.0), "Hips": (0.0, 0.0, 0.0)}
    clothing = [{"positions": [0.0, 0.45, 0.0]}]  # short, within 0.12 threshold
    result = build_physics_bones(points, clothing_meshes=clothing)
    assert result == {}


def test_clothing_cape_generates_bones():
    points = {"Chest": (0.0, 0.5, 0.0), "Hips": (0.0, 0.0, 0.0)}
    clothing = [{"positions": [0.0, 0.2, 0.0] * 10}]  # extends 0.3 below chest
    result = build_physics_bones(points, clothing_meshes=clothing)
    assert len(result) > 0
    assert any(k.startswith("Cape_Chain_") for k in result)


def test_cape_hierarchy():
    points = {"Chest": (0.0, 0.5, 0.0), "Hips": (0.0, 0.0, 0.0)}
    clothing = [{"positions": [0.0, 0.15, 0.0] * 10}]
    extra = build_physics_bones(points, clothing_meshes=clothing)
    hierarchy = get_physics_hierarchy(extra, points)
    for i, (child, parent) in enumerate(hierarchy):
        if i == 0:
            assert parent == "Chest"
        else:
            assert parent == f"Cape_Chain_{i-1}"


def test_hair_and_clothing_together():
    points = {"Head": (0.0, 1.0, 0.0), "Chest": (0.0, 0.5, 0.0)}
    hair = [{"positions": [0.0, 0.3, 0.0] * 10}]
    clothing = [{"positions": [0.0, 0.15, 0.0] * 10}]
    result = build_physics_bones(points, hair_meshes=hair, clothing_meshes=clothing)
    assert len(result) >= 4  # 2-3 hair + 1-2 cape
    hair_keys = [k for k in result if k.startswith("Hair_")]
    cape_keys = [k for k in result if k.startswith("Cape_")]
    assert len(hair_keys) > 0
    assert len(cape_keys) > 0


def test_hair_bones_in_glb():
    from rigging_engine.gltf_exporter import build_gltf_with_mesh
    from rigging_engine.config import MECANIM_BONES
    points = {}
    for i, bone in enumerate(MECANIM_BONES):
        points[bone] = (0.0, i * 0.05, 0.0)
    nv = 7
    hair = [{"name": "Hair", "positions": [0.0, 0.0, 0.0] * nv, "normals": [0.0, 1.0, 0.0] * nv,
             "indices": [0, 1, 2], "joints": [0, 0, 0, 0] * nv,
             "weights": [1.0, 0.0, 0.0, 0.0] * nv, "color": [0.1, 0.1, 0.1]}]
    gltf, _ = build_gltf_with_mesh(points, hair_meshes=hair)
    node_names = [n["name"] for n in gltf["nodes"]]
    hair_nodes = [n for n in node_names if n.startswith("Hair_")]
    assert len(hair_nodes) > 0
