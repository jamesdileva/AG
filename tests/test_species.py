from __future__ import annotations

import math

from rigging_engine.procedural_skeleton import get_procedural_skeleton
from rigging_engine.character_mesh import _build_all_submeshes
from rigging_engine.gltf_exporter import BONE_HIERARCHY, validate_mecanim_compliance, build_gltf_with_mesh
from rigging_engine.face_mesh import build_face_meshes


def _node_indices(sk):
    return {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in sk}


def _merge_verts(parts):
    face = [p for p in parts if p["name"] == "face"][0]
    body = [p for p in parts if p["name"] == "body"][0]
    return len(face["positions"]) // 3, len(body["positions"]) // 3


def test_human_has_no_species_bones():
    sk = get_procedural_skeleton("default", symmetric=True, features={})
    for b in ("Tail", "LeftEar", "RightEar", "Snout", "Brow", "Jaw"):
        assert b not in sk, f"{b} should not exist for a human"


def test_orc_has_species_bones_and_meshes():
    feat = {"brow": True, "snout": True, "ears": True, "tail": True}
    dna = {"features": feat, "skin_color": "light", "eye_color": "brown",
           "face": {}, "belly": 1.0, "clothing": {}, "accessories": {}}
    sk = get_procedural_skeleton("default", symmetric=True, features=feat)
    node = _node_indices(sk)
    for b in ("Tail", "LeftEar", "RightEar", "Snout", "Brow"):
        assert b in sk, f"{b} missing for orc"
    parts = _build_all_submeshes(sk, node, dna, 0.08)
    face_verts, body_verts = _merge_verts(parts)
    # Orc carries more geometry than a human (muzzle/brows/tail/ears).
    human_sk = get_procedural_skeleton("default", symmetric=True, features={})
    human_parts = _build_all_submeshes(human_sk, _node_indices(human_sk),
                                        {"features": {}, "face": {}, "belly": 1.0,
                                         "clothing": {}, "accessories": {}}, 0.08)
    h_face, h_body = _merge_verts(human_parts)
    assert face_verts > h_face, "orc face should have more verts than human"


def test_goblin_has_third_eye():
    feat = {"ears": True, "snout": True, "extra_eyes": True}
    sk = get_procedural_skeleton("default", symmetric=True, features=feat)
    node = _node_indices(sk)
    dna = {"features": feat, "skin_color": "light", "eye_color": "brown", "face": {}}
    meshes = build_face_meshes(sk, BONE_HIERARCHY, node, 0.08, face_dna=dna, features=feat)
    names = [m["name"] for m in meshes]
    assert "ThirdEye" in names, "goblin should grow a third eye"
    assert "Muzzle" in names, "goblin should grow a muzzle"


def test_elf_has_pointy_ears():
    feat = {"ears": True}
    sk = get_procedural_skeleton("default", symmetric=True, features=feat)
    node = _node_indices(sk)
    dna = {"features": feat, "skin_color": "light", "eye_color": "brown", "face": {}}
    meshes = build_face_meshes(sk, BONE_HIERARCHY, node, 0.08, face_dna=dna, features=feat)
    names = [m["name"] for m in meshes]
    assert "LeftEar" in names and "RightEar" in names


def test_mecanim_compliance_for_all_species():
    for species, feat in [
        ("human", {}),
        ("orc", {"brow": True, "snout": True, "ears": True, "tail": True}),
        ("goblin", {"ears": True, "snout": True, "extra_eyes": True}),
        ("elf", {"ears": True}),
    ]:
        dna = {"features": feat, "skin_color": "light", "eye_color": "brown",
               "face": {}, "belly": 1.0, "clothing": {}, "accessories": {},
               "body_type": "average"}
        sk = get_procedural_skeleton("default", symmetric=True, features=feat)
        gltf, _ = build_gltf_with_mesh(sk, thickness_ratio=0.08, character_dna=dna)
        rep = validate_mecanim_compliance(gltf)
        assert rep["compliant"], f"{species} not Mecanim compliant: {rep['bones_missing']}"


def test_clothing_shell_works_with_species_bones():
    """Clothing shell must not crash when the body has extra species bones."""
    from rigging_engine.character_mesh import _generate_procedural
    import tempfile, os
    dna = {"features": {"brow": True, "snout": True, "ears": True, "tail": True},
           "skin_color": "green", "eye_color": "red", "face": {"nose_size": 1.3},
           "belly": 1.0, "clothing": {"shirt": {"color": "red"}, "pants": {"color": "blue"}},
           "accessories": {}, "body_type": "average"}
    out = os.path.join(tempfile.mkdtemp(), "orc.zip")
    r = _generate_procedural(output_path=out, character_dna=dna,
                             skeleton_preset="default", bake_textures=False)
    assert os.path.exists(out)
    assert r["num_verts"] > 0


def test_species_bundle_proportions():
    """apply_species_bundle must shape proportions (orc wide/tall, goblin short)."""
    from rigging_engine.species_presets import apply_species_bundle
    human = apply_species_bundle({"species": "human"}, "human")["proportions"]
    orc = apply_species_bundle({"species": "orc"}, "orc")["proportions"]
    goblin = apply_species_bundle({"species": "goblin"}, "goblin")["proportions"]
    assert orc["shoulder_width"] > human["shoulder_width"]
    assert orc["height"] > human["height"]
    assert goblin["height"] < human["height"]
    assert orc["head_size"] > human["head_size"]


def test_body_shape_changes_hip_shoulder_radii():
    """feminine > masculine hip radius; masculine > feminine shoulder radius."""
    from rigging_engine.mesh_builder import radii_for
    fem_hip = radii_for("Hips", 0.3, girth=1.0, body_shape="feminine")[0]
    masc_hip = radii_for("Hips", 0.3, girth=1.0, body_shape="masculine")[0]
    fem_sh = radii_for("LeftShoulder", 0.3, girth=1.0, body_shape="feminine")[0]
    masc_sh = radii_for("LeftShoulder", 0.3, girth=1.0, body_shape="masculine")[0]
    assert fem_hip > masc_hip
    assert masc_sh > fem_sh


def test_girth_scales_radii():
    from rigging_engine.mesh_builder import radii_for
    thin = radii_for("Chest", 0.3, girth=0.8, body_shape="androgynous")[0]
    fat = radii_for("Chest", 0.3, girth=1.4, body_shape="androgynous")[0]
    assert fat > thin

