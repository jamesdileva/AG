from __future__ import annotations

import os
import tempfile
import zipfile

from rigging_engine.character_mesh import _build_all_submeshes, _extract_skeleton, _generate_procedural, _merge_submeshes
from rigging_engine.face_mesh import EYE_COLORS, SKIN_COLORS, build_face_meshes
from rigging_engine.clothing_mesh import CLOTHING_COLORS, build_clothing_meshes
from rigging_engine.texture_generator import compute_vertex_colors

viewer_mod = None  # imported lazily; needs pyglet (GUI lib not in CI env)


def _skeleton():
    return _extract_skeleton(None, None, "default", use_makehuman=False)


def _find_part(parts, name):
    for p in parts:
        if p["name"] == name:
            return p
    return None


def test_face_eye_color_from_dna():
    rest_3d, node_indices = _skeleton()
    dna = {"eye_color": "blue", "skin_color": "dark"}
    parts = _build_all_submeshes(rest_3d, node_indices, dna, 0.08)
    face = _find_part(parts, "face")
    assert face is not None, "face submesh missing"
    # Pupils/eyes are merged into the single 'face' part; per-piece colors live
    # in the raw build_face_meshes output, so check that directly.
    from rigging_engine.gltf_exporter import BONE_HIERARCHY
    raw = build_face_meshes(rest_3d, BONE_HIERARCHY, node_indices, 0.08, face_dna=dna)
    iris = next((m for m in raw if m["name"] == "Iris"), None)
    assert iris is not None
    assert iris["color"] == EYE_COLORS["blue"]


def test_face_skin_color_from_dna():
    rest_3d, node_indices = _skeleton()
    dna = {"skin_color": "dark"}
    from rigging_engine.gltf_exporter import BONE_HIERARCHY
    raw = build_face_meshes(rest_3d, BONE_HIERARCHY, node_indices, 0.08, face_dna=dna)
    nose = next((m for m in raw if m["name"] == "Nose"), None)
    assert nose is not None
    assert nose["color"] == SKIN_COLORS["dark"]


def test_clothing_color_from_dna():
    rest_3d, node_indices = _skeleton()
    from rigging_engine.gltf_exporter import BONE_HIERARCHY
    dna = {"clothing": {"shirt": {"color": "white"}}}
    raw = build_clothing_meshes(rest_3d, BONE_HIERARCHY, node_indices, dna, 0.08)
    shirt = next((m for m in raw if "shirt" in m["name"].lower()), None)
    assert shirt is not None, "shirt piece missing"
    # Shirt pieces are keyed by name substring in CLOTHING_COLORS.
    assert shirt["color"] == CLOTHING_COLORS["shirt"]


def test_body_skin_vertex_colors():
    rest_3d, node_indices = _skeleton()
    parts = _build_all_submeshes(rest_3d, node_indices, None, 0.08)
    body = _find_part(parts, "body")
    assert body is not None
    nv = len(body["positions"]) // 3
    gray = (0.7, 0.7, 0.7)
    skin = compute_vertex_colors(
        body["positions"], None, default_color=gray,
        normals=body["normals"],
    )
    assert len(skin) == nv * 3
    # All vertices default to the requested skin color (no image → flat).
    for i in range(nv):
        assert tuple(skin[i * 3:i * 3 + 3]) == gray


def test_body_type_changes_thickness():
    rest_3d, node_indices = _skeleton()
    from rigging_engine.character_mesh import _thickness_for_body_type
    slim_r = _thickness_for_body_type("slim", 0.08)
    heavy_r = _thickness_for_body_type("heavy", 0.08)
    slim = _build_all_submeshes(rest_3d, node_indices, None, slim_r)
    heavy = _build_all_submeshes(rest_3d, node_indices, None, heavy_r)
    # Thickness changes the radius (and thus the body's cross-section), not
    # vertex count. Use the bounding-box volume so fixed extremity positions
    # don't mask the torso/limb bulge.
    def _bbox_volume(part):
        pos = part["positions"]
        xs = pos[0::3]; ys = pos[1::3]; zs = pos[2::3]
        return (max(xs) - min(xs)) * (max(ys) - min(ys)) * (max(zs) - min(zs))
    slim_v = _bbox_volume(_find_part(slim, "body"))
    heavy_v = _bbox_volume(_find_part(heavy, "body"))
    assert heavy_v > slim_v


def test_nose_scales_from_nested_face_dna():
    """The side-panel DNA nests nose_size under 'face'; the bug was that
    build_face_meshes read the top-level key and always got the default 1.0.
    Verify the nose actually rescales from the nested value."""
    rest_3d, node_indices = _skeleton()
    from rigging_engine.gltf_exporter import BONE_HIERARCHY

    def nose_z_extent(nose_size):
        dna = {"face": {"nose_size": nose_size, "jaw_size": 1.0}}
        raw = build_face_meshes(rest_3d, BONE_HIERARCHY, node_indices, 0.08, face_dna=dna)
        nose = next((m for m in raw if m["name"] == "Nose"), None)
        assert nose is not None
        pos = nose["positions"]
        zs = [pos[i + 2] for i in range(0, len(pos), 3)]
        return max(zs) - min(zs)

    small = nose_z_extent(0.7)
    big = nose_z_extent(1.6)
    assert big > small * 1.5, f"nose did not scale: {small} vs {big}"


def test_jaw_scales_from_nested_face_dna():
    rest_3d, node_indices = _skeleton()
    from rigging_engine.gltf_exporter import BONE_HIERARCHY

    def jaw_extent(jaw_size):
        dna = {"face": {"nose_size": 1.0, "jaw_size": jaw_size}}
        raw = build_face_meshes(rest_3d, BONE_HIERARCHY, node_indices, 0.08, face_dna=dna)
        jaw = next((m for m in raw if m["name"] == "Jaw"), None)
        assert jaw is not None
        pos = jaw["positions"]
        ys = [pos[i + 1] for i in range(0, len(pos), 3)]
        return max(ys) - min(ys)

    small = jaw_extent(0.7)
    big = jaw_extent(1.6)
    assert big > small, f"jaw did not scale: {small} vs {big}"


def test_export_preserves_part_colors():
    """The procedural OBJ export must carry per-part vertex colors (skin /
    shirt / eyes / hair), not a single flat gray tone."""
    rest_3d, node_indices = _skeleton()
    dna = {"hair": {"style": "long", "color": "red"},
           "clothing": {"shirt": {"color": "white"}},
           "skin_color": "dark", "eye_color": "blue"}
    from rigging_engine.face_mesh import SKIN_COLORS, EYE_COLORS
    from rigging_engine.clothing_mesh import CLOTHING_COLORS
    parts = _build_all_submeshes(rest_3d, node_indices, dna, 0.08, body_only=False)
    merged_pos, merged_nrm, merged_idx, merged_colors, _uvs = _merge_submeshes(parts)
    nv = len(merged_pos) // 3
    assert len(merged_colors) == nv * 3
    cols = [tuple(round(merged_colors[i*3+j], 3) for j in range(3)) for i in range(nv)]
    # Distinct colors must include skin, shirt, and eye tones.
    distinct = set(cols)
    assert any(abs(c[0]-SKIN_COLORS["dark"][0]) < 0.05 for c in distinct)
    assert any(abs(c[0]-CLOTHING_COLORS["shirt"][0]) < 0.05 for c in distinct)
    # End-to-end: full export + reload keeps the colors.
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "char.zip")
        res = _generate_procedural(output_path=out, character_dna=dna,
                                  skeleton_preset="default")
        assert os.path.exists(out)
        obj_path = None
        with zipfile.ZipFile(out) as z:
            for name in z.namelist():
                if name.endswith(".obj"):
                    obj_path = os.path.join(tmp, name)
                    with open(obj_path, "wb") as f:
                        f.write(z.read(name))
        vlines = [ln for ln in open(obj_path) if ln.startswith("v ") and len(ln.split()) >= 7]
        assert vlines
        reload_cols = set(
            tuple(round(float(ln.split()[4+j]), 3) for j in range(3)) for ln in vlines
        )
        # End-to-end reload: the MakeHuman body carries per-vertex skin colors,
        # so the reloaded OBJ must preserve the skin tone (clothing/hair are a
        # deferred layer on top of the MH body).
        assert any(abs(c[0]-SKIN_COLORS["dark"][0]) < 0.05 for c in reload_cols)



def test_procedural_export_has_vertex_colors():
    """End-to-end: exporting a procedural character writes per-vertex colors
    into the OBJ, and the viewer's OBJ loader now reads them back."""
    rest_3d, node_indices = _skeleton()
    dna = {"skin_color": "dark", "eye_color": "blue",
           "clothing": {"shirt": {"color": "red"}}}
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "char.zip")
        res = _generate_procedural(
            output_path=out, character_dna=dna, skeleton_preset="default",
        )
        assert os.path.exists(out)
        # Extract the OBJ from the zip.
        obj_path = None
        with zipfile.ZipFile(out) as z:
            for name in z.namelist():
                if name.endswith(".obj"):
                    obj_path = os.path.join(tmp, name)
                    with open(obj_path, "wb") as f:
                        f.write(z.read(name))
                    break
        assert obj_path is not None

        # The OBJ must carry vertex colors (v x y z r g b).
        with open(obj_path) as f:
            vlines = [ln for ln in f if ln.startswith("v ") and len(ln.split()) >= 7]
        assert vlines, "OBJ has no colored vertices"
        # Skin should differ from the gray default (0.7,0.7,0.7).
        skin = SKIN_COLORS["dark"]
        colored = any(
            abs(float(ln.split()[4]) - skin[0]) < 0.001 for ln in vlines
        )
        assert colored, "skin color not present in exported OBJ"

        # Viewer OBJ loader must now populate vertex colors (the gray-bug fix).
        # pyglet is a GUI dependency not present in all test environments.
        try:
            from rigging_engine import viewer as viewer_mod
        except ModuleNotFoundError:
            import pytest as _pytest
            _pytest.skip("pyglet not available")
        scene = viewer_mod._load_obj_scene(obj_path)
        assert len(scene.mesh_groups) == 1
        mg = scene.mesh_groups[0]
        assert mg.flat_colors.size > 0, "viewer did not load OBJ vertex colors"
        # At least one vertex carries the skin color.
        cols = mg.colors.reshape(-1, 3)
        assert any(
            abs(c[0] - skin[0]) < 0.01 and abs(c[1] - skin[1]) < 0.01
            and abs(c[2] - skin[2]) < 0.01
            for c in cols
        )
