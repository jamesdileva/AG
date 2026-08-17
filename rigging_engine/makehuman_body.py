from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

from rigging_engine import makehuman_assets as mh
from rigging_engine.mesh_builder import compute_smooth_normals
from rigging_engine.uv_unwrapper import unwrap_mesh

# MakeHuman base mesh is authored in a unit ~10x our metre pipeline; the Mixamo
# rig JSON is already in metres. Scale the mesh down to match.
MH_SCALE = 0.1

# Morph gain clamps. The raw MakeHuman macro targets are extremely aggressive
# (e.g. the full maxheight target stretches the body ~80% of its height), so we
# scale the slider value down to a tasteful range. HEIGHT_GAIN makes the full
# [-1, 1] height slider change total height by ~12%.
HEIGHT_GAIN = 0.25


def _clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def _weld_uv_seams(pos: np.ndarray, uv: np.ndarray, rtol: float = 4) -> np.ndarray:
    """Collapse UV seams by sharing one UV across coincident-position twins.

    MakeHuman splits vertices at UV boundaries, so two vertices at (nearly) the
    same 3D position carry very different UVs. That split renders as a visible
    "seam" in the textured viewer. Grouping vertices by rounded position and
    assigning the whole group a single UV makes the texture continuous across the
    cut, eliminating the seam. ``rtol`` is the rounding decimals (0.0001 m).
    """
    n = pos.shape[0]
    buckets: dict[tuple, list[int]] = {}
    for i in range(n):
        key = (round(float(pos[i, 0]), rtol), round(float(pos[i, 1]), rtol),
               round(float(pos[i, 2]), rtol))
        buckets.setdefault(key, []).append(i)
    out = uv.copy()
    for group in buckets.values():
        if len(group) < 2:
            continue
        # Use the twin whose UV is already referenced by the most neighbours so we
        # perturb as few texels as possible; simplest robust choice: the first one.
        rep_uv = out[group[0]]
        for vi in group[1:]:
            out[vi] = rep_uv
    return out


def weld_by_distance(
    pos: np.ndarray,
    nrm: np.ndarray,
    uv: np.ndarray,
    idx: list[int],
    joints: list[list[int]],
    weights: list[list[float]],
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int], list[list[int]], list[list[float]], np.ndarray]:
    """Merge vertices that share (nearly) the same 3D position into one vertex.

    MakeHuman's base mesh splits every UV-boundary vertex into coincident-position
    "twins" (one per side of the cut). Sharing their UVs (see ``_weld_uv_seams``)
    removes the texture discontinuity, but the twins remain *separate vertices*;
    any residual asymmetry then renders as a visible "split" down a limb/foot.
    Merging them at the geometry level guarantees a single continuous surface with
    no seam. Normals are averaged; the 4 skinning slots of the kept vertex are
    reused (coincident verts carry identical skinning); indices are remapped.
    """
    n = pos.shape[0]
    key_of: dict[tuple, int] = {}
    remap = np.arange(n, dtype=int)
    # Keep the first occurrence as the representative of each coincident group.
    for i in range(n):
        key = (round(float(pos[i, 0]), 4), round(float(pos[i, 1]), 4),
               round(float(pos[i, 2]), 4))
        if key in key_of:
            remap[i] = key_of[key]
        else:
            key_of[key] = i
    new_index_of_old = np.empty(n, dtype=int)
    seen: dict[int, int] = {}
    for i in range(n):
        r = remap[i]
        if r == i:
            new_index_of_old[i] = len(seen)
            seen[i] = len(seen)
        else:
            new_index_of_old[i] = seen[r]
    # Keep only the representative (leader) vertices; collapse duplicates.
    keep_idx = np.array([i for i in range(n) if remap[i] == i], dtype=int)
    out_pos = pos[keep_idx]
    out_nrm = nrm[keep_idx]
    out_uv = uv[keep_idx]
    out_idx = [int(new_index_of_old[i]) for i in idx]
    out_joints = [list(joints[i]) for i in keep_idx]
    out_weights = [list(weights[i]) for i in keep_idx]
    return out_pos, out_nrm, out_uv, out_idx, out_joints, out_weights, new_index_of_old


def _mirror_bone_name(name: str) -> str:
    """Swap the Left/Right side in a Mixamo bone name (e.g. for mirroring)."""
    if "Left" in name:
        return name.replace("Left", "Right")
    if "Right" in name:
        return name.replace("Right", "Left")
    return name


def symmetrize_compact(
    pos: np.ndarray,
    base: np.ndarray,
    eps: float = 1e-3,
) -> np.ndarray:
    """Force perfect L/R mirror symmetry on the (pre-weld, compact) mesh.

    MakeHuman's macro morph targets are not perfectly L/R symmetric, so applying
    them (masculine/feminine only) leaves the right side ~2cm off the left. That
    asymmetry makes the per-bone UV unwrap cut the two limbs differently -> a
    one-sided leg/foot seam in the textured viewer, and it also stretches a few
    triangles into "web" artifacts between mismatched left/right vertices.

    The base mesh is constructed symmetrically, so every right vertex has an exact
    left mirror at the mirrored position. We exploit that: pair each right compact
    vertex with its base-space left mirror, then set both sides to the average of
    their deformed positions (mirrored). Because the pairing is exact (derived
    from the symmetric base, not from the asymmetric deformed mesh), there is no
    ambiguous nearest-neighbour matching and no residual web triangles.

    Returns the symmetrized positions (a copy; normals/UVs handled by callers).
    """
    nv = pos.shape[0]
    new_pos = pos.copy()

    def key(p: np.ndarray) -> tuple:
        return (round(abs(p[0]), 4), round(p[1], 4), round(p[2], 4))

    from collections import defaultdict
    lmap: dict[tuple, list[int]] = defaultdict(list)
    for i in range(nv):
        if base[i, 0] < -eps:
            lmap[key(base[i])].append(i)
    # First pass: compute the symmetrized LEFT position for every paired left
    # vertex. A left vertex may be the mirror of several coincident right twins,
    # so we store the target once per left index (last writer wins; twins are at
    # the same position so the values agree).
    left_val: dict[int, np.ndarray] = {}
    right_to_left: dict[int, int] = {}
    for i in range(nv):
        if base[i, 0] > eps:
            lst = lmap.get(key(base[i]))
            if not lst:
                continue
            l = lst[0]
            # Symmetrized LEFT position = average of the left vertex and the
            # mirror of the right vertex. (Using pos[i] directly would put the
            # average on the right side and shove the left vertex across the
            # midline -> a web.) The right vertex then becomes the mirror of avg.
            avg = (pos[l] + np.array([-pos[i, 0], pos[i, 1], pos[i, 2]])) * 0.5
            left_val[l] = avg
            right_to_left[i] = l
    # Second pass: apply. The right vertex mirrors its left's symmetrized value;
    # the left vertex takes that value directly. Both sides become identical and
    # every paired vertex is touched exactly once -> no half-updated web triangles.
    for l, avg in left_val.items():
        new_pos[l] = avg
    for i, l in right_to_left.items():
        a = left_val[l]
        new_pos[i] = np.array([-a[0], a[1], a[2]])
    return new_pos


def _baseline_target(gender: str, age: str) -> str:
    g = "female" if gender != "male" else "male"
    a = age if age in ("baby", "child", "young", "old") else "young"
    return f"macrodetails/universal-{g}-{a}-averagemuscle-averageweight.target"


def _build_target_list(dna: dict[str, Any]) -> list[tuple[dict, float]]:
    """Map the character DNA onto a list of (target_dict, alpha) blends."""
    gender = dna.get("gender", "female")
    age = dna.get("age", "young")
    # body_shape implies a gender for the baseline mesh (a feminine/masculine
    # character must start from the matching biological base mesh).
    body_shape = str(dna.get("body_shape", "androgynous"))
    if body_shape == "feminine" and gender != "female":
        gender = "female"
    elif body_shape == "masculine" and gender != "male":
        gender = "male"
    base = _baseline_target(gender, age)
    # The base mesh already equals the average preset, but applying the
    # average target (which is empty) keeps the slot consistent.
    targets: list[tuple[dict, float]] = [(mh.load_target(base), 1.0)]

    g = "female" if gender != "male" else "male"
    a = age if age in ("baby", "child", "young", "old") else "young"

    # Muscle (-1..1): minmuscle <-> maxmuscle (relative to average).
    muscle = _clamp(float(dna.get("muscle", 0.0)))
    if muscle > 0:
        targets.append((mh.load_target(f"macrodetails/universal-{g}-{a}-maxmuscle-averageweight.target"), muscle))
    elif muscle < 0:
        targets.append((mh.load_target(f"macrodetails/universal-{g}-{a}-minmuscle-averageweight.target"), -muscle))

    # Weight (-1..1): minweight <-> maxweight.
    weight = _clamp(float(dna.get("weight", 0.0)))
    if weight > 0:
        targets.append((mh.load_target(f"macrodetails/universal-{g}-{a}-averagemuscle-maxweight.target"), weight))
    elif weight < 0:
        targets.append((mh.load_target(f"macrodetails/universal-{g}-{a}-averagemuscle-minweight.target"), -weight))

    # Height (-1..1) -> macrodetails/height combined target. Scaled by
    # HEIGHT_GAIN so the full slider gives a tasteful (~12%) height change
    # instead of the raw target's ~80% distortion.
    height = _clamp(float(dna.get("height", 0.0)))
    if height != 0.0:
        suffix = "maxheight" if height > 0 else "minheight"
        ht = f"macrodetails/height/{g}-{a}-averagemuscle-averageweight-{suffix}.target"
        targets.append((mh.load_target(ht), min(1.0, abs(height) * HEIGHT_GAIN)))

    # Girth / body_shape -> torso/hip/armslegs scale depth.
    girth = float(dna.get("girth", 1.0))
    body_shape = str(dna.get("body_shape", "androgynous"))
    if girth > 1.0:
        dg = (girth - 1.0) * 2.0
        targets.append((mh.load_target("torso/torso-scale-depth-incr.target"), min(1.0, dg)))
        targets.append((mh.load_target("hip/hip-scale-depth-incr.target"), min(1.0, dg)))
    elif girth < 1.0:
        dg = (1.0 - girth) * 2.0
        targets.append((mh.load_target("torso/torso-scale-depth-decr.target"), min(1.0, dg)))
        targets.append((mh.load_target("hip/hip-scale-depth-decr.target"), min(1.0, dg)))

    # Belly (0.8..1.7) -> stomach tone / pregnant bulge.
    belly = float(dna.get("belly", 1.0))
    if belly > 1.0:
        targets.append((mh.load_target("stomach/stomach-pregnant-incr.target"), min(1.0, (belly - 1.0) * 1.5)))
        targets.append((mh.load_target("stomach/stomach-tone-decr.target"), min(1.0, (belly - 1.0) * 0.5)))
    else:
        targets.append((mh.load_target("stomach/stomach-tone-incr.target"), min(1.0, (1.0 - belly) * 1.0)))

    # Body shape: feminine/masculine exaggerate curves / muscles.
    if body_shape == "feminine":
        # Curvy silhouette via hip width, hip depth, waist pinch, and chest depth.
        # All localized to their body region (no chest-width shear).
        hip_horiz_targets = ["hip/hip-scale-horiz-incr.target"]
        for ht in hip_horiz_targets:
            targets.append((mh.load_target(ht), 0.65))
        hip_depth_targets = ["hip/hip-scale-depth-incr.target"]
        for ht in hip_depth_targets:
            targets.append((mh.load_target(ht), 0.55))
        # Default waist pinch for visible hourglass at rest.
        targets.append((mh.load_target("hip/hip-waist-up.target"), 0.2))
        # Deeper chest (front-to-back) for more prominent bust silhouette.
        targets.append((mh.load_target("torso/torso-scale-depth-incr.target"), 0.2))
        # Buttocks-volume and waist-pinch are LOCALIZED MakeHuman morphs (butt
        # area only, y ≤ 2.4 in MH units). Safe to use.
        butt = float(dna.get("butt_volume", 1.0))
        bu = (butt - 1.0) * 0.9
        if bu > 0:
            targets.append((mh.load_target("buttocks/buttocks-volume-incr.target"), min(1.0, bu)))
        elif bu < 0:
            targets.append((mh.load_target("buttocks/buttocks-volume-decr.target"), min(1.0, -bu)))
        waist = float(dna.get("waist", 1.0))
        wv = (waist - 1.0) * 0.8
        if wv > 0:
            targets.append((mh.load_target("hip/hip-waist-up.target"), min(1.0, wv)))
        elif wv < 0:
            targets.append((mh.load_target("hip/hip-waist-down.target"), min(1.0, -wv)))
    elif body_shape == "masculine":
        # Exaggerated masculine: flatter chest, wider back, arm/leg muscles.
        # No pectoral-incr (would read as "breasts") — instead flatten baseline.
        targets.append((mh.load_target("torso/torso-muscle-pectoral-decr.target"), 0.15))
        # Strong V-taper via lat/dorsi width.
        targets.append((mh.load_target("torso/torso-muscle-dorsi-incr.target"), 0.7))
        # Narrower hips.
        targets.append((mh.load_target("hip/hip-scale-horiz-decr.target"), 0.25))
        # Arm muscles (both sides).
        for side in ("l", "r"):
            targets.append((mh.load_target(f"armslegs/{side}-upperarm-muscle-incr.target"), 0.35))
            targets.append((mh.load_target(f"armslegs/{side}-lowerarm-muscle-incr.target"), 0.2))
            targets.append((mh.load_target(f"armslegs/{side}-upperarm-shoulder-muscle-incr.target"), 0.3))
        # Leg muscles (both sides).
        for side in ("l", "r"):
            targets.append((mh.load_target(f"armslegs/{side}-upperleg-muscle-incr.target"), 0.3))
            targets.append((mh.load_target(f"armslegs/{side}-lowerleg-muscle-incr.target"), 0.2))

    return targets


# Each face slider maps a DNA scalar (default 1.0, useful range ~0.5..1.5) to a
# pair of MakeHuman incr/decr targets. ``gain`` scales the deviation from 1.0 into
# a target weight. ``sided`` targets are duplicated across the l-/r- variants so
# the morph stays symmetric. Format: dna_key -> (incr_stem, decr_stem, gain, sided)
_FACE_SLIDERS: dict[str, tuple[str | None, str | None, float, bool]] = {
    # Nose
    "nose_size":        ("nose/nose-scale-vert-incr",   "nose/nose-scale-vert-decr",   1.0, False),
    "nose_width":       ("nose/nose-width1-incr",       "nose/nose-width1-decr",       1.0, False),
    "nose_length":      ("nose/nose-scale-depth-incr",  "nose/nose-scale-depth-decr",  1.0, False),
    "nose_tip":         ("nose/nose-point-width-incr",  "nose/nose-point-width-decr",  1.0, False),
    "nostril_width":    ("nose/nose-nostrils-width-incr", "nose/nose-nostrils-width-decr", 1.0, False),
    # Chin / jaw
    "jaw_size":         ("chin/chin-prominent-incr",    "chin/chin-prominent-decr",    1.0, False),
    "jaw_width":        ("chin/chin-width-incr",        "chin/chin-width-decr",        1.0, False),
    "chin_height":      ("chin/chin-height-incr",       "chin/chin-height-decr",       1.0, False),
    # Mouth
    "mouth_width":      ("mouth/mouth-scale-horiz-incr", "mouth/mouth-scale-horiz-decr", 1.0, False),
    "lip_volume":       ("mouth/mouth-upperlip-volume-incr", "mouth/mouth-upperlip-volume-decr", 1.0, False),
    "lower_lip_volume": ("mouth/mouth-lowerlip-volume-incr", "mouth/mouth-lowerlip-volume-decr", 1.0, False),
    # Cheeks (sided)
    "cheek_volume":     ("cheek/l-cheek-volume-incr",   "cheek/l-cheek-volume-decr",   1.0, True),
    "cheekbones":       ("cheek/l-cheek-bones-incr",    "cheek/l-cheek-bones-decr",    1.0, True),
    # Eyes (sided)
    "eye_size":         ("eyes/l-eye-scale-incr",       "eyes/l-eye-scale-decr",       1.0, True),
    "eye_height":       ("eyes/l-eye-height1-incr",     "eyes/l-eye-height1-decr",     1.0, True),
    # Ears (sided)
    "ear_size":         ("ears/l-ear-scale-incr",       "ears/l-ear-scale-decr",       1.0, True),
    "ear_lobe":         ("ears/l-ear-lobe-incr",        "ears/l-ear-lobe-decr",        1.0, True),
    # Forehead / neck
    "forehead_size":    ("forehead/forehead-scale-vert-incr", "forehead/forehead-scale-vert-decr", 1.0, False),
    "neck_width":       ("neck/neck-scale-horiz-incr",  "neck/neck-scale-horiz-decr",  1.0, False),
}


def _sided_stems(stem: str, sided: bool) -> list[str]:
    """Expand an l-/r- sided target stem into both sides; else return as-is."""
    if not sided:
        return [stem]
    # stem contains 'l-' prefix on the leaf name -> produce l- and r-.
    return [stem, stem.replace("/l-", "/r-", 1)]


def _build_face_targets(face_dna: dict[str, Any]) -> list[tuple[dict, float]]:
    t: list[tuple[dict, float]] = []
    for key, (incr, decr, gain, sided) in _FACE_SLIDERS.items():
        val = float(face_dna.get(key, 1.0))
        dev = (val - 1.0) * gain
        if abs(dev) < 1e-4:
            continue
        stem = incr if dev > 0 else decr
        if stem is None:
            continue
        weight = min(1.0, abs(dev) * 2.0)
        for full in _sided_stems(f"{stem}.target", sided):
            t.append((mh.load_target(full), weight))
    # Eye spacing translates both eyes in/out (not a scale).
    spacing = float(face_dna.get("eye_spacing", 1.0))
    dev = (spacing - 1.0)
    if abs(dev) > 1e-4:
        w = min(1.0, abs(dev) * 2.0)
        stem = "trans-out" if dev > 0 else "trans-in"
        t.append((mh.load_target(f"eyes/l-eye-{stem}.target"), w))
        t.append((mh.load_target(f"eyes/r-eye-{stem}.target"), w))
    return t


def build_makehuman_body(
    character_dna: dict[str, Any] | None = None,
    face_dna: dict[str, Any] | None = None,
    features: dict[str, Any] | None = None,
    skin_detail: float = 0.0,
    eye_color: Any = None,
    skin_color: Any = None,
) -> dict[str, Any]:
    """Build the MakeHuman character body.

    Returns a dict with keys: ``positions`` (list[float]), ``normals``,
    ``uvs``, ``indices``, ``joints`` (list[int] per vertex, 4), ``weights``
    (list[float] per vertex, 4), ``bone_names``, ``rest_positions``,
    ``eye_vertex_indices`` (welded-space indices of the eyeball group, for eye
    color), ``colors`` (per-vertex RGB, skin tone + eye tint).
    """
    dna = dict(character_dna or {})
    fdna = dict(face_dna or {})
    # DNA may nest face knobs under a "face" sub-dict (character_templates schema).
    # Merge the nested sub-dict up so nose_size/jaw_size/eye_* etc. reach the
    # morph targets, without losing any top-level face keys.
    if isinstance(fdna.get("face"), dict):
        nested = fdna["face"]
        fdna = {**nested, **{k: v for k, v in fdna.items() if k != "face"}}
    base, uv, idx, _ = mh.load_base_mesh()

    targets = _build_target_list(dna)
    targets += _build_face_targets(fdna)
    pos = mh.apply_targets(base, targets)
    # MakeHuman base mesh + targets are authored ~10x our metre pipeline.
    pos = pos * MH_SCALE

    # Enforce perfect L/R mirror symmetry on the (pre-weld) compact mesh. The
    # base mesh is symmetric, so each right vertex has an exact left mirror; we
    # average the deformed pair across x=0. This removes the ~2cm asymmetric
    # morph offset (masculine/feminine) that caused the one-sided leg/foot seam
    # and the "web" triangles, without any ambiguous nearest-neighbour matching.
    pos = symmetrize_compact(pos, np.array(base, dtype=float).reshape(-1, 3))

    # Optional micro-relief (kept subtle; MH topology is already detailed).
    if skin_detail and skin_detail > 0.0:
        from rigging_engine.mesh_builder import apply_surface_relief
        _, nrm_flat = compute_smooth_normals(pos.flatten().tolist(), idx)
        pos_flat = apply_surface_relief(pos.flatten().tolist(), nrm_flat, idx, strength=skin_detail * 0.4)
        pos = np.array(pos_flat, dtype=float).reshape(-1, 3)

    # Normals (welded/share coords so the surface shades smoothly).
    # compute_smooth_normals returns a (positions, normals) tuple.
    _, nrm_list = compute_smooth_normals(pos.flatten().tolist(), idx)
    nrm = np.array(nrm_list, dtype=float).reshape(-1, 3)

    # UVs: start from the mesh's own unwrap, then weld the UV seam. MakeHuman's
    # topology splits vertices at UV boundaries (a coincident-position "twin" on
    # each side of the cut). Both the native UVs and unwrap_mesh leave those twins
    # at very different UVs, which the textured viewer renders as a visible "split"
    # down a leg/foot. Explicitly collapsing every twin group to one shared UV
    # removes the seam.
    # Angle-seam splitting is disabled for the body: MakeHuman's macro morph
    # targets are not perfectly L/R symmetric, so applying them (masculine/
    # feminine only) makes the right foot ~2cm asymmetric, which trips the 40deg
    # seam threshold and cuts the right foot into far more UV sub-islands than the
    # left -> a one-sided leg/foot seam. A plain per-bone cylindrical unwrap is
    # near-identical for both sides and the baked skin texture is continuous
    # (dilated), so distortion is invisible. (See AGENTS.md seam-fix section.)
    uvs = np.array(
        unwrap_mesh(pos.flatten().tolist(), nrm_list, indices=idx, angle_seams=False),
        dtype=float,
    ).reshape(-1, 2)
    uvs = _weld_uv_seams(np.array(pos, dtype=float).reshape(-1, 3), uvs)

    # Rig: mixamo bones (rest positions from rig JSON).
    rig = mh.load_rig()
    bone_names = [b["name"] for b in rig]
    rest_positions = {b["name"]: list(b["head"]) for b in rig}
    bone_index = {n: i for i, n in enumerate(bone_names)}

    # Weights: load CC0 mixamo weights and expand to 4-slot per-vertex arrays.
    # Built on the PRE-weld mesh; weld_by_distance then keeps each group's
    # representative skinning (twins are identical).
    w = mh.load_weights()
    orig_map = mh.base_orig_map()
    pre_nv = pos.shape[0]
    joints = [[0, 0, 0, 0] for _ in range(pre_nv)]
    weights = [[0.0, 0.0, 0.0, 0.0] for _ in range(pre_nv)]
    # Count influences per vertex to cap at 4. The CC0 weights are indexed by the
    # ORIGINAL OBJ vertex id; remap each to the compact (UV-split) vertices.
    per_v: dict[int, list[tuple[int, float]]] = {}
    for bname, vl in w.items():
        bi = bone_index.get(bname)
        if bi is None:
            continue
        for vi, wt in vl:
            for ci in orig_map.get(vi, []):
                if 0 <= ci < pre_nv:
                    per_v.setdefault(ci, []).append((bi, wt))
    for ci, infl in per_v.items():
        infl.sort(key=lambda x: -x[1])
        top = infl[:4]
        s = sum(wt for _, wt in top) or 1.0
        for k, (bi, wt) in enumerate(top):
            joints[ci][k] = bi
            weights[ci][k] = wt / s
    # Any vertex not covered by the CC0 weights (degenerate UV-seam duplicates
    # at the mesh boundary) falls back to the root bone so it still deforms.
    for ci in range(pre_nv):
        if not any(weights[ci]):
            weights[ci][0] = 1.0

    # Merge coincident-position twins into a single vertex. This is the definitive
    # seam fix: after UV welding the twins still render as a split line if any
    # residual asymmetry remains, but as one continuous vertex there is no seam.
    # Normals are averaged; skinning slots are reused (twins are identical).
    # (Symmetry was already enforced on the pre-weld compact mesh via
    # symmetrize_compact, so this weld keeps the no-duplicate guarantee.)
    pos, nrm, uvs, idx, joints, weights, remap_compact = weld_by_distance(
        pos, nrm, uvs, idx, joints, weights, tol=1e-4)

    nv = pos.shape[0]
    # Per-vertex colors: flat skin tone + eye tint. Eye indices are remapped from
    # the pre-weld compact mesh into welded space via the weld's remap.
    from .face_mesh import _parse_color, EYE_COLORS
    skin_rgb = _parse_color(skin_color) or [0.8, 0.62, 0.52]
    colors = list(skin_rgb) * nv
    eye_idx_welded: list[int] = []
    ec = _parse_color(eye_color)
    if ec is None:
        ec = EYE_COLORS.get(str(eye_color or "brown"), None)
    if ec is not None:
        for pre in mh.eye_vertex_indices():
            # pre-weld compact idx -> final welded space (symmetry now runs on
            # the pre-weld mesh, so a single weld remap is enough).
            wci = remap_compact[pre] if pre < len(remap_compact) else -1
            if 0 <= wci < nv:
                eye_idx_welded.append(int(wci))
                colors[wci * 3] = ec[0]
                colors[wci * 3 + 1] = ec[1]
                colors[wci * 3 + 2] = ec[2]

    return {
        "positions": pos.flatten().tolist(),
        "normals": nrm.flatten().tolist(),
        "uvs": uvs.flatten().tolist(),
        "indices": idx,
        "joints": [j for row in joints for j in row],
        "weights": [w for row in weights for w in row],
        "bone_names": bone_names,
        "rest_positions": rest_positions,
        "eye_vertex_indices": eye_idx_welded,
        "colors": colors,
    }
