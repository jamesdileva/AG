from __future__ import annotations
import math

LEFT_TO_RIGHT = {
    "LeftShoulder": "RightShoulder",
    "LeftUpperArm": "RightUpperArm",
    "LeftLowerArm": "RightLowerArm",
    "LeftHand": "RightHand",
    "LeftUpperLeg": "RightUpperLeg",
    "LeftLowerLeg": "RightLowerLeg",
    "LeftFoot": "RightFoot",
}

_PRESETS: dict[str, dict[str, tuple[float, float, float]]] = {
    "default": {
        "Hips":              ( 0.000, -0.060,  0.000),
        "Spine":             ( 0.000,  0.140,  0.000),
        "Chest":             ( 0.000,  0.300,  0.000),
        "Neck":              ( 0.000,  0.550,  0.000),
        "Head":              ( 0.000,  0.780,  0.060),
        "LeftShoulder":      (-0.180,  0.460,  0.020),
        "LeftUpperArm":      (-0.520,  0.340,  0.020),
        "LeftLowerArm":      (-0.660,  0.120,  0.020),
        "LeftHand":          (-0.700,  0.080,  0.020),
        "LeftUpperLeg":      (-0.140, -0.440,  0.100),
        "LeftLowerLeg":      (-0.180, -0.800,  0.150),
        "LeftFoot":          (-0.180, -0.815,  0.210),
    },
}

_PRESET_SCALES: dict[str, float] = {
    "default": 1.0,
    "tall":    1.15,
    "short":   0.85,
}


def get_procedural_skeleton(
    preset: str = "default",
    symmetric: bool = True,
    proportions: dict | None = None,
    features: dict | None = None,
    girth: float = 1.0,
    posture: dict | None = None,
) -> dict[str, tuple[float, float, float]]:
    """Return a dict of bone_name → (x, y, z) for the given preset.

    No image loading or MediaPipe required — positions are canonical.
    When *symmetric* is True (default) the right-side bones are mirrored
    from the left side.

    *proportions* is an optional dict of multipliers that reshape the
    silhouette without changing the base topology. All multipliers are
    applied relative to each bone's parent position, so they compose
    naturally:
      height          — uniform vertical scale (overall stature)
      limb_length     — scales arm + leg segment Y/Z extents
      torso_length    — scales Spine/Chest vertical spacing
      head_size       — scales the Head↔Neck distance (skull size)
      shoulder_width  — scales Shoulder X spread
      hip_width       — scales UpperLeg X spread
    These are species-agnostic: an orc widens shoulders + head, a goblin
    shortens legs + enlarges the head, all via the same knobs.

    *girth* scales overall mass (limb/torso radii) — consumed by the mesh
    builder, not the skeleton positions. *posture* is a dict of
    bone_name -> (pitch_x, pitch_y, pitch_z) lean angles (radians) that tilt
    each bone's offset from its parent, e.g. an orc's forward hunch.
    """
    scale = _PRESET_SCALES.get(preset, 1.0)
    base = _PRESETS.get(preset)
    if base is None:
        base = _PRESETS["default"]

    props = proportions or {}
    height = float(props.get("height", 1.0)) or 1.0
    limb = float(props.get("limb_length", 1.0)) or 1.0
    torso = float(props.get("torso_length", 1.0)) or 1.0
    head_sz = float(props.get("head_size", 1.0)) or 1.0
    shoulder_w = float(props.get("shoulder_width", 1.0)) or 1.0
    hip_w = float(props.get("hip_width", 1.0)) or 1.0

    # Optional species-anatomy bones. Only added when the matching feature
    # is enabled, so Mecanim/Unity skeletons stay clean for humans.
    features = features or {}
    if features.get("tail"):
        base = dict(base)
        base["Tail"] = (0.000, -0.200, -0.250)
        base["TailMid"] = (0.000, -0.220, -0.480)
        base["TailEnd"] = (0.000, -0.230, -0.720)
    if features.get("ears"):  # pointy/animal ears on the head
        base = dict(base)
        base["LeftEar"] = (-0.110, 0.860, 0.000)
        base["RightEar"] = (0.110, 0.860, 0.000)
    if features.get("snout"):  # muzzle protruding from the head
        base = dict(base)
        base["Snout"] = (0.000, 0.740, 0.180)
    if features.get("brow"):  # heavy brow ridge
        base = dict(base)
        base["Brow"] = (0.000, 0.830, 0.040)
    if features.get("jaw"):  # separate lower jaw
        base = dict(base)
        base["Jaw"] = (0.000, 0.700, 0.090)

    # Parent map so we can scale each bone's offset from its parent.
    parent_of = {b: p for b, p in [
        ("Spine", "Hips"), ("Chest", "Spine"), ("Neck", "Chest"), ("Head", "Neck"),
        ("LeftShoulder", "Chest"), ("RightShoulder", "Chest"),
        ("LeftUpperArm", "LeftShoulder"), ("RightUpperArm", "RightShoulder"),
        ("LeftUpperArmTwist", "LeftUpperArm"), ("RightUpperArmTwist", "RightUpperArm"),
        ("LeftLowerArm", "LeftUpperArm"), ("RightLowerArm", "RightUpperArm"),
        ("LeftHand", "LeftLowerArm"), ("RightHand", "RightLowerArm"),
        ("LeftUpperLeg", "Hips"), ("RightUpperLeg", "Hips"),
        ("LeftUpperLegTwist", "LeftUpperLeg"), ("RightUpperLegTwist", "RightUpperLeg"),
        ("LeftLowerLeg", "LeftUpperLeg"), ("RightLowerLeg", "RightUpperLeg"),
        ("LeftFoot", "LeftLowerLeg"), ("RightFoot", "RightLowerLeg"),
        ("Tail", "Hips"), ("TailMid", "Tail"), ("TailEnd", "TailMid"),
        ("LeftEar", "Head"), ("RightEar", "Head"),
        ("Snout", "Head"), ("Brow", "Head"), ("Jaw", "Head"),
    ]}

    def _rescale(name, pos):
        x, y, z = pos
        par = parent_of.get(name)
        if par and par in base:
            px, py, pz = base[par]
            ox, oy, oz = x - px, y - py, z - pz
        else:
            px, py, pz = 0.0, 0.0, 0.0
            ox, oy, oz = x, y, z
        # Vertical (and depth via torso/limb) scaling.
        if name in ("Spine", "Chest", "Neck"):
            oy *= torso
        if name in ("LeftUpperArm", "RightUpperArm", "LeftLowerArm", "RightLowerArm",
                    "LeftHand", "RightHand", "LeftUpperArmTwist", "RightUpperArmTwist"):
            oy *= limb
            oz *= limb
        if name in ("LeftUpperLeg", "RightUpperLeg", "LeftLowerLeg", "RightLowerLeg",
                    "LeftFoot", "RightFoot", "LeftUpperLegTwist", "RightUpperLegTwist"):
            oy *= limb
            oz *= limb
        if name == "Head":
            oy *= head_sz
            oz *= head_sz
            ox *= head_sz
        if name in ("LeftShoulder", "RightShoulder"):
            ox *= shoulder_w
        if name in ("LeftUpperLeg", "RightUpperLeg"):
            ox *= hip_w
        # Tail/lengthens with limb + depth too, for a believable appendage.
        if name in ("Tail", "TailMid", "TailEnd"):
            oz *= limb
        if name in ("LeftEar", "RightEar"):
            oy *= head_sz
        if name in ("Snout", "Brow", "Jaw"):
            oy *= head_sz
            oz *= head_sz
            ox *= head_sz
        # Overall height scales everything vertically.
        oy *= height
        # Posture: lean the bone's offset-from-parent by a pitch rotation
        # around X (hunch/lean) and Y (twist). Applied before re-adding parent.
        post = (posture or {}).get(name)
        if post:
            px_ang, py_ang, pz_ang = post
            if abs(px_ang) > 1e-6:
                # Rotate (oy, oz) around X axis.
                c, s = math.cos(px_ang), math.sin(px_ang)
                oy, oz = oy * c - oz * s, oy * s + oz * c
            if abs(py_ang) > 1e-6:
                # Rotate (ox, oz) around Y axis.
                c, s = math.cos(py_ang), math.sin(py_ang)
                ox, oz = ox * c + oz * s, -ox * s + oz * c
        return (px + ox, py + oy, pz + oz)

    result: dict[str, tuple[float, float, float]] = {}
    for name, (x, y, z) in base.items():
        result[name] = _rescale(name, (x * scale, y * scale, z * scale))

    if symmetric:
        for left_name, right_name in LEFT_TO_RIGHT.items():
            if left_name in result:
                lx, ly, lz = result[left_name]
                # Mirror across the X axis only (true bilateral symmetry).
                # Negating Z would splay the right limbs backward and break
                # symmetric skinning / clothing coverage.
                result[right_name] = (-lx, ly, lz)

    return result
