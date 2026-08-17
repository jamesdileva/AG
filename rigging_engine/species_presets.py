from __future__ import annotations

from typing import Any


# Each species preset is a full "bundle" that drives silhouette, anatomy and
# palette. The creator applies the bundle automatically when a species is
# selected; individual knobs (proportions/features/body_shape) can still be
# overridden by the user afterward.
#
#   proportions : silhouette multipliers (see procedural_skeleton)
#   features    : optional anatomy bones (tail/ears/snout/brow/extra_eyes)
#   girth       : overall mass multiplier applied to limb/torso radii
#   posture     : bone -> (pitch_x, pitch_y, pitch_z) lean offsets (radians)
#   skin        : default skin tone name for the species palette
SPECIES_PRESETS: dict[str, dict[str, Any]] = {
    "human": {
        "proportions": {
            "height": 1.0, "limb_length": 1.0, "torso_length": 1.0,
            "head_size": 1.0, "shoulder_width": 1.0, "hip_width": 1.0,
        },
        "features": {"tail": False, "ears": False, "snout": False,
                     "brow": False, "extra_eyes": False},
        "girth": 1.0,
        "posture": {},
        "skin": "light",
    },
    "orc": {
        "proportions": {
            "height": 1.05, "limb_length": 1.12, "torso_length": 0.9,
            "head_size": 1.15, "shoulder_width": 1.3, "hip_width": 1.15,
        },
        "features": {"tail": False, "ears": True, "snout": True,
                     "brow": True, "extra_eyes": False},
        "girth": 1.25,
        "posture": {"Spine": (0.18, 0.0, 0.0), "Neck": (0.22, 0.0, 0.0),
                    "Chest": (0.10, 0.0, 0.0)},
        "skin": "green",
    },
    "goblin": {
        "proportions": {
            "height": 0.82, "limb_length": 1.22, "torso_length": 0.85,
            "head_size": 1.32, "shoulder_width": 0.92, "hip_width": 0.92,
        },
        "features": {"tail": False, "ears": True, "snout": True,
                     "brow": True, "extra_eyes": True},
        "girth": 0.92,
        "posture": {"Spine": (0.10, 0.0, 0.0), "Neck": (0.28, 0.0, 0.0)},
        "skin": "olive",
    },
    "elf": {
        "proportions": {
            "height": 1.08, "limb_length": 1.1, "torso_length": 1.0,
            "head_size": 0.9, "shoulder_width": 0.85, "hip_width": 0.85,
        },
        "features": {"tail": False, "ears": True, "snout": False,
                     "brow": False, "extra_eyes": False},
        "girth": 0.85,
        "posture": {"Spine": (-0.05, 0.0, 0.0), "Neck": (-0.05, 0.0, 0.0)},
        "skin": "pale",
    },
}


def get_species_preset(name: str) -> dict[str, Any]:
    return dict(SPECIES_PRESETS.get(name, SPECIES_PRESETS["human"]))


def apply_species_bundle(dna: dict[str, Any], species: str | None = None) -> dict[str, Any]:
    """Return a DNA dict with the species bundle merged in.

    The species combobox value drives proportions/features/girth/posture/skin.
    Any already-set user overrides (e.g. a manually moved proportion slider)
    take precedence over the bundle defaults.
    """
    species = species or dna.get("species", "human")
    preset = get_species_preset(species)
    out = dict(dna)

    # Proportions: bundle fills any key the user hasn't explicitly set.
    props = dict(preset["proportions"])
    props.update(out.get("proportions") or {})
    out["proportions"] = props

    # Features: bundle sets the baseline; raw feat_* toggles override later.
    feats = dict(preset["features"])
    feats.update(out.get("features") or {})
    out["features"] = feats

    out["girth"] = out.get("girth", preset["girth"])
    out["posture"] = dict(preset.get("posture", {}))
    if "skin_color" not in out or not out.get("skin_color"):
        out["skin_color"] = preset["skin"]
    out["species"] = species
    return out
