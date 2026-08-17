from __future__ import annotations
import json
import os
from typing import Any

# Canonical character-DNA schema (Phase 4). All keys are optional; defaults
# are applied on load so older/partial templates still work.
DEFAULT_DNA: dict[str, Any] = {
    "hair": {"style": "short", "color": "black"},
    "clothing": {},
    "accessories": {},
    "body_type": "average",
    "belly": 1.0,
    "muscle": 0.0,
    "weight": 0.0,
    "height": 0.0,
    "breast_size": 1.0,
    "butt_volume": 1.0,
    "waist": 1.0,
    "skin_color": "light",
    "eye_color": "brown",
    "face": {"nose_size": 1.0, "jaw_size": 1.0},
    "skin_detail": 0.5,
    "girth": 1.0,
    "body_shape": "androgynous",
    "proportions": {
        "height": 1.0,
        "limb_length": 1.0,
        "torso_length": 1.0,
        "head_size": 1.0,
        "shoulder_width": 1.0,
        "hip_width": 1.0,
    },
    "features": {
        "tail": False, "ears": False, "snout": False,
        "brow": False, "extra_eyes": False,
    },
}

# Order in which keys are serialized (stable, readable JSON).
_TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "templates")


def _coerce(dna: dict[str, Any] | None) -> dict[str, Any]:
    """Merge a partial/foreign DNA dict onto the canonical schema."""
    dna = dict(dna or {})
    out: dict[str, Any] = {
        "hair": dict(DEFAULT_DNA["hair"]),
        "clothing": dict(dna.get("clothing") or {}),
        "accessories": dict(dna.get("accessories") or {}),
        "body_type": dna.get("body_type", DEFAULT_DNA["body_type"]),
        "belly": float(dna.get("belly", DEFAULT_DNA["belly"]) or DEFAULT_DNA["belly"]),
        "muscle": float(dna.get("muscle", DEFAULT_DNA["muscle"]) or DEFAULT_DNA["muscle"]),
        "weight": float(dna.get("weight", DEFAULT_DNA["weight"]) or DEFAULT_DNA["weight"]),
        "height": float(dna.get("height", DEFAULT_DNA["height"]) or DEFAULT_DNA["height"]),
        "breast_size": float(dna.get("breast_size", DEFAULT_DNA["breast_size"]) or DEFAULT_DNA["breast_size"]),
        "butt_volume": float(dna.get("butt_volume", DEFAULT_DNA["butt_volume"]) or DEFAULT_DNA["butt_volume"]),
        "waist": float(dna.get("waist", DEFAULT_DNA["waist"]) or DEFAULT_DNA["waist"]),
        "skin_color": dna.get("skin_color", DEFAULT_DNA["skin_color"]),
        "eye_color": dna.get("eye_color", DEFAULT_DNA["eye_color"]),
        "face": dict(DEFAULT_DNA["face"]),
        "proportions": dict(DEFAULT_DNA["proportions"]),
        "features": dict(DEFAULT_DNA["features"]),
        "skin_detail": float(dna.get("skin_detail", DEFAULT_DNA["skin_detail"]) or DEFAULT_DNA["skin_detail"]),
        "girth": float(dna.get("girth", DEFAULT_DNA["girth"]) or DEFAULT_DNA["girth"]),
        "body_shape": dna.get("body_shape", DEFAULT_DNA["body_shape"]),
    }
    hd = dna.get("hair")
    if isinstance(hd, dict):
        out["hair"].update(hd)
    fd = dna.get("face")
    if isinstance(fd, dict):
        out["face"].update({k: float(v) for k, v in fd.items()})
    pd = dna.get("proportions")
    if isinstance(pd, dict):
        for k, v in pd.items():
            try:
                out["proportions"][k] = float(v)
            except (TypeError, ValueError):
                pass
    fd = dna.get("features")
    if isinstance(fd, dict):
        for k, v in fd.items():
            out["features"][k] = bool(v)
    return out


def save_template(name: str, dna: dict[str, Any], directory: str | None = None) -> str:
    """Serialize a character DNA to ``<directory>/<name>.json``. Returns the path."""
    directory = directory or _TEMPLATE_DIR
    os.makedirs(directory, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    if not safe:
        safe = "character"
    path = os.path.join(directory, f"{safe}.json")
    payload = _coerce(dna)
    payload["_template"] = name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
    return path


def load_template(path: str) -> dict[str, Any]:
    """Load a character DNA from a JSON file, coerced to the canonical schema."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return _coerce(data)


def list_templates(directory: str | None = None) -> list[str]:
    """Return paths of available ``*.json`` template files."""
    directory = directory or _TEMPLATE_DIR
    if not os.path.isdir(directory):
        return []
    return sorted(
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.lower().endswith(".json")
    )
