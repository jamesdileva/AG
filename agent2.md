# Sprint & Roadmap

## GUI Restructure — 3 Tabs
The app should have three independent tabs, each calling the right pipeline:

| Tab | Pipeline | Input | Output |
|---|---|---|---|
| **Character** | SF3D image→3D | Photo | Rigged character (OBJ+ZIP + GLB animated) |
| **Procedural** | Skeleton + DNA | Bone presets + character DNA | Skinned character, no photo needed |
| **Weapon / Object** | SF3D image→3D | Photo of any object | Static mesh (OBJ+ZIP), no rigging |

SF3D generates any 3D object from a single image — weapons, props, vehicles — so a single `sf3d` pipeline feeds both Character and Weapon/Object tabs. The Procedural tab is our custom skeleton → sub-mesh builder that will grow into a full character creator.

## Phase 1 — Decouple Procedural from Image (HIGHEST PRIORITY)
The procedural pipeline must work without an image. Currently `_extract_skeleton` forces a photo → 2D keypoints → 3D pose. We need a default skeleton path.

- Skeleton presets: `default`, `tall`, `short` — simple scale/offset on canonical proportions
- DNA-driven vertex colors (no photo texture)
- `--skeleton` flag to select preset or pass direct bone positions
- `--no-texture` flag to skip photo → vertex-colors mapping

## Phase 2 — Bone Quality & Geometry
- Bone smoothing: increase cylinder segments, smooth normals, joint capsule blending
- `--subdivide N` for higher-quality hands
- Remove dead code: `triposr_bridge.py`, `fbx_exporter.py`, `--remesh`/`--vertex-count` CLI flags

## Phase 3 — Body Types & DNA Expansion
- `--body-type slim|average|muscular|heavy` — adjusts bone radii and thickness ratios
- Face customization: eye shape, nose, jaw
- Skin / eye / hair color via DNA
- Skeleton manipulation: hunchback, proportion overrides → odd humanoids

## Phase 4 — Character Template System
- Save/load full DNA as JSON
- Template browser in viewer sidebar
- Export presets: Unity-ready, Mixamo-ready

## File Targets
| File | Changes |
|---|---|
| `rigging_engine/character_mesh.py` | `_extract_skeleton` → default path; `_build_all_submeshes` skips texture |
| `rigging_engine/main.py` | `generate_character` → accept `skeleton=` param |
| `rigging_engine/viewer.py` | Skeleton editor panel, body type selector |
| `rigging_engine/mesh_builder.py` | Subdivision, smoothing, joint blending |
| `rigging_engine/obj_exporter.py` | X-flip (DONE) |
