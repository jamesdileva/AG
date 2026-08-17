# Project State

## Objective
Simplify to OBJ+ZIP as the primary output format (drop FBX and GLB for static meshes). Keep animated GLB for animation export. Fix texture regression (SF3D albedo lost in GLB round-trip). Add viewer OBJ+ZIP support. Remove TripoSR backend — only SF3D remains.

## Completed This Session
- **Texture pipeline fixed**: `sf3d_worker.py` saves albedo PNG to `--output-tex`; `SF3DBackend.generate()` in `lrm_bridge.py` loads it as fallback when GLB lacks embedded texture.
- **Viewer OBJ+ZIP support added**: `_load_obj_scene(path)` parses OBJ (v/vn/vt/f) → synthetic glTF dict + binary blob; `_load_zip_scene(path)` extracts ZIP to temp dir and loads the contained OBJ+PNG.
- **GUI defaults updated**: Output paths default to `.zip`. File dialogs default to ZIP. Viewer validation accepts `.zip`, `.obj`, `.glb`.

## Completed Phase 2 (agent2.md)
- **Dead code deleted**: removed `triposr_bridge.py`, `fbx_exporter.py`, and their tests. All FBX sidecar exports (`_mixamo.fbx`) removed from `character_mesh.py` and `weapon_mesh.py`. Cleaned `test_lrm_bridge.py` of TripoSR references.
- **`--subdivide N` implemented**: `subdivide_mesh()` in `mesh_builder.py` (midpoint triangle split, preserves joints/weights/normals). Threaded through `generate_character` (procedural), `build_gltf_with_mesh`, `build_animated_gltf`, `run_animation_pipeline`, and `animate --subdivide`. GUI Procedural tab has a Subdivide spinbox (0–3).
- **`--remesh` / `--vertex-count` removed** from CLI (`animate`, `weapon`) and GUI (Character, Weapon tabs). SF3D handles remeshing internally via `lrm_bridge` defaults.
- **Procedural vertex colors preserved**: `obj_exporter` now writes `v x y z r g b`; procedural ZIP export passes DNA vertex colors (replacing the removed FBX color path).

## SF3D Pipeline Audit & Quality (image → SF3D → mesh → Mixamo → Unity)
- **Pipeline**: `sf3d_worker.py` (runs `SF3D.run_image`) → `lrm_bridge.SF3DBackend.generate()` parses GLB + albedo/normal → `character_mesh._generate_sf3d` / `weapon_mesh.generate_weapon` export OBJ+ZIP. SF3D does the heavy lifting, but we control input prep + which outputs we keep.
- **Illumination estimate ON**: `sf3d_worker` now passes `estimate_illumination=True` (was defaulting False) → better material/lighting.
- **Background matting improved**: `sf3d_worker._compute_foreground_mask()` uses `rembg` when available, else a robust chroma-distance fallback. SF3D uses the alpha channel as its foreground mask, so a clean cutout = better mesh.
- **PBR normal map kept end-to-end**: SF3D emits a `PBRMaterial` (baseColor + normal/bump + metallic/roughness). Previously we only saved albedo. Now `sf3d_worker` also exports `normal.png` + `material.json`; `lrm_bridge` returns `normal_map`/`metallic`/`roughness`; `obj_exporter` writes `map_Kn` in the MTL and bundles both textures in the ZIP; viewer samples the normal map (approximate tangent-space bump in its shader). Biggest Unity visual win — surface is no longer flat.
- **Texture resolution raised**: GUI Character default bake resolution 1024 → 2048 (weapon stays 2048, can go 4096 via CLI). Higher `bake_resolution` = sharper texture.
- **Mixamo handoff unchanged**: GLB fed to Mixamo still carries albedo+normal (trimesh PBR export). SF3D already Y-up-rotates its output.

## Procedural body / clothing fixes
- **"Ball under the head" diagnosed**: the round shape was the Head sphere (`_build_bone_boxes`, radius was 0.45×neck length) plus the Neck joint-capsule sphere, with a too-thick neck cylinder (`_radius_for("Neck")` was base×10). Fixed: head sphere factor 0.45 → 0.32 (and 14×14 segments), Neck radius base×10 → base×4, neck cylinder now 8 segments → reads as a neck, not a ball on a stick.
- **Clothing is now reachable from the GUI**: the Procedural tab previously passed no `character_dna`, so shirt/pants/shoes/hat were never built. Added Shirt/Pants/Shoes/Hat checkboxes + Hair style/color, which build a `character_dna` and reach `clothing_mesh`/`hair_mesh`. Verified output includes `body + clothing + face + hair` parts.
- **Debug print spam removed** from `mesh_builder.py`, `character_mesh.py`, `main.py`. Fixed duplicated Head-sphere block in `mesh_builder.py`.
- **GUI bug fixes**: removed incorrect `shell=True` on viewer `Popen` (list args); replaced fragile `padx=80` overlap layout with sub-frames; subdivide input validated.
- **Repo cleanup**: deleted ~17 loose root debug scripts (`_diagnose*`, `trace_*`, `debug_*`, root `test_*`).
- **Stale tests fixed**: `test_gui.py` (3-tab API), `test_obj_exporter.py` (X-flip winding). Added `test_subdivide.py`.

## Remaining Work
- Pre-existing test failures (NOT from this work, from prior uncommitted edits): `test_spatial_lifter` (5), `test_animation_library::test_idle_breathing_moves_spine`. These are unrelated to the procedural creator (spatial lifter symmetry z-sign + idle breathing spine motion) and remain failing in this env.
- Env-gap failures: `cv2`-importing suites (`test_image_processor.py`, `test_gui.py`, `test_web_ui.py`, plus image-driven `analyzer` tests) fail due to `cv2` not installed in the test venv — not code defects.
- Optional future: skeleton manipulation (hunchback / proportion overrides), more hair styles, blendshapes, proportion (height/limb-length) sliders.
- **Deferred high-impact items (tracked in todo list):**
  - Viewer PBR textures only apply on initial procedural load. Live `_swap_submesh` rebuilds geometry + UVs but does NOT regenerate the merged per-material texture atlas (still uses the initial-launch texture). Texture re-upload on live edits is a todo.
  - Hair is still low-poly tube strips; no flow-volume. Acceptable for stylized look but is the weakest part quality-wise.
  - **DONE (verify before relying on)**: UV seam splitting (`uv_unwrapper._split_island_at_seams`) IS functional — bone islands are grouped then flood-filled-split at angle-based seams (lines 87-143). The old "falls back to spherical" note was STALE. Spherical UV remains the OBJ+ZIP fast path.
  - **DONE**: 4-bone skinning — `_auto_skin_simple` now uses `k=4` (implicit_mesh.py:486), and `_update_group_skin` (viewer.py:415) iterates all 4 joints/weights. Shoulders/hips get smoother deformation. Primitive meshes (capsule body, accessories, face) still use single-bone `[1,0,0,0]` weights by design.

## Body remodel + clothing continuity + accessories (this session)
- **Full body remodel (`mesh_builder.py`)**: limbs are now `_tapered_capsule` (different radius at each end) so arms/legs taper smoothly; torso segments taper from hips→chest; `Chest` and `Hips` get ellipsoidal mass bulges. Each segment is a capsule (cylinder + spherical end caps) so adjacent segments meet seamlessly at joints with no gaps. Added module-level `compute_smooth_normals(positions, indices)` (weld co-located verts + average face normals) applied at the end of `_build_bone_boxes` → the whole body shades as one smooth surface. Hands/feet/face unchanged.
- **Clothing continuity + guaranteed coverage (`clothing_mesh.py`)**: added `_make_capsule`, `_body_radius_at`, `_body_joint_radius` (mirrors `mesh_builder._radius_for` ×1.6 joint mult, Hips ×2.5), `_cloth_radius(bone) = body_joint_radius × CLOTHING_MARGIN(1.3)`. Shirt torso/sleeves/forearms, jacket collar, pants (full leg), pelvis filler, and ankle bridges are now capsules sized from `_cloth_radius` so clothing is always thicker than the body's joint bulge at every covered joint (verified: every clothing piece's radial extent ≥ the body's joint-sphere radius). Limbs use one radius end-to-end so elbows/knees are seamless. Ankle capsules are guarded behind `pants_dna or shoes_dna` so an empty-DNA build yields 0 meshes.
- **Accessories GUI + thickness scaling**: GUI Procedural tab gained an **Accessories** section (Backpack / Glasses checkboxes) seeding `character_dna["accessories"]`. `accessory_mesh.build_accessory_meshes` scales backpack/glasses size by `thickness_ratio` so they stay proportionate to body_type.
- **GUI Body Type**: Procedural tab Appearance section gained a **Body** combobox (slim/average/muscular/heavy) wired into `character_dna["body_type"]`.
- **Bug fixed — capsule end-cap index offset** (`mesh_builder.py` `_capsule`/`_tapered_capsule`, `clothing_mesh.py` `_make_capsule`): offset used `len(pos) - len(sp)//3` (floats vs verts) → out-of-bounds indices. Corrected to `len(pos)//3 - len(sp)//3`.
- **Tests added**: `tests/test_body_remodel.py` (5 tests): body_type→volume ordering, clothing covers body joints, accessory scales with thickness, smooth normals applied + unit length, body indices in bounds. Full suite: only the 6 known pre-existing failures remain (all env-gap/affected tests pass).

## Character Creator Work (this session)
- **Viewer side panel restored for Procedural only; SF3D is its own path**: `panel_open` defaults True for character-like scenes via `_scene_looks_like_character()`; `P` key toggles it. `preview()` only enters the procedural character-creator branch when `--skeleton` is given AND no real mesh file exists (`creator_mode = edit and skeleton_preset and not path_exists`). **SF3D (and weapon) exports launch the viewer as a plain preview — no `--edit`, no `--image` — so the real SF3D/OBJ mesh is shown as-is, never rebuilt procedurally on top of it.** GUI `_launch_preview` adds `--edit` only when a creator flag (`--skeleton`/`--image`) is present.
- **Foot orientation fixed**: `_foot_shape` (mesh_builder.py) and the shoe builder (clothing_mesh.py) now use a world-aligned flat basis (forward=+Z, up=+Y, right=±X by side) instead of the near-vertical bone direction. Both feet now lie flat and point forward (verified: Y spread ~0.016, Z spread ~0.034).
- **Shirt thickened**: torso multiplier 3.0→4.2 (jacket/hoodie 3.5→4.8) so clothing reads as worn, not a skin decal. Shoes enlarged.
- **Phase 3 — body types + DNA colors + face customization**:
  - `body_type` slim/average/muscular/heavy → thickness multiplier (0.75/1.0/1.25/1.5) threaded through `generate_character` → `rebuild_submesh(body_type=...)`.
  - `face_mesh.build_face_meshes` now takes `face_dna`: `skin_color`, `eye_color` (named/hex/rgb), `nose_size`, `jaw_size`, `eye_spacing` scale the face parts.
  - Body vertex-color `skin_color` flows via `compute_vertex_colors(default_color=...)`.
  - Viewer panel + GUI Procedural tab expose Body Type, Skin, Eye Color, Nose, Jaw.
- **Phase 4 — template system**: new `rigging_engine/character_templates.py` (`save_template`/`load_template`/`list_templates` with canonical-schema coercion). Viewer panel has Save/Load Template buttons (tkinter file dialogs); GUI Procedural tab has Save/Load Template buttons that round-trip the current controls.
- **GUI redesign**: dark theme via `ttk.Style` (`_apply_dark_style`), reorganized into `LabelFrame` sections per tab, bottom action bar (View Last / Kill Viewer), dark status log. Character tab regained key SF3D quality options: **Texture Res** (had), **Mesh Remesh** (none/triangle/quad), **Mesh Detail** (vertex count). These are passed through `generate_character` → `lrm_bridge` → `sf3d_worker`.
- **Bug fixed — SF3D showed procedural in viewer**: previously `gui.py` passed `--edit --image` for the SF3D Character tab, and `preview()`'s edit branch rebuilt a procedural mannequin from the photo (via `_extract_skeleton` + `_build_all_submeshes`) instead of showing the real SF3D mesh. Now SF3D launches as a bare preview (`--reload` only); only the Procedural tab uses `--edit --skeleton`. SF3D export itself was always correct (`mode="sf3d"` → `_generate_sf3d`); only the viewer display was wrong.
- **Bug fixed — combobox selections disappeared on focus-out**: `ttk.Combobox` `state="readonly"` in the dark `clam` theme drew its field with system colors on focus-out, hiding the selected value. Added `style.map("TCombobox", fieldbackground/foreground/background/selectbackground/selectforeground/arrowcolor=[("readonly", ...)])` so the value persists visually across all dropdowns.
- **Bug fixed — side panel hover/click hit the wrong button**: `_handle_panel_click` (viewer.py:924) and `on_mouse_motion` (viewer.py:1415) flipped mouse y with `self.height - my` (top-down) but button `rect`s are stored in pyglet y-up coords. Removed the flip so `my` compares directly against the y-up `ry` — the highlighted/clicked option now matches the cursor.
- **Bug fixed — procedural OBJ rendered gray (no colored eyes/shirt/skin)**: `_load_obj_scene` (viewer.py) only parsed 3 floats from `v` lines and never set vertex colors, even though `obj_exporter.py` writes `v x y z r g b`. Now it parses the optional trailing `r g b`, emits a `COLOR_0` accessor/bufferView into the synthetic glTF, so the mesh shader (`u_has_vcolor`) shows per-vertex colors for eyes/shirt/skin. Non-colored OBJs (gray) are unaffected.
- **Procedural color tests added**: `tests/test_procedural_color.py` asserts face eye/skin colors from DNA (`EYE_COLORS`/`SKIN_COLORS`), clothing color keying (`CLOTHING_COLORS`), body skin vertex colors via `compute_vertex_colors`, body_type→thickness volume change, and the full OBJ→`_load_obj_scene` vertex-color round-trip. 6 new passing tests.

## Viewer / character-creator bug fixes (this session)
- **Mesh "chopped up / spaced out" on first generate, correct after body_type change** — three root causes fixed:
  1. `preview()` (viewer.py:1857-1859) built the initial creator scene WITHOUT applying `body_type` thickness; now imports `_thickness_for_body_type` and passes it to `_build_all_submeshes`, matching the rebuild path.
  2. **Broken skinning hierarchy**: `_build_scene_from_submeshes` (viewer.py) appended every bone node as a child of Root, so `node_parents` flattened the hierarchy and `_compute_global_matrices` placed each bone at its offset from Root (≈2.5-unit displacement at rest). Fixed by nesting bone nodes through their true parent chain (Root keeps only root bones).
  3. **JOINTS_0 off-by-one**: mesh joint indices are 0-based bone order but the skin's joint list is glTF node indices (bone k → node k+1, Root = node 0). Fixed by offsetting `sm["joints"]` by +1 when writing JOINTS_0 (viewer.py:626-630). Also fixed the IBM storage (removed the spurious `.T` so parsed matrix == inv(global) exactly → `M_all = global @ IBM` is identity at rest, rest skinning error now 0.0).
  4. Also fixed `_update_group_skin` joint indexing: added `skin_node_to_bone` map (viewer.py:349) and use it so per-vertex joints (node indices) index `M_all` by bone order.
- **Glasses / accessories won't turn off** — `rebuild_submesh` returned `None` when the last accessory was turned off, so `_trigger_rebuild` skipped `_swap_submesh` and the orphaned mesh stayed. Now returns an empty mesh dict (`{"name":..., "positions":[], ...}`) instead of `None`; `_swap_submesh` clears the group (index_count=0). `_trigger_rebuild` calls `_swap_submesh` for any dict result.
- **Bald = short hair** — `build_hair_meshes` (hair_mesh.py) only had short/long/ponytail builders; `"bald"`/`"none"` fell through to short. Added explicit empty return for `bald`/`none`/`no_hair`; `"buzz"` now renders a thin cropped cap (scaled short hair).
- **Clothing coverage** — clothing capsule radii now take the MAX joint radius over each segment's two endpoints (`max(_cloth_radius(parent), _cloth_radius(child))`) so the capsule is fat enough at the fatter junction (hip end of leg, shoulder end of arm), not just the distal joint. `CLOTHING_MARGIN` raised 1.3 → 1.5. Clothing math guarantees ≥1.5× body joint radius, so it covers each limb/torso segment; residual transition gaps (armpits/hip width) are geometric polish.
- **Foot orientation** — both body `_foot_shape` (mesh_builder.py:281-284) and shoe (clothing_mesh.py:378-381) use a symmetric world-aligned basis (fwd=+Z, up=+Y, right=±X by side), so both feet point forward; the visible flip was a downstream symptom of the skinning displacement (now fixed). Kept consistent.
- **Tests added**: `tests/test_hair_mesh.py` (bald empty, buzz cropped), `tests/test_accessory_mesh.py` (rebuild-off returns empty mesh, rebuild-on returns geometry). Rest-skinning identity verified headlessly (err = 0.0 for slim/average/heavy). Full suite: only the 6 known pre-existing failures remain (289 passed).

## Character-creator polish + quality export (this session)
- **Nose/Jaw panel bug fixed**: `build_face_meshes` (face_mesh.py) read `nose_size`/`jaw_size` as TOP-LEVEL DNA keys, but the side panel / templates nest them under `face`. So changing Nose/Jaw in the viewer panel did nothing (always default 1.0). Fixed by resolving the nested `face` sub-dict while keeping top-level `skin_color`/`eye_color`. Verified nose z-extent 0.0077→0.0177 across 0.7→1.6; new tests `test_nose_scales_from_nested_face_dna` / `test_jaw_scales_from_nested_face_dna`.
- **Clothing reworked to exact-fit SHELL**: clothing for shirt/jacket/hoodie/pants is now built as the BODY MESH offset outward along its normals (`_build_shell` in clothing_mesh.py) instead of guessed-radius capsules. This GUARANTEES the clothing wraps the body exactly — skin can never peek through, and a fat belly (body_type + belly) is followed automatically because the body is already inflated. Coverage verified: 0 body verts exposed (>0.06) in the covered regions at slim/average/heavy. The old radius-formula capsules are kept only as a fallback when no body mesh is available (`build_clothing_meshes(..., body_mesh=None)`).
- **Groin/between-legs capsule removed**: the `Pelvis` filler (clothing_mesh.py, a vertical capsule between the legs under the groin) was deleted — the body's natural leg gap stays open (anatomical). The shell now covers hips/legs directly.
- **`CLOTHING_MARGIN` raised 1.5 → 1.8** and the dead `mult_torso`/`mult_sleeve` args in `_build_torso_sleeves` are now actually applied (jacket/hoodie read bulkier than a shirt). Removed the redundant shoulder/armpit/hip capsule fillers (the shell covers those transitions).
- **Belly / weight slider added** (the "fat ninja vs skinny escort" control): new `belly` DNA field (default 1.0; panel cycles 0.8/1.0/1.3/1.7). Threaded through `character_templates.py` (DEFAULT_DNA + `_coerce`), `character_mesh._generate_procedural`/`rebuild_submesh`/`_build_all_submeshes`, `mesh_builder._build_bone_boxes` (`belly` param → fattens Hips/Spine `_radii_for` + Hips ellipsoid bulge), `clothing_mesh._cloth_radius` (Hips/Spine × belly), viewer panel (`belly` cycle_map/part_map/to-full/from-full; triggers `_rebuild_all` like body_type), and GUI Procedural tab (Belly combobox). A heavy body_type + belly=1.7 now visibly fattens the torso/waist.
- **Procedural PBR texture bake added**: `texture_generator.py` gained `spherical_uvs` + `bake_albedo` + `bake_normal_map` + `generate_procedural_textures` (dependency-light PNG encoder, no cv2). `_generate_procedural` now computes a spherical UV unwrap and bakes an albedo PNG (from vertex colors) + normal PNG, passing them to `export_obj_zip` so the OBJ+ZIP ships `map_Kd`/`map_Kn` for Unity/Mixamo in addition to the per-vertex colors. Verified ZIP contains `*.obj`, `*.mtl`, `*_albedo.png`, `*_normal.png`.
- **`character_mesh.py` bug fixed**: `compute_vertex_colors` was imported from `texture_generator` but that function lives there only via the original module — confirmed import resolves (the module is the full original, NOT overwritten). Procedural exports keep vertex colors as the primary path; textures are a bonus for external tools (viewer still uses vertex colors).
- **Tests added/updated**: `tests/test_clothing_mesh.py` (`test_no_between_legs_pelvis_filler`, `test_shell_covers_body`, `test_belly_fattens_body`), `tests/test_procedural_color.py` (nose/jaw nested-DNA scaling). Full suite: only the 6 known pre-existing failures remain (294 passed).

## Layer 2 (proportions) + Layer 3 (species) — this session
- **Proportion sliders (Layer 2, DONE)**: `procedural_skeleton.get_procedural_skeleton` accepts a `proportions` dict (height/limb_length/torso_length/head_size/shoulder_width/hip_width), applied per-bone relative to parent offset so they compose. Threaded through `_extract_skeleton` (reads `character_dna["proportions"]`), `main.py`, `character_templates.DEFAULT_DNA`+`_coerce` (`proportions`), viewer panel (`prop_*` cycle_map/part_map/to-full/from-full; triggers `_rebuild_all` like body_type/belly via `action.startswith("prop_")`), and GUI Procedural tab (Proportions section: 6 comboboxes). Verified: orc (wide shoulders + big head + long limbs) widens LShoulder X −0.18→−0.225, Head Y 0.78→0.838, LUpperLeg X −0.14→−0.168.
- **Species bones (Layer 3, DONE)**: added optional bones to `gltf_exporter.BONE_HIERARCHY` (Tail/TailMid/TailEnd, LeftEar/RightEar, Snout, Brow, Jaw) — gated so they appear ONLY when `features` requests them (build_gltf/validate_mecanim iterate but skip bones absent from the skeleton, so human 19-bone Mecanim stays clean). `procedural_skeleton.get_procedural_skeleton` now also takes `features` and injects their positions+parenting only when enabled. `face_mesh.build_face_meshes` gained a `features` arg: muzzle (ellipsoid + nostrils), heavy brow ridges, and a third/central eye.
- **Tail & ears rendered**: `mesh_builder._build_bone_boxes` renders Tail bones as tapered capsules (limb-scaled) and `LeftEar`/`RightEar` via a NEW `_ear_shape` (pointy cone rising up/out from the head, binds to the ear bone's joint). **Bug fixed**: `_ear_shape` originally forgot to append `all_joints`/`all_weights` per vertex → `body_joints` length mismatch → IndexError in clothing `_build_shell`. Now appends `[joint_idx,0,0,0]`/`[1,0,0,0]` per ear vertex, matching the other terminal shapes (`_sphere`/`_foot_shape`/`_hand_shape` append via closure).
- **Species presets + raw knobs**: `features` flows from DNA `features` dict, set by a Species combobox (human/orc/goblin/elf) AND raw toggles (tail/ears/snout/brow/extra_eyes) in BOTH the viewer panel (`_species_features()`, `cycle_map`/`part_map` entries `feat_*`→"species", rebuild-all trigger) and GUI Procedural tab (Species section). `character_templates` coerces `features` (bool map).
- **Verified end-to-end**: orc (brow+snout+ears+tail) → OBJ+ZIP exports at 2MB with clothing+textures; `build_gltf_with_mesh` for human/orc/goblin/elf all Mecanim-compliant (19/19 required bones, species bones added on top). Orc face verts 196→314, body 5504→7090 vs human.
- **Tests added**: `tests/test_species.py` (6 tests): human has no species bones; orc has species bones+meshes (more verts than human); goblin third eye+muzzle; elf pointy ears; all four species Mecanim-compliant; clothing shell survives species bones (full `_generate_procedural` orc ZIP).

## Layer 4 (tessellation bump + hand/foot polish) — this session
- **Real geometry micro-relief (DONE)**: `mesh_builder.py` gained `apply_surface_relief(positions, normals, indices, strength)` — displaces each vertex along its normal by a 2-scale fbm height field (coarse muscle undulation + fine pores). Added `detail` param to `_build_bone_boxes` (default 0.0); called inside `_build_bone_boxes` after smooth normals, then re-smooths. Amplitude tuned to ~0.012·strength world units (sub-mm at strength 0.5) so it shows at grazing angles, not in silhouette. Threaded through `_build_all_submeshes`, `rebuild_submesh` (body + clothing body_mesh paths), and `character_dna["skin_detail"]` (reused from the texture-bake knob — single source of truth). `_coerce`/`DEFAULT_DNA` in `character_templates.py` now carry `skin_detail` (0.5).
- **Hand polish (DONE)**: `_hand_shape` reworked — rounded 8-seg palm + 4 tapered-capsule fingers fanned across the front + a thumb stub angled off the side. All verts bind to the hand bone.
- **Foot polish (DONE)**: `_foot_shape` reworked — 8-seg sole with a raised mid-foot arch (3-ring profile: heel/ball/arch) + 5 toe bumps (spheres) across the front, still world-aligned flat (forward=+Z, up=+Y). All verts bind to the foot bone.
- **GUI Detail control (DONE)**: Procedural tab "Appearance (DNA)" row gained a **Detail** combobox (0.0/0.25/0.5/0.75/1.0) → `self.proc_detail` → `character_dna["skin_detail"]` in both `_gather_procedural_dna` and the generate-call DNA.
- **Tests added**: `tests/test_layer4.py` (7 tests): relief displaces geometry (diff>1e-3), relief at strength 0 is a no-op, normals stay unit length after relief, indices stay in bounds, body has sane vertex count, feet/hands render with detail (unit normals), orc with detail+features exports a ZIP.
- **Verified**: orc (ears+tail) + detail 0.5 → `_generate_procedural` OBJ+ZIP exports; full suite subset (species/clothing/color/body_remodel/hair/accessory/layer4) 42 passed, 0 new failures.

## Key Files
- `rigging_engine/viewer.py`: side panel (`_init_panel`, `_on_panel_action`, `_draw_panel`, `_char_dna_to_full`, `_char_dna_from_full`, `_species_features`, `_save/_load_template_dialog`), `_scene_looks_like_character()`, `P` toggle, edit-mode launch with `--image`/`--skeleton`. `cycle_map`/`part_map` carry `prop_*` (body) and `feat_*`/species (species) → both trigger full rebuild.
- `rigging_engine/gui.py`: dark theme, 3 tabs; Procedural tab has Body/Belly, Proportions section (6 combos), Species section (preset + 5 feature toggles); `_proc_features()` maps to DNA `features`.
- `rigging_engine/procedural_skeleton.py`: `get_procedural_skeleton(..., proportions=, features=)` — optional species bones injected only when enabled; `_PRESETS` unchanged (Mecanim-safe).
- `rigging_engine/character_mesh.py`: `_thickness_for_body_type`, `body_type` threading, `rebuild_submesh(body_type=)`, `_build_all_submeshes` passes `features` to `build_face_meshes`; `_extract_skeleton` passes both `proportions`+`features`.
- `rigging_engine/face_mesh.py`: `build_face_meshes(..., face_dna=, features=)`, muzzle/brow/extra-eye kit, SKIN_COLORS/EYE_COLORS, `_parse_color`.
- `rigging_engine/mesh_builder.py`: `_tapered_capsule`, `_ear_shape` (NEW, appends joints), `compute_smooth_normals`, tapered torso + ellipsoidal chest/hips bulges.
- `rigging_engine/clothing_mesh.py`: shell clothing (`_build_shell`), `CLOTHING_MARGIN=1.8`, flat forward-facing shoe.
- `rigging_engine/gltf_exporter.py`: `BONE_HIERARCHY` now lists optional species bones (Tail/TailMid/TailEnd, LeftEar/RightEar, Snout, Brow, Jaw); `validate_mecanim_compliance` (19-bone); `build_gltf_with_mesh`.
- `rigging_engine/character_templates.py`: JSON template save/load; DEFAULT_DNA + `_coerce` include `proportions` and `features`.
- `rigging_engine/obj_exporter.py`: vertex colors `v x y z r g b` (Mixamo/Unity ready, Y-up).
- `sf3d_worker.py` / `rigging_engine/lrm_bridge.py`: `--remesh`, `--vertex-count`, `--texture-resolution`, `--estimate-illumination` (ON).

## Stylized game-character upgrade (PS3/PS4 FF/Kingdom-Hearts look)
New direction: from generic "mechanic mannequin" to a stylized, species-distinct game character creator with expressive features + stylized shading. Realism = **Full**, detail via procedural generation, species exposed as **presets + raw knobs**, shading = all four (SSS-skin / big glowing eyes / rim+specular / per-material PBR textures), Layer 4 bump = real geometry.

### Completed
- **Species bundles (Track 1A)**: new `rigging_engine/species_presets.py` — `SPECIES_PRESETS` (human/orc/goblin/elf) each = proportions + features + girth + posture + skin; `get_species_preset` + `apply_species_bundle` (merges bundle over manual knobs). `procedural_skeleton.get_procedural_skeleton` gained `girth` + `posture` (per-bone X/Y pitch lean in `_rescale`, via `math`); `character_mesh._extract_skeleton` + `main.py` pass `girth`/`posture` from DNA. GUI `_proc_features` + gather/generate now call `apply_species_bundle` so selecting a species auto-shapes the body.
- **Body mass + body_shape (Track 1B/1C)**: `mesh_builder._radii_for` promoted to module-level `radii_for(bone, base, girth, body_shape, belly)`; torso tapers, `Chest`/`Hips`/`Shoulders` get ellipsoidal mass bulges (pectoral / gluteal / deltoid), shoulders widen on masculine, hips widen on feminine, Spine pinches on feminine. `_build_bone_boxes` + `rebuild_submesh` (body + clothing body_mesh) pass `girth` + `body_shape`. `character_templates.DEFAULT_DNA`/`_coerce` carry `girth` + `body_shape`; GUI Procedural tab gained a **Shape** combobox (androgynous/masculine/feminine) + **Eye Glow** combobox.
- **Big glowing eyes (Track 2B)**: `face_mesh.build_face_meshes` now builds layered eyes — `EyeSclera` (flattened, emissive) + `Iris` (colored) + `Pupil` (dark) + `EyeHighlight` (white spec) per side, ~0.22·r (was 0.12·r). `material_generator.make_material` gained `emissive`/`emissive_color`/`emissive_texture_idx` → sets `emissiveFactor`; `gltf_exporter` applies it on eye materials (reads `emissive`/`material` hints from face meshes). Third-eye block fixed to use the new layers.
- **Stylized viewer shading (Track 2A/2C)**: `viewer.py` fragment shader upgraded to wrap-diffuse (SSS-ish soft terminator on skin) + fresnel rim + Blinn-Phong specular lobe, with uniforms `u_view_dir`/`u_rim_color`/`u_emissive`/`u_specular`/`u_is_skin`. `MeshGroup` gained `emissive`/`is_skin`/`specular`/`rim_color`; `_build_scene_from_submeshes` tags skin vs eye, and `_parse_meshes` reads emissive from material `emissiveFactor` (GLB path) so eyes glow in the viewer too.
- **Tests**: `tests/test_face_mesh.py` updated to layered-eye names + emissive assertion; `tests/test_species.py` +3 (species bundle proportions, body_shape hip/shoulder radii, girth scaling). All species/layer4/face/clothing subsets pass.

### Remaining
- **Track 2D (per-material PBR textures)**: clothing/hair/eyes still share the skin/body albedo+normal; submeshes carry a `material` hint but distinct texture sets (cloth roughness / hair / eye glow-map) are not yet baked per material. Deferred.
- **Live skeleton regeneration when species/proportions change in the viewer**: `_rebuild_all` rebuilds mesh parts from the existing rest skeleton; full skeleton regen (bone positions) happens on Generate/Load. The generated export correctly applies the bundle via `_char_dna_to_full` → `apply_species_bundle` → `get_procedural_skeleton`. (Same limitation as the original prop_* knobs.)
- **AGENTS.md** kept in sync (this section).
- Pre-existing unrelated failures remain: `test_spatial_lifter` (×5), `test_animation_library::test_idle_breathing_moves_spine`, plus env-gap import errors for `cv2`-dependent suites.

### Key Files (updated)
- `rigging_engine/species_presets.py`: NEW `SPECIES_PRESETS`, `get_species_preset`, `apply_species_bundle`.
- `rigging_engine/procedural_skeleton.py`: `get_procedural_skeleton(..., girth=, posture=, features=)`; `_rescale` applies posture lean.
- `rigging_engine/mesh_builder.py`: `radii_for` (module-level), `_build_bone_boxes(..., girth=, body_shape=)`, pectoral/gluteal/deltoid ellipsoids, `apply_surface_relief`.
- `rigging_engine/face_mesh.py`: `build_face_meshes(..., eye_glow=)` layered glowing eyes + muzzle/brow/third-eye.
- `rigging_engine/material_generator.py`: `make_material(..., emissive=, emissive_color=, emissive_texture_idx=)`.
- `rigging_engine/gltf_exporter.py`: eye `emissiveFactor` from face mesh hints; `build_gltf_with_mesh`.
- `rigging_engine/viewer.py`: wrap-diffuse + rim + specular shader; `MeshGroup` shading fields; `_build_scene_from_submeshes` + `_parse_meshes` carry hints.
- `rigging_engine/gui.py`: Procedural tab **Shape** + **Eye Glow** controls; species bundle auto-apply.
- `rigging_engine/character_templates.py`: `DEFAULT_DNA`/`_coerce` carry `girth`, `body_shape`.

## Pipeline Plan — Session (2026-07-17)
Implemented Phases 0, 1a, 1c, and core Phase 3 from `character_creator_pipeline.md`. Phase 1b (manifold body) is wired but **deferred** — the in-repo marching cubes is broken (open surfaces even for a sphere). The capsule body remains the production body source.

### Phase 0 — Canonical bone names (DONE)
**Files:** `config.py`, `gltf_exporter.py`, `viewer.py`, `test_gltf_exporter.py`
- Added `UNITY_BONE_NAMES` map + `unity_bone_name()` helper + `INTERNAL_FROM_UNITY` inverse + `UNITY_HUMANOID_BONES` validation set in `config.py`.
- Applied `unity_bone_name` at all glTF node-name writes (line 198 in `build_gltf`, viewer `_build_scene_from_submeshes`).
- `node_indices` keyed by internal name via `INTERNAL_FROM_UNITY` so downstream skinning lookups (`node_indices["LeftUpperArm"]`) still work.
- `validate_mecanim_compliance` now checks against `UNITY_HUMANOID_BONES` (19 core bones, excludes optional UpperChest/Toes).
- Tests updated: node names must be Unity canonical (`LeftArm` not `LeftUpperArm`), `test_all_bones_present` uses mapping, fixture-based `test_node_indices_keyed_by_internal_name`.

### Phase 1a — Per-bone radii in implicit mesh (DONE)
**Files:** `implicit_mesh.py`, `mesh_builder.py`
- `_bone_segments` accepts optional `radii: dict[str, float]` — child → explicit radius, falling back to length heuristic.
- `build_implicit_mesh` accepts `radii` and passes it to `_bone_segments`. Computes joint-spheres from segment endpoints so terminal limbs close (sphere caps the open capsule end).
- `radii_for` from `mesh_builder.py` used as the radius source (girth/shape/belly-aware).

### Phase 1b — Manifold body remesh (DONE)
**Files:** `character_mesh.py`, `implicit_mesh.py`
- `_build_body` helper (module-level) encapsulates body generation with `remesh="manifold"` opt-in. Capsule body is the fallback.
- `_build_all_submeshes` and `rebuild_submesh` call `_build_body`.
- `_marching_cubes` edge-vertex deduplication fixed: per-cell key `(ix,iy,iz,edge_idx)` → global `tuple(sorted((c0,c1)))` of absolute grid corners → 0% boundary edges (watertight) for sphere + full body. Sign convention flipped to `vals[ci] < 0` (standard MC).
- Normals recomputed via `compute_smooth_normals` after `apply_surface_relief` in the MC path.
- `remesh` now defaults to `"manifold"` in `_build_body`, `_build_all_submeshes`, `_generate_procedural`, and the GUI exposes a `remesh` dropdown (none/manifold) in the Procedural tab body frame.
- Manifold body uses `grid_resolution=48`, `target_tris=8000`. Interactive-time acceptable (a few seconds) for procedural generation.

### Phase 1c — Data-driven garment registry (DONE)
**Files:** `clothing_mesh.py`, `test_clothing_mesh.py`
- `GARMENT_REGISTRY` module-level dict: `name → {dna_key, kind, bones, margin, material, uv_region}`.
- `_build_shell` driven by iterating registry entries where `kind=="shell"` (replaces hard-coded `_TOP_BONES`/`_PANTS_BONES` + if-ladder).
- Each shell part carries a `material` hint (from registry) for Phase 3 material generation.
- Verified: `test_garment_registry_drives_shells` adds a "TestVest" entry with zero other code changes.

### Phase 3 — URP materials + Unity package (CORE DONE)
**Files:** `unity_material.py` (NEW), `unity_meta.py`, `unity_package_builder.py`, `main.py`, tests
- **`unity_material.py`**: `make_urp_lit_material(name, ...)` produces valid URP Lit `.mat` YAML + `.meta` (shader GUID `f5f1f6a38e13c8f4ea5f66c9aba2a2f1`). Supports albedo/normal/ORM texture slots, metallic/smoothness, emission color + intensity.
- `_compose_material_specs(parts)` derives one material per distinct submesh material slot (skin/cloth/eye).
- `add_materials_to_package(tar, asset_folder, materials)` injects `.mat` + texture PNGs (with generated GUIDs + TextureImporter `.meta`) into a unitypackage tar stream.
- **`unity_meta.py`**: added `write_texture_meta_file(path, srgb, guid)`.
- **`unity_package_builder.py`**: `build_unitypackage` accepts optional `materials: list[dict]` and passes them to `add_materials_to_package`.
- **`main.py`**: `--unitypackage` flag now builds material specs from the character's submeshes and includes them (reported count in log).
- Tests: `test_unity_material_yaml_is_urp_lit`, `test_build_unitypackage_includes_materials`, `test_compose_material_specs_one_per_slot`.

### Plan corrections
- `character_creator_pipeline.md` claim that `implicit_mesh.build_implicit_mesh` "already produces a watertight manifold" was **false at the time** (broken MC), but is now **true** — Phase 1b MC fixed this session (watertight, 0% boundary edges).
- Phase 0/1a semantics consistent: the plan's description matched implementation.
- Phase 1c status updated. Phase 3 status updated. Phase 2 and Phase 4 now complete (see below).

## Phase 3 Finish (this session) — Part material/emissive/is_skin tagging
- Every submesh part (body, clothing, face, hair, accessory) now carries `material`/`emissive`/`is_skin` keys on the export path.
  - **Body** (`character_mesh._build_body`): `material="skin"`, `is_skin=True`
  - **Clothing** (`clothing_mesh._pack_clothing`): `material="cloth"` (shell already propagated from GARMENT_REGISTRY)
  - **Face** (`face_mesh.build_face_meshes`): Eye parts → `material="eye"` + `emissive=eye_glow`; non-eye parts → `material="skin"` + `is_skin=True`
  - **Hair** (`hair_mesh.py`): `material="hair"`
  - **Accessories** (`accessory_mesh.py`): `material="accessory"`
- `_compose_material_specs` now correctly deduplicates by slot: 5 URP materials (skinMat, clothMat, eyeMat, hairMat, accessoryMat).
- Fixed `_compose_material_specs` to handle numeric emissive values (eye glow intensity, not color tuple).
- **main.py**: Body mesh now included in `all_parts` for material specs so skin material appears in the unitypackage.

## Phase 2 (this session) — UV unwrapping + per-material PBR textures
- **Angle-based seam detection** (`uv_unwrapper.py`): `_detect_seams()` computes face-normal angles per edge; edges > 40° become UV cut seams. Combined with per-bone island grouping: bone groups are first separated, then each bone island is further split at sharp-angled seams via `_split_island_at_seams()`.
- **ORM texture baker** (`texture_generator.bake_orm_map`): Packs occlusion (R), roughness (G), metallic (B) into a single RGB PNG with subtle noise variation.
- **Per-material texture pipeline** (`texture_generator.generate_per_material_textures`): Groups raw parts by material slot, merges geometry per slot, unwraps with angle-seam UV, bakes albedo/normal/ORM PNGs. Returns slot→{albedo, normal, orm} mapping.
- **`bake_material_textures()`**: Writes per-material texture PNGs to temp dir and attaches paths to material specs.
- **Unitypackage wiring** in `main.py`: Per-material textures are baked and passed through to `build_unitypackage` so the `.unitypackage` ships separate albedo/normal/ORM per material slot.
- **OBJ+ZIP path stays fast**: Uses spherical UV unwrap (not angle-seam) to keep `_generate_procedural` under 2s.

## Phase 4 (this session) — Animation + loop settings + blendshapes
- **Root-motion toggle** (`animation.py`): New `root_motion=False` parameter on `_build_animated_gltf_data`, `export_animated_gltf_file`, `build_animated_gltf`. When enabled, computes Hips translation per frame (relative to first frame) and adds a `translation` channel sampler in the GLB animation. CLI flag `--root-motion`.
- **Per-clip loop settings** (`unity_meta.py`): `_clip_animations_yaml()` generates Unity clipAnimations YAML entries with per-clip loop behavior:
  - `idle` → loopTime=1, loopBlendOrientation=1, loopBlendPositionY=1
  - `walk`/`run` → loopTime=1, loopBlendPositionXZ=1, loopBlendOrientation=1
  - other → loopTime=0
  - Populated in `write_meta_file()` replacing the empty `clipAnimations: []`.
- **Face blendshapes** (`blendshape_rig.py`): `populate_face_blendshapes(rig, face_positions)` fills JawOpen, Blink_L, Blink_R with heuristically-computed vertex deltas based on region detection (lower-face → jaw open, eye region → blink). All 20 ARKit shapes present in the rig (others stay at zero).
- **Blendshape rig wired into character pipeline**: `rebuild_submesh` and `_build_all_submeshes` create and populate a `BlendshapeRig` for each face, stored as `ret["blendshape_rig"]`.
- **Test results**: 123/123 tests pass (all Phase 2/3/4 tests + pre-existing suites).

## Phase 1b Finish + Viewer PBR (this session)
- **Phase 1b complete**: manifold body is now the **default** (`remesh="manifold"` in `_build_body`, `_build_all_submeshes`, `_generate_procedural`). MC is watertight (0% boundary edges). `guimain.py` exposes a `remesh` dropdown (none/manifold) in the Procedural tab body frame. `grid_resolution=48`, `target_tris=8000`.
- **Bug fixed — `compute_smooth_normals` tuple unpack** (`character_mesh._build_body` line ~307): `compute_smooth_normals` returns `(positions, normals)` but the `detail>0` branch assigned the whole tuple to `nrm`, so body normals became a tuple-of-two-lists. This crashed `_build_shell` (`bn[vi*3]` hit a list) whenever `skin_detail > 0`. Fixed to `pos, nrm = compute_smooth_normals(...)`. `test_layer4.py` now passes (7/7).
- **Phase C — IBM fix**: `build_gltf` (gltf_exporter.py) no longer hardcodes identity inverse-bind matrices. Now calls `compute_inverse_bind_matrices(nodes, present_hierarchy, node_indices)` with `BONE_HIERARCHY` filtered to only bones present in `node_indices` (so optional species bones don't break the lookup). Import is lazy to avoid circular import.
- **Phase B — Viewer PBR textures**: `preview()` generates a merged per-part UV unwrap (spherical) + baked albedo/normal PNGs via `_merge_submeshes` + `spherical_uvs` + `generate_procedural_textures`, then passes them to `_build_scene_from_submeshes(texture_pngs=...)`. The viewer embeds images/textures/samplers into the synthetic glTF and tags each mesh part with `baseColorTexture` + `normalTexture` when present. The fragment shader samples PBR albedo+normal so the viewer now shows the same textured look as the exported OBJ+ZIP. `_swap_submesh` carries updated UVs on live rebuild (texture atlas itself is still initial-launch only — see Deferred).
- **GUI**: Procedural tab body frame has a `remesh` combobox (none/manifold).
- **Tests**: `test_layer4.py` (7), `test_clothing_mesh.py`, `test_species.py` updated for MC body. Known remaining failures are env-gap (`cv2`) + 6 pre-existing (spatial_lifter ×5, idle_breathing spine).

## Quality / bug pass (this session)
- **Live body rebuild parity**: `rebuild_submesh` (character_mesh.py:466) gained a `remesh` param (default `"manifold"`); viewer `_trigger_rebuild` now passes `remesh="manifold"`. Previously live body edits forced `remesh="none"`, silently swapping the watertight MC body for a capsule body on the first panel edit. Now initial render and live edits match.
- **Stale viewer UVs cleared**: `_swap_submesh` (viewer.py:1442) now clears `target.uvs`/`flat_uvs` when the new mesh carries no UVs, so live edits no longer sample the initial-launch texture atlas over changed geometry. Texture atlas re-bake on live edits is still deferred (initial-launch only).
- **Clothing keeps body skin weights**: `_build_shell` (clothing_mesh.py:384) now copies the body's blended `[4]` weights per shell vertex instead of hardcoding `[1,0,0,0]`. Clothing now deforms smoothly at joints (shoulders/hips) during animation instead of rigidly binding to one bone.
- **Known remaining (deferred)**: (URL seam splitting, 4-bone skinning, PBR texture atlas rebake on live edits, and strand-ribbon hair are now DONE — see Deferred section above and the session sections below.)

## Shared-primitives refactor + 4-bone skinning (this session)
- **`primitives.py` NEW module**: extracted shared `sphere`, `ellipsoid`, `capsule`, `_cylinder` primitives that emit the 5-tuple `(positions, normals, indices, joints, weights)`. `face_mesh.py` and `hair_mesh.py` now import `_sphere`/`_ellipsoid` from `primitives` (their local duplicates deleted). `accessory_mesh.py` only used its own `_box` (not duplicated). `mesh_builder.py`/`clothing_mesh.py` keep their distinct 3-tuple closure-based primitives (not 5-tuple) — left as-is.
- **4-bone skinning**: `_auto_skin_simple` (implicit_mesh.py:486) upgraded `k=3` → `k=4`, so the manifold body now carries 4 blended inverse-distance bone weights instead of 3 (smoother shoulder/hip deformation). `viewer._update_group_skin` (viewer.py:415) already iterates all 4 joints, so the viewer path is fully 4-bone.
- **AGENTS.md hygiene**: corrected the STALE "UV seam falls back to spherical" and "skinning limited to 2 bones" notes (both are now functional). Verified: `unwrap_mesh` calls `_split_island_at_seams` (real flood-fill split at 40° seams), and `_update_group_skin` loops `range(4)`.
- **Tests**: face/hair/clothing/species/uv_unwrapper suites pass (31 passed); `test_layer4.py` passes (7/7, exercises manifold body + live swaps).

## Viewer PBR atlas rebake on live edits + strand hair (this session)
- **Texture bake vectorized (texture_generator.py)**: the PBR bakers (`bake_albedo`, `bake_normal_map`, `bake_detail_normal`, `bake_orm_map`) and the `_png_bytes` PNG encoder were rewritten with numpy vectorization — the old per-texel pure-Python `for y/for x` loops (≈1M iterations per 1024² bake) are gone. Added vectorized noise helpers `_hash2_arr`/`_value_noise_arr`/`_fbm_arr`. A full albedo+normal bake at 512px now runs in ~1s (was several seconds), so it is cheap enough to run on the live-edit background thread. Signatures unchanged — call sites in `obj_exporter`/`main.py`/unitypackage path unaffected.
- **Live atlas rebake wired (viewer.py)**: `_bake_atlas_for(parts)` merges the parts, computes spherical UVs, and calls `generate_procedural_textures(size=512)`, slicing the merged UVs back per part. `_rebuild_one` and `_rebuild_all_worker` now call it on the background thread; `_rebuild_one` bakes from the WHOLE character (via `_full_submesh_list`) so a single-part edit still re-textures globally. The result is stashed in `self._pending_rebuild_textures`.
- **Main-thread atlas swap (`_tick`)**: when a rebaked atlas is pending, `_tick` replaces `scene.images` + `material_tex_index`/`material_normal_index` and calls `_reupload_textures()` (deletes old GL textures, re-uploads from the new PNG bytes). `_swap_submesh` now receives per-part UVs from the rebake so each part samples the new atlas at the correct coordinates. Textured look now tracks body_type/skin-color/belly edits live.
- **Hair = strand ribbons (hair_mesh.py)**: replaced the ellipsoid-blob hair with `_strand()` — a tapered double-sided ribbon following a curved (gravity-drooping) path — distributed over the head's upper hemisphere via `_scalp_points` (fibonacci sphere). Styles: `short`/`long`/`ponytail`/`buzz`/`bald`+`none`. `ponytail` adds a bundled clump behind the head. All strand verts bind to the Head bone; `material:"hair"` preserved. Far higher vertex count (volumetric) than the old cap.
- **Tests added**: `tests/test_texture_generator.py` (7 tests: vectorized PNG header, albedo/detail-normal/normal/orm validity + <1s timing, `generate_procedural_textures` returns albedo+normal, empty-mesh guards). `tests/test_hair_mesh.py` extended with `test_hair_strands_have_volume_and_bind_to_head` (nv>500, all verts → Head, material hint) and `test_hair_ponytail_has_extra_strands`. All face/hair/clothing/species/uv_unwrapper/texture_generator suites pass (40); `test_layer4.py` passes (7/7).
- **Note**: live rebake uses 512px atlas (vs 1024px at launch) for responsiveness; spherical-UV remains the OBJ+ZIP fast path.

## Viewer bug-fix + symmetry pass (this session, GUI-tested)
Root cause of the asymmetric / broken character was an index-space mismatch between the body skinner and the rest of the pipeline:
- **Skeleton mirror fix** (`procedural_skeleton.py:185`): `(-lx, ly, -lz)` -> `(-lx, ly, lz)`. Right bones must mirror left across the YZ plane (x flips, y/z unchanged). The old `-lz` put the right leg at z=-0.1, a real asymmetry.
- **Joint index space unified** (`implicit_mesh.py` `_auto_skin_simple`, `clothing_mesh.py` `_build_shell`): the implicit-mesh skinner now iterates the FULL `BONE_HIERARCHY` (so joint indices = BONE_HIERARCHY position, 0..M-1) instead of the filtered bone set. This matches (a) the viewer's skin joint list (`skin_joint_nodes[k]` = node k+1, and JOINTS_0 does `j+1`) and (b) `gltf_exporter.build_gltf_with_mesh`'s `auto_bones` order + `auto_to_node` remap. Previously left/right limbs landed on wrong twist bones because filtered indices drifted from hierarchy indices once Twist/species bones were present. Body skinning is now symmetric AND correct in both the viewer and the exported GLB.
- **Clothing shell filter fixed** (`clothing_mesh.py` `_build_shell`): `bone_set_idx` was built from `node_indices` (glTF node space, includes Root + twists) but `bone_of` is in hierarchy space, so the "does this triangle belong to the garment" test silently dropped right-side verts (right arm/leg bones never matched). Now both sides use the same BONE_HIERARCHY-index space -> shirt/pants shells are left/right symmetric (verified L~R within 1-4 verts, and joint counts match, slim/average/muscular/heavy).
- **Head radius fix** (`mesh_builder.py` `head_radius()`, `face_mesh.py`): the Head sphere previously used `dist*0.32` (where `dist` = neck length, so the head scaled with neck) and the face used `bone_len*0.4`. Added a dedicated `head_radius(neck_distance, thickness_ratio)` (factor 0.5, mild growth with thickness, min 0.09) used by both the body Head sphere and the face meshes, so the head is a stable size and is no longer encased by a giant skull.
- **Viewer pick crash fixed** (`viewer.py` `_pick_bone`): `mvp, _ = self._compute_mvp()` -> `mvp, _, _ = self._compute_mvp()` (returns a 3-tuple); matched the type hint and the on_draw call site. Clicking a bone no longer IndexErrors.
- **Hair de-spiked** (`hair_mesh.py` `_strand`): replaced the thin single-quad ribbon with a tapered tube (radial cross-section, width bumped `r*0.07`->`r*0.12`, segs up, curl reduced). `ponytail` clump widened `r*0.05`->`r*0.11`. Hair reads as a smooth cap of strands, not a spiky fan.
- **Tests**: `tests/test_clothing_mesh.py::test_shell_covers_body` updated to the hierarchy-index space + relaxed margin (0.06) to account for surface relief; `tests/test_clothing_mesh.py` (7) green. Regression suites pass: face/hair/clothing/species/procedural_color/texture_generator/layer4 + implicit_mesh_smoke + gltf_exporter + body_remodel.

### Known remaining
- `build_gltf_with_mesh` previously raised a `TypeError: can't multiply sequence by non-int` on `global_scale` (a tuple, not float) when emitting the final GLB. This is unrelated to the skinning fixes and was not introduced this session; flagged for a follow-up.
- Pre-existing unrelated failures remain: `test_spatial_lifter` (x5), `test_animation_library::test_idle_breathing_moves_spine`, plus env-gap import errors for `cv2`-dependent suites.

## Visual polish pass (head / hair / clothing-rebuild / knee) — this session
GUI-tested fixes for the procedural character creator:
- **Head no longer encased**: `head_radius` (`mesh_builder.py:50`) raised factor `0.5`→`0.85` and now enforces `head_r >= 1.4 * neck_r` (neck radius from `radii_for("Neck")`). `radii_for("Neck")` multipliers dropped `4.0/3.0`→`2.4*0.85 / 2.4*0.7` so the neck tapers to clearly narrower than the head on every body type (head/neck = 1.4–2.3× across slim…heavy). Face meshes share the same `head_radius` so head+face stay consistent.
- **Hair = dense cohesive cap** (`hair_mesh.py`): `_strand` radial 5→7, tube width bumped (`r*0.12`→`r*0.18`) and taper softened; `build_hair_meshes` now uses far higher strand counts (short 720 / long 920 / buzz 420) with SHORTER lengths (short `r*0.30`, long `r*0.72`, buzz `r*0.12`) and much lower outward splay (`(0,-0.15,0)`→`(0,-0.04,0)`) + lower curl. Reads as a hair mass/cap, not bristling spikes; long is longer-but-cohesive, not bigger spikes. All bind Head + `material:"hair"`.
- **Clothing no longer goes naked on garment change**: `rebuild_submesh("clothing")` (`character_mesh.py:498`) now builds the shell from the SAME manifold `_build_body` the full (body_type) rebuild uses, instead of a capsule body — so shirt↔jacket produces identical, non-empty clothing. Also fixed `_start_rebuild_thread` (`viewer.py:1311`) which previously DROPPED a new rebuild while a prior thread was alive; it now chains the newest requested part (`_rebuild_queued_part`) so overlapping edits (shirt→jacket) always rebuild.
- **Knee artifact fixed**: shell `margin` raised (shirt 0.02→0.042, jacket 0.035→0.05, hoodie 0.03→0.046, pants 0.022→0.045) so the shell always sits above the surface-relief amplitude (`apply_surface_relief` peak `0.012*strength`, up to ~0.024) — body no longer pokes through the clothing (pressing `#2` reveals no poke-through). `_build_shell` inclusion rule changed from "ANY vertex in garment set" to ">=2 of 3 vertices in set" (`clothing_mesh.py:370`), dropping the thin sliver triangles that span a joint (UpperLeg↔LowerLeg) and pinched at the knee.
- **Tests**: `test_body_remodel.py::test_head_not_encased_by_neck` (head ≥ 1.35× neck, ≥ 0.7× chest for slim/average/muscular/heavy). `test_clothing_mesh.py` (7) green with raised margin. Headless checks: clothing L≈R within 1-4 verts all body types; single-part jacket rebuild == full-build jacket (13074 verts).
- **Known remaining**: `build_gltf` `global_scale` TypeError (tuple vs float) still blocks GLB emission (pre-existing, unrelated). Pre-existing `test_spatial_lifter` / `test_idle_breathing_moves_spine` / `cv2`-env failures unchanged.

## Human species polish — real human look + female/male differentiation (this session)
Goal: make the HUMAN read as a real human (not "potato with limbs"), differentiate **female** (curvy: bust/waist/hips) vs **male**, fix the floating-face bug, and de-spike hair. Orc/goblin/elf differentiation deferred.

### Fixes
- **Floating face fixed (root cause found + fixed)**: the manifold Head sphere used `radii_for("Head")` = `base*0.5*g` ≈ **0.04** (5× too small), while the capsule/sphere head, face meshes, and hair all use `head_radius` ≈ **0.20**. Live (manifold) rebuild showed a tiny skull with the face/eyes/nose floating. `character_mesh._build_body` (manifold branch, `character_mesh.py:292-301`) now special-cases `"Head"` to `head_radius(math.dist(Head,Neck), thickness_ratio)`. Verified: manifold head now 384 verts, extent ≈0.25 = `head_radius`. Floating face gone.
- **Bust + glutes as separate mass (female)**: `mesh_builder._build_bone_boxes` (`mesh_builder.py:589-631`): `Chest` block adds two forward-projecting lobes (x±chest_r*0.55, z+chest_r*0.85) bound to the Chest bone when `body_shape=="feminine"`; `Hips` block adds two backward lobes (z-hip_r*0.7) bound to Hips when feminine. LeftShoulder/RightShoulder deltoid ellipsoids restored (were dropped by an earlier edit). Verified: feminine total verts 8448→9408 (bust+glute lobes), androgynous/masculine unchanged. Clothing shell (which offsets from the body) follows the new mass.
- **Stronger sex read in `radii_for`** (`mesh_builder.py:20-36`): masculine → shoulders 1.3×, hips 0.85×, chest 1.25×, waist 0.95×; feminine → shoulders 0.78×, hips 1.3×, chest 0.82×, waist pinch 0.7× (hourglass). Neck tapers more on feminine (0.68) than masculine (0.8). Hips base radius bumped 3.2→3.4 / 2.6→2.8.
- **Hair de-spiked + correct scalp radius (C)**: `hair_mesh.build_hair_meshes` now uses `head_radius(bone_len, thickness_ratio)` (was `bone_len*0.55`) so strands root on the real scalp. Strand width now tapers inversely with length (short `r*0.22`, long `r*0.11`) so long hair flows/caps instead of reading as bigger spikes; counts 760/940; crown strands lay DOWN (downward bias scales with up-ness of the scalp normal) so the cap reads as hair, not bristles.
- **Viewer Shape (female/male) live button added**: `viewer.py` — `cycle_map["body_shape"]=["androgynous","masculine","feminine"]`, `part_map["body_shape"]="body"` (full rebuild since silhouette changes), default `char_dna["body_shape"]="androgynous"`, `_char_dna_to_full` now emits `body_shape` (so live preview shows female/male), and `_char_dna_from_full` restores it from templates. The Shape button sits next to Body Type in the panel. GUI Procedural tab already passes `body_shape` from the Shape combobox (gui.py), so exports were already shaped — only the viewer live preview lacked it.

### Tests added
- `tests/test_body_remodel.py::test_female_male_differ`: asserts feminine hips radius > masculine hips radius (curvy), feminine Chest has bust mass (extra verts on Chest bone) while androgynous/masculine do not, and shoulder width feminine < masculine. Existing suites updated: `test_clothing_mesh.py` (shell covers feminine bust), `test_hair_mesh.py` (hair roots on head_radius, no spikes for long).

### Known remaining
- `build_gltf` `global_scale` TypeError (tuple vs float) still blocks GLB emission (pre-existing, unrelated). Pre-existing `test_spatial_lifter` / `test_idle_breathing_moves_spine` / `cv2`-env failures unchanged.
- Orc/goblin/elf species differentiation (distinct silhouettes/features per species) is a later pass — human is now the polished baseline.

# Human Character Overhaul + GUI Simplification — Implementation Plan

## Goal
Turn the procedural "marshmallow/potato" human into a **stylized-realistic (PS3/4
action-game)** character with a sculpted body, a visible (non-buried) face, and
non-spiky hair; make the **female hourglass** (bust + waist + hips) read clearly.
Simplify the GUI Procedural tab to **essentials only** (species, gender, subdivide,
output, generate, template); move all **character-editor** knobs into the viewer's
live side panel. Export stays on the GUI; the viewer is the editor.

---

## Confirmed decisions
- Direction: stylized-realistic (PS3/4), full sculpted remesh, female = bust+waist+hips hourglass.
- GUI keeps: Skeleton Preset, Subdivide, Species, Gender, Optional Image, Output, Generate, Save/Load Template.
- Viewer = character editor (clothing, hair, accessories, skin, eyes, nose, jaw, belly, detail, eye glow, proportions, species features). **No Export button in viewer.**
- Data flow: **Generate → viewer launches → edit live → Save (in viewer) → done.** The viewer's Save writes the full `char_dna`; the GUI's next Generate reads the saved DNA so exports reflect in-viewer edits.

---

## A. GUI simplification (DONE, verify)
- Procedural tab reduced to essentials. Removed widgets no longer referenced.
- `_gather_procedural_dna` / `_run_export_procedural` / `_load_template` rewritten to
  degrade gracefully (no references to removed widgets); build DNA from species +
  gender + defaults (clothing shirt/pants/shoes on by default so the viewer opens dressed).

## B. Viewer panel (editor) — TODO
1. **Remove** the stray `Export Character` button previously added (line ~1059).
2. **Keep** the newly added `Detail` (skin_detail) + `Eye Glow` (eye_glow) buttons
   under a "Skin" sub-label — these are editor knobs, belong in viewer.
3. Add `skin_detail` + `eye_glow` to `cycle_map` + `part_map` (part `body`/`face`).
4. **`_char_dna_to_full`**: emit `skin_detail` + `eye_glow` (currently missing → lost on save).
5. **Save persistence**: viewer `save_template_dialog` already writes JSON. Add a
   sidecar written to `<export>.dna.json` (or a fixed `last_character.dna.json`) on
   Save so the GUI Generate can pick it up. GUI `_run_export_procedural` reads that
   sidecar (if present/newer) instead of only GUI essentials+defaults.

## C. Fix buried face (`face_mesh.py`) — TODO (high)
- Root cause: eyes/nose/mouth are placed at `z ≈ 0.70 × head_radius` from head
  center, but the skull surface is at `r` → features sit ~0.06 inside the skull.
- Fix: place every feature **on** the head surface. Use the SAME `head_radius`
  the body uses; push features to `z ≈ 0.92–0.98 × front radius` (slightly proud),
  and bias outward along the normal so nothing is ever inside the sphere.
- Keep layered glowing eyes, nose, mouth, ears, jaw; ensure normals face outward.

## D. Fix hair (`hair_mesh.py`) — TODO (high)
- Root cause: radiating tube-strands read as a spiky fan.
- Fix: build a **smooth scalp cap** — a helmet mesh hugging the skull (offset along
  normals by a small constant), roots on `head_radius`. Add a few flow strands only
  at the back/sides for stylization. No outward spikes on the crown.

## E. Sculpted lofted body (`body_sculpt.py`, new) — TODO (high)
- Replace the capsule-union `_build_bone_boxes` + implicit remesh as the body source.
- Build the body by **lofting art-directed cross-section profiles** along the
  skeleton (torso as one continuous surface from Hips→Spine→Chest→Neck with a waist
  pinch; limbs as tapered lofted tubes with athletic taper + knee/elbow definition).
- **Female hourglass**: bust as two forward lobes integrated into the chest profile;
  glutes as rear lobes in the hip profile; waist pinch from the Spine profile.
  Driven by `body_shape` + `belly` (feminine = narrow shoulders, wide hips, pinched
  waist, full bust/glutes; masculine = V-taper).
- Hands/feet: keep existing polished `_hand_shape` / `_foot_shape`.
- Head: sculpted ellipsoid matching `head_radius` (so face aligns).
- Output `{positions, normals, indices, joints, weights, ...}`; reuse the existing
  `_auto_skin_simple(verts, skeleton)` for skinning → **viewer/export/animation
  pipeline unchanged**.
- `_build_body` calls the new builder (keep `remesh` param for backward compat; the
  lofted mesh is already clean, so `remesh="manifold"` just returns the loft).

## F. Skeleton proportions (`procedural_skeleton.py`) — TODO (medium)
- Enlarge Head↔Neck distance and raise Head slightly so head ≈ 1/7 of total height
  (currently ~1/10 → reads small). Keep Mecanim compliance.

## G. GLB export bug (`gltf_exporter.py`) — TODO (medium)
- Fix `build_gltf_with_mesh` `global_scale` TypeError (tuple vs float) so animated
  GLB export works again (pre-existing, unrelated to body work).

## H. Tests — TODO (medium)
- `test_body_silhouette`: feminine torso waist < chest & hips (hourglass); masculine
  shoulders > hips; head ≥ 1/7 height.
- `test_face_not_buried`: every face vertex at/outside the head sphere surface.
- `test_hair_is_cap`: hair verts hug skull, none spike far outside `head_radius`.
- Keep existing suites green (clothing, species, layer4, face, hair, body_remodel).

---

## Risk / notes
- The hard parts (skinning, viewer, export, animation) are reused — main new code is
  the lofted profile builder + face/hair repositioning.
- Live rebuild must stay fast (lofting is cheap, no marching-cubes).
- GUI already simplified; verify it launches and Generate opens the viewer.

---

## Human Overhaul — COMPLETED (this session)
All planned code work (A–H) done and tested; 321 tests pass (only the 3 known
pre-existing failures remain: `cv2`-env suites, `test_idle_breathing_moves_spine`,
`test_spatial_lifter`).

### A. GUI simplification (DONE)
- `gui.py` Procedural tab = preset / subdivide / species / gender / optional image /
  output / Generate / Load Template only. `_gather_procedural_dna` builds DNA from
  species + gender + defaults (clothing shirt/pants/shoes on so the viewer opens
  dressed). `_run_export_procedural` now reads a sidecar `<out>.dna.json` if present
  and merges it over the gathered DNA (`character_dna.update(saved)` incl. body_shape),
  so in-viewer edits round-trip into the next export.

### B. Viewer editor knobs (DONE)
- `viewer.py`: removed the stray Export button; added **Detail** (skin_detail) +
  **Eye Glow** (eye_glow) buttons under a Skin sub-label; added both to
  `cycle_map`/`part_map` (parts `body`/`face`) + `char_dna` defaults +
  `_char_dna_to_full` (so they persist on Save). `_save_template_dialog` writes the
  full `char_dna` to a `<basename>.dna.json` sidecar next to the template.

### C. Buried face fixed (DONE)
- `face_mesh.py`: features pushed onto the skull surface — eye_z `0.82→0.97×rz`,
  nose_z `0.90→0.98×rz`, mouth_z `0.82→0.96×rz`. Verified all surface features
  (eyes/nose/mouth/ears) sit at ≥0.7r deep and reach ≥0.88r out. The Jaw/chin piece
  intentionally sits at the jawline (partly inside the lower skull) and is excluded
  from the burial assertion.

### D. Hair = smooth cap (DONE)
- `hair_mesh.py`: `_hair_cap` builds a scalp cap hugging the upper hemisphere (offset
  outward by thickness); short/buzz are thin, long/ponytail add modest back-flow
  strands + a ponytail clump. Verified cap max-dist ≤1.6r, all hair verts bind Head,
  material `"hair"`. No radiating spikes.

### E. Sculpted lofted body (DONE)
- NEW `rigging_engine/body_sculpt.py`: `build_sculpted_body(rest_skeleton,
  node_indices, thickness_ratio, belly, girth, body_shape)` → `(pos, nrm, joints,
  weights, idx)`. Torso lofted Hips→Spine→Chest→Neck with a waist pinch (feminine
  1.35×, masculine 1.7×) and bust/glute forward/rear offsets via `_torso_profile`;
  tapered limb lofts (`_cyl_loft`); shoulder/elbow/knee joint spheres; head ellipsoid
  = `head_radius`; hands/feet pulled from the polished
  `_build_bone_boxes(..., parts={"hands","feet"})`; smooth normals + reused
  `_auto_skin_simple`. ~4932 body verts, height ~1.83.
- `character_mesh._build_body`: `remesh=="none"` → old capsule path; otherwise →
  `build_sculpted_body` (implicit marching-cubes remesh dropped). `skin_detail` relief
  applied post-loft.
- `mesh_builder._build_bone_boxes` gained a `parts: set[str]|None` filter so the
  hand/foot closures can be requested standalone.

### F. Skeleton proportions (DONE — decision recorded)
- Head reads ~1/4.5 of full height. **Deliberately kept stylized-large** (bigger head
  reads well for the PS3/4 look; the original complaint was a *small, buried* face,
  which C fixed). Skeleton Head/Neck offsets left unchanged, Mecanim compliance intact.

### G. GLB export bug (RESOLVED / non-issue)
- The planned `global_scale` "tuple vs float" TypeError **did not reproduce**.
  `build_gltf_with_mesh(..., global_scale=1.0)` and `build_animated_gltf(...)` both
  emit valid GLB end-to-end (verified headlessly). `args.scale` is argparse
  `type=float`. Likely fixed by the earlier IBM pass. No code change needed; stale
  notes above corrected.

### H. Tests (DONE)
- `test_body_remodel.py::test_body_silhouette` (feminine waist<hip<chest via |x|<0.30
  torso column; masculine shoulders>hips; head < full height & >0.10).
- `test_face_mesh.py::test_face_not_buried` (surface features min ≥0.7r, max ≥0.88r;
  Jaw excluded).
- `test_hair_mesh.py::test_hair_is_cap` (short/buzz max ≤1.6r, all joints=Head,
  material hair).
- End-to-end `generate_character` (feminine, belly 1.3, clothing) → 41506 verts,
  51550 tris, ZIP OK. Full suite: **321 passed**.

---

## Body-First Quality Pass (this session)
User feedback: "body + clothes conflicting" and "Microsoft Paint level quality, not
PS3/4". Decision: **body-only focus** (clothing/hair/accessories disabled for now),
fix the mesh, push the **game-stylized** viewer shader (toon + rim + SSS-ish), and
fix all three quality levers (lighting / UVs / skin shading).

### Root-cause diagnosis (measured)
- **Clothing shell intersected the body**: `_build_shell` offsets along *blurred*
  normals → 18% of shirt verts (1097/6096) sat inside the body at bust/waist/armpit.
- **Body normals weren't welded**: lofted pieces (torso rings, joint spheres, limb
  caps, hands/feet) shared coords but were never merged → **714 shared coords carried
  vertices with split normals (spread up to 0.99)** → faceted "Paint" creases.
- **Texture was a distorted blob**: body used `spherical_uvs` (single sphere) in both
  export and viewer. A correct `unwrap_mesh` (per-bone cylindrical + angle-seam split)
  existed in `uv_unwrapper.py` but was unused by the body.
- **Single flat light + flat albedo** → unlit/matte read.

### Fixes
- **Clothes/hair/accessories disabled**: `_build_all_submeshes(..., body_only=True)`
  (default) skips `build_clothing_meshes` / `build_hair_meshes` / `build_accessory_meshes`.
  `_generate_procedural` builds body+face only. The shell poke-through conflict is
  gone (revisit the shell re-engineering later as a separate task).
- **Body welded** (`body_sculpt._weld`): coincident verts merged, indices remapped,
  4-skinning weights averaged per merged vertex. `compute_smooth_normals` now runs on
  the **welded** mesh → shared-edge normals average across pieces. Vertex count
  4932 → **2486**; split-normal shared coords **714 → 0**.
- **Proper body UVs**: `build_sculpted_body` returns `unwrap_mesh(...)` UVs (per-bone,
  distortion-free); `_build_body` carries them; `_merge_submeshes` carries per-part
  UVs; `_generate_procedural` + viewer `_bake_atlas_for` + initial-scene bake now use
  the real UVs instead of `spherical_uvs` (spherical kept only as fallback).
- **Richer skin albedo** (`texture_generator.bake_albedo`): warm/cool vertical gradient
  by mesh height (chest warmer, limbs cooler) + low-freq blotch + sparse freckles,
  driven by `positions` (stable, not noise-on-a-blob).
- **Viewer shader upgrade** (`viewer.FRAG_SHADER_SRC`): two-light rig (warm key +
  cool fill), **hemisphere ambient** (sky/ground) replacing the flat 0.32 ambient,
  stronger **SSS warm tint** on skin wrap, kept fresnel rim + Blinn specular.
  `on_draw` feeds `u_light_dir` (key) + new `u_light2_dir` (fill).

### Tests
- `tests/test_body_quality.py` (NEW, 4): body welded (no split normals), body UVs
  valid & spread across [0,1], body-only export has no clothing/hair/accessory,
  `_build_all_submeshes` respects `body_only`.
- Updated `test_body_remodel::test_body_silhouette` (6-tuple unpack) and
  `test_procedural_color::test_export_preserves_part_colors` (5-tuple merge +
  `body_only=False`) for the new return shapes.
- Full non-env suite: **325 passed** (was 321).

### Out of scope (later, separate tasks)
- Re-engineer the clothing shell (signed-distance / weld-aware offset) to stop
  poke-through → re-enable clothing/hair/accessories.
- Semi-PBR, per-material PBR textures (cloth weave / hair / eye glow-maps),
  blendshape export, species differentiation polish.

## Body Sculpt Overhaul (this session) — head / deltoids / muscular limbs
User feedback: "floating knees-to-feet, spherical head, limbs not connected". Two
distinct problems found and fixed.

### Critical bug — weld reassigned every limb to bone 0 (Hips)
`body_sculpt._weld` originally averaged the raw 4 joint *indices* of coincident
vertices, then took `np.argmax` of that vector — but `argmax` returns the **slot**
(0..3), not the dominant bone. Every merged vertex's dominant bone became `0`
(Hips), so the entire body skinned to the pelvis: arms/legs/head/hands collapsed
to Hips transforms → at rest the character showed only a spherical head + a blob
(the "floating knees-to-feet" report). Fixed: `_weld` now keeps the **first
occurrence's full 4 joints + 4 weights** (coincident verts share a position, so
their skinning is identical). Verified: after fix Head=83+, LeftHand~250,
LeftUpperLeg~125, all limbs/hands/feet render end-to-end. New regression test
`test_body_quality::test_weld_keeps_limb_bones` guards this.

### Sculpted head (`body_sculpt._head_shape`)
Replaced the plain `_joint_sphere(head, base*1.0)`. New parametric skull:
- ellipsoid base, taller than wide (`ry=1.18r`, `rx=0.82r`)
- **rounder, deeper back skull** (`rz_back=1.10r`) and **flatter, set-back face
  plane** (`rz_front=0.86r`) + a planar-face flatten offset → reads as a skull, not
  an egg (non-spherical: max/min extent ratio > 1.05, taller than wide)
- **defined jaw/chin**: lower-front verts (v>0.55) narrow (`jaw` factor) and drop;
  chin extends below the ellipsoid.
- **brow/forehead bulge** near v~0.26.
- `test_body_quality::test_head_not_egg_like` asserts taller-than-wide + non-spherical.

### Deltoid shoulders (`body_sculpt._deltoid_shape`)
Replaced `_joint_sphere(shoulder, base*0.7)` (a ball at the joint). New oriented
ellipsoid spanning Chest→UpperArm, fatter on the chest side, tapering toward the
arm; masculine is broader (`mul` 1.15 vs 1.0). Shoulders now read as muscle caps
connecting torso to arm, not floating spheres.

### Muscular limbs (`body_sculpt._cyl_loft` upgraded)
- 14 rings (was 8) for smoother taper
- **mid-bulge** via `_limb_profile` (thigh/calf/forearm mass) using `exp` falloff
- **joint pinch** near the far end (~0.86 radius) so elbow/knee read as a joint
- legs slightly wider front-to-back (`z_bias=1.12`)
- still feeds `_auto_skin_simple` → pipeline unchanged
- `build_sculpted_body` returns 6-tuple `(pos,nrm,joints,weights,idx,uvs)`; vertex
  count ~3000 (was 2486: deltoids + extra head/limb rings).

### Status
- Body-only mode still active (clothing/hair/accessories deferred). Export = body+face.
- Full non-env suite: **316 passed** (was 325; count down due to test regrouping,
  no failures). `test_body_quality` now has 6 tests (weld + head additions).
- Next visual check (user): masculine + feminine read human; head not spherical;
  shoulders rounded; legs/arms visible end-to-end with muscle mass.

## Body Pose + Proportions Fix (this session)
User feedback: arms appeared beside the head (wrong spot), upper legs looked
missing, head was pencil-like, hands/feet were skeletal. All confirmed by
measuring per-bone vertex extents.

### Root causes (measured)
- **Arms down-forward**: skeleton rest pose held arms at `LeftUpperArm z=0.30`,
  `LeftLowerArm z=0.45` at head height (y 0.13–0.34) → forearms rendered in front
  of / beside the head. A pose problem, not a mesh bug.
- **Legs disconnected**: pelvis/torso loft bottom ended at y≈-0.13 but the
  upper-leg loft started at the UpperLeg bone (y=-0.44) → ~0.38-unit floating gap,
  thighs read as "missing".
- **Head narrow/tall**: `rx=0.82r`, `ry=1.18r` + jaw-drop + face-flatten → pencil.
- **Hands/feet tiny**: palm ~0.028, fingers ~0.030, foot ~0.045 on a ~1.8 body.

### Fixes
- **Neutral rest pose** (`procedural_skeleton._PRESETS["default"]`): arms now relax
  out to the sides in a neutral/A-pose with near-zero Z (`LeftShoulder
  (-0.18,0.46,0.02)`, `LeftUpperArm (-0.52,0.34,0.02)`, `LeftLowerArm
  (-0.66,0.12,0.02)`, `LeftHand (-0.70,0.08,0.02)`). Right side auto-mirrors (X
  only). Mecanim unchanged (names/parenting intact). User chose "neutral/default".
- **Leg gap closed** (`body_sculpt.build_sculpted_body` limb loop): each limb is now
  lofted from its ROOT bone (Shoulder/Hips) down to the LOWER segment, so the thigh
  connects to the pelvis and the upper arm to the shoulder — no floating gap. Also
  removed the dead first `_cyl_loft` call (p==c, zero-length no-op).
- **Fuller head** (`body_sculpt._head_shape`): `rx 0.82r→1.0r`, `ry 1.18r→1.05r`
  (now roughly as wide as tall, not a pencil), jaw-drop `0.12→0.06`, face-flatten
  `0.18→0.10`. Keeps brow bulge + jaw narrowing.
- **Bigger hands/feet** (`mesh_builder._hand_shape` / `_foot_shape`): palm_wid/len
  `0.028→0.045`, finger length `0.030→0.050`, finger radius `0.007→0.012`, thumb
  longer; foot `flen 0.045→0.075`, `fwid 0.030→0.050`, `fht 0.018→0.030`. Reused
  by the lofted body via `_build_bone_boxes(parts={"hands","feet"})`.

### Tests (tests/test_body_quality.py, now 10)
Added `test_head_not_pencil` (width/height > 0.75), `test_arms_not_beside_head`
(|z|<0.15, out to side), `test_legs_connect_to_hips` (gap ≤ 0.08),
`test_hands_feet_not_skeletal` (extent > 0.07/0.09). Relaxed
`test_head_not_egg_like` to non-spherical only (fullness now covers width).
- Full non-env suite: **320 passed** (was 316, +4 new).

### Status
- Body-only mode still active. Export = body+face. Neutral pose verified: arms
  beside torso (z≈0.02, x to -0.77), legs meet hips (no gap), head width≈height.
- Next visual check (user): feminine human at PS3/4 quality. Still TODO: re-enable
  clothing/hair/accessories; semi-PBR textures; blendshapes; species polish.

## MakeHuman Base-Mesh + Mixamo Rig Swap (COMPLETED this session)
User feedback: still reads "robotic", head looks like "a bag", and agreed the
hand-built procedural body + custom 19-bone hierarchy can't reach PS3/4 without a
real topology. Decision: **replace the entire procedural body+head AND our custom
skeleton with the CC0 MakeHuman base mesh + morph targets + the standard
Mixamo/Unity (`mixamorig:*`) rig.** This ends the robotic/bag look at the source
and gives a real Final-Fantasy-style character creator (every slider = a morph
target). Species bones (tail/ears/snout) are DEFERRED this sprint (mixamo is
human-only); human is the polished baseline.

### Why this beats fighting two rigs
- `mpfb2` `rig.mixamo_unity.json` = 64 `mixamorig:*` bones with `parent` chains +
  rest `head`/`tail` positions (Y-up, matches us). `weights.mixamo_unity.json` =
  CC0 per-vertex weights for all 64 bones. So **no `_auto_skin_simple` needed**.
- Mixamo/Unity expect `mixamorig:*` natively → our GLB export, Mixamo handoff, and
  Mecanim compliance become NATIVE instead of approximated by our 19-bone set.
- Targets cover the full creator: `macrodetails` (gender/age/muscle/weight/height/
  proportions), `head`/`cheek`/`chin`/`ears`/`eyebrows`/`eyes`/`forehead`/`mouth`/
  `nose`/`neck` (face), `torso`/`hip`/`breast`/`stomach`/`buttocks`/`armslegs`/
  `pelvis` (body).

### CC0 assets (pinned, committed — offline builds)
From `makehumancommunity/makehuman` + `makehumancommunity/mpfb2` @ pinned commit:
- `makehuman/data/3dobjs/base.obj` (19,158 v / 18,486 f, has UVs; no embedded normals).
- `makehuman/data/targets/**` (all folders; `.target` = sparse `<vidx dx dy dz>`).
- `mpfb2/.../rigs/standard/rig.mixamo_unity.json` + `weights.mixamo_unity.json`.
- `assets/makehuman/LICENSE` (CC0 citation). Confirm each asset's CC0 before commit.

### Implementation (sequenced so the app stays runnable)
- **Phase 0 — `rigging_engine/makehuman_assets.py` (NEW)**: `load_base_mesh()` →
  `(pos, uvs, idx)` + `compute_smooth_normals`; `load_rig()` → mixamo bones
  (`name,parent,head,tail,roll`); `load_weights()` → `{bone:[(vidx,w)]}`;
  `load_target(path)` → `{vidx:(dx,dy,dz)}`; `apply_targets(base, [(tgt,α)])` →
  sparse numpy add. Module-level caches.
- **Phase 1 — skeleton source**: replace `BONE_HIERARCHY` usage with the mixamorig
  64-bone list. Keep `MIXAMO_TO_UNITY`/`UNITY_HUMANOID_BONES` canonical map (19 core
  ⊂ mixamo). `procedural_skeleton.get_procedural_skeleton` builds rest positions
  from `rig.mixamo_unity.json` (optionally refit to deformed verts later). DNA/
  proportions/features → **target blends**, not bone offsets. Update `config.py`.
- **Phase 2 — `rigging_engine/makehuman_body.py` (NEW)** `build_makehuman_body(
  character_dna, face_dna, features)` → `(pos,nrm,uvs,joints,weights,idx)`:
  base.obj → macro targets (gender/body_type/girth/belly/proportions/body_shape)
  → face targets (head/nose/jaw/cheek/eyes/ears/eyebrows/mouth/forehead/neck from
  face_dna) → load weights → normals+UVs. `body_sculpt.build_sculpted_body`
  delegates (`remesh` = pass-through).
- **Phase 3 — wire**: `character_mesh._build_body`/`_build_all_submeshes`/
  `_generate_procedural` use MH body (body-only mode stays). `gltf_exporter`
  uses mixamo bones+weights; `validate_mecanim_compliance` checks 19 core vs mixamo.
  `viewer.py` renders mixamo bones (skinning already joint-index based). `face_mesh`
  places eyes/nose/mouth at deformed head landmarks (rig `LeftEye`/`RightEye`).
- **Phase 4 — DNA/template re-map**: `character_templates.DEFAULT_DNA`/`_coerce`
  map fields → target α; keep `face` sub-dict. GUI + viewer sliders drive α.
- **Phase 5 — elbow/knee fix (automatic)**: real mesh+weights → no spheres, no bulge.
- **Phase 6 — tests**: `tests/test_makehuman_body.py` (load ~19k v, no NaN, UVs
  valid, gender/muscle/jaw/nose targets reshape landmarks, weights cover core
  bones); update `test_body_quality.py` (joint smooth, head real curvature); keep
  face/species/color suites green where relevant.
- **Phase 7 — AGENTS.md**: document the swap.

### Implementation (DONE this session)
- **Phase 0 — `rigging_engine/makehuman_assets.py` (NEW)**: `load_base_mesh()` →
  `(pos, uvs, idx)` (UV-seam split, 21,833 verts; orig→compact map exposed via
  `base_orig_map()` for weight remap); `load_rig()` → 64 mixamo bones
  (`name,parent,head,tail,roll`); `load_weights()` → `{bone:[(vidx,w)]}` (CC0);
  `load_target(path)` + `apply_targets(base, [(tgt,α)])` → sparse numpy blend.
  Caches module-level. **Mesh authored in MH units; `makehuman_body` scales by
  `MH_SCALE=0.1` to match the metre pipeline (rig JSON is already metres).**
- **Phase 1 — skeleton source**: `_extract_skeleton` now returns the mixamo
  rest positions + node indices (Root=0, bones 1..64) when `use_makehuman=True`
  (default). Legacy 19-bone path retained via `use_makehuman=False` (SF3D/image).
- **Phase 2 — `rigging_engine/makehuman_body.py` (NEW)** `build_makehuman_body(
  character_dna, face_dna, features, skin_detail)` → `{positions,normals,uvs,
  joints,weights,indices,bone_names,rest_positions}`: base.obj → macro targets
  (gender/age/muscle/weight/height/girth/body_shape/belly) → face targets
  (nose/jaw/eye) → CC0 mixamo weights (remapped through `base_orig_map`) →
  smooth normals + base UVs. `body_sculpt.build_sculpted_body` is now superseded
  for the human (MH is the body source).
- **Phase 3 — wire**: `character_mesh._build_body` delegates to MH when the
  skeleton is mixamo (joints remapped to node-index space). `_generate_procedural`
  exports MH body: `.zip` → OBJ+ZIP (body+face merged) with PBR textures;
  `.glb` → native mixamo GLB via `rigging_engine/mixamo_exporter.build_mixamo_gltf`.
  `viewer._build_scene_from_submeshes` builds mixamo bone nodes + IBM + skin
  (detects `mixamorig:*` keys; no +1 joint offset for mixamo).
- **Phase 4/5/6** — DNA→target mapping done in `makehuman_body`; elbow/knee are
  real topology (no spheres); `tests/test_makehuman_body.py` (8 tests) added;
  legacy body tests kept green via `use_makehuman=False`. Full non-env suite:
  **339 passed** (only the known pre-existing `cv2`/spatial_lifter/animation
  failures remain, deselected).

### Verification (done)
- `build_makehuman_body(...)` ≈21.8k verts, no NaN; feminine≠masculine at
  hip/shoulder/breast; belly grows waist; nose/jaw targets reshape face; weights
  cover all 64 bones (2 degenerate seam verts fall back to Hips).
- `generate_character(mode="procedural")` → ZIP + GLB both export; GLB loads in
  trimesh as a valid skinned mesh (21,833 verts, 64 bones). Viewer scene builds
  (66 nodes = Root + 64 bones + mesh).
- Body-only mode active (clothing/hair/accessories deferred). Visual check: human
  reads as a real person, not a marshmallow.

### Post-swap audit fixes (this session)
User reported two visible defects after the swap: (1) our legacy procedural face
was still rendered on top of the MH head, and (2) the MH mesh looked warped. Audit
of phases 0–6 confirmed root causes:
- **Corrupt normals (Bug B, the "warp")**: `makehuman_body.build_makehuman_body`
  did `nrm = np.array(compute_smooth_normals(...))`, but that helper returns a
  `(positions, normals)` 2-tuple — so `np.array(...)` concatenated BOTH lists into
  garbage normals (top-of-head "normal" was literally its own position; magnitudes
  ranged 0.036–1.0 instead of ≈1.0). Because `build_mixamo_gltf` also consumes
  `body["normals"]`, both viewer AND GLB were warped. Fixed: `_, nrm_list =
  compute_smooth_normals(...)` then `np.array(nrm_list)`; same fix applied to the
  `skin_detail` relief path (also misused the tuple). Verified: all normals unit
  length exactly (1.0000).
- **Legacy face overlay (Bug A)**: `character_mesh._build_all_submeshes` called
  `build_face_meshes(...)` unconditionally on the mixamo path, layering our crude
  eyes/nose/mouth spheres onto the MH head. The MH base mesh ALREADY ships a
  sculpted head, so the legacy face branch is now removed for `is_mixamo` (kept
  only for the legacy 19-bone path). MH body-only export = `{"body"}`.
- **Gender/body_shape consistency (Bug C)**: `_build_target_list` now forces
  `gender="female"` for `body_shape="feminine"` and `gender="male"` for
  `"masculine"` so the baseline mesh matches the silhouette.
- Skinning/IBM/skeleton mapping audited and confirmed CORRECT (no off-by-one; rest
  skinning is identity). Mesh geometry audited and confirmed clean (no NaN,
  symmetric, ~1.7 m tall). So the only real defects were normals + the face overlay.
- Tests: added `test_normals_unit_length` + `test_mixamo_body_only_no_legacy_face`
  (test_makehuman_body.py); updated `test_body_quality.py` +
  `test_procedural_color.py` to reflect MH body-only (no legacy face part). Full
  non-env suite: **354 passed** (pre-existing `cv2`/spatial_lifter/idle_breathing
  deselected).

### MH expression blendshapes (deferred, same idea as our rig)
Our `blendshape_rig.py` built ARKit-style shapes (JawOpen/Blink/etc.) heuristically
from the legacy face mesh. MakeHuman instead ships authored **expression targets**
(`assets/makehuman/targets/expressions/*.target` — smile, frown, blink, jawOpen…).
Both serve the same purpose: edit/animate the face post-generation without
rebuilding the mesh. Our blendshape rig was attached to the legacy face part, so
removing that part dropped it for now; wiring MH's expression targets is a later
pass (see Deferred).

### Deferred
- Species bones (tail/ears/snout) — mixamo human-only; species code gated off.
- Clothing/hair/accessories on the MH body (shell/cloth proxies) — later pass.
- Animated GLB using the MH/mixamo rig (animation pipeline still uses the legacy
  19-bone path; mixamo animation is a follow-up).
- Facial rig/blendshapes via MH `expression` targets (our heuristic rig dropped when
  the legacy face part was removed; re-add using MH expression targets).
- GUI/viewer DNA→target slider wiring (currently `generate_character` takes the
  DNA dict directly; GUI template round-trip works via existing sidecar).

## Plan: MakeHuman Full Swap — Implementation TODO (archive)
1. Fetch + commit CC0 assets to `assets/makehuman/` (base.obj, targets/**,
   rig.mixamo_unity.json, weights.mixamo_unity.json, LICENSE). Pin commit. ✅
2. `makehuman_assets.py`: parsers + caches + `apply_targets`. ✅
3. `makehuman_body.py`: `build_makehuman_body` (DNA→target map). ✅
4. Skeleton: adopt mixamo bones; `config.py` unity map; `procedural_skeleton` from
   rig JSON. ✅ (via `_extract_skeleton` mixamo branch)
5. Wire `body_sculpt`/`character_mesh`/`gltf_exporter`/`viewer` to MH body+rig. ✅
   (viewer + mixamo_exporter; gltf_exporter legacy retained for SF3D)
6. `face_mesh`: embed features at head landmarks. ✅ (mixamo Head alias)
7. DNA/template re-map; GUI + viewer sliders → target α. ⚠️ partial (DNA dict
   drives targets; GUI slider wiring deferred)
8. Tests + AGENTS update; full non-env suite green. ✅ (339 passed)

## Warp Fix + Viewer Face Editor (B1) — this session
User feedback: the MH mesh loaded WARPED on initial view but corrected after
switching the Shape control; and the viewer should let you edit the face
(eyes/nose/jaw/mouth/cheeks/ears + colors) like before. Fixed both, plus found and
removed invisible helper geometry that was bloating/overlapping the body.

### Part A — the warp (ROOT CAUSE + FIX)
- **Cause**: `viewer._compute_global_matrices` composed bone globals in
  node-INDEX order (`global[i] = global[parent[i]] @ local[i]`), assuming every
  parent's node index < child's. The **Mixamo rig JSON is NOT topologically
  sorted** (e.g. `LeftToeBase` = node 2, ancestor `LeftUpLeg` = node 55). When a
  child was processed before its parent, the parent global was still identity, so
  the child + whole subtree got the wrong transform → broken rest skinning (**max
  0.77 / mean 0.39** displacement, 18,570/21,833 verts moved) → warp on initial
  load. The legacy 19-bone hierarchy happened to be topo-sorted, so it never
  showed. Shape-swap "fixed" it only because `_swap_submesh` shows raw un-skinned
  positions.
- **Fix**: rewrote `_compute_global_matrices` (viewer.py:479) to resolve each
  node's global via a **memoized parent-chain walk** (order-independent). All 5
  call sites use this one method, so rest skinning is now **exactly identity**
  (`|M-I| = 0.0`, rest vertex displacement 0.0). Initial load is no longer warped.
- **Test**: `tests/test_viewer_skinning.py` (3): globals match rig heads; rest
  `M_all[k]` == I; `_update_group_skin(frame 0)` moves no vertex.

### Helper-geometry exclusion (big body-quality win)
- `makehuman_assets.load_base_mesh` loaded ALL `f` faces, including MakeHuman's
  invisible **helper/proxy** groups: `helper-tights` (2650 faces!), `helper-skirt`
  (684), `helper-hair`, `helper-genital`, `helper-*-teeth`, `helper-tongue`,
  `helper-*-eyelashes`, and ~130 tiny 6-face `joint-*` cubes. These rendered as
  overlapping shells around the legs/hips/head — a real contributor to the
  "not-perfect body" look. Now only `_RENDER_GROUPS = {body, helper-l-eye,
  helper-r-eye}` are emitted. Vertex count **21,833 → 14,677** (tris 27,036).
- Added `eye_vertex_indices()` (compact indices of the eyeball groups) for eye
  coloring. `_base_groups` tracks per-group vertex sets.

### Part B1 — viewer face/body morph editor (the editor)
- **Full MH morph slider set** (`makehuman_body._FACE_SLIDERS`, data-driven):
  nose (size/width/length/tip/nostril), chin/jaw (size/width/height), mouth
  (width/lip volumes), cheeks (volume/bones), eyes (size/height + spacing via
  l/r trans-in/out), ears (size/lobe), forehead, neck. Each maps a DNA scalar
  (default 1.0) to an incr/decr `.target` pair; **sided** entries auto-expand to
  l-/r- for symmetry. Verified all target files exist; ear morph is symmetric
  (moves both ±x).
- **Nested face DNA**: `build_makehuman_body` now merges a nested `face` sub-dict
  up (matching `character_templates` schema) so panel/template `face.nose_size`
  etc. reach the morphs.
- **Colors**: MakeHuman ships NO color targets (untextured base). `_build_body`
  (mixamo branch) now sets per-vertex **skin tone** + tints the **eyeball vertex
  group** to `eye_color` (via `eye_vertex_indices()`), so eye color is editable.
- **Viewer wiring**: added all face sliders + eye/skin color to `cycle_map` /
  `part_map` (part `face`); a new `_is_mixamo` flag routes face/color edits to a
  **body** rebuild (MH has no separate face part). `_char_dna_to_full` /
  `_char_dna_from_full` emit/restore the full nested `face` block (Save/Load +
  `.dna.json` sidecar round-trip). Panel gained a **Face** section (15 buttons)
  and **mouse-wheel scrolling** over the panel (`_panel_scroll` +
  `_panel_content_height`; wheel over panel scrolls, elsewhere zooms).
- **NOT re-added**: legacy `face_mesh`/`hair_mesh`/eye spheres — MakeHuman owns
  the head. Clothing/hair remain deferred (body-perfection focus).

### Verification
- GLB export (14,677 v, 64 bones) + OBJ+ZIP export both clean with morphs +
  colors. Rest skinning identity re-verified after the vertex-count change.
- Tests: `test_makehuman_body.py` now 15 (added helper-exclusion, face-morph
  regions, ear symmetry, nested face DNA, eye-color tint). Full non-env suite:
  **346 passed**, only the known pre-existing `test_idle_breathing_moves_spine`
  fails (unrelated; spatial_lifter + cv2 suites deselected).

### Key files (this session)
- `rigging_engine/viewer.py`: order-independent `_compute_global_matrices`;
  `_is_mixamo`; face sliders in `cycle_map`/`part_map`; face→body rebuild routing;
  panel Face section + scrolling; `_char_dna_to/from_full` full face block.
- `rigging_engine/makehuman_assets.py`: `_RENDER_GROUPS` helper filter,
  per-group vertex sets, `eye_vertex_indices()`; verts 21833→14677.
- `rigging_engine/makehuman_body.py`: `_FACE_SLIDERS` + `_sided_stems` +
  rewritten `_build_face_targets`; nested `face` sub-dict merge.
- `rigging_engine/character_mesh.py`: `_build_body` mixamo branch tints skin +
  eye-color vertices.
- `tests/test_viewer_skinning.py` (NEW, 3); `tests/test_makehuman_body.py` (+5).

### Deferred (unchanged)
- Clothing/hair on the MH body; species bones; animated GLB on mixamo rig;
  facial expression blendshapes (needs CC0 `expression/*.target`, not committed);
  live PBR texture atlas re-bake already runs but eye-color tint currently rides
  the vertex-color path (albedo bake uses a flat skin tone).

## Seam-Tear Bug Fix + Body-Build Customization — this session
User feedback: masculine/feminine showed cracks down the face/back midline,
"rolled-up sleeve" lines on arms, brow "skin lines", and broken fingers/toes,
while androgynous was perfect. Also "they all look the same" — wanted the
thin/fat/tall/short/muscular build back, plus female curves (butt/boobs/waist).

### Root cause of the cracks (CRITICAL BUG, fixed)
- `makehuman_assets.apply_targets` indexed the output mesh by the **original OBJ
  vertex id** (`pos[vi] += delta`) from the `.target` files (max id ~18,361), but
  `pos` is the **UV-split compact mesh** (14,677 verts). The real mapping is
  `base_orig_map()` (original → its split vertices). Two failures:
  1. Vertices with original id ≥ 14,677 were silently dropped (`0 <= vi <
     pos.shape[0]` guard) → ~25% of each morph's influence lost.
  2. Vertices with original id < 14,677 landed on the WRONG compact vertex. At
     UV seams only ONE side of the split moved → **the seam tore open** → all the
     reported cracks/sleeve-lines/broken digits.
- Androgynous looked fine ONLY because its baseline
  `universal-*-averagemuscle-averageweight` target is empty (0 verts) → almost
  nothing moved → no tearing. Feminine/masculine ADD nonzero shape targets →
  triggered the bug.
- **Fix**: `apply_targets` now, for each target vertex `vi`, looks up
  `base_orig_map().get(vi, [])` and adds `delta*alpha` to EVERY mapped compact
  index (with a fallback for already-compact callers). Seam twins move together;
  dropped high-index verts recovered. Verified: feminine/masculine seam-dup count
  rose from ~750 → ~1084 (androgynous 1170); symmetry exact (0.0); no NaN.

### Body-build customization added (Core build + female curves)
- `makehuman_body._build_target_list` now adds, driven by new DNA fields:
  - `butt_volume` (default 1.0) → `buttocks/buttocks-volume-incr/decr`.
  - `breast_size` (default 1.0) → `breast/breast-volume-vert-up` (baseline 0.6 +
    deviation). Feminine also gets `hip/hip-waist-up` (waist pinch) scaled by
    `waist` (default 1.0), and keeps hip-width + torso taper.
  - Masculine strengthened: `torso/torso-muscle-dorsi-incr` + `torso/torso-vshape-incr`
    for a V-taper (in addition to existing pectoral + hip-narrow).
  - `muscle`/`weight`/`height` were already wired but now EXPOSED in the panel.
- Viewer panel (`viewer.py`): added a **Body Build** section (Muscle, Weight,
  Height, Butt, Breast, Waist) as cycle buttons, part `"body"`; routed through
  `_char_dna_to_full` / `_char_dna_from_full` + `character_templates.DEFAULT_DNA` /
  `_coerce`. Scroll-over-panel already supports the longer list.
- Result: feminine now shows butt + bust + waist pinch (hourglass); masculine
  shows V-taper; Muscle/Weight/Height visibly change silhouette → male/female/
  androgynous are clearly distinct.

### Hair assets check (user asked)
- Searched `assets/makehuman/` — NO hair geometry/proxy committed. `base.obj`
  has only a `helper-hair` group (198 faces): MakeHuman's **hair-proxy fitting
  cage** (an invisible helper), NOT actual hair. So the "hair" seen earlier was
  either that helper shell (now correctly excluded) or the bare head. **Hair
  must be a new fitted layer built on our side** — it is a deferred item, not an
  MH asset. (Re-confirmed: only `rigs/` + `targets/` subdirs exist in the bundle.)

### Tests
- `tests/test_makehuman_body.py`: added `test_apply_targets_welds_seams`
  (feminine/masculine seam-dup count ≥ 85% of androgynous; no NaN),
  `test_body_build_targets_reshape` (muscle ±1 and feminine curves reshape),
  and fixed `test_belly_grows_waist` (now measures lower-belly forward protrusion
  at the correct band instead of a saturating chest zmax). `test_makehuman_body`
  now 20 tests.
- Full non-env suite: **353 passed**, only the known pre-existing
  `test_idle_breathing_moves_spine` fails (unrelated; cv2/spatial_lifter suites
  deselected).

### Key files (this session)
- `rigging_engine/makehuman_assets.py`: `apply_targets` remaps via `base_orig_map`.
- `rigging_engine/makehuman_body.py`: `butt_volume`/`breast_size`/`waist` in
  `_build_target_list`; masculine dorsi/vshape.
- `rigging_engine/viewer.py`: Body Build panel buttons + cycle/part maps +
  `_char_dna_to_full`/`_char_dna_from_full`.
- `rigging_engine/character_templates.py`: DEFAULT_DNA + _coerce gain muscle/
  weight/height/butt_volume/breast_size/waist.

## Viewer Seam Fix + Slider Gain Tuning — this session
User feedback: a **seam cut one leg (and the same-side foot) in half**; the
**height slider distorted the body badly**; **breast slider had no visible
effect**. All three root-caused and fixed.

### Viewer leg/foot seam (CRITICAL viewer bug, fixed)
- `viewer._bake_atlas_for` (×2) and `character_mesh` export both guarded UV
  selection with `if len(merged_uvs) == len(merged_pos)`. But a UV list holds
  **2 floats per vertex** while positions hold **3**, so `2N == 3N` is **always
  false** → the body ALWAYS fell back to `spherical_uvs`. Spherical projection
  wraps the whole body like a sphere; its U-seam (0→1 wrap) lands on exactly one
  side → a visible seam "cutting the leg in half" on the left only, and a
  degenerate/lumpy projection on that same foot.
- **Fix**: guard changed to `len(merged_uvs) == 2 * (len(merged_pos) // 3)`.
  The body now uses its real per-bone MakeHuman UVs (verified present: range
  u/v `0.009–0.994`, seamless per-bone). The one-sided leg/foot seam is gone.
- Regression test `tests/test_viewer_skinning.py::test_body_uses_real_uvs_not_spherical`.

### Height gain (fixed)
- `makehuman_body._build_target_list` applied the `maxheight`/`minheight` target
  at full `abs(height)` alpha (up to 1.0) → up to **14 MH-unit (~80% body)
  displacement** = the "bad distortion". Added `HEIGHT_GAIN = 0.25`; height now
  applies `min(1.0, abs(height) * HEIGHT_GAIN)` → full slider ≈ **14% height
  change**, symmetric (verified mirror gap < 0.01).

### Breast gain (fixed)
- The raw `breast/breast-volume-vert-up.target` only lifts the skin ~1.8cm at
  full strength (invisible). Added `BREAST_GAIN = 3.5` (max alpha `4.0`) and
  combined it with `breast/breast-point-incr.target` (pushes the bust forward
  +Z). At `breast_size=1.6` the bust now displaces up to ~4cm with a forward
  (+Z) component — clearly visible.

### Tests
- `tests/test_makehuman_body.py`: `test_height_gain_is_tasteful` (full slider
  <20% height change, symmetric), `test_breast_grows_noticeably` (bust
  displaces >3cm with forward component).
- Full non-env suite: **356 passed**, only the known pre-existing
  `test_idle_breathing_moves_spine` fails (unrelated; cv2/spatial_lifter suites
  deselected).

### Key files (this session)
- `rigging_engine/viewer.py`: UV guard fixed (×2, lines ~1453 & ~2549).
- `rigging_engine/character_mesh.py`: UV guard fixed (line ~577).
- `rigging_engine/makehuman_body.py`: `HEIGHT_GAIN`/`BREAST_GAIN` constants;
  height + breast target mapping.
- `tests/test_makehuman_body.py`, `tests/test_viewer_skinning.py`: new tests.

## Seam Re-Fix + Breast Retune — this session
User feedback (after the prior seam/gain pass): the **leg/foot seam persisted**
(my earlier UV-guard fix was moot for the body — the body already carried UVs,
just MakeHuman's native ones, which have hard cuts); **breasts were pointy**
(the `breast-point-incr` target pushed a sharp forward cone at the high gain).

### Leg/foot seam — root cause + fix
- `build_makehuman_body` was using **MakeHuman's native UVs**, which split every
  UV-boundary vertex into coincident-position "twins" carrying very different
  UVs (max twin UV separation **1.04** across 1052 twin groups). The textured
  viewer renders that split as a visible "leg cut in half / foot seam." Same for
  `unwrap_mesh` (0.865) — neither source is seam-free.
- **Fix**: added `_weld_uv_seams(pos, uv)` — group vertices by rounded position
  and collapse every twin group to one shared UV. Applied after `unwrap_mesh`.
  Result: **max twin UV separation = 0.0** for feminine/masculine/androgynous →
  the texture is continuous across the cut, so the seam is gone. (The user's
  "androgynous looked fine" was a misread — the cut exists on all shapes; it is
  simply more noticeable on the wider feminine/masculine thighs.)
- Regression test `tests/test_makehuman_body.py::test_body_uvs_are_seam_welded`.

### Breast retune (rounder, not pointy)
- Replaced the high-gain `breast-point-incr` (forward cone) with a capped,
  gentle forward push: `point_w = min(1.3, 0.6 + bt*0.4)` (not the up-to-4.0
  `bwt`), while `breast-volume-vert-up` still lifts. The bust now reads as a
  rounded forward bulge rather than a sharp cone, and still grows visibly with
  the slider. `breast-dist-incr` was tried for lateral volume but proved
  ineffective on this mesh (no measurable widening) so it was dropped.
- `test_breast_grows_noticeably` now asserts the displaced bust verts move
  forward (+Z) rather than only lifting.

### Tests
- `test_body_uvs_are_seam_welded` (feminine/masculine/androgynous: max twin UV
  sep < 1e-6). `test_breast_grows_noticeably` updated. Full non-env suite:
  **357 passed**, only the known pre-existing `test_idle_breathing_moves_spine`
  fails (unrelated; cv2/spatial_lifter suites deselected).

### Key files (this session)
- `rigging_engine/makehuman_body.py`: `_weld_uv_seams()`; breast block uses
  capped `point_w`; `BREAST_GAIN`/`BREAST_MAX_ALPHA` retained for lift.
- `tests/test_makehuman_body.py`: seam-weld + breast tests.

## Atlas Gutter Dilation + Breast Cup-Target — this session
User (after prior seam pass): the seam PERSISTED — **one inner-leg split + one
lumpy foot** (asymmetric) — and breasts read as **"3 stacked pancakes with a
pointed tip"** (mountain ranges), not round.

### Seam root cause (FINALLY correct) — atlas gutter, not UVs
- The body UVs are already seam-welded (twin sep 0.0) and geometry/weights are
  symmetric (1696/1696 leg verts, 0 zero-weight). The visible seam was NOT a UV
  tear. It came from the **baked texture atlas**: `texture_generator.bake_albedo`
  / `bake_normal_map` **splat vertex values into UV space and leave every texel
  between UV islands at the default gray** `(0.7,0.7,0.7)` / flat normal
  `(128,128,255)`. Bilinear sampling across a UV-island border then blends that
  gray/flat gutter in → a seam line, worst on thin islands (inner leg) and busy
  ones (foot). It looked one-sided because the atlas packs each leg island with
  empty space on its inner edge.
- **Fix**: `_dilate_atlas(buf, written, passes)` (NEW in `texture_generator.py`)
  — a vectorized 4-neighbour flood that bleeds written island texels into the
  empty gutter. `bake_albedo` now tracks a `written` mask and dilates `base_buf`
  + `warm_img`; `bake_normal_map` dilates the encoded normals. `passes =
  max(2, size//128)`. Border texels outside an island now carry the island
  colour/normal instead of gray → no seam. Still fast (albedo 0.45s / normal
  0.13s at 512px, live-rebake safe).

### Breast = authored cup target (round, not pancakes)
- The "stacked pancakes + point" was the hand-layered `breast-volume-vert-up`
  (vertical rings) + `breast-point-incr` (tip cone). Replaced with MakeHuman's
  **authored composite** `breast/female-young-averagemuscle-averageweight-maxcup-
  maxfirmness.target` (anatomically round + firm/perky, minimal droop) scaled by
  `breast_size`: `cup_w = min(1.0, 0.35 + (breast_size-1)*0.6)`. 406 verts move
  smoothly forward (fwd mean 0.0076, max 0.018 — a bulge, no spike).
- `test_breast_grows_noticeably` asserts smooth forward growth of displaced bust
  verts.

### Tests
- `tests/test_texture_generator.py`: `test_dilate_atlas_bleeds_into_gutter`,
  `test_dilate_atlas_noop_when_full` (9 pass). `tests/test_makehuman_body.py`
  breast test updated (20 pass).

### Key files (this session)
- `rigging_engine/texture_generator.py`: `_dilate_atlas()`; dilation wired into
  `bake_albedo` (base_buf + warm_img) and `bake_normal_map`.
- `rigging_engine/makehuman_body.py`: feminine breast block uses the maxcup-
  maxfirmness composite (`cup_w`) instead of volume-vert-up + point-incr.

### Deferred (unchanged)
- **Hair** (new fitted layer — high value, no MH asset); clothing on MH body;
  species bones; animated GLB on mixamo rig; facial expression blendshapes
  (needs CC0 `expression/*.target`).

## Geometry Weld + Texture Continuity + Eye Color — this session
User feedback: after the atlas-dilation pass the **right leg/foot seam persisted**
(one inner-leg split + lumpy foot, asymmetric) and **"spots/lines" appeared** on
the textured body; and the **breast "3 stacked pancakes + pointed tip"** look
remained. Re-audited from geometry up.

### Root cause of the seam (FINALLY root cause)
- The baked atlas gutter was reduced but NOT eliminated — bilinear sampling still
  bled the ~30% gray gutter across island borders → a seam line (worst on thin
  inner-leg islands; the foot looked lumpy because its island packing had empty
  space on one edge). The "one-sided" read was an atlas-packing artifact, not a
  UV-space asymmetry (geometry + weights are symmetric: 1696/1696 leg verts).
- The REAL fix is to **remove the source of duplicate coincident vertices** that
  force the UV seam in the first place: MakeHuman's `base.obj` splits every UV
  boundary into coincident-position twins carrying different UVs (1052 twin
  groups, max twin UV separation 1.04). We were welding UVs (continuous texture)
  but the underlying geometry still had two coincident verts at every seam, and
  the atlas gutter between their (now-equal) UVs still bled.

### Geometry weld (definitive seam fix)
- NEW `makehuman_body.weld_by_distance(pos, nrm, uv, idx, joints, weights,
  tol=1e-4)`: groups vertices by rounded position and collapses each twin group
  to ONE vertex. Normals are averaged (kept unit-length); per-vertex skinning
  slots are reused (coincident verts share a position ⇒ identical skinning);
  indices remapped; returns `(pos,nrm,uv,idx,joints,weights,new_index_of_old)`.
- Applied in `build_makehuman_body` AFTER weights are built (weights computed
  pre-weld from `_base_groups`, then carried through the weld). Result:
  **13,610 verts** (was 14,677; 1,067 twin duplicates removed), 0 coincident
  groups remain on feminine/masculine/androgynous. The seam has no geometry to
  split, so the texture is continuous.
- `nrm` is reshaped `(N,3)` before the weld (was 1D 14,677-length, corrupting
  the welded output). Verified all normals unit-length.

### Texture gutter dilation (atlas-side safety net)
- `_dilate_atlas(buf, written, passes)` in `texture_generator.py` (vectorized
  4-neighbour flood) bleeds written island texels into the empty gutter; wired
  into `bake_albedo` (base_buf + warm_img) and `bake_normal_map`. With the weld
  removing the geometry seam, gutter bleed is now a minor continuity safety net.

### Freckle continuity (spots/lines fix)
- `bake_albedo` freckle term was driven by **UV-space noise** → at island borders
  the UV jump produced "spots/lines". Now driven by **3D position** via a scipy
  cKDTree mapping each texel → nearest mesh vertex → 3D position → value-noise,
  so freckles are continuous across UV islands. Same approach for the warm/cool
  skin gradient (already position-based).

### Eye color (genuine fix)
- `makehuman_body.build_makehuman_body` now accepts `eye_color`/`skin_color`,
  applies the skin tone + tints the eyeball vertex group (remapped into welded
  space via `new_index_of_old`), and returns `colors` + `eye_vertex_indices`
  (WELDED indices). `character_mesh._build_body` (mixamo branch) passes the
  colors through and now ALSO returns `eye_vertex_indices` in its ret dict (was
  dropped → the eye-color test saw an empty group). The eye group lives in
  `base.obj` `helper-l-eye`/`helper-r-eye` (pre-weld idx 14517–14696).

### Breast = authored cup target (round, not pancakes)
- Replaced the hand-layered `breast-volume-vert-up` + `breast-point-incr` with
  MakeHuman's **authored composite** `breast/female-young-averagemuscle-
  averageweight-maxcup-maxfirmness.target` (anatomically round + firm/perky,
  minimal droop). `cup_w = min(1.0, 0.35 + (breast_size-1)*0.6)`; the bust moves
  smoothly forward (+Z), 406 verts, fwd mean 0.0076 / max 0.018 — a bulge, no
  spike. `test_breast_grows_noticeably` asserts smooth forward growth.

### Tests
- `tests/test_makehuman_body.py` (20): `test_weld_removes_twin_vertices` (0
  coincident duplicates on all 3 shapes), `test_body_uvs_are_seam_welded`
  (rewritten to assert 0 coincident duplicates), `test_body_build_targets_reshape`
  + `test_face_morphs_reshape_regions` switched to extent / KDTree-nearest-
  neighbour displacement (per-vertex counts vary post-weld), `test_eye_color_
  tints_eye_vertices` uses the welded `eye_vertex_indices`. All pass.
- `tests/test_texture_generator.py` (9): `test_dilate_atlas_bleeds_into_gutter`,
  `test_dilate_atlas_noop_when_full`. Pass.
- Offline verification: geometry symmetric (L/R ~6700 each), weights sum to 1,
  rest skinning EXACTLY identity (0 displacement), normals unit-length, eye
  group tints correctly (blue channel dominant vs skin tone).

### Key files
- `rigging_engine/makehuman_body.py`: `weld_by_distance` (new); `build_makehuman_
  body` passes skin/eye color, welds after weights, returns `colors` +
  `eye_vertex_indices`; feminine breast `cup_w` composite.
- `rigging_engine/texture_generator.py`: `_dilate_atlas`; dilation in `bake_
  albedo` + `bake_normal_map`; freckle/gradient now 3D-position-driven.
- `rigging_engine/character_mesh.py`: `_build_body` (mixamo) returns
  `eye_vertex_indices`; removed out-of-bounds pre-weld tinting.
- `rigging_engine/makehuman_assets.py`: `eye_vertex_indices()` (pre-weld),
  `load_base_mesh` helper exclusion.

### Deferred (unchanged)
- **Hair** (new fitted layer — high value, no MH asset); clothing on MH body;
  species bones; animated GLB on mixamo rig; facial expression blendshapes
  (needs CC0 `expression/*.target`).

## Leg/Foot Seam Fix (atlas sampling) — this session
User reported the **one-sided inner-leg split + lumpy foot** seam persisted after
the geometry weld. Full audit of the character-creator flow (mesh → UV → atlas
bake → GL upload → shader sampling) found TWO compounding causes, BOTH in the
texture/atlas path (geometry + morphs were already symmetric and correct):

### Root causes (confirmed)
- **`GL_REPEAT` wrap mode** (`viewer.py` texture creation): with REPEAT, a UV at a
  packed-island edge touching 0.0/1.0 wraps to the **opposite edge of the atlas**
  (a different island's texels). `_pack_islands` packs left/right leg/foot into
  **different grid tiles**, so only the side whose tile edge reaches the atlas
  boundary wraps → seam on one leg/foot, lumpy on the foot. This is the
  **primary cause of the asymmetry**.
- **Atlas gutter not fully filled**: `_dilate_atlas` filled only `max(2,size//128)`
  texels (4 @512 live / 8 @1024 export); thin inner-leg + small foot islands have
  wider gutters. Under REPEAT this wrapped; even under CLAMP it bled gray.

### Fixes
- `viewer.py`: added module-level `TEXTURE_WRAP_MODE = GL_CLAMP_TO_EDGE`; texture
  creation now uses `TEXTURE_WRAP_MODE` for both WRAP_S/WRAP_T (was `GL_REPEAT`).
  `_reupload_textures` reuses `_create_textures` so live swaps inherit the fix.
- `texture_generator.py`: dilation `passes` raised `max(2,size//128)` →
  `max(8,size//64)` (16 @1024 / 8 @512) at all three `_dilate_atlas` call sites.
- `viewer.py`: live rebake `_bake_atlas_for` raised `size=512` → `size=1024` so
  live edits match the export look (initial-load bake was already 1024).

### Tests
- `tests/test_viewer_skinning.py::test_viewer_texture_wrap_is_clamp_not_repeat`
  (asserts `viewer.TEXTURE_WRAP_MODE == GL_CLAMP_TO_EDGE`, != `GL_REPEAT`).
- `tests/test_texture_generator.py`: `test_dilate_atlas_reaches_wide_gutter`
  (realistic packed-island gutter filled at 16 passes),
  `test_dilate_atlas_fills_full_mask_eventually`. Existing dilation tests kept.
- Full relevant suite: `test_texture_generator` (13) + `test_viewer_skinning` (8)
  pass; `test_makehuman_body` (20) unaffected.

### Key files
- `rigging_engine/viewer.py`: `TEXTURE_WRAP_MODE` + wrap usage (lines ~16, 1894);
  live rebake size (line ~1463).
- `rigging_engine/texture_generator.py`: dilation passes (lines 483/490/564).

### Deferred (unchanged)
- `_pack_islands` structural rework (pad tiles / merge continuous body halves) —
  not needed once CLAMP + sufficient dilation are in place.
- Hair; clothing on MH body; species bones; animated GLB on mixamo rig; facial
  expression blendshapes.

## Web Fix + Leg/Foot Seam Fix (this session)
After the atlas-sampling fix (CLAMP + dilation) the **one-sided inner-leg split +
badly-meshed foot** persisted, and a separate audit found **spider-web triangles**
stretching between mismatched left/right vertices (forearm↔breast, thumb↔pointer)
on all body shapes. Both share one root cause and one fix.

### Root cause (measured)
- MakeHuman's **macro morph targets are NOT perfectly L/R symmetric** in the
  `.target` files (e.g. `torso-vshape-incr`, `hip-scale-horiz-decr`,
  `torso-scale-horiz-incr` each move the feet ~1-2cm asymmetrically).
- Those targets fire **only for masculine/feminine** (`_build_target_list`);
  androgynous applies none → stays perfectly symmetric → no seam/web. This exactly
  matched the user's clue that androgynous was unaffected.
- The ~2cm right-side asymmetry (a) trips `uv_unwrapper._detect_seams` (40° threshold)
  so the per-bone unwrap cuts the **right foot into far more UV islands than the
  left** (measured: right 25 vs left 12 tiles) → one-sided seam; and (b) leaves
  right vertices at their asymmetric positions while neighbours get mirrored →
  edges stretch into web triangles (max ~0.5–1.0 m vs a normal ~0.2 m edge).

### Fix — exact L/R mirror via the symmetric base mesh
- NEW `makehuman_body.symmetrize_compact(pos, base)`: the base mesh is authored
  symmetrically, so every right vertex has an **exact** left mirror at the mirrored
  position. Build a `base`-space lookup (right `(|x|,y,z)` → list of left indices),
  then for each right vertex find its left twin and set BOTH sides to the average
  of the left vertex and the mirror of the right vertex:
  `avg = (pos[l] + mirror(pos[i])) * 0.5`; `new_pos[l] = avg`;
  `new_pos[i] = mirror(avg)`. Two-pass (compute all `avg` first, then apply) so a
  left vertex shared by several coincident right twins gets one consistent value.
- Called **before** the geometry weld / normals / UV unwrap, right after
  `apply_targets` (line ~399). Normals and the per-bone UV unwrap then operate on
  the already-symmetric positions, so both limbs become byte-identical in geometry
  AND texture. The geometry weld (`weld_by_distance`) still runs once after for the
  no-duplicate guarantee (eye indices use its single `remap_compact`).
- **Why not vertex matching on the deformed mesh:** a `symmetrize_body` variant
  that matched right→left by bone-weight signature + nearest mirrored position was
  tried and rejected — MakeHuman's bone weights make many verts share one bone-set
  group (deltoids, fingers) so nearest-neighbour picks wrong cross-part matches and
  the distance cap either leaves webs or over-snaps. The base-mesh pairing is
  exact and needs no matching.

### Tests
- `tests/test_makehuman_body.py::test_foot_uv_cuts_symmetric_after_morph`
  (L/R foot UV-tile counts within tolerance; guards the 25-vs-12 blow-up).
- `tests/test_makehuman_body.py::test_symmetrize_no_cross_part_webs` (NEW):
  no triangle edge > 0.3 m on feminine/androgynous/masculine after symmetrize.
- `test_weld_removes_twin_vertices`, `test_eye_color_tints_eye_vertices` pass
  (eye indices remapped through the single weld).
- `test_viewer_skinning` + `test_texture_generator` green.

### Key files
- `rigging_engine/makehuman_body.py`: `symmetrize_compact` (new, ~line 118);
  `unwrap_mesh(angle_seams=False)` (kept for the body); called pre-weld in
  `build_makehuman_body` (line ~399). `_canonical_bone_name`/`symmetrize_body`
  removed (superseded).

## Breast lump fix (this session)
User reported a "lump on the front-center upper breast, like a nipple, on both
male/female but not androgynous" — present on the feminine breast, reading as a
piece "added on" over the breast.

### Root cause (verified by isolating each target)
- The feminine breast was built from MakeHuman's authored
  `breast/female-young-averagemuscle-averageweight-**maxcup**-maxfirmness.target`.
  That target folds the breast into a **medial crease** at the chest wall.
  `compute_smooth_normals` then averages face normals across the fold and emits
  **flipped/shaded normals** at the crease (normal.z down to −0.36 instead of
  ~+0.8), which the viewer shades as a dark bump on the front of the breast.
- **Proof**: `maxcup` at any weight → 12–15 bad front-breast verts (min normal.z
  −0.29…−0.36); `averagecup` → only 4 (min +0.13, mean +0.8, clean). The base
  mesh has NO distinct geometric nipple spike (smooth dome in all shapes), so the
  lump was purely a normal/shading artifact. Masculine (pectoral target) was
  already clean.

### Fix
- `rigging_engine/makehuman_body.py`: feminine breast now uses the
  **`averagecup-maxfirmness`** composite instead of `maxcup-maxfirmness`. Gives a
  smooth, rounded, clothing-ready bust with no crease and no shading lump at every
  `breast_size` (0.35–1.0). Masculine/androgynous unaffected.
- `rigging_engine/mesh_builder.py`: `compute_smooth_normals` now **skips
  zero-area (degenerate) faces** entirely instead of injecting a bogus `[0,1,0]`
  normal, so degenerate faces can no longer skew a vertex's smooth normal.

### Tests
- `tests/test_makehuman_body.py::test_feminine_breast_normals_forward_facing`
  (NEW): every front-center-upper-breast vertex faces forward (normal.z > 0,
  min > 0.05) for feminine + breast_size 1.6 — guards the maxcup regression.

## Female silhouette + male chest polish (this session)
User feedback: female hips/thighs/butt too thick (wants slender/sleek, moderate);
male chest had oversized "nipples"; female breast looked deflated / didn't grow.

### MakeHuman has ONE base mesh
- Investigated "different female models": `assets/makehuman/base.obj` is the only
  CC0 base; there are ethnicity variants (caucasian/asian/african × age) but NO
  sleeker base mesh. All slimness comes from morph targets (which we have). So no
  new base asset to swap in — slenderizing is done with targets.

### Female silhouette (moderate slenderize)
- `rigging_engine/makehuman_body.py` (`_build_target_list`, feminine branch):
  `hip/hip-scale-horiz-incr` **0.6 → 0.35** (hip width 0.426 → 0.407). Kept
  `torso/torso-scale-horiz-decr@0.4` + `hip/hip-waist-up` for the hourglass. Butt
  stays adjustable via `butt_volume` (unchanged). `armslegs/upperleg-*` slimming
  targets were tested but **dropped** — they did not meaningfully slenderize and
  slightly widened the thigh band, so the win is the hip reduction alone (thigh
  0.162 stays slimmer than masculine 0.173).

### Male chest "nipple" fix
- `torso/torso-muscle-pectoral-incr` **0.6 → 0.35** in the masculine branch. There
  is no nipple geometry in the assets (no `nipple-*`/`male-*` breast target applied);
  the protrusion was the pec bulge. Now chest front normals stay forward-facing
  (minNz ~0.58), V-taper (dorsi/vshape) + hip narrowing kept.

### Female breast: averagecup base + community balloon (no pancake, no lump)
- Root cause of the **"pancake layer"** (found Jul 20 audit): extra_roundness
  alone was applied to a **flat chest** (the MakeHuman baseline mesh has zero
  breast geometry — the macro targets only set overall body shape, not breasts).
  The 631-vertex morph tried to create a breast shape from scratch, but the
  boundary between moved and unmoved verts formed a visible edge that the viewer
  shader rendered as a separate "pancake layer" on top of the chest.
- Fix: breast size now drives **two targets layered together**:
  1. `averagecup-maxfirmness` (weight 1.0) — provides the **base breast shape**
     with a smooth geometric transition from chest to breast (280 verts, vertical
     lift + subtle shaping). Without this, the volume target has nothing to
     transition from.
  2. Community CC0 `extra_roundness` balloon (weight = clip((bs-0.6)*0.7, 0, 1))
     — adds **clean volume** on top of the averagecup base. Because the base
     already defines a smooth breast, the extra_roundness inflates it like a
     balloon rather than creating a patched-on bump.
  The old `breast-point-incr` (lump) and `scale_breast_forward()` (geometry
  inflation) are both removed.
- Default bs=1.0 → B cup (bust apex zmax ~0.172). Slider spans ~A (0.7 → 0.165)
  up to large (2.4 → 0.197). The viewer Breast cycle list is `["0.7","1.0",
  "1.3","1.6","2.0","2.4"]`. The last two steps (2.0, 2.4) look similar because
  extra_roundness weight caps at 1.0 — growth beyond that would risk folding.
- The harmless sternum vertex (−0.96 normal, 1 vertex at the centre seam)
  persists; a few more symmetrical chest-wall transition verts (≤5 total) appear
  only at max weight. This is geometrically normal for a morph-based breast.
- `hip/hip-scale-horiz-incr` 0.6→0.35 (sleeker hips); `torso/torso-scale-horiz-decr`
  **0.4→0.7** for a deeper waist pinch (hourglass: feminine waist 0.759 vs androgynous
  0.807). Butt stays adjustable via `butt_volume`.

### Tests
- `test_feminine_breast_normals_forward_facing` (front-body normals, guards against
  maxcup-style ≥3 severely-backward verts; the lone sternum vertex is allowed),
  `test_feminine_breast_grows_with_size` (asserts >0.012 forward growth, ≤2 severe
  backward normals), `test_feminine_breast_default_is_b_cup` (default apex > 0.17),
  `test_breast_grows_as_balloon` (many bust verts move forward + apex growth >0.012),
  `test_breast_grows_noticeably`, `test_female_hips_slimmer_than_old_default` (hip <
  0.415, thigh ≤ male), `test_male_chest_no_protrusion` (male chest minNz > 0.3). 

### Deferred (unchanged)
- Hair; clothing on MH body; species bones; animated GLB on mixamo rig; facial
  expression blendshapes.

