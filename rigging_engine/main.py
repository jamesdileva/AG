from __future__ import annotations
import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

from .image_processor import load_image, auto_detect_and_split
from .keypoint_extractor import extract_mecanim_2d
from .spatial_lifter import lift_to_3d, apply_symmetry
from .gltf_exporter import export_gltf_file, validate_mecanim_compliance, build_gltf_with_mesh
from .animation import (
    compute_bone_lengths_map,
    lock_bone_lengths,
    build_animated_gltf,
    build_gltf_with_mesh,
    export_animated_gltf_file,
    compute_bone_rest_rotations,
    REST_POSE_BONES,
)


def run_pipeline(
    front_path: str | Path,
    side_path: str | Path | None = None,
    combined_path: str | Path | None = None,
    output: str = "skeleton.gltf",
    y_up: bool = True,
    global_scale: float = 1.0,
    manual_adjustments_2d: dict | None = None,
    manual_adjustments_3d: dict | None = None,
    symmetric: bool = True,
) -> dict:
    if combined_path:
        front_img, side_img = auto_detect_and_split(str(combined_path))
    else:
        front_img = load_image(str(front_path))
        side_img = load_image(str(side_path)) if side_path else None

    mecanim = extract_mecanim_2d(front_img, side_img, user_adjustments=manual_adjustments_2d)
    points = lift_to_3d(mecanim["front"], mecanim["side"], user_adjustments_3d=manual_adjustments_3d)
    points = apply_symmetry(points, primary_side="left", enabled=symmetric)
    export_gltf_file(points, output, y_up=y_up, global_scale=global_scale)

    with open(output) as f:
        gltf_data = json.loads(f.read())
    compliance = validate_mecanim_compliance(gltf_data)

    from .topology_validator import validate_symmetry, count_bones_per_group
    topology = validate_symmetry(points)
    bone_groups = count_bones_per_group(points)

    return {
        "output_path": output,
        "bone_count": len(points),
        "compliance": compliance,
        "topology": topology,
        "bone_groups": bone_groups,
        "bones": {k: [round(v, 4) for v in vals] for k, vals in points.items()},
    }


def run_animation_pipeline(
    rest_path: str | Path | None = None,
    frame_paths: list[str | Path] | None = None,
    output: str = "character.glb",
    y_up: bool = True,
    global_scale: float = 1.0,
    symmetric: bool = True,
    frame_steps: list[int] | None = None,
    animation_name: str = "Action",
    build_mesh: bool = True,
    thickness_ratio: float = 0.08,
    character_dna: dict | None = None,
    source_image_path: str | None = None,
    fmt: str = "zip",
    lrm_enabled: bool = True,
    builtin_clip: str | None = None,
    use_heat_skinning: bool = False,
    remesh: str = "none",
    vertex_count: int = -1,
    texture_resolution: int = 1024,
    skeleton_preset: str | None = None,
    subdivide: int = 0,
    root_motion: bool = False,
) -> dict:
    if skeleton_preset:
        from .procedural_skeleton import get_procedural_skeleton
        props = ((character_dna or {}).get("proportions") or {}) if character_dna else {}
        features = ((character_dna or {}).get("features") or {}) if character_dna else {}
        girth = float((character_dna or {}).get("girth", 1.0) or 1.0) if character_dna else 1.0
        posture = ((character_dna or {}).get("posture") or {}) if character_dna else {}
        rest_3d = get_procedural_skeleton(skeleton_preset, symmetric=symmetric,
                                          proportions=props, features=features,
                                          girth=girth, posture=posture)
    else:
        if rest_path is None:
            raise ValueError("rest_path is required when not using --skeleton")
        rest_img = load_image(str(rest_path))
        rest_mecanim = extract_mecanim_2d(rest_img, None)
        rest_3d = lift_to_3d(rest_mecanim["front"], rest_mecanim["side"])
        rest_3d = apply_symmetry(rest_3d, enabled=symmetric)

        if character_dna and character_dna.get("ai_refine", True):
            from .ai_refiner import refine_body_proportions, refine_shoulder_width
            rest_3d = refine_body_proportions(rest_3d, rest_mecanim["front"])
            rest_3d = refine_shoulder_width(rest_3d, rest_mecanim["front"])

    lrm_mesh = None
    if lrm_enabled and source_image_path:
        from .lrm_bridge import build_lrm_mesh_data
        ai_src = source_image_path or str(rest_path)
        lrm_mesh = build_lrm_mesh_data(
            rest_3d, ai_src,
            backend="sf3d", character_dna=character_dna,
            remesh=remesh, vertex_count=vertex_count,
            texture_resolution=texture_resolution,
        )
        if lrm_mesh is not None:
            rest_3d = lrm_mesh["retargeted_skeleton"]

    rest_lengths = compute_bone_lengths_map(rest_3d)

    action_frames = []
    if builtin_clip:
        from .animation_library import BUILTIN_CLIPS
        builder = BUILTIN_CLIPS.get(builtin_clip)
        if builder is None:
            raise ValueError(f"Unknown built-in clip: {builtin_clip}. Choose from: {list(BUILTIN_CLIPS.keys())}")
        raw_clip = builder(rest_3d)
        for frame in raw_clip:
            locked = lock_bone_lengths(frame, rest_lengths)
            action_frames.append(locked)
    elif frame_paths:
        for fp in frame_paths:
            img = load_image(str(fp))
            mecanim = extract_mecanim_2d(img, None)
            points = lift_to_3d(mecanim["front"], mecanim["side"])
            points = apply_symmetry(points, enabled=False)
            points = lock_bone_lengths(points, rest_lengths)
            action_frames.append(points)
    has_sf3d_mesh = lrm_mesh is not None and lrm_mesh.get("backend_used") == "sf3d"

    clothing_meshes = None
    if character_dna and build_mesh and not has_sf3d_mesh:
        from .clothing_mesh import build_clothing_meshes
        from .gltf_exporter import BONE_HIERARCHY
        node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in rest_3d}
        clothing_meshes = build_clothing_meshes(
            rest_3d, BONE_HIERARCHY, node_indices, character_dna, thickness_ratio,
        )

    face_meshes = None
    if build_mesh and not has_sf3d_mesh:
        from .face_mesh import build_face_meshes
        from .gltf_exporter import BONE_HIERARCHY
        node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in rest_3d}
        face_meshes = build_face_meshes(
            rest_3d, BONE_HIERARCHY, node_indices, thickness_ratio,
            features=character_dna.get("features") if character_dna else None,
        )

    hair_meshes = None
    if build_mesh and not has_sf3d_mesh:
        from .hair_mesh import build_hair_meshes
        from .gltf_exporter import BONE_HIERARCHY
        node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in rest_3d}
        hair_style = "short"
        hair_color = "black"
        if character_dna and "hair" in character_dna:
            hair_style = character_dna["hair"].get("style", "short")
            hair_color = character_dna["hair"].get("color", "black")
        hair_meshes = build_hair_meshes(
            rest_3d, BONE_HIERARCHY, node_indices,
            hair_style=hair_style, hair_color=hair_color,
            thickness_ratio=thickness_ratio,
        )

    accessory_meshes = None
    if character_dna and build_mesh and not has_sf3d_mesh:
        from .accessory_mesh import build_accessory_meshes
        from .gltf_exporter import BONE_HIERARCHY
        node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in rest_3d}
        accessory_meshes = build_accessory_meshes(
            rest_3d, BONE_HIERARCHY, node_indices, character_dna, thickness_ratio,
        )

    body_part = None
    if build_mesh and not has_sf3d_mesh:
        from .character_mesh import _build_body
        from .gltf_exporter import BONE_HIERARCHY
        node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in rest_3d}
        body_part = _build_body(
            rest_3d, node_indices, character_dna, thickness_ratio, remesh=remesh,
        )

    if not action_frames:
        if fmt == "zip":
            from .obj_exporter import export_obj_zip
            if build_mesh and lrm_mesh is not None:
                export_obj_zip(
                    lrm_mesh["all_pos"], lrm_mesh["all_nrm"],
                    lrm_mesh["all_idx"],
                    output, global_scale,
                    uvs=lrm_mesh.get("uvs"),
                    textures=lrm_mesh.get("textures"),
                )
            elif build_mesh:
                gltf, mesh_binary = build_gltf_with_mesh(
                    rest_3d, y_up=y_up, global_scale=global_scale, thickness_ratio=thickness_ratio,
                    clothing_meshes=clothing_meshes,
                    face_meshes=face_meshes,
                    hair_meshes=hair_meshes,
                    accessory_meshes=accessory_meshes,
                    source_image_path=source_image_path,
                    character_dna=character_dna,
                    use_heat_skinning=use_heat_skinning,
                    subdivide=subdivide,
                )
                mesh_node = gltf.get("meshes", [{}])[0] if gltf.get("meshes") else {}
                prim = mesh_node.get("primitives", [{}])[0] if mesh_node else {}
                acc = gltf.get("accessors", [])
                bv = gltf.get("bufferViews", [])

                def _read_acc(idx_acc):
                    if idx_acc is None:
                        return []
                    a = acc[idx_acc]
                    bvi = a["bufferView"]
                    boff = a.get("byteOffset", 0)
                    count = a["count"]
                    ct = a["componentType"]
                    tp = a["type"]
                    view = bv[bvi]
                    vboff = view.get("byteOffset", 0)
                    vblen = view.get("byteLength", 0)
                    chunk = mesh_binary[vboff + boff : vboff + boff + vblen]
                    if ct == 5126:
                        n = count * (3 if tp == "VEC3" else 4)
                        arr = [struct.unpack_from("<f", chunk, i * 4)[0] for i in range(n)]
                    elif ct == 5121:
                        arr = list(chunk[:count * 4])
                    elif ct == 5123:
                        arr = [struct.unpack_from("<H", chunk, i * 2)[0] for i in range(count)]
                    else:
                        arr = []
                    return arr

                if prim:
                    positions = _read_acc(prim["attributes"].get("POSITION"))
                    normals = _read_acc(prim["attributes"].get("NORMAL"))
                    indices = _read_acc(prim.get("indices"))
                    export_obj_zip(positions, normals, indices, output, global_scale)
                else:
                    raise ValueError("No mesh data available for OBJ export")
            else:
                raise ValueError("No mesh data available for OBJ export")
        else:
            raise ValueError(f"Unsupported static format: '{fmt}'. Use 'zip' for static mesh export.")
    else:
        # Animated export always uses GLB format
        if not output.lower().endswith(".glb"):
            output = output.rsplit(".", 1)[0] + ".glb"
        export_animated_gltf_file(
            rest_3d, action_frames,
            output_path=output,
            frame_steps=frame_steps,
            y_up=y_up,
            global_scale=global_scale,
            animation_name=animation_name,
            build_mesh=build_mesh,
            thickness_ratio=thickness_ratio,
            clothing_meshes=clothing_meshes,
            face_meshes=face_meshes,
            hair_meshes=hair_meshes,
            accessory_meshes=accessory_meshes,
            source_image_path=source_image_path,
            lrm_mesh_data=lrm_mesh,
            character_dna=character_dna,
            use_heat_skinning=use_heat_skinning,
            subdivide=subdivide,
            root_motion=root_motion,
        )

    from .topology_validator import validate_symmetry, count_bones_per_group
    topology = validate_symmetry(rest_3d)
    bone_groups = count_bones_per_group(rest_3d)

    return {
        "output_path": output,
        "rest_bones": len(rest_3d),
        "frames": len(action_frames),
        "animation_name": animation_name,
        "clothing": len(clothing_meshes) if clothing_meshes else 0,
        "face_meshes": len(face_meshes) if face_meshes else 0,
        "hair_meshes": len(hair_meshes) if hair_meshes else 0,
        "accessory_meshes": len(accessory_meshes) if accessory_meshes else 0,
        "topology": topology,
        "bone_groups": bone_groups,
    }


def _determine_clip_names(args) -> list[str]:
    builtin = getattr(args, "builtin", None)
    if builtin:
        return [builtin]
    name = getattr(args, "name", "Action")
    return [name]


def main():
    import json
    parser = argparse.ArgumentParser(description="2D-to-3D Skeleton Extraction Pipeline")
    sub = parser.add_subparsers(dest="command", help="Sub-commands")

    static_p = sub.add_parser("static", help="Extract a single static skeleton from a turnaround")
    static_p.add_argument("--front", help="Front view image path")
    static_p.add_argument("--side", help="Side view image path")
    static_p.add_argument("--combined", help="Combined sheet image path")
    static_p.add_argument("--output", default="skeleton.gltf")
    static_p.add_argument("--z-up", action="store_true")
    static_p.add_argument("--scale", type=float, default=1.0)
    static_p.add_argument("--asymmetric", action="store_true", help="Disable enforced symmetry (for action poses)")

    anim_p = sub.add_parser("animate", help="Build an animated skeleton from sequential poses or built-in clips")
    anim_p.add_argument("--rest", help="Base T-pose/rest image (optional when --skeleton is used)")
    anim_p.add_argument("--skeleton", choices=["default", "tall", "short"], help="Use procedural skeleton preset instead of image-based extraction")
    anim_p.add_argument("--frames", nargs="+", help="Action pose images (in sequence)")
    anim_p.add_argument("--builtin", choices=["idle", "walk", "run"], help="Use built-in animation clip instead of --frames")
    anim_p.add_argument("--output", default="character.zip")
    anim_p.add_argument("--z-up", action="store_true")
    anim_p.add_argument("--scale", type=float, default=1.0)
    anim_p.add_argument("--name", default="Action", help="Animation track name")
    anim_p.add_argument("--frame-steps", type=int, nargs="+", help="Frame numbers for each pose (e.g. 0 5 10)")
    anim_p.add_argument("--no-mesh", action="store_true", help="Export skeleton-only (no procedural stick mesh)")
    anim_p.add_argument("--dna", help="Path to character DNA JSON file for clothing generation")
    anim_p.add_argument("--texture", help="Source image path for per-vertex color extraction")
    anim_p.add_argument("--multi-anim", action="store_true", help="Generate multi-animation GLB with all frames as separate clips")
    anim_p.add_argument("--lrm", action="store_true", default=True, help="Enable AI mesh generation via SF3D (default: on)")
    anim_p.add_argument("--analyze", action="store_true", help="Auto-analyze character DNA from rest image (replaces --dna)")
    anim_p.add_argument("--meta", action="store_true", help="Generate Unity .meta files alongside export")
    anim_p.add_argument("--unitypackage", action="store_true", help="Generate .unitypackage with .meta + .prefab (implies --meta)")
    anim_p.add_argument("--heat-skinning", action="store_true", help="Use heat-diffusion skinning for cleaner bone weight isolation")
    anim_p.add_argument("--asymmetric", action="store_true", help="Disable enforced symmetry on rest pose (for asymmetrical characters)")
    anim_p.add_argument("--subdivide", type=int, default=0, help="Subdivide procedural mesh N times for higher quality (default: 0)")
    anim_p.add_argument("--texture-res", type=int, default=1024, choices=[256, 512, 1024, 2048, 4096], help="Texture resolution (default: 1024)")
    anim_p.add_argument("--root-motion", action="store_true", dest="root_motion", help="Export Hips translation channel for root motion (default: off)")
    weapon_p = sub.add_parser("weapon", help="Generate a standalone weapon mesh from a 2D image (no skeleton)")
    weapon_p.add_argument("--image", required=True, help="Weapon 2D image (front/isolated)")
    weapon_p.add_argument("--output", default="weapon.zip", help="Output path (.obj, .zip)")
    weapon_p.add_argument("--device", default="auto", help="Device to run on (auto, cpu, cuda)")
    weapon_p.add_argument("--remesh", type=str, default="quad", choices=["none", "triangle", "quad"], help="Remesh mode (default: quad)")
    weapon_p.add_argument("--vertex-count", type=int, default=50000, help="Target vertex count after remesh (default: 50000)")
    weapon_p.add_argument("--texture-res", type=int, default=2048, choices=[256, 512, 1024, 2048, 4096], help="Texture resolution (default: 2048)")

    batch_p = sub.add_parser("batch", help="Batch process a directory of T-pose images")
    batch_p.add_argument("--input-dir", required=True, help="Directory containing T-pose images")
    batch_p.add_argument("--output-dir", default="poses/batch", help="Output directory (default: poses/batch)")
    batch_p.add_argument("--format", choices=["zip", "glb"], default="zip", help="Output format")
    batch_p.add_argument("--builtin", choices=["idle", "walk", "run"], default="idle", help="Built-in animation clip")
    batch_p.add_argument("--build-mesh", action="store_true", default=True, help="Build procedural mesh (default: on)")
    batch_p.add_argument("--no-mesh", action="store_true", dest="no_mesh", help="Disable mesh generation")
    batch_p.add_argument("--meta", action="store_true", help="Generate Unity .meta files")
    batch_p.add_argument("--unitypackage", action="store_true", help="Generate .unitypackage (implies --meta)")
    batch_p.add_argument("--analyze", action="store_true", help="Auto-analyze character DNA from images")
    batch_p.add_argument("--heat-skinning", action="store_true", help="Use heat-diffusion skinning for cleaner bone weight isolation")
    batch_p.add_argument("--texture", help="Source image path for per-vertex color extraction")
    batch_p.add_argument("--scale", type=float, default=1.0, help="Global scale factor")
    batch_p.add_argument("--asymmetric", action="store_true", help="Disable enforced symmetry on rest pose (for asymmetrical characters)")
    batch_p.add_argument("--thickness", type=float, default=0.08, help="Mesh thickness ratio (default: 0.08)")

    web_p = sub.add_parser("web", help="Launch web demo (requires Flask)")
    web_p.add_argument("--port", type=int, default=5000, help="Port to serve on (default: 5000)")
    web_p.add_argument("--host", default="0.0.0.0", help="Host to bind (default: 0.0.0.0)")

    gui_p = sub.add_parser("gui", help="Launch the graphical application")

    args = parser.parse_args()

    if args.command == "animate":
        skeleton_preset = getattr(args, "skeleton", None)
        if not skeleton_preset and not args.rest:
            parser.error("--rest is required when --skeleton is not used")
        dna = None
        if args.analyze:
            from .character_analyzer import analyze_character
            dna = analyze_character(image_path=args.rest)
        elif args.dna:
            with open(args.dna) as f:
                dna = json.load(f)
        elif args.lrm and args.texture:
            from .character_analyzer import analyze_character
            dna = analyze_character(image_path=args.texture)
        result = run_animation_pipeline(
            rest_path=args.rest,
            frame_paths=args.frames,
            output=args.output,
            y_up=not args.z_up,
            global_scale=args.scale,
            symmetric=not getattr(args, "asymmetric", False),
            frame_steps=args.frame_steps,
            animation_name=args.name,
            build_mesh=not args.no_mesh,
            character_dna=dna,
            source_image_path=args.texture,
            fmt="glb" if (args.builtin or args.frames) else "zip",
            lrm_enabled=args.lrm,
            builtin_clip=args.builtin,
            use_heat_skinning=getattr(args, "heat_skinning", False),
            texture_resolution=args.texture_res,
skeleton_preset=skeleton_preset,
              subdivide=getattr(args, "subdivide", 0),
              root_motion=getattr(args, "root_motion", False),
          )
        if getattr(args, "meta", False) or getattr(args, "unitypackage", False):
            from .unity_meta import write_meta_file, read_guid_from_meta, write_controller_meta_file
            from .unity_prefab import write_prefab_file
            from .unity_controller import write_controller_file, compute_controller_file_id
            clip_names = _determine_clip_names(args)
            write_meta_file(result["output_path"], clip_names=clip_names)
            controller_path = write_controller_file(result["output_path"], clip_names=clip_names)
            controller_meta_path = write_controller_meta_file(controller_path)
            controller_guid = read_guid_from_meta(controller_meta_path)
            controller_fileid = compute_controller_file_id()
            write_prefab_file(
                result["output_path"],
                controller_guid=controller_guid,
                controller_fileid=controller_fileid,
            )
            print(f"  Unity .meta + .controller + .prefab written for {result['output_path']}")
            if getattr(args, "unitypackage", False):
                from .unity_package_builder import build_unitypackage
                from .unity_material import _compose_material_specs
                from .texture_generator import bake_material_textures
                # Derive one URP Lit material per distinct material slot from the
                # character's sub-mesh parts (skin / shirt / eye-glow / ...).
                all_parts = []
                if body_part:
                    all_parts.append(body_part)
                for grp in (clothing_meshes, face_meshes, hair_meshes, accessory_meshes):
                    if grp:
                        all_parts.extend(grp)
                material_specs = _compose_material_specs(all_parts)
                # Bake per-material albedo/normal/ORM textures and attach paths.
                detail = float((character_dna or {}).get("skin_detail", 0.5))
                fabric = float((character_dna or {}).get("fabric_roughness", 0.3))
                material_specs = bake_material_textures(
                    all_parts, material_specs,
                    size=args.texture_res if hasattr(args, 'texture_res') else 1024,
                    detail_strength=max(0.0, min(1.0, detail)),
                    fabric_roughness=max(0.0, min(1.0, fabric)),
                )
                upkg_path = build_unitypackage(
                    result["output_path"], clip_names=clip_names, materials=material_specs,
                )
                print(f"  Unity package: {upkg_path} ({len(material_specs)} URP materials)")
    elif args.command == "batch":
        from .unity_meta import write_meta_file
        from .unity_prefab import write_prefab_file
        from .animation_library import BUILTIN_CLIPS
        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        ext = ".zip" if args.format == "zip" else ".glb"
        images = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
        if not images:
            print(f"No images found in {input_dir}")
            return
        print(f"Batch processing {len(images)} images from {input_dir}...")
        results = []
        for i, img_path in enumerate(images):
            stem = img_path.stem
            out = output_dir / f"{stem}{ext}"
            dna = None
            if args.analyze:
                from .character_analyzer import analyze_character
                dna = analyze_character(image_path=str(img_path))
            try:
                res = run_animation_pipeline(
                    rest_path=str(img_path),
                    output=str(out),
                    build_mesh=not args.no_mesh,
                    fmt=args.format,
                    lrm_enabled=True,
                    builtin_clip=args.builtin if args.builtin else "idle",
                    character_dna=dna,
                    global_scale=args.scale,
                    symmetric=not getattr(args, "asymmetric", False),
                    source_image_path=args.texture,
                    thickness_ratio=args.thickness,
                    use_heat_skinning=getattr(args, "heat_skinning", False),
                )
                if args.meta or args.unitypackage:
                    from .unity_meta import write_controller_meta_file, read_guid_from_meta
                    from .unity_controller import write_controller_file, compute_controller_file_id
                    builtin_clip_name = args.builtin if args.builtin else "idle"
                    write_meta_file(out, clip_names=[builtin_clip_name])
                    controller_path = write_controller_file(out, clip_names=[builtin_clip_name])
                    controller_meta_path = write_controller_meta_file(controller_path)
                    controller_guid = read_guid_from_meta(controller_meta_path)
                    controller_fileid = compute_controller_file_id()
                    write_prefab_file(
                        out,
                        controller_guid=controller_guid,
                        controller_fileid=controller_fileid,
                    )
                    if args.unitypackage:
                        from .unity_package_builder import build_unitypackage
                        build_unitypackage(out, clip_names=[builtin_clip_name])
                results.append({"image": img_path.name, "output": res.get("output_path", str(out)), "status": "ok"})
                print(f"  [{i+1}/{len(images)}] {img_path.name} -> {out.name}")
            except Exception as e:
                results.append({"image": img_path.name, "status": "error", "error": str(e)})
                print(f"  [{i+1}/{len(images)}] {img_path.name} FAILED: {e}")
        report = output_dir / "_batch_report.json"
        with open(report, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Batch complete. Report: {report}")
        return
    elif args.command == "weapon":
        from .weapon_mesh import generate_weapon
        result = generate_weapon(
            image_path=args.image,
            output_path=args.output,
            device=args.device,
            remesh=args.remesh,
            vertex_count=args.vertex_count,
            texture_resolution=args.texture_res,
        )
        print(json.dumps(result, indent=2))
        return
    elif args.command == "web":
        from .web_demo import main as web_main
        import sys
        sys.argv = [sys.argv[0], "--port", str(getattr(args, "port", 5000)), "--host", getattr(args, "host", "0.0.0.0")]
        web_main()
        return
    elif args.command == "gui":
        from .gui import main as gui_main
        gui_main()
        return
    elif args.command == "static" or args.command is None:
        if args.command is None and (args.front or args.combined):
            args.command = "static"
        if args.command is None:
            parser.print_help()
            return
        if not args.combined and not args.front:
            parser.error("Provide --front/--side or --combined for static extraction")
        result = run_pipeline(
            front_path=args.front,
            side_path=args.side,
            combined_path=args.combined,
            output=args.output,
            y_up=not args.z_up,
            global_scale=args.scale,
            symmetric=not args.asymmetric,
        )
    else:
        parser.print_help()
        return

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
