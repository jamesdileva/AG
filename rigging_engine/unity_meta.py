from __future__ import annotations
import os
import json
from pathlib import Path

from .gltf_exporter import BONE_HIERARCHY
from .unity_controller import compute_clip_file_id


def _internal_id_table_yaml(clip_names: list[str]) -> str:
    if not clip_names:
        return "[]"
    entries: list[str] = []
    for name in clip_names:
        fid = compute_clip_file_id(name)
        entries.append(f"  - first:\n      fileID: {fid}\n    second: {name}")
    return "\n" + "\n".join(entries)


UNITY_GLB_META_TEMPLATE = """fileFormatVersion: 2
guid: {guid}
ModelImporter:
  serializedVersion: 22200
  internalIDToNameTable:{internal_id_table}
  externalObjects: {{}}
  materialDescription: 1
  materialImportMode: 2
  tangentSpace: 1
  generateLightmapUVs: 1
  generateSecondaryUV: 0
  keepQuads: 0
  weldVertices: 1
  preserveHierarchy: 0
  indexFormat: 0
  skinnedMeshImportMeshes: 1
  importAnimation: true
  enforceSkinWeights: 1
  animationType: 2
  humanoidOversampling: 1
  avatarSetup: 0
  addCollider: 0
  importMaterials: 1
  materialLocation: 1
  useFileUnits: 1
  useFileScale: 1
  swapUVChannels: 0
  legacyGenerateAnimSet: 0
  animationCompression: 1
  animationRotationError: 0.5
  animationPositionError: 0.5
  animationScaleError: 0.5
  animationRetargetingWarning: 1
  animationWrapMode: 0
  extraExposedTransformPaths: []
  extraUserProperties: []
  clipAnimations: []
  motionNodeName: Hips
  rig:
    genericRig:
      rootNode: Hips
      rootMotionNodeName: Hips
    humanoidRig:
      humanBones: {human_bones_json}
      skeleton: {skeleton_json}
  meshCompression: 0
  importVisibility: 1
  assetBundleName: ""
  assetBundleVariant: ""
"""


HUMAN_BONE_MAP = [
    ("Hips", "Hips"),
    ("Spine", "Spine"),
    ("Chest", "Chest"),
    ("Neck", "Neck"),
    ("Head", "Head"),
    ("LeftShoulder", "Left Shoulder"),
    ("LeftUpperArm", "Left Upper Arm"),
    ("LeftLowerArm", "Left Lower Arm"),
    ("LeftHand", "Left Hand"),
    ("RightShoulder", "Right Shoulder"),
    ("RightUpperArm", "Right Upper Arm"),
    ("RightLowerArm", "Right Lower Arm"),
    ("RightHand", "Right Hand"),
    ("LeftUpperLeg", "Left Upper Leg"),
    ("LeftLowerLeg", "Left Lower Leg"),
    ("LeftFoot", "Left Foot"),
    ("RightUpperLeg", "Right Upper Leg"),
    ("RightLowerLeg", "Right Lower Leg"),
    ("RightFoot", "Right Foot"),
]


PREFAB_META_TEMPLATE = """fileFormatVersion: 2
guid: {guid}
PrefabImporter:
  externalObjects: {{}}
  userData:
  assetBundleName:
  assetBundleVariant:
"""

CONTROLLER_META_TEMPLATE = """fileFormatVersion: 2
guid: {guid}
AnimatorControllerImporter:
  externalObjects: {{}}
  userData:
  assetBundleName:
  assetBundleVariant:
"""


def _generate_guid() -> str:
    import uuid
    return uuid.uuid4().hex[:32]


def _build_human_bones_json() -> str:
    bones = []
    for bone_name, human_name in HUMAN_BONE_MAP:
        bones.append(f'{{"human":["{human_name}",10],"bone":"{bone_name}"}}')
    return "[" + ",".join(bones) + "]"


def _build_skeleton_json() -> str:
    entries = []
    for child, parent in BONE_HIERARCHY:
        if parent is None:
            entries.append(f'{{"name":"{child}"}}')
        else:
            entries.append(f'{{"name":"{child}","parent":"{parent}"}}')
    return "[" + ",".join(entries) + "]"


def _clip_animations_yaml(clip_names: list[str]) -> str:
    """Build YAML entries for clipAnimations with per-clip loop settings.

    Idle: loop with orientation blending.
    Walk/Run: loop with position XZ + orientation blending.
    Other: no loop.
    """
    lines: list[str] = []
    for name in clip_names:
        loop = "1" if name.lower() in ("idle", "walk", "run", "loop", "cycle") else "0"
        loop_blend_orient = "1" if loop == "1" else "0"
        loop_blend_pos_y = "1" if name.lower() == "idle" else "0"
        loop_blend_pos_xz = "1" if name.lower() in ("walk", "run") else "0"
        lines.append(f"""  - serializedVersion: 3
    name: {name}
    loopTime: {loop}
    loopBlend: {loop_blend_orient}
    cycleOffset: 0
    loopBlendOrientation: {loop_blend_orient}
    loopBlendPositionY: {loop_blend_pos_y}
    loopBlendPositionXZ: {loop_blend_pos_xz}
    keepOriginalOrientation: 0
    keepOriginalPositionY: 1
    keepOriginalPositionXZ: 1
    heightFromFeet: 0
    mirror: 0
    maskType: 0
""")
    return "\n".join(lines)


def write_meta_file(asset_path: str | Path, clip_names: list[str] | None = None) -> str:
    asset_path = str(asset_path)
    meta_path = asset_path + ".meta"
    if os.path.exists(meta_path):
        return meta_path
    if clip_names is None:
        clip_names = ["idle", "walk", "run"]
    guid = _generate_guid()
    human_bones_json = _build_human_bones_json()
    skeleton_json = _build_skeleton_json()
    internal_id_table = _internal_id_table_yaml(clip_names)
    clip_anims = _clip_animations_yaml(clip_names)
    content = UNITY_GLB_META_TEMPLATE.format(guid=guid, internal_id_table=internal_id_table, human_bones_json=human_bones_json, skeleton_json=skeleton_json)
    content = content.replace("clipAnimations: []", f"clipAnimations:\n{clip_anims}")
    with open(meta_path, "w") as f:
        f.write(content)
    return meta_path


def write_prefab_meta_file(prefab_path: str | Path, guid: str | None = None) -> str:
    prefab_path = str(prefab_path)
    meta_path = prefab_path + ".meta"
    if os.path.exists(meta_path):
        return meta_path
    if guid is None:
        guid = _generate_guid()
    content = PREFAB_META_TEMPLATE.format(guid=guid)
    with open(meta_path, "w") as f:
        f.write(content)
    return meta_path


def write_controller_meta_file(controller_path: str | Path, guid: str | None = None) -> str:
    controller_path = str(controller_path)
    meta_path = controller_path + ".meta"
    if os.path.exists(meta_path):
        return meta_path
    if guid is None:
        guid = _generate_guid()
    content = CONTROLLER_META_TEMPLATE.format(guid=guid)
    with open(meta_path, "w") as f:
        f.write(content)
    return meta_path


TEXTURE_META_TEMPLATE = """fileFormatVersion: 2
guid: {guid}
TextureImporter:
  serializedVersion: 11
  externalObjects: {{}}
  spriteMode: 0
  sRGBTexture: {srgb}
  alphaUsage: 1
  alphaIsTransparency: 0
  textureType: 1
  singleChannelComponent: 0
  flipbookRows: 1
  flipbookColumns: 1
  filterMode: 1
  generateCubemap: 0
  convolutionFilter: 0
  fixupEdgeSeams: 0
  paddingColor: 0
  userData:
  assetBundleName:
  assetBundleVariant:
"""


def write_texture_meta_file(texture_path: str | Path, srgb: bool = True, guid: str | None = None) -> str:
    texture_path = str(texture_path)
    meta_path = texture_path + ".meta"
    if os.path.exists(meta_path):
        return meta_path
    if guid is None:
        guid = _generate_guid()
    content = TEXTURE_META_TEMPLATE.format(guid=guid, srgb=("1" if srgb else "0"))
    with open(meta_path, "w") as f:
        f.write(content)
    return meta_path


def read_guid_from_meta(meta_path: str) -> str:
    try:
        with open(meta_path) as f:
            for line in f:
                if line.startswith("guid:"):
                    return line.split(":", 1)[1].strip()
    except FileNotFoundError:
        pass
    return _generate_guid()
