from __future__ import annotations
import os
import uuid

from .unity_controller import compute_controller_file_id


PREFAB_TEMPLATE = """%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!114 &11400000
MonoBehaviour:
  m_ObjectHideFlags: 0
  m_CorrespondingSourceObject: {{fileID: 0}}
  m_PrefabInstance: {{fileID: 0}}
  m_PrefabAsset: {{fileID: 0}}
  m_GameObject: {{fileID: 120000}}
  m_Enabled: 1
  m_EditorHideFlags: 0
  m_Script: {{fileID: 11500000, guid: 000f47a3a39f24c2492e6b393cfaf171, type: 3}}
  m_Name: {name}
  m_Controller: {{fileID: {controller_fileid}, guid: {controller_guid}, type: 2}}
  m_Avatar: {{fileID: 9000000, guid: {guid}, type: 3}}
  m_ApplyRootMotion: 1
  m_CullingMode: 0
  m_UpdateMode: 0
  m_WarningMessage: ""
--- !u!4 &12400000
Transform:
  m_ObjectHideFlags: 0
  m_CorrespondingSourceObject: {{fileID: 0}}
  m_PrefabInstance: {{fileID: 0}}
  m_PrefabAsset: {{fileID: 0}}
  m_GameObject: {{fileID: 120000}}
  m_LocalRotation: {{x: 0, y: 0, z: 0, w: 1}}
  m_LocalPosition: {{x: 0, y: 0, z: 0}}
  m_LocalScale: {{x: 1, y: 1, z: 1}}
  m_ConstrainProportionsScale: 0
  m_Children: []
  m_Father: {{fileID: 0}}
  m_LocalEulerAnglesHint: {{x: 0, y: 0, z: 0}}
--- !u!1 &120000
GameObject:
  m_ObjectHideFlags: 0
  m_CorrespondingSourceObject: {{fileID: 0}}
  m_PrefabInstance: {{fileID: 0}}
  m_PrefabAsset: {{fileID: 0}}
  serializedVersion: 6
  m_Component:
  - component: {{fileID: 12400000}}
  - component: {{fileID: 11400000}}
  m_Layer: 0
  m_Name: {name}
  m_TagString: Untagged
  m_Icon: {{fileID: 0}}
  m_NavMeshLayer: 0
  m_StaticEditorFlags: 0
  m_IsActive: 1
"""


def write_prefab_file(
    asset_path: str,
    controller_guid: str | None = None,
    controller_fileid: int | None = None,
) -> str:
    asset_path = str(asset_path)
    prefab_path = asset_path.rsplit(".", 1)[0] + ".prefab"
    if os.path.exists(prefab_path):
        return prefab_path
    meta_path = asset_path + ".meta"
    guid = "00000000000000000000000000000000"
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            for line in f:
                if line.startswith("guid:"):
                    guid = line.split(":", 1)[1].strip()
                    break
    name = os.path.splitext(os.path.basename(asset_path))[0]
    if controller_guid is None:
        controller_guid = "00000000000000000000000000000000"
    if controller_fileid is None:
        controller_fileid = 0
    content = PREFAB_TEMPLATE.format(
        name=name,
        guid=guid,
        controller_guid=controller_guid,
        controller_fileid=controller_fileid,
    )
    with open(prefab_path, "w") as f:
        f.write(content)
    return prefab_path
