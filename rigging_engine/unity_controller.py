from __future__ import annotations
import os
from pathlib import Path

CONTROLLER_TEMPLATE = """%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!91 &{controller_fileid}
AnimatorController:
  m_ObjectHideFlags: 0
  m_CorrespondingSourceObject: {{fileID: 0}}
  m_PrefabInstance: {{fileID: 0}}
  m_PrefabAsset: {{fileID: 0}}
  m_Name: {name}
  serializedVersion: 5
  m_StateMachines:
  - {{fileID: {sm_fileid}}}
  m_VisuallySetStateMachines: []
  m_DefaultStateMachine: {{fileID: {sm_fileid}}}
  m_AnimatorParameters:
{parameters_yaml}
  m_AnimatorLayers:
  - {{fileID: {layer_fileid}}}
--- !u!1107 &{layer_fileid}
AnimatorControllerLayer:
  m_ObjectHideFlags: 0
  m_CorrespondingSourceObject: {{fileID: 0}}
  m_PrefabInstance: {{fileID: 0}}
  m_PrefabAsset: {{fileID: 0}}
  m_Name: Base Layer
  m_StateMachine: {{fileID: {sm_fileid}}}
  m_Mask: {{fileID: 0}}
  m_Motions: []
  m_Behaviours: []
  m_BlendingMode: 0
  m_SyncedLayerIndex: -1
  m_DefaultWeight: 1.0
  m_IKPass: 0
  m_ClampFloatWeights: 0
  m_Solo: 0
  m_Mute: 0
--- !u!1107 &{sm_fileid}
AnimatorStateMachine:
  m_ObjectHideFlags: 0
  m_CorrespondingSourceObject: {{fileID: 0}}
  m_PrefabInstance: {{fileID: 0}}
  m_PrefabAsset: {{fileID: 0}}
  m_Name: Base Layer
  m_ChildStates:
{child_states_yaml}
  m_ChildStateMachines: []
  m_AnyStateTransitions: []
  m_EntryTransitions: []
  m_StateMachineTransitions: {{}}
  m_StateMachineBehaviours: []
  m_AnyStatePosition: {{x: 50, y: 0, z: 0}}
  m_EntryPosition: {{x: 50, y: -50, z: 0}}
  m_ExitPosition: {{x: 800, y: 400, z: 0}}
  m_ParentStateMachinePosition: {{x: 800, y: 20, z: 0}}
  m_DefaultState: {{fileID: {default_state_fileid}}}
{state_definitions_yaml}
{transition_definitions_yaml}"""

STATE_TEMPLATE = """--- !u!1102 &{state_fileid}
AnimatorState:
  serializedVersion: 5
  m_ObjectHideFlags: 0
  m_CorrespondingSourceObject: {{fileID: 0}}
  m_PrefabInstance: {{fileID: 0}}
  m_PrefabAsset: {{fileID: 0}}
  m_Name: {state_name}
  m_Speed: 1.0
  m_CycleOffset: 0.0
  m_Transitions:
{transition_refs_yaml}
  m_StateMachineBehaviours: []
  m_Position: {{x: {pos_x}, y: {pos_y}, z: 0}}
  m_IKOnFeet: 0
  m_WriteDefaultValues: 1
  m_Mirror: 0.0
  m_SpeedParameter: m_Speed
  m_MirrorParameterActive: 0
  m_CycleOffsetParameterActive: 0
  m_TimeParameterActive: 0
  m_Motion: {{fileID: {clip_fileid}, guid: {clip_guid}, type: 3}}
  m_Tag: ""
  m_SpeedParameterActive: 1
  m_MirrorParameter: ""
  m_CycleOffsetParameter: ""
  m_TimeParameter: """""

TRANSITION_TEMPLATE = """--- !u!1101 &{transition_fileid}
AnimatorStateTransition:
  m_ObjectHideFlags: 0
  m_CorrespondingSourceObject: {{fileID: 0}}
  m_PrefabInstance: {{fileID: 0}}
  m_PrefabAsset: {{fileID: 0}}
  m_Name: ""
  m_Conditions:
  - m_ConditionMode: {cond_mode}
    m_ConditionEvent: {cond_param}
    m_EventTreshold: {cond_threshold}
  m_DstStateMachine: {{fileID: 0}}
  m_DstState: {{fileID: {dst_state_fileid}}}
  m_Solo: 0
  m_Mute: 0
  m_IsExit: 0
  serializedVersion: 3
  m_TransitionDuration: {trans_duration}
  m_TransitionOffset: 0.0
  m_ExitTime: {exit_time}
  m_HasExitTime: {has_exit_time}
  m_HasFixedDuration: 1
  m_InterruptionSource: 0
  m_OrderedInterruption: 1
  m_CanTransitionToSelf: 0"""

PARAMETER_TEMPLATE = """  - m_Name: {param_name}
    m_Type: {param_type}
    m_DefaultFloat: {default_float}
    m_DefaultInt: 0
    m_DefaultBool: 0
    m_Controller: {{fileID: {controller_fileid}}}"""

CHILD_STATE_TEMPLATE = """  - serializedVersion: 1
    m_State: {{fileID: {state_fileid}}}
    m_Position: {{x: {pos_x}, y: {pos_y}, z: 0}}"""


def _fnv1a64(data: bytes) -> int:
    h = 14695981039346656037
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def compute_clip_file_id(clip_name: str) -> int:
    path = "s_AnimationClip." + clip_name
    h = _fnv1a64(path.encode("utf-8"))
    return h & 0x7FFFFFFFFFFFFFFF


def compute_controller_file_id() -> int:
    return 91000000


def compute_state_machine_file_id() -> int:
    return 110700000


def compute_layer_file_id() -> int:
    return 110700001


def compute_state_file_id(state_name: str) -> int:
    h = _fnv1a64(state_name.encode("utf-8"))
    return 110200000 + (h % 1000000)


def compute_transition_file_id(src_state: str, dst_state: str) -> int:
    h = _fnv1a64((src_state + "->" + dst_state).encode("utf-8"))
    return 110100000 + (h % 1000000)


def build_controller_yaml(
    clip_names: list[str],
    controller_name: str = "CharacterController",
    clip_guid: str = "00000000000000000000000000000000",
) -> str:
    if not clip_names:
        clip_names = ["idle", "walk", "run"]

    controller_fileid = compute_controller_file_id()
    sm_fileid = compute_state_machine_file_id()
    layer_fileid = compute_layer_file_id()

    param_names = set()
    for clip_name in clip_names:
        if clip_name in ("walk", "run"):
            param_names.add("Speed")

    state_fileids: dict[str, int] = {}
    for clip_name in clip_names:
        state_fileids[clip_name] = compute_state_file_id(clip_name)

    transition_fileids: dict[str, int] = {}
    for src in clip_names:
        for dst in clip_names:
            if src != dst:
                key = (src, dst)
                transition_fileids[key] = compute_transition_file_id(src, dst)

    # build child states
    child_states_lines: list[str] = []
    positions = {
        "idle": (200, 0),
        "walk": (200, 100),
        "run": (200, 200),
        "Action": (200, 0),
    }
    for i, clip_name in enumerate(clip_names):
        pos = positions.get(clip_name, (200, i * 100))
        child_states_lines.append(CHILD_STATE_TEMPLATE.format(
            state_fileid=state_fileids[clip_name],
            pos_x=pos[0],
            pos_y=pos[1],
        ))
    child_states_yaml = "\n".join(child_states_lines)

    # build state definitions
    state_defs_lines: list[str] = []
    for clip_name in clip_names:
        sfid = state_fileids[clip_name]
        # collect transitions FROM this state TO all others where appropriate
        trans_refs: list[str] = []
        for dst in clip_names:
            if dst != clip_name:
                key = (clip_name, dst)
                tfid = transition_fileids.get(key)
                if tfid is not None:
                    trans_refs.append(f"  - {{fileID: {tfid}}}")
        trans_refs_yaml = "\n".join(trans_refs) if trans_refs else "  []"

        state_defs_lines.append(STATE_TEMPLATE.format(
            state_fileid=sfid,
            state_name=clip_name,
            transition_refs_yaml=trans_refs_yaml,
            pos_x=positions.get(clip_name, (200, 0))[0],
            pos_y=positions.get(clip_name, (200, 0))[1],
            clip_fileid=compute_clip_file_id(clip_name),
            clip_guid=clip_guid,
        ))
    state_definitions_yaml = "\n".join(state_defs_lines)

    # build transitions
    trans_defs_lines: list[str] = []
    for src in clip_names:
        for dst in clip_names:
            if src == dst:
                continue
            key = (src, dst)
            tfid = transition_fileids.get(key)
            if tfid is None:
                continue
            # Determine condition: Speed > 0.1 for idle→walk/walk→run
            # Greater than threshold (mode=3) or less than (mode=4)
            if src == "idle" and dst in ("walk", "run"):
                cond_mode = 3  # Greater
                cond_param = "Speed"
                cond_threshold = 0.1
                has_exit_time = 0
                exit_time = 0.75
            elif src in ("walk", "run") and dst == "idle":
                cond_mode = 4  # Less
                cond_param = "Speed"
                cond_threshold = 0.1
                has_exit_time = 0
                exit_time = 0.75
            else:
                cond_mode = 1  # Always (no condition)
                cond_param = ""
                cond_threshold = 0.0
                has_exit_time = 1
                exit_time = 0.75
            trans_defs_lines.append(TRANSITION_TEMPLATE.format(
                transition_fileid=tfid,
                cond_mode=cond_mode,
                cond_param=cond_param,
                cond_threshold=cond_threshold,
                dst_state_fileid=state_fileids[dst],
                trans_duration=0.25,
                exit_time=exit_time,
                has_exit_time=has_exit_time,
            ))
    transition_definitions_yaml = "\n".join(trans_defs_lines)

    # build parameters
    param_lines: list[str] = []
    for param_name in sorted(param_names):
        param_lines.append(PARAMETER_TEMPLATE.format(
            param_name=param_name,
            param_type=1,
            default_float=1.0 if param_name == "Speed" else 0.0,
            controller_fileid=controller_fileid,
        ))
    parameters_yaml = "\n".join(param_lines) if param_lines else "  []"

    # determine default state (first clip that isn't walk/run)
    default_clip = clip_names[0] if clip_names else "idle"
    if default_clip in ("walk", "run") and "idle" in clip_names:
        default_clip = "idle"
    default_state_fileid = state_fileids.get(default_clip, state_fileids[clip_names[0]])

    return CONTROLLER_TEMPLATE.format(
        controller_fileid=controller_fileid,
        name=controller_name,
        sm_fileid=sm_fileid,
        layer_fileid=layer_fileid,
        parameters_yaml=parameters_yaml,
        child_states_yaml=child_states_yaml,
        default_state_fileid=default_state_fileid,
        state_definitions_yaml=state_definitions_yaml,
        transition_definitions_yaml=transition_definitions_yaml,
    )


def write_controller_file(
    asset_path: str | Path,
    clip_names: list[str] | None = None,
    clip_guid: str | None = None,
) -> str:
    asset_path = str(asset_path)
    controller_path = asset_path.rsplit(".", 1)[0] + ".controller"
    if os.path.exists(controller_path):
        return controller_path

    if clip_guid is None:
        meta_path = asset_path + ".meta"
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                for line in f:
                    if line.startswith("guid:"):
                        clip_guid = line.split(":", 1)[1].strip()
                        break
        if clip_guid is None:
            clip_guid = "00000000000000000000000000000000"

    if clip_names is None:
        clip_names = ["idle", "walk", "run"]

    name = os.path.splitext(os.path.basename(asset_path))[0]
    content = build_controller_yaml(
        clip_names=clip_names,
        controller_name=name,
        clip_guid=clip_guid,
    )
    with open(controller_path, "w") as f:
        f.write(content)
    return controller_path
