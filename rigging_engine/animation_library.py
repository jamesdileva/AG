from __future__ import annotations
import math
from typing import Any, Callable

from .animation import REST_POSE_BONES, PARENT_MAP, compute_bone_lengths_map

BONE_MIRROR: dict[str, str] = {
    "LeftShoulder": "RightShoulder",
    "LeftUpperArm": "RightUpperArm",
    "LeftLowerArm": "RightLowerArm",
    "LeftHand": "RightHand",
    "LeftUpperLeg": "RightUpperLeg",
    "LeftLowerLeg": "RightLowerLeg",
    "LeftFoot": "RightFoot",
}


def _mirror_bone(name: str) -> str | None:
    return BONE_MIRROR.get(name)


AnimationClip = list[dict[str, tuple[float, float, float]]]


def _two_bone_ik(
    hip: tuple[float, float, float],
    foot_target: tuple[float, float, float],
    upper_len: float,
    lower_len: float,
    knee_dir: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Analytical 2-bone IK for leg chain.

    Returns (knee_pos, ankle_pos) satisfying the reach constraint.
    """
    dx = foot_target[0] - hip[0]
    dy = foot_target[1] - hip[1]
    dz = foot_target[2] - hip[2]
    dist = math.sqrt(dx*dx + dy*dy + dz*dz)

    max_reach = upper_len + lower_len
    min_reach = abs(upper_len - lower_len)

    if dist > max_reach:
        scale = max_reach / dist
        dx *= scale; dy *= scale; dz *= scale
        dist = max_reach
    elif dist < min_reach and dist > 1e-6:
        scale = max(min_reach / dist, 1e-6)
        dx *= scale; dy *= scale; dz *= scale
        dist = min_reach
    elif dist < 1e-6:
        dy = min_reach
        dist = min_reach

    nd = (dx / dist, dy / dist, dz / dist)

    cos_knee = (upper_len*upper_len + lower_len*lower_len - dist*dist) / (2.0 * upper_len * lower_len)
    cos_knee = max(-1.0, min(1.0, cos_knee))
    knee_bend = math.acos(cos_knee)

    cos_hip = (upper_len*upper_len + dist*dist - lower_len*lower_len) / (2.0 * upper_len * dist)
    cos_hip = max(-1.0, min(1.0, cos_hip))
    hip_angle = math.acos(cos_hip)

    kd_dot = knee_dir[0]*nd[0] + knee_dir[1]*nd[1] + knee_dir[2]*nd[2]
    perp = (
        knee_dir[0] - kd_dot*nd[0],
        knee_dir[1] - kd_dot*nd[1],
        knee_dir[2] - kd_dot*nd[2],
    )
    perp_len = math.sqrt(perp[0]**2 + perp[1]**2 + perp[2]**2)
    if perp_len < 1e-6:
        perp = (-nd[1], nd[0], 0.0)
        perp_len = math.sqrt(perp[0]**2 + perp[1]**2)
    perp = (perp[0]/perp_len, perp[1]/perp_len, perp[2]/perp_len)

    s_hip = math.sin(hip_angle)
    knee = (
        hip[0] + upper_len * (cos_hip * nd[0] + s_hip * perp[0]),
        hip[1] + upper_len * (cos_hip * nd[1] + s_hip * perp[1]),
        hip[2] + upper_len * (cos_hip * nd[2] + s_hip * perp[2]),
    )

    ankle = (hip[0] + dx, hip[1] + dy, hip[2] + dz)
    return knee, ankle


def build_idle_clip(
    rest_pose: dict[str, tuple[float, float, float]],
    num_frames: int = 30,
    fps: float = 30.0,
) -> AnimationClip:
    clip: AnimationClip = []
    for t in range(num_frames + 1):
        phase = 2.0 * math.pi * t / float(num_frames)
        frame = dict(rest_pose)
        spine_breathe = 0.001 * math.sin(phase)
        chest_breathe = 0.001 * math.sin(phase + 0.3)
        sway = 0.0 * math.sin(2.0 * phase)

        for name in REST_POSE_BONES:
            if name not in frame:
                continue
            if name in ("LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "RightUpperLeg", "RightLowerLeg", "RightFoot"):
                continue
            x, y, z = frame[name]
            if name == "Spine":
                frame[name] = (x, y + spine_breathe, z + sway * 0.5)
            elif name == "Chest":
                frame[name] = (x, y + chest_breathe, z + sway * 0.3)
            elif name in ("Neck", "Head"):
                frame[name] = (x, y + chest_breathe * 0.5, z + sway * 0.2)
        clip.append(frame)
    return clip


def _compute_leg_lengths(
    rest_pose: dict[str, tuple[float, float, float]],
    prefix: str,
) -> tuple[float, float, float]:
    hip = rest_pose.get("Hips", (0.0, 0.0, 0.0))
    ul = rest_pose.get(f"{prefix}UpperLeg", hip)
    ll = rest_pose.get(f"{prefix}LowerLeg", hip)
    ft = rest_pose.get(f"{prefix}Foot", hip)
    upper_len = math.sqrt((ul[0]-hip[0])**2 + (ul[1]-hip[1])**2 + (ul[2]-hip[2])**2)
    lower_len = math.sqrt((ll[0]-ul[0])**2 + (ll[1]-ul[1])**2 + (ll[2]-ul[2])**2)
    foot_len = math.sqrt((ft[0]-ll[0])**2 + (ft[1]-ll[1])**2 + (ft[2]-ll[2])**2)
    return upper_len, lower_len, foot_len


def _knee_dir(prefix: str) -> tuple[float, float, float]:
    return (-0.1, 0.0, 1.0) if prefix == "Left" else (0.1, 0.0, 1.0)


def _ik_swing_pose(
    rest_pose: dict[str, tuple[float, float, float]],
    phase: float,
    swing_amp: float = 0.35,
    hip_bob_amp: float = 0.025,
    hip_sway_amp: float = 0.03,
    arm_swing_amp: float = 0.25,
    stance_fraction: float = 0.6,
) -> dict[str, tuple[float, float, float]]:
    """Generate a single walk/run frame with IK foot locking."""
    frame = dict(rest_pose)
    leg_phase_offset: dict[str, float] = {"Left": 0.0, "Right": math.pi}
    arm_phase_offset: dict[str, float] = {"Left": math.pi, "Right": 0.0}

    hips_rest = rest_pose.get("Hips", (0.0, 0.0, 0.0))

    h_bob = hip_bob_amp * math.sin(phase)
    h_sway = hip_sway_amp * math.sin(2.0 * phase)
    frame["Hips"] = (hips_rest[0], hips_rest[1] + h_bob, hips_rest[2] + h_sway)
    hip_pos = frame["Hips"]

    for name, amp in (("Spine", 0.5), ("Chest", 0.3), ("Neck", 0.2), ("Head", 0.15)):
        if name in frame:
            rx, ry, rz = rest_pose.get(name, (0.0, 0.0, 0.0))
            frame[name] = (rx, ry + h_bob * amp, rz + h_sway * amp * 0.3)

    for prefix in ("Left", "Right"):
        leg_phase = phase + leg_phase_offset[prefix]
        heel_strike_phase = math.pi / 2.0
        gait_t = ((leg_phase - heel_strike_phase) % (2.0 * math.pi)) / (2.0 * math.pi)

        ul_name = f"{prefix}UpperLeg"
        ll_name = f"{prefix}LowerLeg"
        ft_name = f"{prefix}Foot"
        if ul_name not in frame or ll_name not in frame:
            continue

        upper_len, lower_len, _ = _compute_leg_lengths(rest_pose, prefix)

        if gait_t < stance_fraction:
            stance_t = gait_t / stance_fraction
            foot_z_rel = swing_amp * (1.0 - 2.0 * stance_t) - h_sway
            foot_y_rel = 0.0
        else:
            swing_t = (gait_t - stance_fraction) / (1.0 - stance_fraction)
            smooth = swing_t * swing_t * (3.0 - 2.0 * swing_t)
            foot_z_rel = -swing_amp + smooth * 2.0 * swing_amp
            foot_y_rel = math.sin(swing_t * math.pi) * 0.05

        foot_target = (hip_pos[0], hip_pos[1] + foot_y_rel, hip_pos[2] + foot_z_rel)
        knee_pos, ankle_pos = _two_bone_ik(
            hip_pos, foot_target, upper_len, lower_len, _knee_dir(prefix),
        )
        frame[ul_name] = knee_pos
        frame[ll_name] = ankle_pos
        if ft_name in frame:
            rx, ry, rz = rest_pose[ft_name]
            frame[ft_name] = (rx, ry + foot_y_rel, rz + foot_z_rel * 0.6)

    for prefix in ("Left", "Right"):
        arm_phase = phase + arm_phase_offset[prefix]
        arm_z = arm_swing_amp * math.sin(arm_phase)
        for bone, mult in (
            (f"{prefix}Shoulder", 0.3),
            (f"{prefix}UpperArm", 1.0),
            (f"{prefix}LowerArm", 1.3),
            (f"{prefix}Hand", 1.5),
        ):
            if bone in frame:
                rx, ry, rz = rest_pose[bone]
                frame[bone] = (rx, ry, rz + arm_z * mult)

    return frame


def build_walk_clip(
    rest_pose: dict[str, tuple[float, float, float]],
    num_frames: int = 30,
    fps: float = 30.0,
) -> AnimationClip:
    clip: AnimationClip = []
    bl = compute_bone_lengths_map(rest_pose)
    hip_rest = rest_pose.get("Hips", (0.0, 0.0, 0.0))

    for t in range(num_frames + 1):
        phase = 2.0 * math.pi * t / float(num_frames)
        frame = dict(rest_pose)

        h_bob = 0.003 * math.sin(2.0 * phase)
        h_sway = 0.006 * math.sin(phase)
        frame["Hips"] = (hip_rest[0], hip_rest[1] + h_bob, hip_rest[2] + h_sway * 0.3)
        hip_pos = frame["Hips"]

        for name, amp in (("Spine", 0.4), ("Chest", 0.3), ("Neck", 0.15), ("Head", 0.1)):
            if name in frame:
                rx, ry, rz = rest_pose[name]
                frame[name] = (rx, ry + h_bob * amp, rz + h_sway * amp * 0.5)

        for prefix in ("Left", "Right"):
            leg_phase = phase + (0.0 if prefix == "Left" else math.pi)
            swing_z = 0.020 * math.sin(leg_phase)
            lift_y = 0.010 * max(0.0, math.sin(leg_phase))

            for bn, mult in ((f"{prefix}UpperLeg", 1.0), (f"{prefix}LowerLeg", 0.5), (f"{prefix}Foot", 0.5)):
                if bn in frame:
                    rx, ry, rz = rest_pose[bn]
                    frame[bn] = (rx, ry + lift_y * mult, rz + swing_z * mult)

        for prefix, sign in (("Left", 1), ("Right", -1)):
            arm_phase = phase + (math.pi if prefix == "Left" else 0.0)
            sh = f"{prefix}Shoulder"
            ua = f"{prefix}UpperArm"
            la = f"{prefix}LowerArm"
            ha = f"{prefix}Hand"

            ua_len = bl.get(ua, 0.25)
            la_len = bl.get(la, 0.25)

            swing_angle = 0.08 * math.sin(arm_phase)

            dz = math.sin(swing_angle) * 0.5
            norm = math.sqrt(1.0 + dz * dz)
            dy = -1.0 / norm
            dz /= norm

            frame[ua] = (
                frame[sh][0] + 0.0 * ua_len,
                frame[sh][1] + dy * ua_len,
                frame[sh][2] + dz * ua_len,
            )

            dz2 = math.sin(swing_angle) * 0.8
            norm2 = math.sqrt(1.0 + dz2 * dz2)
            dy2 = -1.0 / norm2
            dz2 /= norm2

            # Add slight lateral offset to lower arm so bone direction ≠ upper arm direction
            # UpperArm direction is purely vertical+swing, lower arm adds an elbow bend
            elbow_x = -sign * 0.015 * la_len

            frame[la] = (
                frame[ua][0] + elbow_x,
                frame[ua][1] + dy2 * la_len,
                frame[ua][2] + dz2 * la_len,
            )

            if ha in frame:
                ha_len = bl.get(ha, 0.05)
                if ha_len < 1e-8:
                    ha_len = 0.05
                # Hand uses a different ratio (smaller lateral component) so direction differs from
                # both UpperArm (which has 0 lateral) and LowerArm (which has stronger lateral)
                hand_x = -sign * 0.005 * ha_len
                frame[ha] = (
                    frame[la][0] + hand_x,
                    frame[la][1] + dy2 * ha_len,
                    frame[la][2] + dz2 * ha_len,
                )

        clip.append(frame)
    return clip


def build_run_clip(
    rest_pose: dict[str, tuple[float, float, float]],
    num_frames: int = 20,
    fps: float = 30.0,
) -> AnimationClip:
    clip: AnimationClip = []
    for t in range(num_frames + 1):
        phase = 2.0 * math.pi * t / float(num_frames)
        frame = dict(rest_pose)
        h_sway = 0.012 * math.sin(phase)
        h_bob = 0.008 * math.sin(2.0 * phase)
        frame["Hips"] = (rest_pose["Hips"][0], rest_pose["Hips"][1] + h_bob, rest_pose["Hips"][2] + h_sway)
        for name, amp in (("Spine", 0.4), ("Chest", 0.3), ("Neck", 0.15), ("Head", 0.1)):
            if name in frame:
                rx, ry, rz = rest_pose[name]
                frame[name] = (rx, ry + h_bob * amp, rz - h_sway * amp * 0.5)
        for prefix in ("Left", "Right"):
            leg_phase = phase + (0.0 if prefix == "Left" else math.pi)
            foot_z = 0.025 * math.sin(leg_phase)
            foot_y = 0.01 * abs(math.sin(leg_phase))
            for bn, mult in ((f"{prefix}UpperLeg", 0.4), (f"{prefix}LowerLeg", 0.6), (f"{prefix}Foot", 0.6)):
                if bn in frame:
                    rx, ry, rz = rest_pose[bn]
                    frame[bn] = (rx, ry + foot_y * mult, rz + foot_z)
            arm_z = 0.025 * math.sin(phase + (math.pi if prefix == "Left" else 0.0))
            for bn, mult in ((f"{prefix}Shoulder", 0.3), (f"{prefix}UpperArm", 0.6), (f"{prefix}LowerArm", 0.6), (f"{prefix}Hand", 0.6)):
                if bn in frame:
                    rx, ry, rz = rest_pose[bn]
                    frame[bn] = (rx, ry, rz + arm_z * mult)
        clip.append(frame)
    return clip


BUILTIN_CLIPS: dict[str, Callable[..., AnimationClip]] = {
    "idle": build_idle_clip,
    "walk": build_walk_clip,
    "run": build_run_clip,
}
