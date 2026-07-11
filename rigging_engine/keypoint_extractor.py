import logging
from typing import Any
import numpy as np

from .config import (
    MEDIAPIPE_LANDMARK_NAMES,
    YOLO_KEYPOINT_NAMES,
    DEFAULT_HUMAN_PROPORTIONS,
    MECANIM_BONES,
)

logger = logging.getLogger(__name__)

MediaPipeLandmark = Any
MediaPipePose = Any

_mediapipe_detector = None


def _get_mediapipe_detector():
    global _mediapipe_detector
    if _mediapipe_detector is not None:
        return _mediapipe_detector
    try:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        model_path = _get_mediapipe_model_path()
        if model_path is None:
            return None
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
        )
        _mediapipe_detector = vision.PoseLandmarker.create_from_options(options)
        return _mediapipe_detector
    except Exception as e:
        logger.warning("MediaPipe detector init failed: %s", e)
        return None


def _try_mediapipe(image: np.ndarray) -> list[tuple[int, float, float, float]] | None:
    try:
        import mediapipe as mp
        detector = _get_mediapipe_detector()
        if detector is None:
            return None
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        result = detector.detect(mp_image)
        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            return None
        landmarks = []
        for idx, lm in enumerate(result.pose_landmarks[0]):
            landmarks.append((idx, float(lm.x), float(lm.y), float(lm.visibility)))
        return landmarks
    except Exception as e:
        logger.warning("MediaPipe failed: %s", e)
        return None


def _get_mediapipe_model_path() -> str | None:
    import os
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "pose_landmarker_heavy.task"),
        os.path.join(os.path.expanduser("~"), "models", "pose_landmarker_heavy.task"),
    ]
    for p in candidates:
        resolved = os.path.abspath(p)
        if os.path.isfile(resolved):
            return resolved
    logger.warning(
        "MediaPipe model not found. Download to ~/models/pose_landmarker_heavy.task "
        "from https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
    )
    return None


def _try_yolo(image: np.ndarray) -> list[tuple[int, float, float, float]] | None:
    try:
        from ultralytics import YOLO

        model = YOLO("yolov8x-pose.pt")
        results = model(image, verbose=False)
        if not results or len(results) == 0:
            return None
        keypoints = results[0].keypoints
        if keypoints is None or len(keypoints.data) == 0:
            return None
        kp_data = keypoints.data[0].cpu().numpy()
        h, w = image.shape[:2]
        landmarks = []
        for idx, kp in enumerate(kp_data):
            x, y, conf = float(kp[0]), float(kp[1]), float(kp[2])
            if conf > 0.3:
                landmarks.append((idx, x / w, y / h, conf))
            else:
                landmarks.append((idx, 0.0, 0.0, conf))
        return landmarks
    except Exception as e:
        logger.warning("YOLO failed: %s", e)
        return None


def extract_2d_landmarks(
    image: np.ndarray,
    preferred: str = "mediapipe",
) -> dict[str, list[tuple[int, float, float, float]]]:
    result = None
    used_engine = None
    if preferred == "mediapipe":
        result = _try_mediapipe(image)
        if result is not None:
            used_engine = "mediapipe"
        else:
            result = _try_yolo(image)
            if result is not None:
                used_engine = "yolo"
    else:
        result = _try_yolo(image)
        if result is not None:
            used_engine = "yolo"
        else:
            result = _try_mediapipe(image)
            if result is not None:
                used_engine = "mediapipe"
    if result is None:
        logger.warning("Both vision engines failed. Using default fallback proportions.")
    return {
        "landmarks": result or [],
        "engine": used_engine or "fallback_defaults",
    }


def _mediapipe_to_mecanim(
    landmarks: list[tuple[int, float, float, float]],
) -> dict[str, tuple[float, float]]:
    lm = {lm_id: (x, y, conf) for lm_id, x, y, conf in landmarks}
    out: dict[str, tuple[float, float]] = {}

    def _safe(idx: int) -> tuple[float, float] | None:
        if idx in lm:
            return (lm[idx][0], lm[idx][1])
        return None

    left_hip = _safe(23)
    right_hip = _safe(24)
    left_shoulder = _safe(11)
    right_shoulder = _safe(12)
    left_elbow = _safe(13)
    right_elbow = _safe(14)
    left_wrist = _safe(15)
    right_wrist = _safe(16)
    left_knee = _safe(25)
    right_knee = _safe(26)
    left_ankle = _safe(27)
    right_ankle = _safe(28)
    nose = _safe(0)
    left_ear = _safe(7)
    right_ear = _safe(8)

    if left_hip and right_hip:
        out["Hips"] = ((left_hip[0] + right_hip[0]) / 2, (left_hip[1] + right_hip[1]) / 2)
    elif left_hip:
        out["Hips"] = left_hip
    elif right_hip:
        out["Hips"] = right_hip

    if left_shoulder and right_shoulder:
        mid_shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2
    elif left_shoulder:
        mid_shoulder_y = left_shoulder[1]
    elif right_shoulder:
        mid_shoulder_y = right_shoulder[1]
    else:
        mid_shoulder_y = 0.3

    if "Hips" in out:
        cx = out["Hips"][0]
        spine_y = out["Hips"][1] + (mid_shoulder_y - out["Hips"][1]) * 0.4
        chest_y = out["Hips"][1] + (mid_shoulder_y - out["Hips"][1]) * 0.65
        out["Spine"] = (cx, spine_y)
        out["Chest"] = (cx, chest_y)
    else:
        out["Spine"] = (0.5, 0.4)
        out["Chest"] = (0.5, 0.55)

    if left_shoulder:
        out["LeftShoulder"] = left_shoulder
        out["RightShoulder"] = (1.0 - left_shoulder[0], left_shoulder[1])
    elif right_shoulder:
        out["RightShoulder"] = right_shoulder
        out["LeftShoulder"] = (1.0 - right_shoulder[0], right_shoulder[1])
    else:
        out["LeftShoulder"] = (0.45, 0.38)
        out["RightShoulder"] = (0.55, 0.38)

    if left_elbow:
        out["LeftUpperArm"] = left_elbow
    if right_elbow:
        out["RightUpperArm"] = right_elbow
    if left_wrist:
        out["LeftLowerArm"] = left_wrist
        out["LeftHand"] = left_wrist
    if right_wrist:
        out["RightLowerArm"] = right_wrist
        out["RightHand"] = right_wrist

    if left_knee:
        out["LeftUpperLeg"] = left_knee
    if right_knee:
        out["RightUpperLeg"] = right_knee
    if left_ankle:
        out["LeftLowerLeg"] = left_ankle
        out["LeftFoot"] = left_ankle
    if right_ankle:
        out["RightLowerLeg"] = right_ankle
        out["RightFoot"] = right_ankle

    if nose:
        cx = out["Hips"][0] if "Hips" in out else nose[0]
        neck_y = nose[1] + 0.05
        head_y = nose[1] - 0.05
        out["Neck"] = (cx, neck_y)
        out["Head"] = (cx, head_y)

    return out


def _yolo_to_mecanim(
    landmarks: list[tuple[int, float, float, float]],
) -> dict[str, tuple[float, float]]:
    lm = {lm_id: (x, y, conf) for lm_id, x, y, conf in landmarks}
    out: dict[str, tuple[float, float]] = {}

    def _safe(idx: int) -> tuple[float, float] | None:
        if idx in lm:
            return (lm[idx][0], lm[idx][1])
        return None

    nose = _safe(0)
    left_shoulder = _safe(5)
    right_shoulder = _safe(6)
    left_elbow = _safe(7)
    right_elbow = _safe(8)
    left_wrist = _safe(9)
    right_wrist = _safe(10)
    left_hip = _safe(11)
    right_hip = _safe(12)
    left_knee = _safe(13)
    right_knee = _safe(14)
    left_ankle = _safe(15)
    right_ankle = _safe(16)

    if left_hip and right_hip:
        out["Hips"] = ((left_hip[0] + right_hip[0]) / 2, (left_hip[1] + right_hip[1]) / 2)
    elif left_hip:
        out["Hips"] = left_hip
    elif right_hip:
        out["Hips"] = right_hip

    if left_shoulder and right_shoulder:
        mid_shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2
    elif left_shoulder:
        mid_shoulder_y = left_shoulder[1]
    elif right_shoulder:
        mid_shoulder_y = right_shoulder[1]
    else:
        mid_shoulder_y = 0.3

    if "Hips" in out:
        cx = out["Hips"][0]
        spine_y = out["Hips"][1] + (mid_shoulder_y - out["Hips"][1]) * 0.4
        chest_y = out["Hips"][1] + (mid_shoulder_y - out["Hips"][1]) * 0.65
        out["Spine"] = (cx, spine_y)
        out["Chest"] = (cx, chest_y)
    else:
        out["Spine"] = (0.5, 0.4)
        out["Chest"] = (0.5, 0.55)

    if left_shoulder:
        out["LeftShoulder"] = left_shoulder
        out["RightShoulder"] = (1.0 - left_shoulder[0], left_shoulder[1])
    elif right_shoulder:
        out["RightShoulder"] = right_shoulder
        out["LeftShoulder"] = (1.0 - right_shoulder[0], right_shoulder[1])
    else:
        out["LeftShoulder"] = (0.45, 0.38)
        out["RightShoulder"] = (0.55, 0.38)

    if left_elbow:
        out["LeftUpperArm"] = left_elbow
    if right_elbow:
        out["RightUpperArm"] = right_elbow
    if left_wrist:
        out["LeftLowerArm"] = left_wrist
        out["LeftHand"] = left_wrist
    if right_wrist:
        out["RightLowerArm"] = right_wrist
        out["RightHand"] = right_wrist

    if left_knee:
        out["LeftUpperLeg"] = left_knee
    if right_knee:
        out["RightUpperLeg"] = right_knee
    if left_ankle:
        out["LeftLowerLeg"] = left_ankle
        out["LeftFoot"] = left_ankle
    if right_ankle:
        out["RightLowerLeg"] = right_ankle
        out["RightFoot"] = right_ankle

    if nose:
        cx = out["Hips"][0] if "Hips" in out else nose[0]
        neck_y = nose[1] + 0.05
        head_y = nose[1] - 0.05
        out["Neck"] = (cx, neck_y)
        out["Head"] = (cx, head_y)

    return out


def extract_mecanim_2d(
    front_image: np.ndarray,
    side_image: np.ndarray | None = None,
    preferred: str = "mediapipe",
    user_adjustments: dict[str, tuple[float, float]] | None = None,
) -> dict[str, dict[str, tuple[float, float]]]:
    front_result = extract_2d_landmarks(front_image, preferred=preferred)
    side_mecanim = None
    if side_image is not None:
        side_result = extract_2d_landmarks(side_image, preferred=preferred)
        if side_result["engine"] == "mediapipe":
            side_mecanim = _mediapipe_to_mecanim(side_result["landmarks"])
        elif side_result["engine"] == "yolo":
            side_mecanim = _yolo_to_mecanim(side_result["landmarks"])

    if front_result["engine"] == "mediapipe":
        front_mecanim = _mediapipe_to_mecanim(front_result["landmarks"])
    elif front_result["engine"] == "yolo":
        front_mecanim = _yolo_to_mecanim(front_result["landmarks"])
    else:
        front_mecanim = _get_fallback_2d()

    if front_result["engine"] == "fallback_defaults":
        front_mecanim = _get_fallback_2d()
        if side_mecanim is None:
            side_mecanim = _get_fallback_2d()

    if user_adjustments:
        for bone, coords in user_adjustments.items():
            if bone in front_mecanim:
                front_mecanim[bone] = coords
            if side_mecanim is not None and bone in side_mecanim:
                side_mecanim[bone] = coords

    return {
        "front": front_mecanim,
        "side": side_mecanim if side_mecanim else front_mecanim,
    }


def _get_fallback_2d() -> dict[str, tuple[float, float]]:
    fallback = {}
    for bone, (x, y, z) in DEFAULT_HUMAN_PROPORTIONS.items():
        fx = (x + 1.0) / 2.0
        fy = (1.0 - y) / 2.0
        fallback[bone] = (fx, fy)
    return fallback
