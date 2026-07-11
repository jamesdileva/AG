MECANIM_BONES = [
    "Hips", "Spine", "Chest",
    "Neck", "Head",
    "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
    "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
    "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
    "RightUpperLeg", "RightLowerLeg", "RightFoot",
]

TWIST_BONES = [
    "LeftUpperArmTwist", "RightUpperArmTwist",
    "LeftUpperLegTwist", "RightUpperLegTwist",
]

MEDIAPIPE_LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

YOLO_KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

DEFAULT_HUMAN_PROPORTIONS = {
    "Hips": (0.0, 0.0, 0.0),
    "Spine": (0.0, 0.2, 0.0),
    "Chest": (0.0, 0.35, 0.0),
    "Neck": (0.0, 0.48, 0.0),
    "Head": (0.0, 0.58, 0.0),
    "LeftShoulder": (0.15, 0.38, 0.0),
    "LeftUpperArm": (0.15, 0.28, 0.0),
    "LeftLowerArm": (0.15, 0.15, 0.0),
    "LeftHand": (0.15, 0.05, 0.0),
    "RightShoulder": (-0.15, 0.38, 0.0),
    "RightUpperArm": (-0.15, 0.28, 0.0),
    "RightLowerArm": (-0.15, 0.15, 0.0),
    "RightHand": (-0.15, 0.05, 0.0),
    "LeftUpperLeg": (0.08, -0.1, 0.0),
    "LeftLowerLeg": (0.08, -0.4, 0.0),
    "LeftFoot": (0.08, -0.55, 0.0),
    "RightUpperLeg": (-0.08, -0.1, 0.0),
    "RightLowerLeg": (-0.08, -0.4, 0.0),
    "RightFoot": (-0.08, -0.55, 0.0),
}
