# Role: Senior Python & Graphics Engineer
# Task: Build an Automated 2D-to-3D Skeleton Extraction Pipeline (MVP)

You are tasked with writing a self-contained Python script or FastAPI backend that processes a 2D character turnaround sheet (Front/Side views) and exports a functional, symmetrical 3D skeleton (.gltf or .fbx) mapped explicitly to the Unity Mecanim Humanoid standard.

---

## 1. TECHNICAL INPUT / OUTPUT SPECIFICATION

- INPUT: 
  - `front_view`: Image path/buffer (.png or .jpg). A clean, orthographic front-facing humanoid character.
  - `side_view`: Image path/buffer (.png or .jpg). A clean, orthographic profile side-facing character.
  - NOTE: The script must assume these images are already split or cropped to the same height scale.

- OUTPUT:
  - A valid `.gltf` 2.0 or binary `.fbx` file containing an armature/skeleton hierarchy.
  - The skeleton must use native bone-parenting relationships.
  - Scale: Metric system (1 unit = 1 meter).
  - Orientation: Z-Up or Y-Up explicitly defined for native Blender/Unity compatibility.

---

## 2. DETAILED PIPELINE ARCHITECTURE

### Phase 1: 2D Keypoint Extraction
Using an open-source framework (e.g., MediaPipe Pose or YOLOv8-Pose), extract the standard humanoid landmark coordinates independently from both frames.
- Front Matrix: Extract elements to array `F_coords = [(x_0, y_0), ... (x_n, y_n)]` normalized between 0.0 and 1.0.
- Side Matrix: Extract elements to array `S_coords = [(z_0, y_0), ... (z_n, y_n)]` normalized between 0.0 and 1.0.

### Phase 2: 3D Spatial Lifting & Calibration Logic
For each tracked joint, merge the coordinate arrays into a unified 3D vector tuple: `(X, Y, Z)`. Apply the following math operations to handle artist imperfections:

1. Height Synchronization (Y-Axis Alignment):
   Because hand-drawn assets rarely align perfectly across views, calculate the true vertical position by averaging the heights across both views:
   Y_final = (Y_front + Y_side) / 2

2. Center Calibration:
   Normalize coordinates around the origin (0, 0, 0) by mapping the 0.0 - 1.0 bounds to a relative coordinate system:
   X = (X_front - 0.5) * 2
   Y = (0.5 - Y_final) * 2  # Invert Y to flip standard image coordinate space to 3D space
   Z = (Z_side - 0.5) * 2

3. Enforced Left/Right Symmetry:
   To prevent asymmetrical tracking jitter, calculate the absolute 3D position of the primary left-side joints (Hips, Shoulders, Arms, Legs). For the corresponding right-side joints, mirror the data across the X-axis:
   X_right = -X_left
   Y_right = Y_left
   Z_right = Z_left

---

## 3. RIG HIERARCHY & NAMING CONVENTION

The generated output asset must map its bone tree structure exactly to Unity's Mecanim expectations. Implement the following structural tree graph:

Hips (Root World Object)
├── Spine
│   └── Chest
│       ├── Neck
│       │   └── Head
│       ├── LeftShoulder
│       │   └── LeftUpperArm
│       │       └── LeftLowerArm
│       │           └── LeftHand
│       └── RightShoulder
│           └── RightUpperArm
│               └── RightLowerArm
│                   └── RightHand
├── LeftUpperLeg
│   └── LeftLowerLeg
│       └── LeftFoot
└── RightUpperLeg
    └── RightLowerLeg
        └── RightFoot

---

## 4. SYSTEM ERROR HANDLING & FALLBACKS

- NO LANDMARKS FOUND: If the vision framework fails to register keypoints in either view due to stylized artwork limitations, catch the exception, log the failing frame, and return a clean JSON payload mapping default standard human proportions as a fallback template.
- INTERACTIVE TWEAK HOOK: Structure the processing function to accept an optional dictionary payload of `user_adjusted_joints`. If this dictionary is passed, override the computed AI keypoints with these manual coordinates before running the 3D serialization step.

---

## 5. EXPECTED CODE GENERATION STEPS

1. Implement `extract_2d_landmarks(image_path)` handling OpenCV conversions.
2. Implement `lift_to_3d(front_data, side_data)` containing the math equations, calibration, and symmetry logic.
3. Implement `build_gltf_hierarchy(points_3d)` using libraries like `gltflib`, `trimesh`, or native python file-writing packages to serialize the named bone nodes.
4. Provide a simple command-line execution entry point (`if __name__ == '__main__':`) to test the system with mock images.