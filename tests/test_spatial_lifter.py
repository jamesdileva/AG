import pytest
import math
from rigging_engine.spatial_lifter import (
    lift_to_3d,
    apply_symmetry,
    compute_bone_lengths,
    compute_center_of_mass,
    LEFT_BONES,
    RIGHT_BONES,
    CENTER_BONES,
    LEFT_TO_RIGHT,
)
from rigging_engine.config import MECANIM_BONES


@pytest.fixture
def sample_2d_data():
    front = {}
    side = {}
    for bone in MECANIM_BONES:
        front[bone] = (0.5, 0.5)
        side[bone] = (0.5, 0.5)
    front["Head"] = (0.5, 0.15)
    side["Head"] = (0.5, 0.15)
    front["LeftShoulder"] = (0.4, 0.35)
    side["LeftShoulder"] = (0.5, 0.35)
    front["RightShoulder"] = (0.6, 0.35)
    side["RightShoulder"] = (0.5, 0.35)
    front["Hips"] = (0.5, 0.65)
    side["Hips"] = (0.5, 0.65)
    return front, side


class TestLiftTo3D:
    def test_center_bone_at_origin(self):
        front = {"Hips": (0.5, 0.5)}
        side = {"Hips": (0.5, 0.5)}
        result = lift_to_3d(front, side)
        x, y, z = result["Hips"]
        assert x == pytest.approx(0.0, abs=1e-6)
        assert y == pytest.approx(0.0, abs=1e-6)
        assert z == pytest.approx(0.0, abs=1e-6)

    def test_height_sync_averaging(self):
        front = {"Head": (0.5, 0.1)}
        side = {"Head": (0.5, 0.2)}
        result = lift_to_3d(front, side)
        _, y, _ = result["Head"]
        expected_y = (0.5 - (0.1 + 0.2) / 2.0) * 2.0
        assert y == pytest.approx(expected_y, abs=1e-6)

    def test_x_from_front(self):
        front = {"LeftShoulder": (0.4, 0.5)}
        side = {"LeftShoulder": (0.5, 0.5)}
        result = lift_to_3d(front, side)
        x, _, _ = result["LeftShoulder"]
        assert x == pytest.approx(-0.2, abs=1e-6)

    def test_z_from_side(self):
        front = {"Hips": (0.5, 0.5)}
        side = {"Hips": (0.55, 0.5)}
        result = lift_to_3d(front, side)
        _, _, z = result["Hips"]
        assert z == pytest.approx(0.1, abs=1e-6)

    def test_all_mecanim_bones_present(self, sample_2d_data):
        front, side = sample_2d_data
        result = lift_to_3d(front, side)
        for bone in MECANIM_BONES:
            assert bone in result, f"Missing bone: {bone}"

    def test_y_inversion(self):
        front = {"Head": (0.5, 0.1)}
        side = {"Head": (0.5, 0.1)}
        result = lift_to_3d(front, side)
        _, y, _ = result["Head"]
        assert y > 0, "Top of image should map to positive Y in 3D"

    def test_side_none_uses_front(self):
        front = {"Hips": (0.5, 0.5)}
        result = lift_to_3d(front, None)
        assert "Hips" in result

    def test_user_adjustments_3d(self):
        front = {"Hips": (0.5, 0.5)}
        side = {"Hips": (0.5, 0.5)}
        adjustments = {"Hips": (0.1, 0.2, 0.3)}
        result = lift_to_3d(front, side, user_adjustments_3d=adjustments)
        assert result["Hips"] == (0.1, 0.2, 0.3)

    def test_missing_bone_graceful(self):
        front = {}
        side = {}
        result = lift_to_3d(front, side)
        assert result == {}

    def test_metric_range_center(self):
        front = {"Hips": (0.5, 0.5)}
        side = {"Hips": (0.5, 0.5)}
        result = lift_to_3d(front, side)
        for val in result["Hips"]:
            assert -1.0 <= val <= 1.0

    def test_metric_range_extreme(self):
        front = {"LeftHand": (0.0, 1.0)}
        side = {"LeftHand": (0.0, 1.0)}
        result = lift_to_3d(front, side)
        x, y, z = result["LeftHand"]
        assert x == pytest.approx(-1.0, abs=1e-6)
        assert y == pytest.approx(-1.0, abs=1e-6)
        assert z == pytest.approx(-1.0, abs=1e-6)


class TestApplySymmetry:
    def test_mirror_left_to_right(self):
        points = {
            "Hips": (0.0, 0.0, 0.0),
            "LeftShoulder": (0.3, 0.4, 0.1),
            "RightShoulder": (-0.35, 0.39, 0.09),
        }
        result = apply_symmetry(points, primary_side="left")
        assert result["RightShoulder"] == (-0.3, 0.4, 0.1)

    def test_force_symmetry_overwrites_right(self):
        points = {
            "LeftShoulder": (0.3, 0.4, 0.1),
            "RightShoulder": (-0.35, 0.39, 0.09),
        }
        result = apply_symmetry(points, primary_side="left")
        assert result["RightShoulder"] == (-0.3, 0.4, 0.1)

    def test_mirror_all_left_bones(self, sample_2d_data):
        front, side = sample_2d_data
        points = lift_to_3d(front, side)
        non_mirrored = {k: v for k, v in points.items() if k in LEFT_BONES or k in CENTER_BONES}
        result = apply_symmetry(non_mirrored, primary_side="left")
        for left_bone, right_bone in LEFT_TO_RIGHT.items():
            if left_bone in non_mirrored:
                assert right_bone in result
                lx, ly, lz = non_mirrored[left_bone]
                rx, ry, rz = result[right_bone]
                assert rx == pytest.approx(-lx, abs=1e-6)
                assert ry == pytest.approx(ly, abs=1e-6)
                assert rz == pytest.approx(lz, abs=1e-6)

    def test_mirror_right_to_left(self):
        points = {
            "Hips": (0.0, 0.0, 0.0),
            "RightShoulder": (-0.3, 0.4, 0.1),
        }
        result = apply_symmetry(points, primary_side="right")
        assert result["LeftShoulder"] == (0.3, 0.4, 0.1)

    def test_all_right_bones_generated(self):
        left_points = {}
        for bone in MECANIM_BONES:
            if bone in LEFT_BONES:
                left_points[bone] = (0.2, 0.5, 0.0)
            elif bone in CENTER_BONES:
                left_points[bone] = (0.0, 0.5, 0.0)
        result = apply_symmetry(left_points, primary_side="left")
        for right_bone in RIGHT_BONES:
            assert right_bone in result

    def test_center_bones_unchanged(self):
        points = {
            "Hips": (0.0, 0.0, 0.0),
            "LeftShoulder": (0.3, 0.4, 0.1),
        }
        result = apply_symmetry(points, primary_side="left")
        assert result["Hips"] == (0.0, 0.0, 0.0)

    def test_symmetry_disabled(self):
        points = {
            "LeftShoulder": (0.3, 0.4, 0.1),
            "RightShoulder": (-0.35, 0.39, 0.09),
        }
        result = apply_symmetry(points, primary_side="left", enabled=False)
        assert result["RightShoulder"] == (-0.35, 0.39, 0.09)


class TestComputeBoneLengths:
    def test_known_length(self, sample_2d_data):
        front, side = sample_2d_data
        points = lift_to_3d(front, side)
        lengths = compute_bone_lengths(points)
        assert isinstance(lengths, dict)
        assert len(lengths) > 0
        for key, val in lengths.items():
            assert val >= 0.0

    def test_empty_input(self):
        lengths = compute_bone_lengths({})
        assert lengths == {}

    def test_vertical_length(self):
        points = {
            "Hips": (0.0, 0.0, 0.0),
            "Spine": (0.0, 0.3, 0.0),
        }
        lengths = compute_bone_lengths(points)
        assert lengths["Hips→Spine"] == pytest.approx(0.3, abs=1e-6)


class TestCenterOfMass:
    def test_single_point(self):
        com = compute_center_of_mass({"Hips": (0.1, 0.2, 0.3)})
        assert com == (0.1, 0.2, 0.3)

    def test_multiple_points(self):
        points = {
            "A": (1.0, 2.0, 3.0),
            "B": (3.0, 4.0, 5.0),
        }
        com = compute_center_of_mass(points)
        assert com == (2.0, 3.0, 4.0)

    def test_empty(self):
        com = compute_center_of_mass({})
        assert com == (0.0, 0.0, 0.0)
