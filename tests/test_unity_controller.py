from __future__ import annotations
from rigging_engine.unity_controller import (
    build_controller_yaml,
    write_controller_file,
    compute_clip_file_id,
    compute_controller_file_id,
    compute_state_machine_file_id,
    compute_layer_file_id,
    compute_state_file_id,
    compute_transition_file_id,
)


def test_compute_clip_file_id_deterministic():
    fid1 = compute_clip_file_id("idle")
    fid2 = compute_clip_file_id("idle")
    assert fid1 == fid2
    assert isinstance(fid1, int)
    assert fid1 > 0


def test_compute_clip_file_id_different():
    idle_id = compute_clip_file_id("idle")
    walk_id = compute_clip_file_id("walk")
    assert idle_id != walk_id


def test_compute_controller_file_id():
    fid = compute_controller_file_id()
    assert fid == 91000000


def test_compute_state_machine_file_id():
    fid = compute_state_machine_file_id()
    assert fid == 110700000


def test_compute_layer_file_id():
    fid = compute_layer_file_id()
    assert fid == 110700001


def test_compute_state_file_id():
    fid1 = compute_state_file_id("idle")
    fid2 = compute_state_file_id("idle")
    assert fid1 == fid2
    assert 110200000 <= fid1 < 111200000


def test_compute_transition_file_id():
    fid1 = compute_transition_file_id("idle", "walk")
    fid2 = compute_transition_file_id("idle", "walk")
    assert fid1 == fid2
    assert 110100000 <= fid1 < 111100000


def test_build_controller_yaml_basic():
    yaml = build_controller_yaml(
        clip_names=["idle"],
        controller_name="TestController",
        clip_guid="abcdef1234567890abcdef1234567890",
    )
    assert "%YAML 1.1" in yaml
    assert "AnimatorController" in yaml
    assert "TestController" in yaml
    assert "idle" in yaml
    assert "abcdef1234567890abcdef1234567890" in yaml
    assert "91000000" in yaml


def test_build_controller_yaml_multiple_clips():
    yaml = build_controller_yaml(
        clip_names=["idle", "walk", "run"],
        controller_name="CharacterController",
    )
    assert "idle" in yaml
    assert "walk" in yaml
    assert "run" in yaml
    assert "Speed" in yaml
    assert "AnimatorState" in yaml
    assert "AnimatorStateTransition" in yaml
    assert "AnimatorStateMachine" in yaml
    assert "AnimatorControllerLayer" in yaml
    assert "m_Motion" in yaml


def test_build_controller_yaml_empty_clips_fallback():
    yaml = build_controller_yaml(
        clip_names=[],
        controller_name="Fallback",
    )
    assert "idle" in yaml
    assert "walk" in yaml
    assert "run" in yaml


def test_build_controller_yaml_contains_transition_conditions():
    yaml = build_controller_yaml(
        clip_names=["idle", "walk"],
        controller_name="Test",
    )
    assert "m_Conditions" in yaml
    assert "Speed" in yaml
    assert "m_DstState" in yaml


def test_write_controller_file(tmp_path):
    glb_path = tmp_path / "test_anim.glb"
    glb_path.write_text("dummy")
    meta_path = str(glb_path) + ".meta"
    with open(meta_path, "w") as f:
        f.write("guid: abcdef1234567890abcdef1234567890\n")

    result = write_controller_file(str(glb_path), clip_names=["idle", "walk"])
    assert result.endswith(".controller")
    assert "controller" in result

    with open(result) as f:
        content = f.read()
    assert "idle" in content
    assert "walk" in content
    assert "AnimatorController" in content
    assert "abcdef1234567890abcdef1234567890" in content


def test_write_controller_file_skips_existing(tmp_path):
    glb_path = tmp_path / "test_anim.glb"
    glb_path.write_text("dummy")
    controller_path = str(glb_path).rsplit(".", 1)[0] + ".controller"
    with open(controller_path, "w") as f:
        f.write("existing")

    result = write_controller_file(str(glb_path), clip_names=["idle"])
    assert result == controller_path
    with open(result) as f:
        assert f.read() == "existing"
