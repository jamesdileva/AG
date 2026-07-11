from __future__ import annotations
import os
from rigging_engine.viewer import SceneData, load_glb


def test_scene_parse():
    path = "poses/unity/viewer_test.glb"
    if not os.path.exists(path):
        return
    gltf, bin_data = load_glb(path)
    scene = SceneData(gltf, bin_data)
    assert len(scene.mesh_groups) > 0
    mg = scene.mesh_groups[0]
    assert mg.positions.shape[0] > 0
    assert len(mg.indices) > 0
    assert len(scene.skin_joint_nodes) == 19
    scene._update_group_skin(mg, 0)
    assert mg.flat_positions.shape[0] > 0


def test_scene_parse_multiframe():
    path = "poses/unity/viewer_multiframe.glb"
    if not os.path.exists(path):
        return
    gltf, bin_data = load_glb(path)
    scene = SceneData(gltf, bin_data)
    assert len(scene.anim_times) >= 2
    for fi in range(len(scene.anim_times)):
        for mg in scene.mesh_groups:
            scene._update_group_skin(mg, fi)
            assert mg.flat_positions.shape[0] > 0
