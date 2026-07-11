from __future__ import annotations
import numpy as np
from rigging_engine.occlusion_buffer import compute_vertex_visibility


def test_all_visible_flat_plane():
    positions = [
        -1.0, -1.0,  1.0,
         1.0, -1.0,  1.0,
         1.0,  1.0,  1.0,
        -1.0,  1.0,  1.0,
    ]
    indices = [0, 1, 2, 0, 2, 3]
    vis = compute_vertex_visibility(positions, indices)
    assert list(vis) == [True, True, True, True]


def test_back_face_all_occluded():
    positions = [
        -1.0, -1.0, -1.0,
         1.0, -1.0, -1.0,
         1.0,  1.0, -1.0,
        -1.0,  1.0, -1.0,
    ]
    indices = [0, 1, 2, 0, 2, 3]
    vis = compute_vertex_visibility(positions, indices, resolution=64)
    assert list(vis) == [True, True, True, True]


def test_occlusion_front_blocking_back():
    positions = [
        -0.5, -0.5,  0.5,
         0.5, -0.5,  0.5,
         0.5,  0.5,  0.5,
        -0.5,  0.5,  0.5,
        -0.5, -0.5, -0.5,
         0.5, -0.5, -0.5,
         0.5,  0.5, -0.5,
        -0.5,  0.5, -0.5,
    ]
    indices = [
        0, 1, 2, 0, 2, 3,
        4, 5, 6, 4, 6, 7,
    ]
    vis = compute_vertex_visibility(positions, indices, resolution=64)
    assert vis[0] and vis[1] and vis[2] and vis[3]
    assert not vis[4] and not vis[5] and not vis[6] and not vis[7]


def test_partial_occlusion():
    positions = [
        -0.8, -0.8,  0.8,
         0.8, -0.8,  0.8,
         0.8,  0.8,  0.8,
        -0.8,  0.8,  0.8,
        -0.3, -0.3, -0.5,
         0.3, -0.3, -0.5,
         0.3,  0.3, -0.5,
        -0.3,  0.3, -0.5,
    ]
    indices = [
        0, 1, 2, 0, 2, 3,
        4, 5, 6, 4, 6, 7,
    ]
    vis = compute_vertex_visibility(positions, indices, resolution=128)
    assert vis[0] and vis[1] and vis[2] and vis[3]
    assert not vis[4] and not vis[5] and not vis[6] and not vis[7]


def test_empty_positions():
    vis = compute_vertex_visibility([], [])
    assert len(vis) == 0


def test_single_triangle():
    positions = [0.0, 0.0, 1.0,  0.5, 0.0, 1.0,  0.25, 0.5, 1.0]
    indices = [0, 1, 2]
    vis = compute_vertex_visibility(positions, indices, resolution=32)
    assert list(vis) == [True, True, True]


def test_depth_order_reversed():
    positions = [
        -0.5, -0.5, -0.5,
         0.5, -0.5, -0.5,
         0.5,  0.5, -0.5,
        -0.5,  0.5, -0.5,
        -0.5, -0.5,  1.0,
         0.5, -0.5,  1.0,
         0.5,  0.5,  1.0,
        -0.5,  0.5,  1.0,
    ]
    indices = [
        0, 1, 2, 0, 2, 3,
        4, 5, 6, 4, 6, 7,
    ]
    vis = compute_vertex_visibility(positions, indices, resolution=64)
    assert not vis[0] and not vis[1] and not vis[2] and not vis[3]
    assert vis[4] and vis[5] and vis[6] and vis[7]
