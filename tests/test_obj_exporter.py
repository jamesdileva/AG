from __future__ import annotations
import os
from rigging_engine.obj_exporter import export_obj_file, export_static_mesh


def _sample_mesh():
    return {
        "vertices": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "normals": [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        "indices": [0, 1, 2],
    }


def test_export_obj_file(tmp_path):
    mesh = _sample_mesh()
    out = os.path.join(tmp_path, "test.obj")
    result = export_obj_file(mesh["vertices"], mesh["normals"], mesh["indices"], out)
    assert os.path.exists(result)
    with open(result) as f:
        content = f.read()
    assert "v " in content
    assert "f " in content
    assert "vn " in content


def test_export_obj_adds_extension(tmp_path):
    mesh = _sample_mesh()
    out = os.path.join(tmp_path, "test")
    result = export_obj_file(mesh["vertices"], mesh["normals"], mesh["indices"], out)
    assert result.endswith(".obj")


def test_export_static_mesh(tmp_path):
    mesh = _sample_mesh()
    out = os.path.join(tmp_path, "test_static.obj")
    result = export_static_mesh(mesh, out)
    assert os.path.exists(result)


def test_obj_triangle_indices():
    mesh = _sample_mesh()
    out = os.path.join(os.environ.get("TEMP", "/tmp"), "_test_obj_indices.obj")
    export_obj_file(mesh["vertices"], mesh["normals"], mesh["indices"], out)
    with open(out) as f:
        content = f.read()
    assert "f 1//1 3//3 2//2" in content
    os.remove(out)
