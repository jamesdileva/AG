from __future__ import annotations
import io
import os
import tarfile
from pathlib import Path

from .unity_meta import _generate_guid, write_meta_file, write_prefab_meta_file, write_controller_meta_file, read_guid_from_meta
from .unity_prefab import write_prefab_file, PREFAB_TEMPLATE
from .unity_controller import write_controller_file, compute_controller_file_id
from .unity_material import add_materials_to_package


def build_unitypackage(
    glb_path: str | Path,
    output_path: str | Path | None = None,
    asset_folder: str = "Assets/MyCharacter",
    clip_names: list[str] | None = None,
    materials: list[dict] | None = None,
) -> str:
    glb_path = str(glb_path)
    if output_path is None:
        output_path = glb_path.rsplit(".", 1)[0] + ".unitypackage"
    output_path = str(output_path)

    meta_path = write_meta_file(glb_path, clip_names=clip_names)
    controller_path = write_controller_file(glb_path, clip_names=clip_names)
    controller_meta_path = write_controller_meta_file(controller_path)
    controller_guid = read_guid_from_meta(controller_meta_path)
    controller_fileid = compute_controller_file_id()

    prefab_path = write_prefab_file(
        glb_path,
        controller_guid=controller_guid,
        controller_fileid=controller_fileid,
    )
    prefab_meta_path = write_prefab_meta_file(prefab_path)

    glb_guid = read_guid_from_meta(meta_path)
    prefab_guid = read_guid_from_meta(prefab_meta_path)

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        _add_to_tar(tar, glb_guid, "asset", glb_path, "rb")
        _add_to_tar(tar, glb_guid, "asset.meta", meta_path, "r")
        _add_to_tar(tar, glb_guid, "pathname", None, None,
                    content=os.path.join(asset_folder, os.path.basename(glb_path)))

        _add_to_tar(tar, prefab_guid, "asset", prefab_path, "r")
        _add_to_tar(tar, prefab_guid, "asset.meta", prefab_meta_path, "r")
        _add_to_tar(tar, prefab_guid, "pathname", None, None,
                    content=os.path.join(asset_folder, os.path.basename(prefab_path)))

        _add_to_tar(tar, controller_guid, "asset", controller_path, "r")
        _add_to_tar(tar, controller_guid, "asset.meta", controller_meta_path, "r")
        _add_to_tar(tar, controller_guid, "pathname", None, None,
                    content=os.path.join(asset_folder, os.path.basename(controller_path)))

        if materials:
            add_materials_to_package(tar, asset_folder, materials)

    with open(output_path, "wb") as f:
        f.write(buf.getvalue())

    return output_path


def _add_to_tar(
    tar: tarfile.TarFile,
    guid: str,
    entry_name: str,
    file_path: str | None,
    mode: str | None,
    content: str | None = None,
) -> None:
    arcname = f"{guid}/{entry_name}"
    if file_path is not None and mode is not None:
        tar.add(file_path, arcname=arcname)
    elif content is not None:
        data = content.encode("utf-8")
        info = tarfile.TarInfo(name=arcname)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
