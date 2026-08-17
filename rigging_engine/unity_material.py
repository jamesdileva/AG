from __future__ import annotations
import io
import os
import tarfile
from typing import Any

from .unity_meta import _generate_guid, write_texture_meta_file

# Well-known Unity URP Lit shader GUID (Shader "Universal Render Pipeline/Lit").
URP_LIT_SHADER_GUID = "f5f1f6a38e13c8f4ea5f66c9aba2a2f1"
URP_LIT_SHADER_FILEID = 949654941


def make_urp_lit_material(
    name: str,
    albedo_path: str | None = None,
    normal_path: str | None = None,
    orm_path: str | None = None,
    base_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    metallic: float = 0.0,
    smoothness: float = 0.5,
    normal_strength: float = 1.0,
    emission_color: tuple[float, float, float] | None = None,
    emissive_intensity: float = 0.0,
    guid: str | None = None,
) -> tuple[str, str, str]:
    """Build a URP Lit ``.mat`` YAML + its ``.meta`` for a single material.

    Returns ``(mat_yaml, meta_yaml, guid)``. Texture inputs are referenced by
    their own asset GUID (resolved by the caller and passed via ``*_guid``-style
    lookups in ``add_materials_to_package``). Here we emit the texture slots as
    ``{fileID: 0}`` unless a guid is supplied through ``*_path`` being a tuple of
    (path, guid).
    """
    if guid is None:
        guid = _generate_guid()

    def tex_slot(ref):
        # ref is either None, a guid string, or a (path, guid) tuple.
        if isinstance(ref, tuple):
            g = ref[1]
        else:
            g = ref
        if g:
            return f"{{fileID: 2800000, guid: {g}, type: 3}}"
        return "{fileID: 0}"

    albedo_guid = tex_slot(albedo_path)
    normal_guid = tex_slot(normal_path)
    orm_guid = tex_slot(orm_path)

    r, g, b, a = (float(x) for x in base_color)
    er, eg, eb = (float(x) for x in (emission_color or (0.0, 0.0, 0.0)))
    emissive_on = 1 if (emission_color is not None and emissive_intensity > 0.0) else 0

    mat = f"""%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!21 &2100000
Material:
  serializedVersion: 8
  m_ObjectHideFlags: 0
  m_CorrespondingSourceObject: {{fileID: 0}}
  m_PrefabInstance: {{fileID: 0}}
  m_PrefabAsset: {{fileID: 0}}
  m_Name: {name}
  m_Shader: {{fileID: {URP_LIT_SHADER_FILEID}, guid: {URP_LIT_SHADER_GUID}, type: 3}}
  m_ValidKeywords: []
  m_InvalidKeywords: []
  m_LightmapFlags: 4
  m_EnableInstancingVariants: 0
  m_DoubleSidedGI: 0
  m_CustomRenderQueue: -1
  stringTagMap: {{}}
  disabledShaderPasses: []
  m_SavedProperties:
    m_TexEnvs:
    - _BaseMap:
        m_Texture: {albedo_guid}
        m_Scale: {{x: 1, y: 1}}
        m_Offset: {{x: 0, y: 0}}
    - _BumpMap:
        m_Texture: {normal_guid}
        m_Scale: {{x: 1, y: 1}}
        m_Offset: {{x: 0, y: 0}}
    - _MetallicGlossMap:
        m_Texture: {orm_guid}
        m_Scale: {{x: 1, y: 1}}
        m_Offset: {{x: 0, y: 0}}
    - _OcclusionMap:
        m_Texture: {orm_guid}
        m_Scale: {{x: 1, y: 1}}
        m_Offset: {{x: 0, y: 0}}
    m_Ints: []
    m_Floats:
    - _Surface: 0
    - _Blend: 0
    - _SrcBlend: 1
    - _DstBlend: 0
    - _ZWrite: 1
    - _Cull: 2
    - _QueueOffset: 0
    - _Metallic: {metallic}
    - _Smoothness: {smoothness}
    - _BumpScale: {normal_strength}
    - _OcclusionStrength: 1
    - _EnvRefl: 1
    - _GlossyReflections: 1
    - _WorkflowMode: 1
    - _SpecularHighlights: 1
    - _Reflections: 1
    - _ReceiveShadows: 1
    - _EmissionEnabled: {emissive_on}
    - _EmissiveIntensity: {emissive_intensity}
    m_Colors:
    - _BaseColor: {{r: {r}, g: {g}, b: {b}, a: {a}}}
    - _EmissionColor: {{r: {er}, g: {eg}, b: {eb}, a: 1}}
"""
    meta = f"""fileFormatVersion: 2
guid: {guid}
NativeFormatImporter:
  externalObjects: {{}}
  mainObjectFileID: 2100000
  userData:
  assetBundleName:
  assetBundleVariant:
"""
    return mat, meta, guid


def _compose_material_specs(parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate pipeline sub-mesh parts into URP material specs.

    Each distinct ``material`` slot (from GARMENT_REGISTRY / face / skin) becomes
    one URP Lit material. ``emissive``/``is_skin`` hints (already produced by the
    viewer/shader path) tune the material: eyes glow, skin gets subsurface-ish
    high smoothness.
    """
    specs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for p in parts:
        slot = p.get("material") or p.get("name") or "Body"
        if slot in seen:
            continue
        seen.add(slot)
        emissive = p.get("emissive")
        is_skin = p.get("is_skin", False)
        if emissive is not None and emissive is not False:
            if isinstance(emissive, (int, float)):
                pc = p.get("color") or [1.0, 1.0, 1.0]
                ec = tuple(pc[:3])
                ei = float(emissive)
                bc = tuple(pc[:3]) + (1.0,)
            else:
                ec = emissive if isinstance(emissive, (list, tuple)) else (1.0, 1.0, 1.0)
                ei = 1.0
                bc = tuple(emissive) + (1.0,) if isinstance(emissive, (list, tuple)) and len(emissive) == 3 else (1.0, 1.0, 1.0, 1.0)
            spec = {
                "name": f"{slot}Mat",
                "base_color": bc,
                "metallic": 0.0,
                "smoothness": 0.4,
                "emission_color": tuple(ec[:3]),
                "emissive_intensity": ei,
            }
        elif is_skin:
            spec = {
                "name": f"{slot}Mat",
                "base_color": (0.86, 0.72, 0.62, 1.0),
                "metallic": 0.0,
                "smoothness": 0.55,
            }
        else:
            spec = {
                "name": f"{slot}Mat",
                "base_color": p.get("color") or (0.7, 0.7, 0.7, 1.0),
                "metallic": 0.0,
                "smoothness": 0.5,
            }
        specs.append(spec)
    return specs


def add_materials_to_package(
    tar: tarfile.TarFile,
    asset_folder: str,
    materials: list[dict[str, Any]],
) -> dict[str, str]:
    """Add URP Lit ``.mat`` assets (+ their texture PNGs) into a unitypackage.

    ``materials`` entries:
        name            str
        base_color      (r,g,b,a) 0..1
        metallic        float
        smoothness      float
        normal_strength float
        emission_color  (r,g,b) | None
        emissive_intensity float
        textures        dict slot->png_path  (slots: albedo/normal/orm/emissive)

    Returns a mapping ``material_name -> mat_guid`` so callers can wire the
    prefab/material references if needed.
    """
    mat_guids: dict[str, str] = {}

    # First pass: assign a stable GUID to every unique texture path.
    tex_guid: dict[str, str] = {}
    for spec in materials:
        for p in (spec.get("textures") or {}).values():
            if p and p not in tex_guid:
                tex_guid[p] = _generate_guid()

    # Second pass: add textures, then materials referencing them.
    for path, guid in tex_guid.items():
        if not os.path.exists(path):
            continue
        srgb = True  # albedo/emissive are sRGB; ORM/normal are linear but Unity
                     # tolerates sRGB import for our purposes here.
        meta_path = write_texture_meta_file(path, srgb=srgb, guid=guid)
        arc = os.path.basename(path)
        _tar_add_file(tar, guid, "asset", path, "rb")
        _tar_add_file(tar, guid, "asset.meta", meta_path, "r")
        _tar_add_pathname(tar, guid, os.path.join(asset_folder, "Textures", arc))

    for spec in materials:
        name = spec["name"]
        guid = _generate_guid()
        texs = spec.get("textures") or {}
        albedo = _tex_ref(texs.get("albedo"), tex_guid)
        normal = _tex_ref(texs.get("normal"), tex_guid)
        orm = _tex_ref(texs.get("orm"), tex_guid)
        mat_yaml, meta_yaml, _ = make_urp_lit_material(
            name=name,
            albedo_path=albedo,
            normal_path=normal,
            orm_path=orm,
            base_color=tuple(spec.get("base_color", (1.0, 1.0, 1.0, 1.0))),
            metallic=float(spec.get("metallic", 0.0)),
            smoothness=float(spec.get("smoothness", 0.5)),
            normal_strength=float(spec.get("normal_strength", 1.0)),
            emission_color=spec.get("emission_color"),
            emissive_intensity=float(spec.get("emissive_intensity", 0.0)),
            guid=guid,
        )
        _tar_add_content(tar, guid, "asset", mat_yaml)
        _tar_add_content(tar, guid, "asset.meta", meta_yaml)
        _tar_add_pathname(tar, guid, os.path.join(asset_folder, "Materials", name + ".mat"))
        mat_guids[name] = guid

    return mat_guids


def _tex_ref(path: str | None, tex_guid: dict[str, str]) -> str | None:
    if not path:
        return None
    return tex_guid.get(path)


def _tar_add_file(tar: tarfile.TarFile, guid: str, entry: str, path: str, mode: str) -> None:
    tar.add(path, arcname=f"{guid}/{entry}")


def _tar_add_content(tar: tarfile.TarFile, guid: str, entry: str, content: str) -> None:
    data = content.encode("utf-8")
    info = tarfile.TarInfo(name=f"{guid}/{entry}")
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def _tar_add_pathname(tar: tarfile.TarFile, guid: str, pathname: str) -> None:
    _tar_add_content(tar, guid, "pathname", pathname)
