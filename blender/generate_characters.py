#!/usr/bin/env python3
"""
Wintermarkt 1898 — Stylized Sculpted & Rigged 3D Character Pipeline
===================================================================
Blender 5.2.2 LTS procedural character sculpting, analytical smooth skinning,
and Draco-compressed glTF 2.0 binary (`public/models/characters.glb`) generator.

Generates all 4 fully rigged `SkinnedMesh` character archetypes in one GLB:
  1. `Arch_Santa`      (~1.84m, Father Christmas in crimson velvet belted coat,
                        continuous shearling collar->placket->hem trim, layered
                        beard/mustache, spectacles, 2-bone drooping cap + holly)
  2. `Arch_Lady`       (~1.66m, 1898 Victorian promenade coat-bodice, sloped
                        shoulder capelet, full pleated skirt, chignon bun,
                        2-bone scarf, switchable Hat_Bonnet & Hat_FurCap)
  3. `Arch_Gentleman`  (~1.77m, tailored Ulster greatcoat with lapels & brocade
                        waistcoat, 2-bone scarf, 6 switchable hats, skinned
                        FacialHair_Beard & Apron_Artisan)
  4. `Arch_Child`      (~1.24m, adorable 1:5.3 Alpine winter child in toggle
                        duffle coat with resting hood, fur trim, bouncy curls,
                        2-bone scarf, switchable Hat_Beanie & Hat_FurCap)

Coordinate Convention:
  - Blender: facing -Y, up +Z, left +X, boot soles planted at z = 0.000
  - glTF 2.0 (`export_yup=True`): facing +Z, up +Y, left +X, soles at y = 0.000

Usage:
  /usr/bin/blender --background --python blender/generate_characters.py
  /usr/bin/blender --background --python blender/generate_characters.py -- --render-previews /tmp/previews
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Matrix, Vector

# =============================================================================
# PATHS & CLI ARGUMENTS
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUT_GLB = PROJECT_ROOT / "public" / "models" / "characters.glb"


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Wintermarkt 1898 Character Generator")
    parser.add_argument(
        "--render-previews",
        type=str,
        default="",
        help="Optional output directory (outside repo) for Cycles verification renders",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=48,
        help="Cycles render samples for verification portraits",
    )
    return parser.parse_args(argv)


# =============================================================================
# MATH & SCULPTING UTILITIES
# =============================================================================

def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_vec(a: Vector, b: Vector, t: float) -> Vector:
    return a.lerp(b, t)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-8:
        return 1.0 if x >= edge1 else 0.0
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def gauss(d: float, sigma: float) -> float:
    if sigma <= 1e-8:
        return 0.0
    q = d / sigma
    return math.exp(-0.5 * q * q)


def gauss2(dx: float, dy: float, sx: float, sy: float) -> float:
    qx = dx / sx
    qy = dy / sy
    return math.exp(-0.5 * (qx * qx + qy * qy))


def srgb_to_linear(c: float) -> float:
    c = clamp(c, 0.0, 1.0)
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def rgb_srgb(r: float, g: float, b: float, a: float = 1.0) -> Tuple[float, float, float, float]:
    return (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), a)


def mix_rgba(
    c0: Tuple[float, float, float, float],
    c1: Tuple[float, float, float, float],
    t: float,
) -> Tuple[float, float, float, float]:
    t = clamp(t, 0.0, 1.0)
    return (
        lerp(c0[0], c1[0], t),
        lerp(c0[1], c1[1], t),
        lerp(c0[2], c1[2], t),
        lerp(c0[3], c1[3], t),
    )


def dist_point_to_segment(p: Vector, a: Vector, b: Vector) -> Tuple[float, float]:
    ab = b - a
    ab_len_sq = ab.dot(ab)
    if ab_len_sq < 1e-10:
        return (p - a).length, 0.0
    t = clamp((p - a).dot(ab) / ab_len_sq, 0.0, 1.0)
    closest = a + ab * t
    return (p - closest).length, t


def pseudo_noise(x: float, y: float, z: float) -> float:
    return (
        0.50 * math.sin(x * 37.3 + y * 23.1 + z * 41.7)
        + 0.30 * math.cos(x * 71.9 - y * 59.3 + z * 29.5)
        + 0.20 * math.sin(x * 113.1 + y * 97.7 - z * 83.3)
    )


def set_smooth_shading(mesh: bpy.types.Mesh) -> None:
    if hasattr(mesh, "polygons") and len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()


def generate_box_uvs(mesh: bpy.types.Mesh, scale: float = 2.0) -> None:
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data
    verts = mesh.vertices
    for poly in mesh.polygons:
        n = poly.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop_idx in poly.loop_indices:
            v = verts[mesh.loops[loop_idx].vertex_index].co
            if az >= ax and az >= ay:
                u, w = v.x * scale, v.y * scale
            elif ax >= ay:
                u, w = v.y * scale, v.z * scale
            else:
                u, w = v.x * scale, v.z * scale
            uv_layer[loop_idx].uv = (u, w)


def apply_subsurf_to_mesh(obj: bpy.types.Object, levels: int = 1) -> None:
    if levels <= 0:
        return
    mod = obj.modifiers.new(name="Subsurf", type="SUBSURF")
    mod.levels = levels
    mod.render_levels = levels
    mod.subdivision_type = "CATMULL_CLARK"
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.modifier_apply(modifier=mod.name)
    obj.select_set(False)
    set_smooth_shading(obj.data)


def ensure_color_attribute(mesh: bpy.types.Mesh, default_rgba=(1.0, 1.0, 1.0, 1.0)):
    ca = mesh.color_attributes.get("Color")
    if ca is None:
        ca = mesh.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="CORNER")
    mesh.color_attributes.active_color = ca
    mesh.color_attributes.render_color_index = 0
    for item in ca.data:
        item.color = default_rgba
    return ca


def create_mesh_object(
    name: str,
    bm: bmesh.types.BMesh,
    mat: Optional[bpy.types.Material],
    collection: bpy.types.Collection,
    subsurf: int = 0,
    uv_scale: float = 2.2,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    if mat is not None:
        mesh.materials.append(mat)
    set_smooth_shading(mesh)
    if subsurf > 0:
        apply_subsurf_to_mesh(obj, levels=subsurf)
    generate_box_uvs(obj.data, scale=uv_scale)
    set_smooth_shading(obj.data)
    return obj


def join_objects_with_part_tags(
    name: str,
    parts: List[Tuple[bpy.types.Object, str]],
    collection: bpy.types.Collection,
    has_vertex_colors: bool = False,
) -> Tuple[bpy.types.Object, List[str]]:
    assert len(parts) > 0
    if has_vertex_colors:
        for obj, _ in parts:
            if obj.data.color_attributes.get("Color") is None:
                ensure_color_attribute(obj.data, (1.0, 1.0, 1.0, 1.0))

    combined_verts: List[Tuple[float, float, float]] = []
    combined_faces: List[List[int]] = []
    combined_face_mats: List[int] = []
    combined_part_tags: List[str] = []
    combined_uvs: List[Tuple[float, float]] = []
    combined_colors: List[Tuple[float, float, float, float]] = []
    mat_list: List[bpy.types.Material] = []
    mat_to_idx: Dict[str, int] = {}

    for obj, tag in parts:
        mesh = obj.data
        world_m = obj.matrix_world
        local_mat_map: List[int] = []
        for m in mesh.materials:
            if m is None:
                local_mat_map.append(0)
                continue
            if m.name not in mat_to_idx:
                mat_to_idx[m.name] = len(mat_list)
                mat_list.append(m)
            local_mat_map.append(mat_to_idx[m.name])
        if not local_mat_map:
            local_mat_map = [0]

        v_offset = len(combined_verts)
        for v in mesh.vertices:
            co = world_m @ v.co
            combined_verts.append((co.x, co.y, co.z))
            combined_part_tags.append(tag)

        uv_data = mesh.uv_layers.active.data if mesh.uv_layers.active else None
        ca = mesh.color_attributes.get("Color") if has_vertex_colors else None

        for poly in mesh.polygons:
            combined_faces.append([v_offset + mesh.loops[li].vertex_index for li in poly.loop_indices])
            m_idx = local_mat_map[poly.material_index] if poly.material_index < len(local_mat_map) else 0
            combined_face_mats.append(m_idx)
            for li in poly.loop_indices:
                if uv_data is not None:
                    uv = uv_data[li].uv
                    combined_uvs.append((uv[0], uv[1]))
                else:
                    combined_uvs.append((0.0, 0.0))
                if has_vertex_colors:
                    if ca is not None:
                        c = ca.data[li].color
                        combined_colors.append((c[0], c[1], c[2], c[3]))
                    else:
                        combined_colors.append((1.0, 1.0, 1.0, 1.0))

    for obj, _ in parts:
        mesh_data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh_data)

    new_mesh = bpy.data.meshes.new(name)
    new_mesh.from_pydata(combined_verts, [], combined_faces)
    for m in mat_list:
        new_mesh.materials.append(m)
    for poly, m_idx in zip(new_mesh.polygons, combined_face_mats):
        poly.material_index = m_idx
        poly.use_smooth = True

    uv_layer = new_mesh.uv_layers.new(name="UVMap")
    for i, uv in enumerate(combined_uvs):
        uv_layer.data[i].uv = uv

    if has_vertex_colors:
        ca = new_mesh.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="CORNER")
        new_mesh.color_attributes.active_color = ca
        new_mesh.color_attributes.render_color_index = 0
        for i, c in enumerate(combined_colors):
            ca.data[i].color = c

    new_mesh.update()
    new_obj = bpy.data.objects.new(name, new_mesh)
    collection.objects.link(new_obj)
    return new_obj, combined_part_tags


# =============================================================================
# MATERIAL LIBRARY (EXACT 17 CONTRACTED MATERIAL SLOTS)
# =============================================================================

def create_materials() -> Dict[str, bpy.types.Material]:
    mats: Dict[str, bpy.types.Material] = {}

    def make_pbr(
        name: str,
        base_srgb: Tuple[float, float, float],
        roughness: float = 0.72,
        metallic: float = 0.0,
        coat: float = 0.0,
        sheen: float = 0.0,
        alpha: float = 1.0,
        use_vertex_color_multiply: bool = False,
        use_vertex_color_direct: bool = False,
    ) -> bpy.types.Material:
        mat = bpy.data.materials.new(name=name)
        if not mat.node_tree:
            mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        base_lin = rgb_srgb(*base_srgb)

        if use_vertex_color_direct:
            vc = nt.nodes.new("ShaderNodeVertexColor")
            vc.layer_name = "Color"
            nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
        elif use_vertex_color_multiply:
            vc = nt.nodes.new("ShaderNodeVertexColor")
            vc.layer_name = "Color"
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            mix.inputs[7].default_value = base_lin
            nt.links.new(vc.outputs["Color"], mix.inputs[6])
            nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
        else:
            bsdf.inputs["Base Color"].default_value = base_lin

        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = coat
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = sheen
        if alpha < 0.999:
            bsdf.inputs["Alpha"].default_value = alpha
            if hasattr(mat, "blend_method"):
                mat.blend_method = "BLEND"
        mats[name] = mat
        return mat

    make_pbr("Mat_Skin", (0.95, 0.77, 0.66), roughness=0.54, sheen=0.22, use_vertex_color_multiply=True)
    make_pbr("Mat_Eyes", (1.0, 1.0, 1.0), roughness=0.04, coat=1.0, use_vertex_color_direct=True)
    make_pbr("Mat_Hair", (0.24, 0.14, 0.08), roughness=0.56, sheen=0.28)
    make_pbr("Mat_Coat", (0.58, 0.10, 0.12), roughness=0.80, sheen=0.45)
    make_pbr("Mat_CoatSecondary", (0.14, 0.18, 0.24), roughness=0.76, sheen=0.35)
    make_pbr("Mat_FurTrim", (0.95, 0.93, 0.89), roughness=0.92, sheen=0.65)
    make_pbr("Mat_Scarf", (0.72, 0.24, 0.16), roughness=0.88, sheen=0.40)
    make_pbr("Mat_Waistcoat", (0.48, 0.34, 0.16), roughness=0.68, sheen=0.30)
    make_pbr("Mat_Trousers", (0.18, 0.17, 0.18), roughness=0.84, sheen=0.15)
    make_pbr("Mat_Boots", (0.11, 0.08, 0.07), roughness=0.38, coat=0.25)
    make_pbr("Mat_Mittens", (0.34, 0.15, 0.12), roughness=0.82, sheen=0.30)
    make_pbr("Mat_Hat", (0.16, 0.14, 0.16), roughness=0.74, sheen=0.30)
    make_pbr("Mat_HatBand", (0.14, 0.32, 0.18), roughness=0.55, sheen=0.35)
    make_pbr("Mat_Apron", (0.82, 0.78, 0.70), roughness=0.86, sheen=0.20)
    make_pbr("Mat_Brass", (0.86, 0.68, 0.28), roughness=0.24, metallic=0.92)
    make_pbr("Mat_Beard", (0.95, 0.94, 0.91), roughness=0.86, sheen=0.55)
    make_pbr("Mat_Glass", (0.88, 0.95, 1.00), roughness=0.04, coat=0.9, alpha=0.28)
    return mats


# =============================================================================
# PARAMETERIZED ARCHETYPE HEAD PROFILE
# =============================================================================

@dataclass
class HeadSpec:
    neck_z: float
    head_center_z: float
    head_rx: float
    head_ry: float
    head_rz: float
    jaw_width: float
    chin_taper: float
    chin_drop: float
    cheek_fullness: float
    brow_strength: float
    nose_len: float
    nose_proj: float
    nose_width: float
    nose_upturn: float
    eye_sep: float
    eye_z_offset: float
    eye_radius: float
    mouth_width: float
    mouth_z_offset: float
    smile_lift: float
    lip_fullness: float
    blush_strength: float
    lip_rosiness: float
    iris_rgb_inner: Tuple[float, float, float]
    iris_rgb_outer: Tuple[float, float, float]
    lash_wing: float = 0.0
    brow_thickness: float = 0.0052
    brow_arch: float = 0.0045
    brow_mat: str = "Mat_Hair"


# =============================================================================
# 1. SCULPTED PIXAR / KLAUS STYLIZED HUMAN HEAD
#    Warm Curved Smile + Concentric Lip Loops + Subsurf Level 2 (~4.8k tris!)
# =============================================================================

def build_sculpted_head_and_face(
    prefix: str,
    spec: HeadSpec,
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> Tuple[List[Tuple[bpy.types.Object, str]], Dict[str, Vector]]:
    parts: List[Tuple[bpy.types.Object, str]] = []
    cz = spec.head_center_z
    rx, ry, rz = spec.head_rx, spec.head_ry, spec.head_rz

    eye_z = cz + spec.eye_z_offset
    eye_x = spec.eye_sep
    # Seat eyeballs naturally INSIDE orbital socket so corneas never bulge in side profile!
    eye_y = -(ry * 0.805)
    eye_center_l = Vector((+eye_x, eye_y, eye_z))
    eye_center_r = Vector((-eye_x, eye_y, eye_z))

    nose_tip_z = eye_z - spec.nose_len
    mouth_z = cz + spec.mouth_z_offset
    chin_z = cz - rz * (0.93 + spec.chin_drop)
    jaw_pivot = Vector((0.0, -ry * 0.14, cz - rz * 0.28))

    # -------------------------------------------------------------------------
    # A. LEAN CLEAN ALL-QUAD ANATOMICAL HEAD CAGE (14x10) -> SUBSURF LEVEL 2!
    #    140 base quads + concentric Pixar lip loop + mouth cavity -> ~5k tris!
    # -------------------------------------------------------------------------
    bm = bmesh.new()

    # 14 symmetric azimuth columns (10 concentrated across front face, 4 cleanly across back!)
    half_angles_deg = [0.0, 12.0, 25.0, 40.0, 58.0, 86.0, 132.0, 180.0]
    phis: List[float] = [math.radians(d) for d in half_angles_deg] + [
        math.radians(-d) for d in reversed(half_angles_deg[1:-1])
    ]
    nu = len(phis)  # 14 columns

    row_z_fracs = [
        0.92,   # 0 crown ring
        0.64,   # 1 forehead
        0.30,   # 2 brow ridge
        0.04,   # 3 eye socket center
        -0.19,  # 4 lower eye rim / upper cheek / nose bridge
        -0.37,  # 5 nose tip / cheekbone apple
        -0.54,  # 6 upper lip boundary
        -0.75,  # 7 lower lip boundary
        -0.95,  # 8 chin & jawline
        -1.14,  # 9 under-chin submental shelf
        -1.66,  # 10 neck base
    ]
    nv = len(row_z_fracs)

    def eval_cage_pt(phi: float, r_idx: int) -> Vector:
        zf = row_z_fracs[r_idx]
        s_phi = math.sin(phi)
        c_phi = math.cos(phi)
        front = max(0.0, c_phi)
        back = max(0.0, -c_phi)
        abs_phi = abs(phi)

        if r_idx <= 8:
            z = cz + zf * rz
            if r_idx == 8:
                z -= spec.chin_drop * rz * (front ** 1.6)
                z += rz * 0.24 * (back ** 1.3)
            elif r_idx == 7:
                z += rz * 0.12 * (back ** 1.4)

            t_sph = clamp(zf, -0.97, 0.97)
            rad_env = math.sqrt(max(0.11, 1.0 - t_sph * t_sph * 0.87))
            cranium_boost = 1.0 + 0.065 * gauss(zf - 0.34, 0.34)
            back_occip = 1.0 + 0.09 * back * gauss(zf - 0.10, 0.45)

            below_eye = smoothstep(0.06, -0.95, zf)
            jaw_w = lerp(1.0, spec.jaw_width, below_eye)
            chin_narrow = 1.0 - (1.0 - spec.chin_taper) * below_eye * (front ** 1.6) * 0.22

            x_rad = rx * rad_env * cranium_boost * jaw_w * chin_narrow
            y_rad = ry * rad_env * cranium_boost * back_occip
            y_rad *= 1.0 - 0.045 * (front ** 2.2) * gauss(zf - 0.08, 0.55)
            y_rad *= lerp(1.0, 0.90, below_eye * front)
            y_rad *= lerp(1.0, 0.60, smoothstep(-0.45, -0.95, zf) * back)

            x = s_phi * x_rad
            y = -c_phi * y_rad

            if r_idx == 2:
                brow_b = spec.brow_strength * 1.30 * gauss(abs_phi - 0.28, 0.36) * front
                y -= brow_b
                z += brow_b * 0.22

            if r_idx in (3, 4):
                eye_phi = math.atan2(spec.eye_sep, ry * 0.88)
                w_eye = gauss(abs_phi - eye_phi, 0.22) * (1.0 if r_idx == 3 else 0.38)
                y += 0.0175 * w_eye
                w_br = gauss(abs_phi, 0.15) * (0.65 if r_idx == 3 else 1.08)
                y -= spec.nose_proj * 0.65 * w_br

            if r_idx == 5:
                w_tip = gauss(abs_phi, 0.15)
                y -= spec.nose_proj * 1.65 * w_tip
                z += spec.nose_upturn * w_tip
                w_ala = gauss(abs_phi - 0.23, 0.10)
                y -= spec.nose_proj * 0.70 * w_ala
                # Warm Duchenne smiling cheekbone apples!
                w_cheek = gauss(abs_phi - 0.54, 0.28)
                y -= spec.cheek_fullness * 1.35 * w_cheek
                x += math.copysign(spec.cheek_fullness * 0.90 * w_cheek, s_phi) if abs_phi > 0.05 else 0.0
                z += spec.cheek_fullness * 0.42 * w_cheek

            if r_idx == 4:
                w_ch_hi = gauss(abs_phi - 0.56, 0.28)
                y -= spec.cheek_fullness * 0.88 * w_ch_hi
                x += math.copysign(spec.cheek_fullness * 0.58 * w_ch_hi, s_phi) if abs_phi > 0.05 else 0.0

            if r_idx in (6, 7):
                w_muz = gauss(abs_phi, 0.36)
                y -= (0.0075 + spec.lip_fullness * 0.65) * w_muz
                w_ch_lo = gauss(abs_phi - 0.62, 0.28)
                y -= spec.cheek_fullness * 0.52 * w_ch_lo
                x += math.copysign(spec.cheek_fullness * 0.38 * w_ch_lo, s_phi) if abs_phi > 0.05 else 0.0

            if r_idx == 8:
                w_ch = gauss(abs_phi, 0.32)
                y -= (0.0085 + spec.lip_fullness * 0.45) * w_ch

        elif r_idx == 9:
            z = lerp(chin_z - rz * 0.07, cz - rz * 0.92, smoothstep(0.3, 1.5, abs_phi))
            neck_rx, neck_ry = rx * 0.45, ry * 0.42
            x_rad = lerp(neck_rx * 1.08, rx * spec.jaw_width * 0.62, front * 0.62)
            y_rad = lerp(neck_ry * 1.08, ry * 0.54, front * 0.70)
            x = s_phi * x_rad
            y = -c_phi * y_rad + ry * 0.11
        else:
            z = spec.neck_z - 0.038
            x = s_phi * (rx * 0.55)
            y = -c_phi * (ry * 0.51) + ry * 0.11

        return Vector((x, y, z))

    grid = [[bm.verts.new(eval_cage_pt(phis[u_i], r_i)) for u_i in range(nu)] for r_i in range(nv)]

    mouth_faces: List[bmesh.types.BMFace] = []
    # Mouth spans central 4 columns across row 6 -> row 7: cols (nu-2, nu-1, 0, 1)
    mouth_col_set = {nu - 2, nu - 1, 0, 1}
    for r_i in range(nv - 1):
        for u_i in range(nu):
            un = (u_i + 1) % nu
            f = bm.faces.new((grid[r_i][u_i], grid[r_i + 1][u_i], grid[r_i + 1][un], grid[r_i][un]))
            if r_i == 6 and u_i in mouth_col_set:
                mouth_faces.append(f)

    # Close top crown cleanly
    crown_ring = grid[0]
    crown_inner = [bm.verts.new(Vector((v.co.x * 0.46, v.co.y * 0.46, cz + rz * 1.005))) for v in crown_ring]
    for u_i in range(nu):
        un = (u_i + 1) % nu
        bm.faces.new((crown_inner[u_i], crown_ring[u_i], crown_ring[un], crown_inner[un]))
    v_top = bm.verts.new(Vector((0.0, 0.0, cz + rz * 1.028)))
    for u_i in range(nu):
        bm.faces.new((v_top, crown_inner[u_i], crown_inner[(u_i + 1) % nu]))

    # Close neck bottom cap
    neck_ring = grid[-1]
    v_bot = bm.verts.new(sum((v.co for v in neck_ring), Vector((0, 0, 0))) / nu)
    for u_i in range(nu):
        bm.faces.new((neck_ring[u_i], v_bot, neck_ring[(u_i + 1) % nu]))

    # -------------------------------------------------------------------------
    # WARM STORYBOOK CLOSED-LIP SMILE + RECESSED OPENABLE MOUTH CAVITY!
    # -------------------------------------------------------------------------
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Helper: joyful curved smile arc height (sweeps sweetly UP at corners!)
    def smile_z_at(x_val: float) -> float:
        nx_f = clamp(abs(x_val) / max(0.01, spec.mouth_width), 0.0, 1.35)
        return mouth_z + spec.smile_lift * 1.65 * (nx_f * nx_f)

    # Ring 1: Outer lip vermilion cushion loop (curves upward into warm smile corners!)
    bmesh.ops.inset_region(
        bm, faces=mouth_faces, thickness=0.0062, depth=0.0055, use_boundary=True, use_even_offset=True
    )
    # Curve outer mouth corners gently upward & slightly tucked inward into smile dimples!
    outer_ring_verts = set()
    for f in mouth_faces:
        for e in f.edges:
            for lf in e.link_faces:
                for v in lf.verts:
                    outer_ring_verts.add(v)
    for v in outer_ring_verts:
        nx_f = abs(v.co.x) / max(0.01, spec.mouth_width)
        if nx_f > 0.65:
            # Lift smile corners warmly!
            lift = spec.smile_lift * 1.45 * smoothstep(0.60, 1.25, nx_f)
            v.co.z += lift

    # Ring 2: Inner lip roll-in rim — pinched cleanly closed into a sweet smiling seam!
    bmesh.ops.inset_region(
        bm, faces=mouth_faces, thickness=0.0040, depth=-0.0032, use_boundary=True, use_even_offset=True
    )

    inner_mouth_verts = {v for f in mouth_faces for v in f.verts}
    for v in inner_mouth_verts:
        nx_f = clamp(abs(v.co.x) / max(0.01, spec.mouth_width), 0.0, 1.25)
        sz = smile_z_at(v.co.x)
        # Taper lip opening smoothly to ZERO at corners (almond smile shape `<===>`, ZERO boxy slot!)
        corner_pinch = 1.0 - smoothstep(0.45, 0.98, nx_f)
        dz_sign = 1.0 if v.co.z >= sz else -1.0
        # Tiny 0.6mm closed-lip contact line at rest!
        v.co.z = sz + dz_sign * 0.0006 * corner_pinch
        v.co.y += 0.0028 + 0.0035 * (nx_f * nx_f)

    # Extrude sealed recessed inner mouth pocket inward along +Y (opens warmly when Jaw rotates!)
    ext1 = bmesh.ops.extrude_face_region(bm, geom=mouth_faces)
    ext1_verts = [e for e in ext1["geom"] if isinstance(e, bmesh.types.BMVert)]
    ext1_faces = [e for e in ext1["geom"] if isinstance(e, bmesh.types.BMFace)]
    for v in ext1_verts:
        sz = smile_z_at(v.co.x)
        v.co.x *= 0.86
        v.co.y += 0.015
        v.co.z = sz + (0.0045 if v.co.z >= sz else -0.0045)

    ext2 = bmesh.ops.extrude_face_region(bm, geom=ext1_faces)
    ext2_verts = [e for e in ext2["geom"] if isinstance(e, bmesh.types.BMVert)]
    for v in ext2_verts:
        sz = smile_z_at(v.co.x)
        v.co.x *= 0.72
        v.co.y += 0.018
        v.co.z = sz + (0.0065 if v.co.z >= sz else -0.0065)

    # Apply TRUE Catmull-Clark Subdivision Surface Level 2!
    head_obj = create_mesh_object(f"{prefix}_HeadMesh", bm, mats["Mat_Skin"], col, subsurf=2, uv_scale=3.0)

    # -------------------------------------------------------------------------
    # STAGE 2: FINE PIXAR ANATOMICAL SCULPT POLISH ON SUBSURF L2 VERTICES
    # -------------------------------------------------------------------------
    hmesh = head_obj.data
    nose_tip_pos = Vector((0.0, -(ry * 1.03 + spec.nose_proj), nose_tip_z))

    for v in hmesh.vertices:
        p = v.co.copy()
        sz_cur = smile_z_at(p.x)
        in_cavity = abs(p.x) < spec.mouth_width * 1.15 and abs(p.z - sz_cur) < 0.022 and p.y > -(ry * 0.79)
        if p.y < 0.0 and not in_cavity:
            # 1. Precision orbital socket + smiling soft lower eyelid cushion!
            for ec in (eye_center_l, eye_center_r):
                dv = p - ec
                d_xz = math.hypot(dv.x, dv.z)
                if d_xz < spec.eye_radius * 1.38 and p.y < ec.y + spec.eye_radius * 0.85:
                    w_sock = gauss2(dv.x, dv.z, spec.eye_radius * 0.85, spec.eye_radius * 0.72)
                    target_y = ec.y + spec.eye_radius * 0.28
                    if p.y < target_y:
                        p.y = lerp(p.y, target_y, w_sock * 0.85)
                    # Warm gentle smiling lower lid rim hugging eyeball bottom cleanly!
                    w_lowlid = gauss2(dv.x, dv.z + spec.eye_radius * 0.80, spec.eye_radius * 0.88, spec.eye_radius * 0.28)
                    p.y -= 0.0062 * w_lowlid
                    p.z += 0.0026 * w_lowlid

            # 2. Appealing Sculpted Storybook Nose (Sleek Bridge + Soft Rounded Tip + Delicate Wings!)
            w_ntip = gauss2(p.x, p.z - nose_tip_z, spec.nose_width * 0.56, spec.nose_width * 0.50)
            p.y -= spec.nose_proj * 0.36 * w_ntip
            p.z += spec.nose_upturn * 0.40 * w_ntip

            if nose_tip_z < p.z < eye_z + 0.015:
                t_b = clamp((p.z - nose_tip_z) / max(0.01, (eye_z - nose_tip_z)), 0.0, 1.0)
                w_br = gauss(p.x, spec.nose_width * lerp(0.46, 0.32, t_b)) * math.sin(t_b * math.pi)
                p.y -= spec.nose_proj * 0.26 * w_br

            # Subtle delicate nostril wings
            for sx in (-1.0, 1.0):
                ala_x = sx * spec.nose_width * 0.64
                w_ala = gauss2(p.x - ala_x, p.z - (nose_tip_z - 0.0018), spec.nose_width * 0.34, spec.nose_width * 0.26)
                p.y -= spec.nose_proj * 0.14 * w_ala
                p.x += sx * spec.nose_width * 0.09 * w_ala

            # 3. Sculpted Smiling Lips (Warm Natural Cushion Tapering Softly into Gentle Smile Corners!)
            nx_m = clamp(abs(p.x) / max(0.01, spec.mouth_width), 0.0, 1.3)
            lip_taper = (1.0 - smoothstep(0.55, 1.06, nx_m)) ** 0.72
            # Soft philtrum groove
            w_phil = gauss2(p.x, p.z - (mouth_z + 0.013), 0.0042, 0.0058)
            p.y += 0.0014 * w_phil
            # Upper lip vermilion crest + gentle Cupid's bow
            w_ulip = gauss(p.z - (sz_cur + 0.0044), 0.0038) * lip_taper
            cupid = 1.0 - 0.14 * gauss(p.x, 0.0042) + 0.16 * gauss(abs(p.x) - 0.0085, 0.0052)
            p.y -= spec.lip_fullness * 0.48 * w_ulip * cupid
            # Lower lip full warm pillow
            w_llip = gauss(p.z - (sz_cur - 0.0050), 0.0048) * (1.0 - smoothstep(0.46, 0.96, nx_m))
            p.y -= spec.lip_fullness * 0.56 * w_llip
            # Soft joyful smile lift at corners (gentle, never pinched!)
            for sx in (-1.0, 1.0):
                w_corn = gauss2(p.x - sx * spec.mouth_width * 0.96, p.z - sz_cur, 0.0095, 0.0075)
                p.z += spec.smile_lift * 0.42 * w_corn
                p.y += 0.0018 * w_corn

        v.co = p

    hmesh.update()
    set_smooth_shading(hmesh)

    # -------------------------------------------------------------------------
    # STAGE 3: PAINTERLY VERTEX-COLOR AIRBRUSH ON `Mat_Skin` ("Color")
    # -------------------------------------------------------------------------
    ca = ensure_color_attribute(hmesh, (1.0, 1.0, 1.0, 1.0))

    col_neutral = (1.00, 0.99, 0.98, 1.0)
    col_blush = rgb_srgb(1.00, 0.72, 0.68)
    col_nose_rosy = rgb_srgb(1.00, 0.77, 0.73)
    col_lip_upper = rgb_srgb(0.76, 0.36, 0.38)
    col_lip_lower = rgb_srgb(0.85, 0.44, 0.44)
    col_lip_crease = rgb_srgb(0.54, 0.22, 0.23)
    col_mouth_inner = rgb_srgb(0.36, 0.11, 0.13)
    col_ao_warm = rgb_srgb(0.78, 0.65, 0.61)

    v_colors: List[Tuple[float, float, float, float]] = []
    for v in hmesh.vertices:
        p = v.co
        c = col_neutral
        sz_cur = smile_z_at(p.x)

        # Deep inner mouth cavity ONLY!
        in_cavity = abs(p.x) < spec.mouth_width * 1.05 and abs(p.z - sz_cur) < 0.020 and p.y > -(ry * 0.80)
        if in_cavity:
            depth_t = smoothstep(-(ry * 0.84), -(ry * 0.66), p.y)
            c = mix_rgba(col_lip_upper, col_mouth_inner, depth_t)
            v_colors.append(c)
            continue

        if p.y < ry * 0.25:
            # 1. Soft rosy winter cheek glow across cheekbone apples
            for sx in (-1.0, 1.0):
                w_blush = gauss2(p.x - sx * rx * 0.52, p.z - (nose_tip_z - 0.002), rx * 0.35, rz * 0.22)
                w_blush *= smoothstep(0.05, -ry * 0.55, p.y)
                c = mix_rgba(c, col_blush, w_blush * spec.blush_strength)

            # 2. Subtle warm winter-chill rosy nose tip
            w_nrosy = gauss2(p.x, p.z - nose_tip_z, spec.nose_width * 0.85, spec.nose_width * 0.75)
            w_nrosy *= smoothstep(-ry * 0.72, -ry * 1.00, p.y)
            c = mix_rgba(c, col_nose_rosy, w_nrosy * spec.blush_strength * 0.65)

            # 3. Clean warm sculpted smiling lips hugging the curved smile arch!
            if p.y < -(ry * 0.78):
                nx_m = clamp(abs(p.x) / max(0.01, spec.mouth_width), 0.0, 1.3)
                lip_x_u = smoothstep(1.04, 0.48, nx_m)
                lip_x_l = smoothstep(0.94, 0.40, nx_m)
                w_ulip = gauss(p.z - (sz_cur + 0.0046), 0.0044) * lip_x_u
                w_llip = gauss(p.z - (sz_cur - 0.0052), 0.0054) * lip_x_l
                c = mix_rgba(c, col_lip_upper, w_ulip * spec.lip_rosiness)
                c = mix_rgba(c, col_lip_lower, w_llip * spec.lip_rosiness * 0.94)
                # Subtle warm smile line between closed lips!
                w_seam = gauss(p.z - sz_cur, 0.0018) * smoothstep(1.06, 0.62, nx_m)
                c = mix_rgba(c, col_lip_crease, w_seam * 0.34)

            # 4. Soft warm orbital eye-socket AO
            for ec in (eye_center_l, eye_center_r):
                d_sock = math.hypot((p.x - ec.x) / (spec.eye_radius * 1.15), (p.z - (ec.z + 0.005)) / (spec.eye_radius * 0.92))
                w_eye_ao = gauss(d_sock, 0.70) * smoothstep(-ry * 0.58, -ry * 0.84, p.y)
                c = mix_rgba(c, col_ao_warm, w_eye_ao * 0.38)

            # 5. Delicate shadow strictly UNDERNEATH the nose tip
            w_unose = gauss2(p.x, p.z - (nose_tip_z - 0.0105), spec.nose_width * 0.55, 0.0030)
            c = mix_rgba(c, col_ao_warm, w_unose * 0.26)

        # Gentle under-chin & neck shadow
        w_chin_ao = smoothstep(chin_z + 0.008, chin_z - 0.032, p.z) * smoothstep(spec.neck_z - 0.01, chin_z - 0.014, p.z)
        c = mix_rgba(c, col_ao_warm, w_chin_ao * 0.42)
        v_colors.append(c)

    for poly in hmesh.polygons:
        for li in poly.loop_indices:
            ca.data[li].color = v_colors[hmesh.loops[li].vertex_index]

    parts.append((head_obj, "HEAD"))

    # -------------------------------------------------------------------------
    # B. CONTOURED EARS (Lean Smooth Analytical Mesh — ~200 tris total!)
    # -------------------------------------------------------------------------
    ear_z = eye_z - spec.nose_len * 0.46
    ear_y = ry * 0.06
    ear_x_base = rx * 0.94

    for side, sx in (("L", +1.0), ("R", -1.0)):
        bm_e = bmesh.new()
        ear_h, ear_d, ear_w = rz * 0.245, ry * 0.135, rx * 0.125
        bmesh.ops.create_uvsphere(bm_e, u_segments=10, v_segments=7, radius=1.0)
        for v in bm_e.verts:
            ux, uy, uz = v.co.x, v.co.y, v.co.z
            lobe_taper = lerp(0.76, 1.06, smoothstep(-1.0, 0.6, uz))
            px, py, pz = ux * ear_w, uy * ear_d * lobe_taper, uz * ear_h
            if sx * ux > 0.0:
                concha = gauss2(uy + 0.12, uz - 0.05, 0.55, 0.55)
                px -= sx * ear_w * 0.60 * concha
                px += sx * ear_w * 0.26 * smoothstep(0.45, 0.92, math.hypot(uy, uz))
            py += 0.005 * (uz + 0.4)
            px += sx * 0.004 * smoothstep(-0.3, 0.9, uy)
            v.co = Vector((sx * ear_x_base + px, ear_y + py, ear_z + pz))
        ear_obj = create_mesh_object(f"{prefix}_Ear_{side}", bm_e, mats["Mat_Skin"], col, subsurf=0, uv_scale=4.0)
        ca_e = ensure_color_attribute(ear_obj.data, col_neutral)
        for poly in ear_obj.data.polygons:
            for li in poly.loop_indices:
                vp = ear_obj.data.vertices[ear_obj.data.loops[li].vertex_index].co
                d_con = math.hypot((vp.y - (ear_y - 0.002)) / (ear_d * 0.6), (vp.z - ear_z) / (ear_h * 0.55))
                ce = mix_rgba(col_neutral, col_ao_warm, gauss(d_con, 0.72) * 0.52)
                ce = mix_rgba(ce, col_blush, smoothstep(ear_z, ear_z - ear_h, vp.z) * spec.blush_strength * 0.48)
                ca_e.data[li].color = ce
        parts.append((ear_obj, "HEAD"))

    # -------------------------------------------------------------------------
    # C. GLOSSY SPARKLING EYEBALLS (`Mat_Eyes`: Sclera + Iris + Limbal + Pupil!)
    # -------------------------------------------------------------------------
    col_sclera = rgb_srgb(0.97, 0.95, 0.92)
    col_sclera_ao = rgb_srgb(0.76, 0.72, 0.74)
    col_iris_in = rgb_srgb(*spec.iris_rgb_inner)
    col_iris_out = rgb_srgb(*spec.iris_rgb_outer)
    col_limbal = rgb_srgb(
        spec.iris_rgb_outer[0] * 0.28,
        spec.iris_rgb_outer[1] * 0.28,
        spec.iris_rgb_outer[2] * 0.32,
    )
    col_pupil = rgb_srgb(0.014, 0.016, 0.026)

    for side, sx, ec in (("L", +1.0, eye_center_l), ("R", -1.0, eye_center_r)):
        bm_eye = bmesh.new()
        n_seg = 14
        rot_gaze = Matrix.Rotation(sx * math.radians(2.8), 4, "Z")
        thetas_deg = [0.0, 10.5, 17.5, 25.0, 32.0, 37.0, 41.5, 58.0, 86.0, 128.0]
        rings: List[List[bmesh.types.BMVert]] = []
        pole_front = bm_eye.verts.new(ec + (rot_gaze @ Vector((0.0, -spec.eye_radius * 1.03, 0.0))))
        for td in thetas_deg[1:]:
            th = math.radians(td)
            r_sin = math.sin(th) * spec.eye_radius
            y_cos = -math.cos(th) * spec.eye_radius
            if td < 40.0:
                y_cos -= 0.0008 * math.cos(th * 2.2)
            ring = [
                bm_eye.verts.new(ec + (rot_gaze @ Vector((math.cos(2.0 * math.pi * s / n_seg) * r_sin, y_cos, math.sin(2.0 * math.pi * s / n_seg) * r_sin))))
                for s in range(n_seg)
            ]
            rings.append(ring)
        pole_back = bm_eye.verts.new(ec + (rot_gaze @ Vector((0.0, +spec.eye_radius * 0.72, 0.0))))

        for s in range(n_seg):
            bm_eye.faces.new((pole_front, rings[0][(s + 1) % n_seg], rings[0][s]))
        for r_i in range(len(rings) - 1):
            for s in range(n_seg):
                sn = (s + 1) % n_seg
                bm_eye.faces.new((rings[r_i][s], rings[r_i][sn], rings[r_i + 1][sn], rings[r_i + 1][s]))
        for s in range(n_seg):
            bm_eye.faces.new((rings[-1][s], rings[-1][(s + 1) % n_seg], pole_back))

        eye_obj = create_mesh_object(f"{prefix}_Eye_{side}", bm_eye, mats["Mat_Eyes"], col, subsurf=0, uv_scale=8.0)
        ca_eye = ensure_color_attribute(eye_obj.data, col_sclera)
        inv_gaze = rot_gaze.inverted()
        for poly in eye_obj.data.polygons:
            for li in poly.loop_indices:
                vp = eye_obj.data.vertices[eye_obj.data.loops[li].vertex_index].co
                lp = inv_gaze @ (vp - ec)
                ang = math.degrees(math.atan2(math.hypot(lp.x, lp.z), -lp.y))
                if ang < 17.0:
                    ce = col_pupil
                elif ang < 19.5:
                    ce = mix_rgba(col_pupil, col_iris_in, smoothstep(17.0, 19.5, ang))
                elif ang < 33.5:
                    ce = mix_rgba(col_iris_in, col_iris_out, smoothstep(19.5, 33.5, ang))
                    if lp.z > 0.0:
                        ce = mix_rgba(ce, col_limbal, clamp(lp.z / spec.eye_radius * 0.45, 0.0, 0.36))
                    else:
                        ce = mix_rgba(ce, (1.0, 0.96, 0.85, 1.0), clamp(-lp.z / spec.eye_radius * 0.44, 0.0, 0.34))
                elif ang < 38.5:
                    ce = mix_rgba(col_iris_out, col_limbal, smoothstep(33.5, 36.8, ang))
                elif ang < 41.5:
                    ce = mix_rgba(col_limbal, col_sclera, smoothstep(38.5, 41.5, ang))
                else:
                    ao_t = smoothstep(54.0, 95.0, ang) * 0.62
                    top_ao = smoothstep(0.0, spec.eye_radius * 0.78, lp.z) * 0.22
                    ce = mix_rgba(col_sclera, col_sclera_ao, clamp(ao_t + top_ao, 0.0, 0.74))
                ca_eye.data[li].color = ce
        parts.append((eye_obj, "HEAD"))

    # -------------------------------------------------------------------------
    # D. BRIGHT ALERT CURVED UPPER EYELID SHELLS (Smooth Analytical Sphere Shell!)
    #    Centered EXACTLY at eyeball center -> rotating +X lowers cleanly!
    # -------------------------------------------------------------------------
    col_lash = rgb_srgb(0.15, 0.10, 0.08)
    for side, sx, ec in (("L", +1.0, eye_center_l), ("R", -1.0, eye_center_r)):
        bm_lid = bmesh.new()
        r_in = spec.eye_radius + 0.0014
        r_out = spec.eye_radius + 0.0040
        n_az, n_el = 11, 5
        az_min, az_max = math.radians(-62.0), math.radians(+62.0)
        # Relaxed soulful upper eyelid resting cleanly over top ~15% of iris (never startled!)
        el_rest_bottom = math.radians(21.0)
        el_top = math.radians(118.0)

        outer_grid, inner_grid = [], []
        for j in range(n_el):
            tf = j / (n_el - 1)
            row_o, row_i = [], []
            for i in range(n_az):
                uf = i / (n_az - 1)
                az = lerp(az_min, az_max, uf)
                arch_drop = math.radians(19.0) * ((2.0 * uf - 1.0) ** 2)
                outer_t = smoothstep(0.55, 1.0, uf if sx > 0 else (1.0 - uf))
                wing_lift = spec.lash_wing * math.radians(7.0) * outer_t
                el_bot = el_rest_bottom - arch_drop + wing_lift
                el = lerp(el_bot, el_top, tf)

                lash_flare = 0.0014 * (1.0 - smoothstep(0.0, 0.28, tf))
                if outer_t > 0.2 and j == 0:
                    lash_flare += spec.lash_wing * 0.0020 * outer_t

                dir_v = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
                ro = r_in + (r_out - r_in) * lerp(1.0, 0.45, smoothstep(0.4, 1.0, tf)) + lash_flare
                row_o.append(bm_lid.verts.new(ec + dir_v * ro))
                row_i.append(bm_lid.verts.new(ec + dir_v * r_in))
            outer_grid.append(row_o)
            inner_grid.append(row_i)

        for j in range(n_el - 1):
            for i in range(n_az - 1):
                bm_lid.faces.new((outer_grid[j][i], outer_grid[j][i + 1], outer_grid[j + 1][i + 1], outer_grid[j + 1][i]))
                bm_lid.faces.new((inner_grid[j][i], inner_grid[j + 1][i], inner_grid[j + 1][i + 1], inner_grid[j][i + 1]))
        for i in range(n_az - 1):
            bm_lid.faces.new((outer_grid[0][i], inner_grid[0][i], inner_grid[0][i + 1], outer_grid[0][i + 1]))
            bm_lid.faces.new((outer_grid[-1][i], outer_grid[-1][i + 1], inner_grid[-1][i + 1], inner_grid[-1][i]))
        for j in range(n_el - 1):
            bm_lid.faces.new((outer_grid[j][0], outer_grid[j + 1][0], inner_grid[j + 1][0], inner_grid[j][0]))
            bm_lid.faces.new((outer_grid[j][-1], inner_grid[j][-1], inner_grid[j + 1][-1], outer_grid[j + 1][-1]))

        lid_obj = create_mesh_object(f"{prefix}_Eyelid_{side}", bm_lid, mats["Mat_Skin"], col, subsurf=0, uv_scale=6.0)
        ca_lid = ensure_color_attribute(lid_obj.data, col_neutral)
        for poly in lid_obj.data.polygons:
            for li in poly.loop_indices:
                vp = lid_obj.data.vertices[lid_obj.data.loops[li].vertex_index].co
                dv = vp - ec
                el_deg = math.degrees(math.asin(clamp(dv.z / max(1e-5, dv.length), -1.0, 1.0)))
                az_deg = math.degrees(math.atan2(dv.x, -dv.y))
                rim_target = 21.0 - 18.5 * ((az_deg / 62.0) ** 2)
                w_lash = smoothstep(rim_target + 8.5, rim_target + 1.5, el_deg)
                w_crease = gauss(el_deg - 56.0, 12.0) * 0.25
                cl = mix_rgba(col_neutral, col_ao_warm, w_crease)
                cl = mix_rgba(cl, col_lash, w_lash * 0.92)
                ca_lid.data[li].color = cl
        parts.append((lid_obj, f"EYELID_{side}"))

    # -------------------------------------------------------------------------
    # E. WARM FRIENDLY SCULPTED 3D ARCHED EYEBROWS (Relaxed Cheerful Arch!)
    # -------------------------------------------------------------------------
    brow_mat = mats[spec.brow_mat]
    for side, sx, ec in (("L", +1.0, eye_center_l), ("R", -1.0, eye_center_r)):
        bm_b = bmesh.new()
        n_seg = 9
        brow_rings = []
        brow_base_z = ec.z + spec.eye_radius * 1.44
        for i in range(n_seg):
            t = i / (n_seg - 1)
            bx = sx * lerp(spec.eye_sep * 0.36, spec.eye_sep * 1.58, t)
            # Cheerful, relaxed warm arch (slightly higher in middle & outer arch — NEVER worried/flat!)
            arch = spec.brow_arch * 1.25 * math.sin(math.pi * (t ** 0.72))
            bz = brow_base_z + arch - 0.0012 * (t ** 2)
            by = -(ry * 0.968) + 0.017 * ((bx / rx) ** 2) - spec.brow_strength * 0.45
            rad_z = spec.brow_thickness * lerp(0.86, 0.32, smoothstep(0.55, 1.0, t)) * (0.65 + 0.35 * math.sin(math.pi * clamp(t * 1.1, 0.0, 1.0)))
            rad_y = rad_z * 0.72
            if i == 0 or i == n_seg - 1:
                rad_z *= 0.42
                rad_y *= 0.42
            brow_rings.append([
                bm_b.verts.new(Vector((bx, by + math.cos(2.0 * math.pi * k / 6) * rad_y, bz + math.sin(2.0 * math.pi * k / 6) * rad_z)))
                for k in range(6)
            ])
        for i in range(n_seg - 1):
            for k in range(6):
                kn = (k + 1) % 6
                if sx > 0:
                    bm_b.faces.new((brow_rings[i][k], brow_rings[i + 1][k], brow_rings[i + 1][kn], brow_rings[i][kn]))
                else:
                    bm_b.faces.new((brow_rings[i][k], brow_rings[i][kn], brow_rings[i + 1][kn], brow_rings[i + 1][k]))
        bm_b.faces.new(list(reversed(brow_rings[0])) if sx > 0 else list(brow_rings[0]))
        bm_b.faces.new(list(brow_rings[-1]) if sx > 0 else list(reversed(brow_rings[-1])))
        parts.append((create_mesh_object(f"{prefix}_Brow_{side}", bm_b, brow_mat, col, subsurf=0, uv_scale=6.0), "HEAD"))

    landmarks = {
        "eye_l": eye_center_l,
        "eye_r": eye_center_r,
        "jaw_pivot": jaw_pivot,
        "mouth_center": Vector((0.0, -(ry * 0.92), mouth_z)),
        "nose_tip": nose_tip_pos,
        "chin": Vector((0.0, -(ry * 0.86), chin_z)),
        "crown": Vector((0.0, 0.0, cz + rz * 1.028)),
        "head_center": Vector((0.0, 0.0, cz)),
    }
    return parts, landmarks


# =============================================================================
# 2. SCULPTED ORGANIC GARMENTS, LIMBS, MITTENS, BOOTS, HAIR & ACCESSORIES
# =============================================================================

def build_tube_strand(
    bm: bmesh.types.BMesh,
    pts: Sequence[Vector],
    radii: Sequence[Tuple[float, float]],
    n_sides: int = 7,
    twist_rate: float = 0.0,
    cap_start: bool = True,
    cap_end: bool = True,
) -> None:
    """Sweep elliptical tube along pts using a twist-free Parallel Transport (Bishop) frame."""
    assert len(pts) >= 2 and len(pts) == len(radii)
    rings: List[List[bmesh.types.BMVert]] = []
    up_hint = Vector((0.0, 0.0, 1.0))

    prev_tangent: Optional[Vector] = None
    prev_binorm: Optional[Vector] = None
    prev_norm: Optional[Vector] = None

    for i, p in enumerate(pts):
        if i == 0:
            tangent = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1:
            tangent = (pts[-1] - pts[-2]).normalized()
        else:
            tangent = (pts[i + 1] - pts[i - 1]).normalized()
        if tangent.length < 1e-6:
            tangent = prev_tangent.copy() if prev_tangent is not None else Vector((0.0, 0.0, -1.0))

        if prev_tangent is None or prev_binorm is None or prev_norm is None:
            ref = up_hint if abs(tangent.dot(up_hint)) < 0.90 else Vector((0.0, 1.0, 0.0))
            binorm = tangent.cross(ref).normalized()
            norm = binorm.cross(tangent).normalized()
        else:
            # Minimal-rotation parallel transport from previous tangent -> current tangent (ZERO 180-deg flips!)
            q_step = prev_tangent.rotation_difference(tangent)
            binorm = (q_step @ prev_binorm)
            binorm = binorm - tangent * binorm.dot(tangent)
            if binorm.length < 1e-6:
                ref = up_hint if abs(tangent.dot(up_hint)) < 0.90 else Vector((0.0, 1.0, 0.0))
                binorm = tangent.cross(ref).normalized()
            else:
                binorm.normalize()
            norm = binorm.cross(tangent).normalized()

        prev_tangent = tangent
        prev_binorm = binorm
        prev_norm = norm

        rx, ry = radii[i]
        tw = twist_rate * i
        ring = [
            bm.verts.new(p + binorm * (math.cos(2.0 * math.pi * k / n_sides + tw) * rx) + norm * (math.sin(2.0 * math.pi * k / n_sides + tw) * ry))
            for k in range(n_sides)
        ]
        rings.append(ring)

    for i in range(len(rings) - 1):
        for k in range(n_sides):
            kn = (k + 1) % n_sides
            bm.faces.new((rings[i][k], rings[i + 1][k], rings[i + 1][kn], rings[i][kn]))
    if cap_start:
        bm.faces.new(list(reversed(rings[0])))
    if cap_end:
        bm.faces.new(list(rings[-1]))


def build_lofted_shell(
    name: str,
    rings_fn: Callable[[int, int], Vector],
    n_u: int,
    n_v: int,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    closed_u: bool = True,
    cap_top: bool = False,
    cap_bottom: bool = False,
    turn_under_bottom: float = 0.0,
    subsurf: int = 0,
    uv_scale: float = 2.0,
) -> bpy.types.Object:
    bm = bmesh.new()
    grid = [[bm.verts.new(rings_fn(u_i, v_i)) for u_i in range(n_u)] for v_i in range(n_v)]

    if turn_under_bottom > 0.0:
        bot = grid[-1]
        center_bot = sum((v.co for v in bot), Vector((0, 0, 0))) / len(bot)
        lip_row, inner_row = [], []
        for v in bot:
            d = v.co - center_bot
            d.z = 0.0
            dir_in = -d.normalized() if d.length > 1e-5 else Vector((0, 0, 0))
            lip_row.append(bm.verts.new(v.co + dir_in * (turn_under_bottom * 0.45) + Vector((0, 0, -0.004))))
            inner_row.append(bm.verts.new(v.co + dir_in * turn_under_bottom + Vector((0, 0, 0.028))))
        grid.append(lip_row)
        grid.append(inner_row)

    u_count = n_u if closed_u else (n_u - 1)
    for v_i in range(len(grid) - 1):
        for u_i in range(u_count):
            u_n = (u_i + 1) % n_u
            bm.faces.new((grid[v_i][u_i], grid[v_i + 1][u_i], grid[v_i + 1][u_n], grid[v_i][u_n]))

    if cap_top and closed_u:
        vt = bm.verts.new(sum((v.co for v in grid[0]), Vector((0, 0, 0))) / n_u)
        for u_i in range(n_u):
            bm.faces.new((vt, grid[0][u_i], grid[0][(u_i + 1) % n_u]))
    if cap_bottom and closed_u:
        vb = bm.verts.new(sum((v.co for v in grid[-1]), Vector((0, 0, 0))) / n_u)
        for u_i in range(n_u):
            bm.faces.new((grid[-1][u_i], vb, grid[-1][(u_i + 1) % n_u]))

    return create_mesh_object(name, bm, mat, col, subsurf=subsurf, uv_scale=uv_scale)


def build_thick_curved_panel(
    name: str,
    pt_fn: Callable[[int, int], Vector],
    n_u: int,
    n_v: int,
    thickness: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    subsurf: int = 0,
    uv_scale: float = 2.2,
) -> bpy.types.Object:
    bm = bmesh.new()
    outer_grid, inner_grid = [], []
    for v_i in range(n_v):
        o_row, i_row = [], []
        for u_i in range(n_u):
            p = pt_fn(u_i, v_i)
            rad = Vector((p.x, p.y, 0.0))
            in_dir = -rad.normalized() if rad.length > 1e-5 else Vector((0.0, 1.0, 0.0))
            o_row.append(bm.verts.new(p))
            i_row.append(bm.verts.new(p + in_dir * thickness))
        outer_grid.append(o_row)
        inner_grid.append(i_row)

    for v_i in range(n_v - 1):
        for u_i in range(n_u - 1):
            bm.faces.new((outer_grid[v_i][u_i], outer_grid[v_i + 1][u_i], outer_grid[v_i + 1][u_i + 1], outer_grid[v_i][u_i + 1]))
            bm.faces.new((inner_grid[v_i][u_i], inner_grid[v_i][u_i + 1], inner_grid[v_i + 1][u_i + 1], inner_grid[v_i + 1][u_i]))
        bm.faces.new((outer_grid[v_i][0], inner_grid[v_i][0], inner_grid[v_i + 1][0], outer_grid[v_i + 1][0]))
        bm.faces.new((outer_grid[v_i][-1], outer_grid[v_i + 1][-1], inner_grid[v_i + 1][-1], inner_grid[v_i][-1]))
    for u_i in range(n_u - 1):
        bm.faces.new((outer_grid[0][u_i], outer_grid[0][u_i + 1], inner_grid[0][u_i + 1], inner_grid[0][u_i]))
        bm.faces.new((outer_grid[-1][u_i], inner_grid[-1][u_i], inner_grid[-1][u_i + 1], outer_grid[-1][u_i + 1]))

    return create_mesh_object(name, bm, mat, col, subsurf=subsurf, uv_scale=uv_scale)


def build_continuous_sleeve(
    name: str,
    shoulder_pt: Vector,
    elbow_pt: Vector,
    wrist_pt: Vector,
    r_shoulder: float,
    r_elbow: float,
    r_wrist: float,
    side_sign: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Smoothly tailored organic sleeve tucked flush into sloped coat shoulder contour (ZERO step block!)."""
    bm = bmesh.new()
    # Taper inner anchor gently down & inward inside coat torso so shoulder seam stays silky-flush
    inner_anchor = shoulder_pt + Vector((-side_sign * 0.056, 0.0, -0.026))
    deltoid_top = shoulder_pt + Vector((-side_sign * 0.014, 0.0, -0.012))

    spine_pts = [
        inner_anchor,
        deltoid_top,
        lerp_vec(shoulder_pt, elbow_pt, 0.14),
        lerp_vec(shoulder_pt, elbow_pt, 0.42),
        lerp_vec(shoulder_pt, elbow_pt, 0.74),
        elbow_pt,
        lerp_vec(elbow_pt, wrist_pt, 0.34),
        lerp_vec(elbow_pt, wrist_pt, 0.68),
        wrist_pt,
    ]
    radii_list = [
        (r_shoulder * 0.72, r_shoulder * 0.74),
        (r_shoulder * 0.90, r_shoulder * 0.94),
        (r_shoulder * 0.95, r_shoulder * 0.96),
        (lerp(r_shoulder, r_elbow, 0.42), lerp(r_shoulder, r_elbow, 0.42)),
        (lerp(r_shoulder, r_elbow, 0.76), lerp(r_shoulder, r_elbow, 0.76)),
        (r_elbow * 1.02, r_elbow * 0.98),
        (lerp(r_elbow, r_wrist, 0.34), lerp(r_elbow, r_wrist, 0.34)),
        (lerp(r_elbow, r_wrist, 0.68), lerp(r_elbow, r_wrist, 0.68)),
        (r_wrist * 1.04, r_wrist * 1.04),
    ]
    build_tube_strand(bm, spine_pts, radii_list, n_sides=12, cap_start=True, cap_end=True)
    return create_mesh_object(name, bm, mat, col, subsurf=0, uv_scale=2.5)


def build_mitten_with_thumb(
    name: str,
    wrist_pt: Vector,
    hand_dir: Vector,
    side_sign: float,
    scale: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    bm = bmesh.new()
    fwd = hand_dir.normalized()
    palm_in = Vector((-side_sign * 0.82, -0.57, 0.0))
    palm_in = (palm_in - fwd * palm_in.dot(fwd)).normalized()
    thumb_side = fwd.cross(palm_in).normalized()
    if thumb_side.y > 0.0:
        thumb_side = -thumb_side

    pouch_len = 0.116 * scale
    pouch_pts = [
        wrist_pt - fwd * (0.014 * scale),
        wrist_pt + fwd * (0.014 * scale),
        wrist_pt + fwd * (0.048 * scale) + palm_in * (0.004 * scale),
        wrist_pt + fwd * (0.082 * scale) + palm_in * (0.010 * scale),
        wrist_pt + fwd * (0.106 * scale) + palm_in * (0.013 * scale),
        wrist_pt + fwd * pouch_len + palm_in * (0.014 * scale),
    ]
    w_list = [0.028, 0.036, 0.041, 0.036, 0.026, 0.014]
    t_list = [0.024, 0.025, 0.023, 0.019, 0.014, 0.008]
    n_sides = 10
    rings = [
        [
            bm.verts.new(p + thumb_side * (math.cos(2.0 * math.pi * k / n_sides) * rw * scale) + palm_in * (math.sin(2.0 * math.pi * k / n_sides) * rt * scale))
            for k in range(n_sides)
        ]
        for p, rw, rt in zip(pouch_pts, w_list, t_list)
    ]
    for i in range(len(rings) - 1):
        for k in range(n_sides):
            kn = (k + 1) % n_sides
            bm.faces.new((rings[i][k], rings[i + 1][k], rings[i + 1][kn], rings[i][kn]))
    v_tip = bm.verts.new(pouch_pts[-1] + fwd * (0.008 * scale) + palm_in * (0.002 * scale))
    for k in range(n_sides):
        bm.faces.new((rings[-1][k], v_tip, rings[-1][(k + 1) % n_sides]))
    bm.faces.new(list(reversed(rings[0])))

    thumb_base = wrist_pt + fwd * (0.026 * scale) + thumb_side * (0.022 * scale) + palm_in * (0.006 * scale)
    thumb_dir = (fwd * 0.62 + thumb_side * 0.72 + palm_in * 0.30).normalized()
    thumb_pts = [
        thumb_base - thumb_dir * (0.008 * scale),
        thumb_base + thumb_dir * (0.020 * scale),
        thumb_base + thumb_dir * (0.044 * scale) + palm_in * (0.005 * scale),
        thumb_base + thumb_dir * (0.062 * scale) + palm_in * (0.009 * scale),
    ]
    build_tube_strand(
        bm, thumb_pts,
        [(0.017 * scale, 0.015 * scale), (0.016 * scale, 0.014 * scale), (0.013 * scale, 0.012 * scale), (0.007 * scale, 0.007 * scale)],
        n_sides=8,
    )
    return create_mesh_object(name, bm, mat, col, subsurf=0, uv_scale=4.0)


def build_victorian_boot(
    name: str,
    ankle_x: float,
    ankle_y: float,
    shaft_top_z: float,
    foot_len: float,
    foot_w: float,
    heel_h: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    add_cuff_mat: Optional[bpy.types.Material] = None,
    cuff_radius_boost: float = 1.24,
) -> List[bpy.types.Object]:
    objs: List[bpy.types.Object] = []
    bm = bmesh.new()

    n_u = 14
    z_ankle = 0.115 * (foot_len / 0.24)
    z_sole_top = 0.018 * (foot_len / 0.24)
    shaft_r = foot_w * 0.80

    ring_specs = [
        (shaft_top_z, shaft_r * 1.14, shaft_r * 1.16, shaft_r * 1.12, 0.0),
        (lerp(shaft_top_z, z_ankle, 0.35), shaft_r * 1.04, shaft_r * 1.06, shaft_r * 1.04, 0.0),
        (lerp(shaft_top_z, z_ankle, 0.72), shaft_r * 0.98, shaft_r * 1.02, shaft_r * 1.00, -foot_len * 0.02),
        (z_ankle, shaft_r * 0.96, shaft_r * 1.14, shaft_r * 1.06, -foot_len * 0.05),
        (z_ankle * 0.62, foot_w * 0.96, foot_len * 0.65, foot_len * 0.30, -foot_len * 0.10),
        (z_sole_top * 2.1, foot_w * 1.02, foot_len * 0.76, foot_len * 0.30, -foot_len * 0.12),
        (z_sole_top, foot_w * 1.04, foot_len * 0.78, foot_len * 0.30, -foot_len * 0.12),
        (0.0, foot_w * 0.98, foot_len * 0.74, foot_len * 0.28, -foot_len * 0.12),
    ]

    grid: List[List[bmesh.types.BMVert]] = []
    for r_i, (z, r_x, ry_f, ry_b, yc) in enumerate(ring_specs):
        row = []
        for u_i in range(n_u):
            a = 2.0 * math.pi * u_i / n_u
            sa, ca = math.sin(a), math.cos(a)
            ry_use = ry_f if ca >= 0.0 else ry_b
            toe_taper = 1.0 - 0.18 * (max(0.0, ca) ** 2.5) if r_i >= 4 else 1.0
            px = ankle_x + sa * r_x * toe_taper
            py = ankle_y + yc - ca * ry_use
            pz = z
            if r_i == len(ring_specs) - 1:
                pz = heel_h * 0.55 * gauss(ca + 0.15, 0.28)
                if ca > 0.75:
                    pz += 0.005 * smoothstep(0.75, 1.0, ca)
            elif r_i == 4 and ca > 0.2:
                pz -= z_ankle * 0.18 * (ca ** 1.4)
            row.append(bm.verts.new(Vector((px, py, pz))))
        grid.append(row)

    for r_i in range(len(grid) - 1):
        for u_i in range(n_u):
            un = (u_i + 1) % n_u
            bm.faces.new((grid[r_i][u_i], grid[r_i + 1][u_i], grid[r_i + 1][un], grid[r_i][un]))

    vt = bm.verts.new(sum((v.co for v in grid[0]), Vector((0, 0, 0))) / n_u)
    vb_pos = sum((v.co for v in grid[-1]), Vector((0, 0, 0))) / n_u
    vb_pos.z = heel_h * 0.35
    vb = bm.verts.new(vb_pos)
    for u_i in range(n_u):
        un = (u_i + 1) % n_u
        bm.faces.new((vt, grid[0][u_i], grid[0][un]))
        bm.faces.new((grid[-1][u_i], vb, grid[-1][un]))

    heel_y = ankle_y + foot_len * 0.10
    heel_rx, heel_ry = foot_w * 0.68, foot_len * 0.17
    heel_rings = [
        [bm.verts.new(Vector((ankle_x + math.sin(2.0 * math.pi * k / 8) * heel_rx * sc, heel_y - math.cos(2.0 * math.pi * k / 8) * heel_ry * sc, hz))) for k in range(8)]
        for hz, sc in ((heel_h + 0.012, 1.02), (0.0, 0.94))
    ]
    for k in range(8):
        kn = (k + 1) % 8
        bm.faces.new((heel_rings[0][k], heel_rings[1][k], heel_rings[1][kn], heel_rings[0][kn]))
    bm.faces.new(list(heel_rings[-1]))
    bm.faces.new(list(reversed(heel_rings[0])))

    boot_obj = create_mesh_object(name, bm, mat, col, subsurf=0, uv_scale=3.5)
    min_z = min(v.co.z for v in boot_obj.data.vertices)
    if abs(min_z) > 1e-5:
        for v in boot_obj.data.vertices:
            v.co.z -= min_z
        boot_obj.data.update()
    objs.append(boot_obj)

    if add_cuff_mat is not None:
        cuff_obj = build_fur_ring(
            f"{name}_Cuff",
            Vector((ankle_x, ankle_y, shaft_top_z - 0.014)),
            shaft_r * cuff_radius_boost, shaft_r * (cuff_radius_boost + 0.02),
            tube_r=0.022 * (foot_len / 0.24),
            mat=add_cuff_mat, col=col, n_u=16, n_v=7, puff_amp=0.0045,
        )
        objs.append(cuff_obj)

    return objs


def build_trouser_leg(
    name: str,
    hip_pt: Vector,
    knee_pt: Vector,
    ankle_pt: Vector,
    r_hip: float,
    r_knee: float,
    r_ankle: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    bm = bmesh.new()
    pts = [
        hip_pt + Vector((0.0, 0.0, 0.06)),
        hip_pt,
        lerp_vec(hip_pt, knee_pt, 0.50),
        knee_pt,
        lerp_vec(knee_pt, ankle_pt, 0.45),
        ankle_pt,
    ]
    radii = [
        (r_hip * 1.05, r_hip * 1.05),
        (r_hip, r_hip * 1.04),
        (lerp(r_hip, r_knee, 0.50), lerp(r_hip, r_knee, 0.50)),
        (r_knee, r_knee * 1.02),
        (lerp(r_knee, r_ankle, 0.45), lerp(r_knee, r_ankle, 0.45)),
        (r_ankle * 0.88, r_ankle * 0.88),
    ]
    build_tube_strand(bm, pts, radii, n_sides=10, cap_start=True, cap_end=True)
    return create_mesh_object(name, bm, mat, col, subsurf=0, uv_scale=2.2)


def build_fur_ring(
    name: str,
    center: Vector,
    rx: float,
    ry: float,
    tube_r: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    n_u: int = 12,
    n_v: int = 5,
    puff_amp: float = 0.0055,
    axis_rot: Optional[Matrix] = None,
    z_wave_fn: Optional[Callable[[float], float]] = None,
    z_scale: float = 1.15,
) -> bpy.types.Object:
    bm = bmesh.new()
    rings = []
    # Cap base cage cleanly before Catmull-Clark Subsurf L1 so silhouettes are silky-plush & lean!
    nu_use = max(10, min(14, int(n_u * 0.70)))
    nv_use = max(5, min(6, n_v))
    for i in range(nu_use):
        u = 2.0 * math.pi * i / nu_use
        cu, su = math.cos(u), math.sin(u)
        dz_u = z_wave_fn(u) if z_wave_fn is not None else 0.0
        ring_c = Vector((su * rx, -cu * ry, dz_u))
        rad_dir = Vector((su, -cu, 0.0)).normalized()
        up_dir = Vector((0.0, 0.0, 1.0))
        puff_u = 1.0 + (puff_amp / max(1e-4, tube_r)) * (0.65 * math.sin(u * 6.0) + 0.35 * math.cos(u * 10.0 + 0.8))
        row = []
        for j in range(nv_use):
            v = 2.0 * math.pi * j / nv_use
            local_r = tube_r * puff_u * (1.0 + 0.08 * math.sin(u * 5.0 + v * 3.0))
            pt = ring_c + rad_dir * (math.cos(v) * local_r) + up_dir * (math.sin(v) * local_r * z_scale)
            if axis_rot is not None:
                pt = axis_rot @ pt
            row.append(bm.verts.new(center + pt))
        rings.append(row)

    for i in range(nu_use):
        inext = (i + 1) % nu_use
        for j in range(nv_use):
            jn = (j + 1) % nv_use
            bm.faces.new((rings[i][j], rings[inext][j], rings[inext][jn], rings[i][jn]))
    return create_mesh_object(name, bm, mat, col, subsurf=1, uv_scale=3.5)


def build_draped_scarf(
    prefix: str,
    neck_z: float,
    chest_y_front: float,
    collar_rx: float,
    collar_ry: float,
    tail_x: float,
    tail_top_z: float,
    tail_len: float,
    tail_width: float,
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> Tuple[List[Tuple[bpy.types.Object, str]], Vector, Vector, Vector]:
    parts: List[Tuple[bpy.types.Object, str]] = []
    wrap_lo = build_fur_ring(
        f"{prefix}_ScarfWrapLo", Vector((0.0, 0.010, neck_z + 0.002)),
        rx=collar_rx * 0.90, ry=collar_ry * 0.88, tube_r=0.0175 * (collar_rx / 0.095),
        mat=mats["Mat_Scarf"], col=col, n_u=18, n_v=7, puff_amp=0.0018, z_scale=1.35,
        z_wave_fn=lambda u: -0.010 * math.cos(u) + 0.004 * math.sin(u * 2.0),
    )
    parts.append((wrap_lo, "SCARF_NECK"))

    wrap_hi = build_fur_ring(
        f"{prefix}_ScarfWrapHi", Vector((0.0, 0.012, neck_z + 0.022)),
        rx=collar_rx * 0.80, ry=collar_ry * 0.78, tube_r=0.0145 * (collar_rx / 0.095),
        mat=mats["Mat_Scarf"], col=col, n_u=18, n_v=7, puff_amp=0.0015, z_scale=1.25,
        z_wave_fn=lambda u: -0.006 * math.cos(u) - 0.004 * math.sin(u),
    )
    parts.append((wrap_hi, "SCARF_NECK"))

    bm = bmesh.new()
    n_len, n_w = 10, 5
    # Drape snugly against the front coat contour (zero forward board gap & zero coat clip!)
    tail_pts = [
        Vector((
            tail_x + 0.010 * math.sin((i / (n_len - 1)) * 2.2) + 0.006 * (i / (n_len - 1)),
            chest_y_front - 0.010 - 0.006 * math.sin((i / (n_len - 1)) * math.pi * 0.75) + 0.003 * (i / (n_len - 1)),
            tail_top_z - tail_len * (i / (n_len - 1)),
        ))
        for i in range(n_len)
    ]

    thick = 0.010 * (tail_width / 0.082)
    grid_front, grid_back = [], []
    for i, c_pt in enumerate(tail_pts):
        t = i / (n_len - 1)
        hw = tail_width * 0.5 * lerp(0.84, 1.08, t)
        rf, rb = [], []
        for j in range(n_w):
            u = (j / (n_w - 1)) * 2.0 - 1.0
            dy_curve = 0.004 * (u * u)
            rf.append(bm.verts.new(Vector((c_pt.x + u * hw, c_pt.y - thick * 0.5 + dy_curve, c_pt.z))))
            rb.append(bm.verts.new(Vector((c_pt.x + u * hw, c_pt.y + thick * 0.5 + dy_curve, c_pt.z))))
        grid_front.append(rf)
        grid_back.append(rb)

    for i in range(n_len - 1):
        for j in range(n_w - 1):
            bm.faces.new((grid_front[i][j], grid_front[i + 1][j], grid_front[i + 1][j + 1], grid_front[i][j + 1]))
            bm.faces.new((grid_back[i][j], grid_back[i][j + 1], grid_back[i + 1][j + 1], grid_back[i + 1][j]))
        bm.faces.new((grid_front[i][0], grid_back[i][0], grid_back[i + 1][0], grid_front[i + 1][0]))
        bm.faces.new((grid_front[i][-1], grid_front[i + 1][-1], grid_back[i + 1][-1], grid_back[i][-1]))
    for j in range(n_w - 1):
        bm.faces.new((grid_front[0][j], grid_front[0][j + 1], grid_back[0][j + 1], grid_back[0][j]))
        bm.faces.new((grid_front[-1][j], grid_back[-1][j], grid_back[-1][j + 1], grid_front[-1][j + 1]))

    end_c = tail_pts[-1]
    hw_end = tail_width * 0.50
    for f_i in range(5):
        fu = (f_i / 4.0) * 2.0 - 1.0
        fx = end_c.x + fu * hw_end
        build_tube_strand(
            bm, [Vector((fx, end_c.y, end_c.z + 0.003)), Vector((fx + 0.003 * fu, end_c.y - 0.001, end_c.z - 0.028))],
            [(0.0038, 0.0038), (0.0022, 0.0022)], n_sides=5,
        )

    tail_obj = create_mesh_object(f"{prefix}_ScarfTail", bm, mats["Mat_Scarf"], col, subsurf=0, uv_scale=4.0)
    parts.append((tail_obj, "SCARF_TAIL"))
    return parts, tail_pts[0], tail_pts[len(tail_pts) // 2], tail_pts[-1] + Vector((0.0, 0.0, -0.022))


# =============================================================================
# VOLUMETRIC LAYERED HAIRSTYLES (SOFT ROMANTIC CONTOURS, TOUSLED CHILD FRINGE!)
# =============================================================================

def build_hair_cap_base(
    name: str,
    spec: HeadSpec,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    offset_scale: float = 1.055,
    front_hairline_z_frac: float = 0.44,
    back_nape_z_frac: float = -0.58,
    part_x: float = 0.0,
    wave_amp: float = 0.004,
) -> bpy.types.Object:
    bm = bmesh.new()
    cz = spec.head_center_z
    rx, ry, rz = spec.head_rx * offset_scale, spec.head_ry * offset_scale, spec.head_rz * offset_scale
    nu, nv = 12, 6

    grid = []
    for vi in range(nv):
        tv = vi / (nv - 1)
        row = []
        for ui in range(nu):
            phi = 2.0 * math.pi * ui / nu
            sp, cp = math.sin(phi), math.cos(phi)
            front = max(0.0, cp)
            side_t = smoothstep(0.32, 1.35, abs(math.atan2(sp, cp)))
            bottom_zf = lerp(front_hairline_z_frac, back_nape_z_frac, side_t)
            if front > 0.3:
                bottom_zf += 0.09 * gauss(sp - part_x, 0.24) * front
            zf = lerp(0.96, bottom_zf, tv)
            rad_env = math.sqrt(max(0.06, 1.0 - clamp(zf, -0.96, 0.96) ** 2 * 0.86))
            strand_wave = wave_amp * math.sin(phi * 6.0 + tv * 2.5) * math.sin(tv * math.pi)
            part_groove = -0.0045 * gauss(sp - part_x, 0.14) * smoothstep(0.08, 0.55, tv) * front
            if vi == nv - 1:
                r_mod = 0.935
            elif vi == nv - 2:
                r_mod = 1.032
            else:
                r_mod = 1.0 + 0.055 * math.sin(tv * math.pi)

            px = sp * (rx * rad_env * r_mod + strand_wave + part_groove)
            py = -cp * (ry * rad_env * r_mod + strand_wave + part_groove)
            if cp < 0.0:
                py += (-cp) * 0.012 * math.sin(tv * math.pi)
            pz = cz + zf * rz + 0.005 * (1.0 - tv)
            row.append(bm.verts.new(Vector((px, py, pz))))
        grid.append(row)

    for vi in range(nv - 1):
        for ui in range(nu):
            un = (ui + 1) % nu
            bm.faces.new((grid[vi][ui], grid[vi + 1][ui], grid[vi + 1][un], grid[vi][un]))
    vt = bm.verts.new(Vector((0.0, 0.0, cz + rz * 1.03)))
    for ui in range(nu):
        bm.faces.new((vt, grid[0][ui], grid[0][(ui + 1) % nu]))
    return create_mesh_object(name, bm, mat, col, subsurf=1, uv_scale=3.5)


def build_hair_lady(
    spec: HeadSpec,
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> List[Tuple[bpy.types.Object, str]]:
    parts: List[Tuple[bpy.types.Object, str]] = []
    mat = mats["Mat_Hair"]
    cz, rx, ry, rz = spec.head_center_z, spec.head_rx, spec.head_ry, spec.head_rz

    parts.append((
        build_hair_cap_base("Lady_HairCap", spec, mat, col, 1.06, 0.42, -0.60, part_x=0.0, wave_amp=0.0045),
        "HEAD",
    ))

    bm = bmesh.new()
    for sx in (-1.0, 1.0):
        pts_u = [
            Vector((sx * 0.005, -ry * 0.78, cz + rz * 0.80)),
            Vector((sx * rx * 0.44, -ry * 0.90, cz + rz * 0.56)),
            Vector((sx * rx * 0.92, -ry * 0.46, cz + rz * 0.24)),
            Vector((sx * rx * 1.01, +ry * 0.16, cz - rz * 0.04)),
            Vector((sx * rx * 0.62, +ry * 0.88, cz - rz * 0.16)),
            Vector((sx * rx * 0.14, +ry * 1.06, cz - rz * 0.14)),
        ]
        build_tube_strand(bm, pts_u, [(0.007, 0.012), (0.013, 0.022), (0.015, 0.024), (0.017, 0.024), (0.016, 0.021), (0.011, 0.012)], n_sides=8)

        pts_l = [
            Vector((sx * rx * 0.56, -ry * 0.74, cz + rz * 0.36)),
            Vector((sx * rx * 0.98, -ry * 0.22, cz + rz * 0.02)),
            Vector((sx * rx * 0.98, +ry * 0.32, cz - rz * 0.28)),
            Vector((sx * rx * 0.58, +ry * 0.88, cz - rz * 0.34)),
            Vector((sx * rx * 0.12, +ry * 1.04, cz - rz * 0.24)),
        ]
        build_tube_strand(bm, pts_l, [(0.007, 0.012), (0.014, 0.020), (0.015, 0.020), (0.014, 0.018), (0.010, 0.011)], n_sides=7)

    bun_c = Vector((0.0, ry * 1.14, cz - rz * 0.14))
    n_prev = len(bm.verts)
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=1.0)
    bm.verts.ensure_lookup_table()
    for v in bm.verts[n_prev:]:
        v.co = Vector((v.co.x * 0.056, v.co.y * 0.044, v.co.z * 0.050)) + bun_c

    braid_pts, braid_rad = [], []
    for k in range(18):
        t = k / 17.0
        ang = t * 2.0 * math.pi * 1.35
        r_ring = lerp(0.050, 0.022, t)
        braid_pts.append(bun_c + Vector((math.cos(ang) * r_ring, 0.025 * (1.0 - 0.35 * t) + 0.006 * math.sin(ang * 4.0), math.sin(ang) * r_ring * 0.90)))
        braid_rad.append((0.014 * (1.0 - 0.25 * t), 0.012 * (1.0 - 0.25 * t)))
    build_tube_strand(bm, braid_pts, braid_rad, n_sides=6, twist_rate=0.4)

    parts.append((create_mesh_object("Lady_HairLocks", bm, mat, col, subsurf=1, uv_scale=4.0), "HEAD"))
    return parts


def build_hair_gentleman(
    spec: HeadSpec,
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> List[Tuple[bpy.types.Object, str]]:
    parts: List[Tuple[bpy.types.Object, str]] = []
    mat = mats["Mat_Hair"]
    cz, rx, ry, rz = spec.head_center_z, spec.head_rx, spec.head_ry, spec.head_rz

    parts.append((
        build_hair_cap_base("Gent_HairCap", spec, mat, col, 1.042, 0.45, -0.56, part_x=0.36, wave_amp=0.0032),
        "HEAD",
    ))

    bm = bmesh.new()
    wave_pts = [
        Vector((rx * 0.34, -ry * 0.78, cz + rz * 0.74)),
        Vector((rx * 0.02, -ry * 0.93, cz + rz * 0.62)),
        Vector((-rx * 0.44, -ry * 0.86, cz + rz * 0.54)),
        Vector((-rx * 0.84, -ry * 0.54, cz + rz * 0.34)),
        Vector((-rx * 0.97, -ry * 0.04, cz + rz * 0.14)),
    ]
    build_tube_strand(bm, wave_pts, [(0.007, 0.011), (0.012, 0.018), (0.013, 0.019), (0.012, 0.016), (0.008, 0.011)], n_sides=8)

    wave_l = [
        Vector((rx * 0.42, -ry * 0.80, cz + rz * 0.66)),
        Vector((rx * 0.78, -ry * 0.56, cz + rz * 0.40)),
        Vector((rx * 0.97, -ry * 0.06, cz + rz * 0.14)),
    ]
    build_tube_strand(bm, wave_l, [(0.007, 0.011), (0.012, 0.016), (0.008, 0.011)], n_sides=7)

    for sx in (-1.0, 1.0):
        sb_pts = [
            Vector((sx * rx * 0.95, -ry * 0.15, cz + rz * 0.14)),
            Vector((sx * rx * 0.93, -ry * 0.21, cz - rz * 0.15)),
            Vector((sx * rx * 0.85, -ry * 0.25, cz - rz * 0.38)),
        ]
        build_tube_strand(bm, sb_pts, [(0.008, 0.012), (0.008, 0.011), (0.004, 0.007)], n_sides=6)

    parts.append((create_mesh_object("Gent_HairLocks", bm, mat, col, subsurf=1, uv_scale=4.0), "HEAD"))
    return parts


def build_hair_child(
    spec: HeadSpec,
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> List[Tuple[bpy.types.Object, str]]:
    """Adorable natural side-swept storybook fringe & bouncy curls framing Child's cheeks (ZERO forehead pretzels!)."""
    parts: List[Tuple[bpy.types.Object, str]] = []
    mat = mats["Mat_Hair"]
    cz, rx, ry, rz = spec.head_center_z, spec.head_rx, spec.head_ry, spec.head_rz

    # Lower natural fringe hairline slightly so hair frames forehead warmly!
    parts.append((
        build_hair_cap_base("Child_HairCap", spec, mat, col, 1.058, 0.40, -0.58, part_x=-0.30, wave_amp=0.0045),
        "HEAD",
    ))

    bm = bmesh.new()
    # Continuous soft side-swept tousled fringe locks flowing organically from left-side part across forehead!
    fringe_locks = [
        # Sweeping left-to-right gently over brow (blended seamlessly from crown!)
        (
            [
                Vector((-rx * 0.34, -ry * 0.72, cz + rz * 0.76)),
                Vector((-rx * 0.05, -ry * 0.96, cz + rz * 0.54)),
                Vector((+rx * 0.32, -ry * 0.93, cz + rz * 0.42)),
                Vector((+rx * 0.72, -ry * 0.70, cz + rz * 0.34)),
            ],
            [(0.008, 0.012), (0.013, 0.022), (0.013, 0.021), (0.007, 0.012)],
        ),
        (
            [
                Vector((-rx * 0.24, -ry * 0.76, cz + rz * 0.74)),
                Vector((+rx * 0.14, -ry * 0.95, cz + rz * 0.46)),
                Vector((+rx * 0.56, -ry * 0.80, cz + rz * 0.32)),
                Vector((+rx * 0.86, -ry * 0.48, cz + rz * 0.20)),
            ],
            [(0.008, 0.012), (0.012, 0.020), (0.012, 0.018), (0.006, 0.010)],
        ),
        # Soft framing lock on parted side (-X)
        (
            [
                Vector((-rx * 0.36, -ry * 0.74, cz + rz * 0.72)),
                Vector((-rx * 0.70, -ry * 0.68, cz + rz * 0.46)),
                Vector((-rx * 0.96, -ry * 0.30, cz + rz * 0.16)),
                Vector((-rx * 0.98, +ry * 0.05, cz - rz * 0.18)),
            ],
            [(0.008, 0.012), (0.013, 0.020), (0.014, 0.020), (0.007, 0.011)],
        ),
    ]
    for pts, rads in fringe_locks:
        build_tube_strand(bm, pts, rads, n_sides=7)

    # Cozy bouncy winter curls peeking around ears & back nape!
    for side_deg in (-66.0, -96.0, -132.0, 180.0, 132.0, 96.0, 66.0):
        a = math.radians(side_deg)
        pts = [
            Vector((math.sin(a) * rx * 0.98, -math.cos(a) * ry * 0.98, cz + rz * 0.04)),
            Vector((math.sin(a) * rx * 1.07, -math.cos(a) * ry * 1.07, cz - rz * 0.34)),
            Vector((math.sin(a + 0.10) * rx * 0.96, -math.cos(a + 0.10) * ry * 0.96, cz - rz * 0.64)),
        ]
        build_tube_strand(bm, pts, [(0.012, 0.013), (0.017, 0.017), (0.008, 0.009)], n_sides=6)

    parts.append((create_mesh_object("Child_HairCurls", bm, mat, col, subsurf=1, uv_scale=4.0), "HEAD"))
    return parts


def build_santa_hair_and_beard(
    spec: HeadSpec,
    landmarks: Dict[str, Vector],
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> List[Tuple[bpy.types.Object, str]]:
    parts: List[Tuple[bpy.types.Object, str]] = []
    mat = mats["Mat_Beard"]
    cz, rx, ry, rz = spec.head_center_z, spec.head_rx, spec.head_ry, spec.head_rz
    mouth_z = landmarks["mouth_center"].z
    nose_z = landmarks["nose_tip"].z

    bm_h = bmesh.new()
    for deg in (-76.0, -106.0, -142.0, 180.0, 142.0, 106.0, 76.0):
        a = math.radians(deg)
        pts = [
            Vector((math.sin(a) * rx * 0.98, -math.cos(a) * ry * 0.98, cz + rz * 0.24)),
            Vector((math.sin(a) * rx * 1.11, -math.cos(a) * ry * 1.11, cz - rz * 0.24)),
            Vector((math.sin(a) * rx * 1.02, -math.cos(a) * ry * 1.02, cz - rz * 0.80)),
        ]
        build_tube_strand(bm_h, pts, [(0.016, 0.016), (0.025, 0.023), (0.014, 0.014)], n_sides=7)
    parts.append((create_mesh_object("Santa_WhiteHair", bm_h, mat, col, subsurf=1, uv_scale=3.5), "HEAD"))

    # Full plush billowing snow-white Father Christmas beard (continuous cloud-sculpted volume, ZERO vertical stripes!)
    bm_b = bmesh.new()
    nu, nv = 18, 9
    grid, grid_back = [], []
    for vi in range(nv):
        tv = vi / (nv - 1)
        row, row_b = [], []
        for ui in range(nu):
            uf = ui / (nu - 1)
            ang = lerp(-math.radians(92.0), +math.radians(92.0), uf)
            sa, ca = math.sin(ang), math.cos(ang)
            ca_pos = max(0.0, ca)
            w_env = math.sin(math.pi * clamp(0.16 + 0.80 * tv, 0.0, 1.0)) ** 0.50
            if tv > 0.68:
                w_env *= lerp(1.0, 0.34, smoothstep(0.68, 1.0, tv))
            bx = sa * rx * 1.16 * w_env
            top_z = lerp(cz - rz * 0.14, mouth_z - 0.016, ca_pos ** 1.35)
            # Gentle rounded cloud-scallop along bottom silhouette
            scallop = 0.012 * math.cos(ang * 3.0) * (tv ** 1.4)
            bot_z = lerp(cz - rz * 1.36, cz - rz * 2.22, ca_pos ** 1.25) - scallop
            bz = lerp(top_z, bot_z, tv)
            # Plush billowing softness without sharp vertical grooves!
            puff = 0.048 * math.sin(tv * math.pi) * (0.58 + 0.42 * ca_pos)
            wave = 0.0045 * math.sin(ang * 4.0 + tv * 3.0) * math.sin(tv * math.pi)
            by = -(ry * lerp(0.92, 0.80, tv) * ca + puff + wave) - 0.016 * (1.0 - tv) * (ca_pos ** 2)
            row.append(bm_b.verts.new(Vector((bx, by, bz))))
            thick = 0.042 * math.sin(clamp(0.15 + 0.82 * tv, 0.0, 1.0) * math.pi) + 0.012
            row_b.append(bm_b.verts.new(Vector((bx * 0.86, by + thick, bz + 0.006))))
        grid.append(row)
        grid_back.append(row_b)

    for vi in range(nv - 1):
        for ui in range(nu - 1):
            bm_b.faces.new((grid[vi][ui], grid[vi + 1][ui], grid[vi + 1][ui + 1], grid[vi][ui + 1]))
            bm_b.faces.new((grid_back[vi][ui], grid_back[vi][ui + 1], grid_back[vi + 1][ui + 1], grid_back[vi + 1][ui]))
        bm_b.faces.new((grid[vi][0], grid_back[vi][0], grid_back[vi + 1][0], grid[vi + 1][0]))
        bm_b.faces.new((grid[vi][-1], grid[vi + 1][-1], grid_back[vi + 1][-1], grid_back[vi][-1]))
    for ui in range(nu - 1):
        bm_b.faces.new((grid[0][ui], grid[0][ui + 1], grid_back[0][ui + 1], grid_back[0][ui]))
        bm_b.faces.new((grid[-1][ui], grid_back[-1][ui], grid_back[-1][ui + 1], grid[-1][ui + 1]))

    parts.append((create_mesh_object("Santa_Beard", bm_b, mat, col, subsurf=1, uv_scale=3.5), "BEARD"))

    bm_m = bmesh.new()
    for sx in (-1.0, 1.0):
        m_pts = [
            Vector((sx * 0.003, -ry * 1.01 - 0.014, (nose_z + mouth_z) * 0.5 + 0.004)),
            Vector((sx * 0.026, -ry * 1.00 - 0.022, mouth_z + 0.012)),
            Vector((sx * 0.058, -ry * 0.90 - 0.016, mouth_z + 0.003)),
            Vector((sx * 0.086, -ry * 0.74 - 0.006, mouth_z - 0.002)),
            Vector((sx * 0.104, -ry * 0.62, mouth_z + 0.011)),
        ]
        build_tube_strand(bm_m, m_pts, [(0.015, 0.012), (0.020, 0.017), (0.019, 0.015), (0.013, 0.011), (0.006, 0.006)], n_sides=6)
    parts.append((create_mesh_object("Santa_Mustache", bm_m, mat, col, subsurf=1, uv_scale=5.0), "HEAD"))
    return parts


def build_gentleman_beard(
    spec: HeadSpec,
    landmarks: Dict[str, Vector],
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Rich continuous volumetric full Victorian gentleman/artisan beard & neatly groomed mustache (ZERO gaps!)."""
    bm = bmesh.new()
    cz, rx, ry, rz = spec.head_center_z, spec.head_rx, spec.head_ry, spec.head_rz
    mouth_z = landmarks["mouth_center"].z
    nose_z = landmarks["nose_tip"].z

    # Continuous full jaw-hugging sculpted beard volume!
    nu, nv = 15, 7
    grid, grid_back = [], []
    for vi in range(nv):
        tv = vi / (nv - 1)
        row, row_b = [], []
        for ui in range(nu):
            uf = ui / (nu - 1)
            ang = lerp(-math.radians(86.0), +math.radians(86.0), uf)
            sa, ca = math.sin(ang), math.cos(ang)
            ca_pos = max(0.0, ca)
            w_env = lerp(1.0, 0.56, smoothstep(0.45, 1.0, tv))
            bx = sa * rx * 0.98 * w_env
            top_z = lerp(cz - rz * 0.14, mouth_z - 0.015, ca_pos ** 1.5)
            bot_z = lerp(cz - rz * 0.94, cz - rz * 1.34, ca_pos ** 1.2)
            bz = lerp(top_z, bot_z, tv)
            puff = 0.018 * math.sin(tv * math.pi) * (0.55 + 0.45 * ca_pos)
            wave = 0.004 * math.sin(ang * 7.0 + tv * 3.0) * math.sin(tv * math.pi)
            by = -(ry * lerp(0.92, 0.80, tv) * ca + puff + wave) - 0.010 * (1.0 - tv) * (ca_pos ** 2)
            row.append(bm.verts.new(Vector((bx, by, bz))))
            thick = 0.022 * math.sin(clamp(0.15 + 0.80 * tv, 0.0, 1.0) * math.pi) + 0.008
            row_b.append(bm.verts.new(Vector((bx * 0.84, by + thick, bz + 0.005))))
        grid.append(row)
        grid_back.append(row_b)

    for vi in range(nv - 1):
        for ui in range(nu - 1):
            bm.faces.new((grid[vi][ui], grid[vi + 1][ui], grid[vi + 1][ui + 1], grid[vi][ui + 1]))
            bm.faces.new((grid_back[vi][ui], grid_back[vi][ui + 1], grid_back[vi + 1][ui + 1], grid_back[vi + 1][ui]))
        bm.faces.new((grid[vi][0], grid_back[vi][0], grid_back[vi + 1][0], grid[vi + 1][0]))
        bm.faces.new((grid[vi][-1], grid[vi + 1][-1], grid_back[vi + 1][-1], grid_back[vi][-1]))
    for ui in range(nu - 1):
        bm.faces.new((grid[0][ui], grid[0][ui + 1], grid_back[0][ui + 1], grid_back[0][ui]))
        bm.faces.new((grid[-1][ui], grid_back[-1][ui], grid_back[-1][ui + 1], grid[-1][ui + 1]))

    # Groomed handlebar Victorian mustache framing upper lip cleanly!
    for sx in (-1.0, 1.0):
        m_pts = [
            Vector((sx * 0.003, -ry * 1.00 - 0.009, (nose_z + mouth_z) * 0.5 + 0.002)),
            Vector((sx * 0.024, -ry * 0.98 - 0.013, mouth_z + 0.009)),
            Vector((sx * 0.048, -ry * 0.87 - 0.008, mouth_z + 0.001)),
            Vector((sx * 0.068, -ry * 0.74, mouth_z - 0.002)),
        ]
        build_tube_strand(bm, m_pts, [(0.009, 0.007), (0.012, 0.010), (0.011, 0.009), (0.005, 0.005)], n_sides=7)

    return create_mesh_object("FacialHair_Beard", bm, mats["Mat_Beard"], col, subsurf=1, uv_scale=4.0)


# =============================================================================
# SWITCHABLE HATS & SPECTACLES (PARENTED TO HEAD BONE)
# =============================================================================

def build_santa_spectacles(
    spec: HeadSpec,
    landmarks: Dict[str, Vector],
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    eye_l, eye_r = landmarks["eye_l"], landmarks["eye_r"]
    lens_y = eye_l.y - spec.eye_radius * 1.50
    lens_z = eye_l.z - 0.002
    lens_r = spec.eye_radius * 1.24
    wire_r = 0.0016

    bm_f = bmesh.new()
    for sx, ec in ((+1.0, eye_l), (-1.0, eye_r)):
        rim_pts = [Vector((ec.x + math.cos(2.0 * math.pi * (k % 14) / 14.0) * lens_r, lens_y, lens_z + math.sin(2.0 * math.pi * (k % 14) / 14.0) * lens_r)) for k in range(15)]
        build_tube_strand(bm_f, rim_pts, [(wire_r, wire_r)] * len(rim_pts), n_sides=4, cap_start=False, cap_end=False)
        arm_pts = [
            Vector((ec.x + sx * lens_r, lens_y, lens_z + 0.002)),
            Vector((sx * spec.head_rx * 1.04, lens_y + 0.048, lens_z + 0.004)),
            Vector((sx * spec.head_rx * 1.04, spec.head_ry * 0.05, lens_z + 0.005)),
            Vector((sx * spec.head_rx * 0.98, spec.head_ry * 0.22, lens_z - 0.015)),
        ]
        build_tube_strand(bm_f, arm_pts, [(wire_r, wire_r)] * 4, n_sides=4)

    br_pts = [
        Vector((-eye_l.x + lens_r, lens_y, lens_z + 0.002)),
        Vector((0.0, lens_y - 0.006, lens_z + 0.009)),
        Vector((+eye_l.x - lens_r, lens_y, lens_z + 0.002)),
    ]
    build_tube_strand(bm_f, br_pts, [(wire_r * 1.1, wire_r * 1.1)] * 3, n_sides=4)
    frame_obj = create_mesh_object("Santa_SpecFrame", bm_f, mats["Mat_Brass"], col, subsurf=0, uv_scale=10.0)

    bm_g = bmesh.new()
    for ec in (eye_l, eye_r):
        center_v = bm_g.verts.new(Vector((ec.x, lens_y - 0.0022, lens_z)))
        ring_v = [bm_g.verts.new(Vector((ec.x + math.cos(2.0 * math.pi * k / 12.0) * (lens_r * 0.96), lens_y, lens_z + math.sin(2.0 * math.pi * k / 12.0) * (lens_r * 0.96)))) for k in range(12)]
        for k in range(12):
            bm_g.faces.new((center_v, ring_v[(k + 1) % 12], ring_v[k]))
    glass_obj = create_mesh_object("Santa_SpecGlass", bm_g, mats["Mat_Glass"], col, subsurf=0, uv_scale=10.0)

    spec_obj, _ = join_objects_with_part_tags("Santa_Spectacles", [(frame_obj, "HEAD"), (glass_obj, "HEAD")], col)
    return spec_obj


def build_hat_tophat(spec: HeadSpec, mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> bpy.types.Object:
    z0 = spec.head_center_z + spec.head_rz * 0.56
    rx, ry = spec.head_rx * 1.07, spec.head_ry * 1.07
    hat_ring_data = [
        (0.018, 1.48, 1.42, 0.022),
        (0.000, 1.24, 1.22, 0.005),
        (0.004, 1.01, 1.01, 0.000),
        (0.055, 0.96, 0.96, 0.000),
        (0.135, 1.02, 1.02, 0.000),
        (0.188, 1.09, 1.09, 0.000),
        (0.194, 0.94, 0.94, 0.000),
    ]
    def ring_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 20
        sa, ca = math.sin(a), math.cos(a)
        zo, s_x, s_y, cz_s = hat_ring_data[v_i]
        return Vector((sa * rx * s_x, -ca * ry * s_y, z0 + zo + cz_s * (sa * sa) - cz_s * 0.35 * (ca * ca)))

    main_obj = build_lofted_shell("TH_Main", ring_fn, 20, len(hat_ring_data), mats["Mat_Hat"], col, cap_bottom=True, subsurf=0)
    def band_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 20
        zo = 0.004 if v_i == 0 else 0.044
        sc = 1.035 if v_i == 0 else 0.995
        return Vector((math.sin(a) * rx * sc, -math.cos(a) * ry * sc, z0 + zo))
    band_obj = build_lofted_shell("TH_Band", band_fn, 20, 2, mats["Mat_HatBand"], col, subsurf=0)
    hat_obj, _ = join_objects_with_part_tags("Hat_TopHat", [(main_obj, "H"), (band_obj, "H")], col)
    return hat_obj


def build_hat_bowler(spec: HeadSpec, mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> bpy.types.Object:
    z0 = spec.head_center_z + spec.head_rz * 0.54
    rx, ry = spec.head_rx * 1.08, spec.head_ry * 1.08
    rings = [
        (0.018, 1.32, 1.30, 0.018),
        (0.000, 1.18, 1.18, 0.004),
        (0.005, 1.02, 1.02, 0.000),
        (0.055, 1.00, 1.00, 0.000),
        (0.100, 0.88, 0.88, 0.000),
        (0.132, 0.62, 0.62, 0.000),
        (0.146, 0.25, 0.25, 0.000),
    ]
    def ring_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 20
        sa, ca = math.sin(a), math.cos(a)
        zo, sx, sy, cs = rings[v_i]
        return Vector((sa * rx * sx, -ca * ry * sy, z0 + zo + cs * (sa * sa)))

    main_obj = build_lofted_shell("BW_Main", ring_fn, 20, len(rings), mats["Mat_Hat"], col, cap_bottom=True, subsurf=0)
    def band_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 20
        return Vector((math.sin(a) * rx * 1.04, -math.cos(a) * ry * 1.04, z0 + (0.005 if v_i == 0 else 0.034)))
    band_obj = build_lofted_shell("BW_Band", band_fn, 20, 2, mats["Mat_HatBand"], col, subsurf=0)
    hat_obj, _ = join_objects_with_part_tags("Hat_Bowler", [(main_obj, "H"), (band_obj, "H")], col)
    return hat_obj


def build_hat_furcap(
    name: str,
    spec: HeadSpec,
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
    tilted: bool = False,
) -> bpy.types.Object:
    z0 = spec.head_center_z + spec.head_rz * 0.54
    rx, ry = spec.head_rx * 1.10, spec.head_ry * 1.10
    rot = Matrix.Rotation(math.radians(-6.5 if tilted else 0.0), 4, "Y")
    center = Vector((0.0, 0.004, z0 + 0.030))

    cuff_obj = build_fur_ring(
        f"{name}_FurCuff", center, rx=rx * 1.04, ry=ry * 1.04,
        tube_r=0.038 * (rx / 0.10), mat=mats["Mat_FurTrim"], col=col,
        n_u=18, n_v=7, puff_amp=0.006, axis_rot=rot,
    )
    def crown_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 18
        tv = v_i / 4.0
        r_sc = lerp(0.96, 0.18, tv ** 1.4)
        pt = Vector((math.sin(a) * rx * r_sc, -math.cos(a) * ry * r_sc, lerp(0.014, 0.086, math.sin(tv * math.pi * 0.5))))
        return center + (rot @ pt)
    crown_obj = build_lofted_shell(f"{name}_Crown", crown_fn, 18, 5, mats["Mat_Hat"], col, cap_bottom=True, subsurf=0)
    hat_obj, _ = join_objects_with_part_tags(name, [(cuff_obj, "H"), (crown_obj, "H")], col)
    return hat_obj


def build_hat_bonnet(spec: HeadSpec, mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> bpy.types.Object:
    cz, rx, ry, rz = spec.head_center_z, spec.head_rx * 1.12, spec.head_ry * 1.12, spec.head_rz
    z0 = cz + rz * 0.44

    def bonnet_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 20
        sa, ca = math.sin(a), math.cos(a)
        rings = [
            (0.000, 1.38, 1.32, -0.022),
            (0.012, 1.14, 1.14, -0.006),
            (0.048, 1.04, 1.04, +0.005),
            (0.095, 0.86, 0.88, +0.012),
            (0.125, 0.48, 0.50, +0.014),
            (0.135, 0.14, 0.14, +0.014),
        ]
        zo, sx, sy, yc = rings[v_i]
        brim_arch = 0.028 * max(0.0, ca) if v_i == 0 else (0.012 * max(0.0, ca) if v_i == 1 else 0.0)
        return Vector((sa * rx * sx, -ca * ry * sy + yc - 0.010, z0 + zo + brim_arch + 0.020 * ca))

    main_obj = build_lofted_shell("BN_Main", bonnet_fn, 20, 6, mats["Mat_Hat"], col, cap_bottom=True, subsurf=0)

    bm_f = bmesh.new()
    fur_pts = [
        Vector((math.sin(a) * rx * 1.32, -math.cos(a) * ry * 1.28 - 0.030, z0 + 0.008 + 0.044 * max(0.0, math.cos(a))))
        for a in (lerp(-math.radians(105.0), +math.radians(105.0), k / 12.0) for k in range(13))
    ]
    build_tube_strand(bm_f, fur_pts, [(0.014, 0.014)] * len(fur_pts), n_sides=7)
    fur_obj = create_mesh_object("BN_Fur", bm_f, mats["Mat_FurTrim"], col, subsurf=0, uv_scale=4.0)

    def band_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 20
        return Vector((math.sin(a) * rx * 1.10, -math.cos(a) * ry * 1.10 - 0.012, z0 + (0.014 if v_i == 0 else 0.038) + 0.018 * math.cos(a)))
    band_obj = build_lofted_shell("BN_Band", band_fn, 20, 2, mats["Mat_HatBand"], col, subsurf=0)

    bm_bow = bmesh.new()
    bow_c = Vector((rx * 1.12, -ry * 0.25, z0 + 0.036))
    for dir_y in (-1.0, 1.0):
        b_pts = [
            bow_c,
            bow_c + Vector((0.022, dir_y * 0.024, 0.016)),
            bow_c + Vector((0.026, dir_y * 0.034, 0.002)),
            bow_c + Vector((0.016, dir_y * 0.018, -0.012)),
            bow_c,
        ]
        build_tube_strand(bm_bow, b_pts, [(0.006, 0.009), (0.008, 0.013), (0.009, 0.014), (0.007, 0.011), (0.006, 0.009)], n_sides=6)
    bow_obj = create_mesh_object("BN_Bow", bm_bow, mats["Mat_HatBand"], col, subsurf=0, uv_scale=5.0)

    hat_obj, _ = join_objects_with_part_tags("Hat_Bonnet", [(main_obj, "H"), (fur_obj, "H"), (band_obj, "H"), (bow_obj, "H")], col)
    return hat_obj


def build_hat_tyrolean(spec: HeadSpec, mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> bpy.types.Object:
    z0 = spec.head_center_z + spec.head_rz * 0.54
    rx, ry = spec.head_rx * 1.08, spec.head_ry * 1.08
    rings = [
        (0.005, 1.44, 1.46),
        (0.000, 1.20, 1.22),
        (0.006, 1.02, 1.02),
        (0.068, 0.92, 0.98),
        (0.118, 0.68, 0.86),
        (0.145, 0.22, 0.52),
    ]
    def ring_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 20
        sa, ca = math.sin(a), math.cos(a)
        zo, sx, sy = rings[v_i]
        snap = (-0.018 * ca) if v_i == 0 else (-0.007 * ca if v_i == 1 else 0.0)
        crease = -0.014 * (1.0 - abs(sa)) if v_i == len(rings) - 1 else 0.0
        return Vector((sa * rx * sx, -ca * ry * sy, z0 + zo + snap + crease))

    main_obj = build_lofted_shell("TY_Main", ring_fn, 20, len(rings), mats["Mat_Hat"], col, cap_bottom=True, subsurf=0)
    cord_obj = build_fur_ring("TY_Cord", Vector((0.0, 0.0, z0 + 0.020)), rx * 1.04, ry * 1.04, 0.0085, mats["Mat_HatBand"], col, n_u=18, n_v=6, puff_amp=0.0012)
    bm_f = bmesh.new()
    f_pts = [Vector((rx * 1.02, -ry * 0.08, z0 + 0.022)), Vector((rx * 1.12, +ry * 0.06, z0 + 0.085)), Vector((rx * 1.22, +ry * 0.24, z0 + 0.148)), Vector((rx * 1.30, +ry * 0.42, z0 + 0.195))]
    build_tube_strand(bm_f, f_pts, [(0.004, 0.004), (0.004, 0.014), (0.003, 0.015), (0.002, 0.005)], n_sides=6)
    feather_obj = create_mesh_object("TY_Feather", bm_f, mats["Mat_FurTrim"], col, subsurf=0, uv_scale=6.0)
    hat_obj, _ = join_objects_with_part_tags("Hat_Tyrolean", [(main_obj, "H"), (cord_obj, "H"), (feather_obj, "H")], col)
    return hat_obj


def build_hat_chefcap(spec: HeadSpec, mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> bpy.types.Object:
    z0 = spec.head_center_z + spec.head_rz * 0.56
    rx, ry = spec.head_rx * 1.08, spec.head_ry * 1.08
    rings = [
        (0.000, 1.02, 1.02, 0.000),
        (0.056, 1.04, 1.04, 0.000),
        (0.082, 1.26, 1.26, 0.014),
        (0.148, 1.44, 1.42, 0.019),
        (0.215, 1.24, 1.22, 0.015),
        (0.258, 0.72, 0.72, 0.007),
        (0.272, 0.20, 0.20, 0.000),
    ]
    def ring_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 24
        sa, ca = math.sin(a), math.cos(a)
        zo, sx, sy, pl = rings[v_i]
        pleat = pl * math.sin(a * 10.0)
        return Vector((sa * (rx * sx + pleat), -ca * (ry * sy + pleat) + 0.008 * (v_i / 6.0), z0 + zo))
    return build_lofted_shell("Hat_ChefCap", ring_fn, 24, len(rings), mats["Mat_Hat"], col, cap_bottom=True, subsurf=0)


def build_hat_conductorcap(spec: HeadSpec, mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> bpy.types.Object:
    z0 = spec.head_center_z + spec.head_rz * 0.54
    rx, ry = spec.head_rx * 1.07, spec.head_ry * 1.07
    rings = [
        (0.000, 1.02, 1.02, 0.000),
        (0.038, 1.04, 1.04, 0.000),
        (0.095, 1.20, 1.24, -0.012),
        (0.116, 1.12, 1.16, -0.010),
        (0.118, 0.62, 0.64, -0.005),
        (0.116, 0.16, 0.16, 0.000),
    ]
    def ring_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 20
        sa, ca = math.sin(a), math.cos(a)
        zo, sx, sy, yc = rings[v_i]
        return Vector((sa * rx * sx, -ca * ry * sy + yc, z0 + zo + (0.022 * max(0.0, ca) if v_i >= 2 else 0.0)))

    main_obj = build_lofted_shell("CC_Main", ring_fn, 20, len(rings), mats["Mat_Hat"], col, cap_bottom=True, subsurf=0)
    band_obj = build_fur_ring("CC_Band", Vector((0.0, 0.0, z0 + 0.018)), rx * 1.05, ry * 1.05, 0.010, mats["Mat_HatBand"], col, n_u=18, n_v=6, puff_amp=0.001)

    def visor_fn(u_i: int, v_i: int) -> Vector:
        a = lerp(-math.radians(74.0), +math.radians(74.0), u_i / 10.0)
        sa, ca = math.sin(a), math.cos(a)
        ext = 0.068 * (ca ** 1.15)
        t = v_i / 3.0
        return Vector((sa * rx * lerp(1.03, 0.98, t), -ca * ry * 1.03 - ext * t, z0 + lerp(0.004, -0.022, t)))
    visor_obj = build_thick_curved_panel("CC_Visor", visor_fn, 11, 4, 0.005, mats["Mat_Boots"], col, subsurf=0, uv_scale=5.0)

    bm_b = bmesh.new()
    badge_c = Vector((0.0, -ry * 1.16, z0 + 0.066))
    bmesh.ops.create_uvsphere(bm_b, u_segments=8, v_segments=5, radius=1.0)
    for v in bm_b.verts:
        v.co = Vector((v.co.x * 0.022, v.co.y * 0.008, v.co.z * 0.017)) + badge_c
    for sx in (-1.0, 1.0):
        build_tube_strand(bm_b, [badge_c + Vector((sx * 0.016, 0.001, 0.0)), badge_c + Vector((sx * 0.044, 0.008, 0.006))], [(0.004, 0.007), (0.002, 0.003)], n_sides=4)
    badge_obj = create_mesh_object("CC_Badge", bm_b, mats["Mat_Brass"], col, subsurf=0, uv_scale=8.0)

    hat_obj, _ = join_objects_with_part_tags("Hat_ConductorCap", [(main_obj, "H"), (band_obj, "H"), (visor_obj, "H"), (badge_obj, "H")], col)
    return hat_obj


def build_hat_beanie(spec: HeadSpec, mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> bpy.types.Object:
    z0 = spec.head_center_z + spec.head_rz * 0.42
    rx, ry = spec.head_rx * 1.09, spec.head_ry * 1.09

    cuff_obj = build_fur_ring("BN_Cuff", Vector((0.0, 0.006, z0 + 0.016)), rx * 1.04, ry * 1.04, 0.022, mats["Mat_HatBand"], col, n_u=18, n_v=7, puff_amp=0.002, z_wave_fn=lambda u: 0.014 * math.cos(u))
    def dome_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 20
        sa, ca = math.sin(a), math.cos(a)
        tv = v_i / 5.0
        r_sc = math.cos(tv * math.pi * 0.48) * 1.06
        rib = 0.0035 * math.sin(a * 10.0) * math.sin(tv * math.pi)
        return Vector((sa * (rx * r_sc + rib), -ca * (ry * r_sc + rib) + 0.022 * (tv ** 1.4), z0 + 0.022 + 0.115 * math.sin(tv * math.pi * 0.5) + 0.012 * ca * (1.0 - tv)))
    dome_obj = build_lofted_shell("BN_Dome", dome_fn, 20, 6, mats["Mat_Hat"], col, cap_bottom=True, subsurf=0)

    bm_p = bmesh.new()
    pom_c = Vector((0.0, 0.026, z0 + 0.152))
    bmesh.ops.create_icosphere(bm_p, subdivisions=2, radius=0.036)
    for v in bm_p.verts:
        v.co = v.co * (1.0 + 0.14 * pseudo_noise(v.co.x * 3.0, v.co.y * 3.0, v.co.z * 3.0)) + pom_c
    pom_obj = create_mesh_object("BN_Pom", bm_p, mats["Mat_FurTrim"], col, subsurf=0, uv_scale=6.0)

    hat_obj, _ = join_objects_with_part_tags("Hat_Beanie", [(cuff_obj, "H"), (dome_obj, "H"), (pom_obj, "H")], col)
    return hat_obj


# =============================================================================
# 3. STANDARDIZED A-POSE ARMATURE & ANALYTICAL SMOOTH SKINNING ENGINE
# =============================================================================

def align_bone_x_axis(eb: bpy.types.EditBone, desired_x: Vector) -> None:
    y_dir = (eb.tail - eb.head).normalized()
    x_proj = desired_x - y_dir * desired_x.dot(y_dir)
    if x_proj.length < 1e-6:
        x_proj = Vector((1.0, 0.0, 0.0))
    else:
        x_proj.normalize()
    z_dir = x_proj.cross(y_dir).normalized()
    eb.align_roll(z_dir)


@dataclass
class RigLayout:
    hips_z: float
    spine_z: float
    chest_z: float
    neck_z: float
    head_z: float
    head_top_z: float
    jaw_pivot: Vector
    jaw_tip: Vector
    eye_l: Vector
    eye_r: Vector
    shoulder_x: float
    shoulder_z: float
    arm_angle_deg: float
    upper_arm_len: float
    forearm_len: float
    hand_len: float
    hip_x: float
    thigh_z: float
    knee_z: float
    ankle_z: float
    foot_len: float
    coat_start_z: float
    coat_hem_z: float
    coat_radius: float
    scarf_pts: Optional[Tuple[Vector, Vector, Vector]] = None
    hat_tail_pts: Optional[Tuple[Vector, Vector, Vector]] = None


def compute_limb_joints(layout: RigLayout) -> Dict[str, Vector]:
    ang = math.radians(layout.arm_angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    joints: Dict[str, Vector] = {}
    for side, sx in (("L", +1.0), ("R", -1.0)):
        clav = Vector((sx * 0.032, 0.0, layout.shoulder_z))
        sh = Vector((sx * layout.shoulder_x, 0.006, layout.shoulder_z))
        el = sh + Vector((sx * ca * layout.upper_arm_len, +0.014, -sa * layout.upper_arm_len))
        wr = el + Vector((sx * ca * layout.forearm_len, -0.024, -sa * layout.forearm_len))
        hd = wr + Vector((sx * ca * layout.hand_len, -0.018, -sa * layout.hand_len))
        joints[f"clav_{side}"] = clav
        joints[f"shoulder_{side}"] = sh
        joints[f"elbow_{side}"] = el
        joints[f"wrist_{side}"] = wr
        joints[f"hand_tip_{side}"] = hd

        hip = Vector((sx * layout.hip_x, 0.0, layout.thigh_z))
        knee = Vector((sx * layout.hip_x, -0.008, layout.knee_z))
        ankle = Vector((sx * layout.hip_x, 0.006, layout.ankle_z))
        toe = Vector((sx * layout.hip_x, -layout.foot_len * 0.65, 0.022))
        joints[f"hip_{side}"] = hip
        joints[f"knee_{side}"] = knee
        joints[f"ankle_{side}"] = ankle
        joints[f"toe_{side}"] = toe
    return joints


def build_character_armature(
    arch_name: str,
    layout: RigLayout,
    joints: Dict[str, Vector],
    col: bpy.types.Collection,
) -> Tuple[bpy.types.Object, Dict[str, Tuple[Vector, Vector]]]:
    arm_data = bpy.data.armatures.new(f"{arch_name}_ArmData")
    arm_obj = bpy.data.objects.new(arch_name, arm_data)
    col.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    bone_segs: Dict[str, Tuple[Vector, Vector]] = {}

    def add_bone(
        name: str,
        head: Vector,
        tail: Vector,
        parent: Optional[bpy.types.EditBone] = None,
        desired_x: Vector = Vector((1.0, 0.0, 0.0)),
    ) -> bpy.types.EditBone:
        eb = arm_data.edit_bones.new(name)
        eb.head = head
        eb.tail = tail
        if parent is not None:
            eb.parent = parent
            eb.use_connect = False
        align_bone_x_axis(eb, desired_x)
        bone_segs[name] = (head.copy(), tail.copy())
        return eb

    b_hips = add_bone("Hips", Vector((0, 0, layout.hips_z)), Vector((0, 0, layout.spine_z)))
    b_spine = add_bone("Spine", Vector((0, 0, layout.spine_z)), Vector((0, 0, layout.chest_z)), b_hips)
    b_chest = add_bone("Chest", Vector((0, 0, layout.chest_z)), Vector((0, 0, layout.neck_z)), b_spine)
    b_neck = add_bone("Neck", Vector((0, 0, layout.neck_z)), Vector((0, 0, layout.head_z)), b_chest)
    b_head = add_bone("Head", Vector((0, 0, layout.head_z)), Vector((0, 0, layout.head_top_z)), b_neck)

    add_bone("Jaw", layout.jaw_pivot, layout.jaw_tip, b_head, desired_x=Vector((1.0, 0.0, 0.0)))
    add_bone("Eyelid_L", layout.eye_l, layout.eye_l + Vector((0.0, 0.0, 0.032)), b_head, desired_x=Vector((1.0, 0.0, 0.0)))
    add_bone("Eyelid_R", layout.eye_r, layout.eye_r + Vector((0.0, 0.0, 0.032)), b_head, desired_x=Vector((1.0, 0.0, 0.0)))

    if layout.hat_tail_pts is not None:
        ht0, ht1, ht2 = layout.hat_tail_pts
        b_ht1 = add_bone("HatTail_1", ht0, ht1, b_head)
        add_bone("HatTail_2", ht1, ht2, b_ht1)

    for side in ("L", "R"):
        b_sh = add_bone(f"Shoulder_{side}", joints[f"clav_{side}"], joints[f"shoulder_{side}"], b_chest, desired_x=Vector((0.0, -1.0, 0.0)))
        b_ua = add_bone(f"UpperArm_{side}", joints[f"shoulder_{side}"], joints[f"elbow_{side}"], b_sh, desired_x=Vector((1.0, 0.0, 0.0)))
        b_fa = add_bone(f"Forearm_{side}", joints[f"elbow_{side}"], joints[f"wrist_{side}"], b_ua, desired_x=Vector((1.0, 0.0, 0.0)))
        add_bone(f"Hand_{side}", joints[f"wrist_{side}"], joints[f"hand_tip_{side}"], b_fa, desired_x=Vector((1.0, 0.0, 0.0)))

    if layout.scarf_pts is not None:
        sc0, sc1, sc2 = layout.scarf_pts
        b_sc1 = add_bone("Scarf_1", sc0, sc1, b_chest, desired_x=Vector((1.0, 0.0, 0.0)))
        add_bone("Scarf_2", sc1, sc2, b_sc1, desired_x=Vector((1.0, 0.0, 0.0)))

    for side in ("L", "R"):
        b_th = add_bone(f"Thigh_{side}", joints[f"hip_{side}"], joints[f"knee_{side}"], b_hips, desired_x=Vector((1.0, 0.0, 0.0)))
        b_shn = add_bone(f"Shin_{side}", joints[f"knee_{side}"], joints[f"ankle_{side}"], b_th, desired_x=Vector((1.0, 0.0, 0.0)))
        add_bone(f"Foot_{side}", joints[f"ankle_{side}"], joints[f"toe_{side}"], b_shn, desired_x=Vector((1.0, 0.0, 0.0)))

    r_c = layout.coat_radius
    z_cs, z_ch = layout.coat_start_z, layout.coat_hem_z
    add_bone("CoatFront", Vector((0.0, -r_c, z_cs)), Vector((0.0, -r_c * 1.18, z_ch)), b_hips, desired_x=Vector((1.0, 0.0, 0.0)))
    add_bone("CoatBack", Vector((0.0, +r_c, z_cs)), Vector((0.0, +r_c * 1.18, z_ch)), b_hips, desired_x=Vector((1.0, 0.0, 0.0)))
    add_bone("Coat_L", Vector((+r_c, 0.0, z_cs)), Vector((+r_c * 1.18, 0.0, z_ch)), b_hips, desired_x=Vector((0.0, -1.0, 0.0)))
    add_bone("Coat_R", Vector((-r_c, 0.0, z_cs)), Vector((-r_c * 1.18, 0.0, z_ch)), b_hips, desired_x=Vector((0.0, -1.0, 0.0)))

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj, bone_segs


def bind_skinned_mesh_analytical(
    mesh_obj: bpy.types.Object,
    part_tags: List[str],
    arm_obj: bpy.types.Object,
    bone_segs: Dict[str, Tuple[Vector, Vector]],
    layout: RigLayout,
    landmarks: Dict[str, Vector],
    joints: Dict[str, Vector],
    is_full_skirt: bool = False,
) -> None:
    mesh_obj.parent = arm_obj
    mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj

    vgroups = {b_name: mesh_obj.vertex_groups.new(name=b_name) for b_name in bone_segs.keys()}

    mouth_z = landmarks["mouth_center"].z
    head_z, neck_z, chest_z, spine_z = layout.head_z, layout.neck_z, layout.chest_z, layout.spine_z
    coat_start_z, coat_hem_z = layout.coat_start_z, layout.coat_hem_z

    def write_weights(vi: int, wmap: Dict[str, float]) -> None:
        items = [(k, v) for k, v in wmap.items() if v > 1e-4 and k in vgroups]
        if not items:
            vgroups["Hips"].add([vi], 1.0, "REPLACE")
            return
        items.sort(key=lambda kv: kv[1], reverse=True)
        items = items[:4]
        total = sum(v for _, v in items)
        for k, v in items:
            vgroups[k].add([vi], v / total, "REPLACE")

    for vi, vert in enumerate(mesh_obj.data.vertices):
        p = vert.co
        tag = part_tags[vi] if vi < len(part_tags) else "TORSO"
        w: Dict[str, float] = {}

        if tag == "EYELID_L":
            w["Eyelid_L"] = 1.0
        elif tag == "EYELID_R":
            w["Eyelid_R"] = 1.0

        elif tag == "HEAD":
            if p.z < head_z + 0.015:
                t_hn = smoothstep(neck_z - 0.015, head_z + 0.015, p.z)
                w["Neck"] = 1.0 - t_hn
                w["Head"] = t_hn
            else:
                w["Head"] = 1.0

            if p.y < -0.018 and p.z < mouth_z + 0.002 and p.z > neck_z + 0.012:
                t_below = smoothstep(mouth_z + 0.001, mouth_z - 0.014, p.z)
                t_fwd = smoothstep(-0.018, -0.056, p.y)
                t_lat = smoothstep(0.064, 0.026, abs(p.x))
                t_above_neck = smoothstep(neck_z + 0.012, neck_z + 0.046, p.z)
                jaw_w = clamp(t_below * t_fwd * t_lat * t_above_neck, 0.0, 0.94)
                if jaw_w > 0.01:
                    h_rem = 1.0 - jaw_w
                    for k in list(w.keys()):
                        w[k] *= h_rem
                    w["Jaw"] = jaw_w

        elif tag == "BEARD":
            t_below = smoothstep(mouth_z + 0.003, mouth_z - 0.052, p.z)
            t_fwd = smoothstep(-0.012, -0.058, p.y)
            t_center = smoothstep(0.108, 0.034, abs(p.x))
            jaw_w = clamp(t_below * t_fwd * t_center * 0.88, 0.0, 0.88)
            w["Jaw"] = jaw_w
            w["Head"] = 1.0 - jaw_w

        elif tag == "SANTA_HAT":
            if "HatTail_1" in bone_segs and "HatTail_2" in bone_segs:
                h1_a, h1_b = bone_segs["HatTail_1"]
                h2_a, h2_b = bone_segs["HatTail_2"]
                d1, t1 = dist_point_to_segment(p, h1_a, h1_b)
                d2, t2 = dist_point_to_segment(p, h2_a, h2_b)
                if p.x < h1_a.x - 0.02 and p.y < h1_a.y + 0.04:
                    w["Head"] = 1.0
                else:
                    w_head = gauss(max(0.0, p.x - (h1_a.x - 0.03)), 0.055)
                    w_t1 = gauss(d1, 0.075) * (0.35 + 0.65 * (1.0 - t1))
                    w_t2 = gauss(d2, 0.085) * (0.35 + 0.65 * t2)
                    if (p - h2_b).length < 0.078:
                        w_t2 += 2.5
                    w["Head"] = w_head
                    w["HatTail_1"] = w_t1
                    w["HatTail_2"] = w_t2
            else:
                w["Head"] = 1.0

        elif tag == "SCARF_NECK":
            t_n = smoothstep(chest_z + 0.02, head_z, p.z)
            w["Chest"] = 1.0 - t_n * 0.45
            w["Neck"] = t_n * 0.45

        elif tag == "SCARF_TAIL":
            if "Scarf_1" in bone_segs and "Scarf_2" in bone_segs:
                s1_a, s1_b = bone_segs["Scarf_1"]
                s2_a, s2_b = bone_segs["Scarf_2"]
                if p.z >= s1_a.z:
                    w["Chest"] = 0.80
                    w["Scarf_1"] = 0.20
                elif p.z >= s1_b.z:
                    t = smoothstep(s1_a.z, s1_b.z, p.z)
                    w["Chest"] = (1.0 - t) * 0.70
                    w["Scarf_1"] = 0.30 + t * 0.70
                else:
                    t = smoothstep(s1_b.z, s2_b.z, p.z)
                    w["Scarf_1"] = 1.0 - t
                    w["Scarf_2"] = t
            else:
                w["Chest"] = 1.0

        elif tag in ("ARM_L", "ARM_R"):
            side = "L" if tag == "ARM_L" else "R"
            sh, el, wr, hd = joints[f"shoulder_{side}"], joints[f"elbow_{side}"], joints[f"wrist_{side}"], joints[f"hand_tip_{side}"]
            d_ua, t_ua = dist_point_to_segment(p, sh, el)
            d_fa, t_fa = dist_point_to_segment(p, el, wr)
            d_hd, t_hd = dist_point_to_segment(p, wr, hd)
            sx = +1.0 if side == "L" else -1.0
            inward_x = (sh.x - p.x) * sx

            if d_ua <= d_fa and t_ua < 0.88:
                # Continuous C1 shoulder -> deltoid -> upper-arm -> elbow blend (ZERO seam discontinuity!)
                t_torso = smoothstep(-0.015, 0.058, inward_x) * smoothstep(0.28, 0.0, t_ua)
                t_sh = smoothstep(0.30, 0.0, t_ua) * (1.0 - t_torso * 0.5)
                t_el = smoothstep(0.62, 1.0, t_ua)
                w["Chest"] = t_torso * 0.62
                w[f"Shoulder_{side}"] = t_torso * 0.28 + t_sh * 0.24
                rem = max(0.05, 1.0 - w["Chest"] - w[f"Shoulder_{side}"])
                w[f"UpperArm_{side}"] = rem * (1.0 - t_el * 0.42)
                w[f"Forearm_{side}"] = rem * (t_el * 0.42)
            elif d_fa <= d_hd:
                t_el = smoothstep(0.32, 0.0, t_fa)
                t_wr = smoothstep(0.76, 1.0, t_fa)
                w[f"UpperArm_{side}"] = t_el * 0.48
                w[f"Forearm_{side}"] = 1.0 - t_el * 0.48 - t_wr * 0.34
                w[f"Hand_{side}"] = t_wr * 0.34
            else:
                t_wr = smoothstep(0.26, 0.0, t_hd)
                w[f"Forearm_{side}"] = t_wr * 0.34
                w[f"Hand_{side}"] = 1.0 - t_wr * 0.34

        elif tag in ("HAND_L", "HAND_R"):
            side = "L" if tag == "HAND_L" else "R"
            _, t_hd = dist_point_to_segment(p, joints[f"wrist_{side}"], joints[f"hand_tip_{side}"])
            t_w = smoothstep(0.22, 0.0, t_hd)
            w[f"Forearm_{side}"] = t_w * 0.32
            w[f"Hand_{side}"] = 1.0 - t_w * 0.32

        elif tag in ("LEG_L", "LEG_R"):
            side = "L" if tag == "LEG_L" else "R"
            hip, knee, ankle = joints[f"hip_{side}"], joints[f"knee_{side}"], joints[f"ankle_{side}"]
            if p.z >= hip.z - 0.03:
                t_hp = smoothstep(hip.z - 0.03, hip.z + 0.05, p.z)
                w["Hips"] = t_hp * 0.78
                w[f"Thigh_{side}"] = 1.0 - t_hp * 0.78
            elif p.z >= knee.z:
                t_k = smoothstep(knee.z + 0.075, knee.z - 0.01, p.z)
                t_h = smoothstep(hip.z - 0.08, hip.z + 0.02, p.z)
                w["Hips"] = t_h * 0.42
                w[f"Thigh_{side}"] = 1.0 - t_h * 0.42 - t_k * 0.45
                w[f"Shin_{side}"] = t_k * 0.45
            elif p.z >= ankle.z:
                t_k = smoothstep(knee.z - 0.075, knee.z + 0.01, p.z)
                t_a = smoothstep(ankle.z + 0.055, ankle.z - 0.01, p.z)
                w[f"Thigh_{side}"] = t_k * 0.45
                w[f"Shin_{side}"] = 1.0 - t_k * 0.45 - t_a * 0.45
                w[f"Foot_{side}"] = t_a * 0.45
            else:
                t_a = smoothstep(ankle.z - 0.045, ankle.z + 0.01, p.z)
                w[f"Shin_{side}"] = t_a * 0.35
                w[f"Foot_{side}"] = 1.0 - t_a * 0.35

        elif tag in ("TORSO", "COAT", "SKIRT", "APRON"):
            if p.z >= coat_start_z + 0.02:
                if p.z >= neck_z - 0.02:
                    t_n = smoothstep(neck_z - 0.02, head_z - 0.02, p.z)
                    w["Chest"] = 1.0 - t_n * 0.55
                    w["Neck"] = t_n * 0.55
                elif p.z >= chest_z:
                    t_c = smoothstep(chest_z, neck_z - 0.02, p.z)
                    w["Spine"] = (1.0 - t_c) * 0.35
                    w["Chest"] = 0.65 + t_c * 0.35
                    if abs(p.x) > layout.shoulder_x * 0.68 and p.z > layout.shoulder_z - 0.09:
                        side = "L" if p.x > 0 else "R"
                        t_sh = smoothstep(layout.shoulder_x * 0.68, layout.shoulder_x * 1.02, abs(p.x))
                        w[f"Shoulder_{side}"] = t_sh * 0.36
                        w["Chest"] *= (1.0 - t_sh * 0.36)
                elif p.z >= spine_z:
                    t_s = smoothstep(spine_z, chest_z, p.z)
                    w["Hips"] = (1.0 - t_s) * 0.30
                    w["Spine"] = 0.70 - abs(t_s - 0.5) * 0.40
                    w["Chest"] = t_s * 0.65
                else:
                    t_h = smoothstep(coat_start_z, spine_z, p.z)
                    w["Hips"] = 1.0 - t_h * 0.55
                    w["Spine"] = t_h * 0.55
            else:
                t_skirt = smoothstep(coat_start_z + 0.02, coat_hem_z + 0.06, p.z)
                hip_w = lerp(0.88, 0.14 if is_full_skirt else 0.18, t_skirt)
                coat_total = 1.0 - hip_w

                r_xy = math.hypot(p.x, p.y)
                nx = p.x / max(1e-5, r_xy)
                ny = p.y / max(1e-5, r_xy)
                wf, wb = max(0.0, -ny) ** 1.6, max(0.0, +ny) ** 1.6
                wl, wr = max(0.0, +nx) ** 1.6, max(0.0, -nx) ** 1.6
                wsum = max(1e-5, wf + wb + wl + wr)

                thigh_share = (0.30 if is_full_skirt else 0.38) * smoothstep(coat_start_z + 0.01, coat_hem_z, p.z)
                coat_share = coat_total * (1.0 - thigh_share)

                w["Hips"] = hip_w
                w["CoatFront"] = coat_share * (wf / wsum)
                w["CoatBack"] = coat_share * (wb / wsum)
                w["Coat_L"] = coat_share * (wl / wsum)
                w["Coat_R"] = coat_share * (wr / wsum)

                t_side = smoothstep(-0.04, +0.04, p.x)
                w["Thigh_L"] = coat_total * thigh_share * t_side
                w["Thigh_R"] = coat_total * thigh_share * (1.0 - t_side)
        else:
            w["Hips"] = 1.0

        write_weights(vi, w)


def parent_object_to_head_bone(
    obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    head_bone_pos: Vector,
) -> None:
    for v in obj.data.vertices:
        v.co -= head_bone_pos
    obj.data.update()

    obj.parent = arm_obj
    obj.parent_type = "BONE"
    obj.parent_bone = "Head"
    bpy.context.view_layer.update()
    pb = arm_obj.pose.bones["Head"]
    bone_tail_world = arm_obj.matrix_world @ pb.matrix @ Matrix.Translation((0.0, pb.bone.length, 0.0))
    obj.matrix_parent_inverse = bone_tail_world.inverted() @ Matrix.Translation(head_bone_pos)
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()


# =============================================================================
# 4. THE FOUR 1898 STORYBOOK ARCHETYPE BUILDERS
# =============================================================================

# -----------------------------------------------------------------------------
# ARCHETYPE 1: Arch_Santa (~1.84m, Father Christmas!)
# -----------------------------------------------------------------------------
def build_arch_santa(mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> Dict:
    head_spec = HeadSpec(
        neck_z=1.50,
        head_center_z=1.675,
        head_rx=0.110,
        head_ry=0.116,
        head_rz=0.128,
        jaw_width=0.90,
        chin_taper=0.84,
        chin_drop=0.03,
        cheek_fullness=0.0175,
        brow_strength=0.011,
        nose_len=0.042,
        nose_proj=0.025,
        nose_width=0.022,
        nose_upturn=0.002,
        eye_sep=0.038,
        eye_z_offset=0.008,
        eye_radius=0.0168,
        mouth_width=0.035,
        mouth_z_offset=-0.062,
        smile_lift=0.0095,
        lip_fullness=0.0074,
        blush_strength=0.62,
        lip_rosiness=0.54,
        iris_rgb_inner=(0.36, 0.64, 0.90),
        iris_rgb_outer=(0.14, 0.30, 0.56),
        brow_thickness=0.0095,
        brow_arch=0.0070,
        brow_mat="Mat_Beard",
    )

    body_parts, landmarks = build_sculpted_head_and_face("Santa", head_spec, mats, col)
    body_parts.extend(build_santa_hair_and_beard(head_spec, landmarks, mats, col))

    hat_tail_pts = (
        Vector((0.038, 0.035, 1.842)),
        Vector((0.158, 0.075, 1.788)),
        Vector((0.238, 0.095, 1.662)),
    )
    layout = RigLayout(
        hips_z=0.90,
        spine_z=1.08,
        chest_z=1.28,
        neck_z=1.50,
        head_z=1.56,
        head_top_z=1.812,
        jaw_pivot=landmarks["jaw_pivot"],
        jaw_tip=landmarks["chin"] + Vector((0.0, -0.012, 0.006)),
        eye_l=landmarks["eye_l"],
        eye_r=landmarks["eye_r"],
        shoulder_x=0.214,
        shoulder_z=1.410,
        arm_angle_deg=69.0,
        upper_arm_len=0.295,
        forearm_len=0.265,
        hand_len=0.115,
        hip_x=0.105,
        thigh_z=0.87,
        knee_z=0.47,
        ankle_z=0.12,
        foot_len=0.265,
        coat_start_z=0.96,
        coat_hem_z=0.51,
        coat_radius=0.255,
        hat_tail_pts=hat_tail_pts,
    )
    joints = compute_limb_joints(layout)

    coat_profile = [
        (1.505, 0.112, 0.106, 0.106, 0.000),
        (1.482, 0.206, 0.140, 0.136, 0.000),
        (1.448, 0.244, 0.162, 0.152, 0.000),
        (1.360, 0.246, 0.194, 0.166, 0.000),
        (1.220, 0.248, 0.246, 0.175, 0.000),
        (1.060, 0.254, 0.266, 0.184, 0.002),
        (0.995, 0.238, 0.242, 0.176, 0.002),
        (0.860, 0.270, 0.252, 0.210, 0.006),
        (0.680, 0.306, 0.278, 0.252, 0.010),
        (0.515, 0.338, 0.305, 0.285, 0.013),
    ]
    def santa_coat_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 24
        sa, ca = math.sin(a), math.cos(a)
        z, rx_c, ry_f, ry_b, pa = coat_profile[v_i]
        ry_use = ry_f if ca >= 0.0 else ry_b
        pleat = pa * (0.65 * math.sin(a * 7.0) + 0.35 * math.cos(a * 11.0))
        z_drop = -0.012 * (sa * sa) if v_i == 1 else (-0.018 * (sa * sa) if v_i == 2 else 0.0)
        return Vector((sa * (rx_c + pleat), -ca * (ry_use + pleat), z + z_drop))

    body_parts.append((
        build_lofted_shell("Santa_Coat", santa_coat_fn, 24, len(coat_profile), mats["Mat_Coat"], col, turn_under_bottom=0.030, subsurf=0),
        "COAT",
    ))

    # ONE continuous snowy shearling fur trim (collar -> vertical placket -> flared bottom hem, ZERO '+' seam!)
    body_parts.append((
        build_fur_ring("Santa_FurCollar", Vector((0.0, 0.005, 1.495)), 0.145, 0.135, 0.036, mats["Mat_FurTrim"], col, n_u=20, n_v=7, puff_amp=0.0065, z_wave_fn=lambda u: -0.028 * max(0.0, math.cos(u))),
        "COAT",
    ))

    bm_pl = bmesh.new()
    pl_pts = [Vector((0.0, -(ry_f + (0.004 if v_i == 6 else 0.016)), z)) for v_i, (z, _, ry_f, _, _) in enumerate(coat_profile) if v_i > 0]
    pl_rads = [((0.034 if v_i == 6 else 0.044), (0.012 if v_i == 6 else 0.022)) for v_i in range(1, len(coat_profile))]
    build_tube_strand(bm_pl, pl_pts, pl_rads, n_sides=8)
    body_parts.append((create_mesh_object("Santa_FurPlacket", bm_pl, mats["Mat_FurTrim"], col, subsurf=0, uv_scale=3.5), "COAT"))

    body_parts.append((
        build_fur_ring("Santa_FurHem", Vector((0.0, -0.010, 0.515)), 0.340, 0.300, 0.042, mats["Mat_FurTrim"], col, n_u=24, n_v=7, puff_amp=0.008),
        "COAT",
    ))

    # Heavy black leather belt + beveled curved brass buckle!
    def belt_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 24
        sa, ca = math.sin(a), math.cos(a)
        ry_use = 0.252 if ca >= 0.0 else 0.184
        bulge = 0.012 if v_i in (1, 2) else 0.003
        return Vector((sa * (0.246 + bulge), -ca * (ry_use + bulge), lerp(0.955, 1.042, v_i / 3.0)))
    body_parts.append((build_lofted_shell("Santa_Belt", belt_fn, 24, 4, mats["Mat_Boots"], col, subsurf=0, uv_scale=3.0), "TORSO"))

    bm_bk = bmesh.new()
    bk_y, bk_z, bw, bh = -0.266, 0.998, 0.062, 0.056
    frame_loop = [
        Vector((-bw, bk_y + 0.008, bk_z - bh)), Vector((0.0, bk_y - 0.004, bk_z - bh)),
        Vector((+bw, bk_y + 0.008, bk_z - bh)), Vector((+bw, bk_y + 0.008, bk_z)),
        Vector((+bw, bk_y + 0.008, bk_z + bh)), Vector((0.0, bk_y - 0.004, bk_z + bh)),
        Vector((-bw, bk_y + 0.008, bk_z + bh)), Vector((-bw, bk_y + 0.008, bk_z)),
        Vector((-bw, bk_y + 0.008, bk_z - bh)),
    ]
    build_tube_strand(bm_bk, frame_loop, [(0.011, 0.012)] * len(frame_loop), n_sides=6, cap_start=False, cap_end=False)
    build_tube_strand(bm_bk, [Vector((-bw * 0.65, bk_y + 0.002, bk_z)), Vector((+bw * 0.25, bk_y - 0.005, bk_z))], [(0.006, 0.006), (0.005, 0.005)], n_sides=5)
    body_parts.append((create_mesh_object("Santa_Buckle", bm_bk, mats["Mat_Brass"], col, subsurf=0, uv_scale=6.0), "TORSO"))

    for side, sx in (("L", +1.0), ("R", -1.0)):
        sh, el, wr = joints[f"shoulder_{side}"], joints[f"elbow_{side}"], joints[f"wrist_{side}"]
        body_parts.append((build_continuous_sleeve(f"Santa_Sleeve_{side}", sh, el, wr, 0.080, 0.064, 0.052, sx, mats["Mat_Coat"], col), f"ARM_{side}"))
        arm_dir = (wr - el).normalized()
        q_rot = Vector((0.0, 0.0, 1.0)).rotation_difference(arm_dir).to_matrix().to_4x4()
        body_parts.append((build_fur_ring(f"Santa_WristCuff_{side}", wr - arm_dir * 0.015, 0.056, 0.056, 0.024, mats["Mat_FurTrim"], col, n_u=14, n_v=6, puff_amp=0.0045, axis_rot=q_rot), f"ARM_{side}"))
        body_parts.append((build_mitten_with_thumb(f"Santa_Mitten_{side}", wr, (joints[f"hand_tip_{side}"] - wr).normalized(), sx, 1.10, mats["Mat_Mittens"], col), f"HAND_{side}"))

    # Trousers tapered cleanly INSIDE Santa's fur-cuffed winter boots (ZERO poke-through!)
    for side in ("L", "R"):
        hip, knee, ankle = joints[f"hip_{side}"], joints[f"knee_{side}"], joints[f"ankle_{side}"]
        body_parts.append((build_trouser_leg(f"Santa_Trouser_{side}", hip, knee, ankle, 0.076, 0.052, 0.038, mats["Mat_Trousers"], col), f"LEG_{side}"))
        for b_obj in build_victorian_boot(f"Santa_Boot_{side}", ankle.x, ankle.y, 0.39, 0.265, 0.070, 0.028, mats["Mat_Boots"], col, add_cuff_mat=mats["Mat_FurTrim"], cuff_radius_boost=1.34):
            body_parts.append((b_obj, f"LEG_{side}"))

    # Silky Smooth Drooping Velvet Santa Cap (ZERO top-bend kink!) + Holly Sprig + Pom-Pom
    cap_z0 = head_spec.head_center_z + head_spec.head_rz * 0.44
    body_parts.append((build_fur_ring("Santa_HatBrim", Vector((0.0, 0.005, cap_z0 + 0.022)), head_spec.head_rx * 1.13, head_spec.head_ry * 1.13, 0.035, mats["Mat_FurTrim"], col, n_u=16, n_v=6, puff_amp=0.006, z_wave_fn=lambda u: 0.016 * math.cos(u)), "SANTA_HAT"))

    bm_cap = bmesh.new()
    # Smooth C2-curved velvet cap arch sweeping organically without sharp tangents!
    cap_pts = [
        Vector((0.000, 0.004, cap_z0 + 0.016)),
        Vector((0.006, 0.010, cap_z0 + 0.074)),
        Vector((0.024, 0.022, cap_z0 + 0.130)),
        Vector((0.064, 0.038, cap_z0 + 0.162)),
        Vector((0.118, 0.056, cap_z0 + 0.156)),
        Vector((0.168, 0.072, cap_z0 + 0.118)),
        Vector((0.206, 0.084, cap_z0 + 0.056)),
        Vector((0.228, 0.092, cap_z0 - 0.005)),
        hat_tail_pts[2],
    ]
    cap_rads = [
        (head_spec.head_rx * 1.12, head_spec.head_ry * 1.12),
        (head_spec.head_rx * 1.03, head_spec.head_ry * 1.03),
        (0.094, 0.092),
        (0.078, 0.076),
        (0.062, 0.060),
        (0.046, 0.044),
        (0.032, 0.030),
        (0.020, 0.020),
        (0.013, 0.013),
    ]
    build_tube_strand(bm_cap, cap_pts, cap_rads, n_sides=10)
    body_parts.append((create_mesh_object("Santa_HatVelvet", bm_cap, mats["Mat_Hat"], col, subsurf=1, uv_scale=2.8), "SANTA_HAT"))

    bm_pom = bmesh.new()
    bmesh.ops.create_icosphere(bm_pom, subdivisions=2, radius=0.048)
    for v in bm_pom.verts:
        v.co = v.co * (1.0 + 0.15 * pseudo_noise(v.co.x * 3.0, v.co.y * 3.0, v.co.z * 3.0)) + hat_tail_pts[2] + Vector((0.010, 0.005, -0.022))
    body_parts.append((create_mesh_object("Santa_HatPom", bm_pom, mats["Mat_FurTrim"], col, subsurf=0, uv_scale=5.0), "SANTA_HAT"))

    holly_base = Vector((0.094, -0.096, cap_z0 + 0.046))
    bm_hl = bmesh.new()
    for leaf_ang, leaf_pitch in ((math.radians(30), 0.35), (math.radians(-35), 0.15)):
        rot_l = Matrix.Rotation(leaf_ang, 4, "Z") @ Matrix.Rotation(leaf_pitch, 4, "X")
        l_pts = [holly_base + (rot_l @ p) for p in (Vector((0, 0, 0)), Vector((0.018, -0.006, 0.012)), Vector((0.042, -0.010, 0.022)), Vector((0.058, -0.008, 0.025)))]
        build_tube_strand(bm_hl, l_pts, [(0.003, 0.004), (0.004, 0.013), (0.003, 0.011), (0.002, 0.003)], n_sides=6)
    body_parts.append((create_mesh_object("Santa_HollyLeaves", bm_hl, mats["Mat_HatBand"], col, subsurf=0, uv_scale=8.0), "HEAD"))

    bm_hb = bmesh.new()
    for off in (Vector((0.0, -0.008, 0.004)), Vector((0.011, -0.009, -0.004)), Vector((-0.009, -0.010, -0.005))):
        bmesh.ops.create_icosphere(bm_hb, subdivisions=1, radius=0.0085, matrix=Matrix.Translation(holly_base + off))
    body_parts.append((create_mesh_object("Santa_HollyBerries", bm_hb, mats["Mat_Coat"], col, subsurf=0, uv_scale=8.0), "HEAD"))

    arm_obj, bone_segs = build_character_armature("Arch_Santa", layout, joints, col)
    body_obj, part_tags = join_objects_with_part_tags("Santa_Body", body_parts, col, has_vertex_colors=True)
    bind_skinned_mesh_analytical(body_obj, part_tags, arm_obj, bone_segs, layout, landmarks, joints, is_full_skirt=False)

    spec_obj = build_santa_spectacles(head_spec, landmarks, mats, col)
    parent_object_to_head_bone(spec_obj, arm_obj, bone_segs["Head"][0])

    return {
        "armature": arm_obj, "layout": layout, "joints": joints, "landmarks": landmarks,
        "bone_segs": bone_segs, "skinned_meshes": [body_obj], "head_attachments": [spec_obj],
    }


# -----------------------------------------------------------------------------
# ARCHETYPE 2: Arch_Lady (~1.66m, 1898 Victorian Promenade Lady!)
# -----------------------------------------------------------------------------
def build_arch_lady(mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> Dict:
    head_spec = HeadSpec(
        neck_z=1.355,
        head_center_z=1.522,
        head_rx=0.098,
        head_ry=0.105,
        head_rz=0.115,
        jaw_width=0.77,
        chin_taper=0.72,
        chin_drop=0.01,
        cheek_fullness=0.0145,
        brow_strength=0.0055,
        nose_len=0.035,
        nose_proj=0.0145,
        nose_width=0.0148,
        nose_upturn=0.0048,
        eye_sep=0.034,
        eye_z_offset=0.005,
        eye_radius=0.0156,
        mouth_width=0.032,
        mouth_z_offset=-0.054,
        smile_lift=0.0090,
        lip_fullness=0.0086,
        blush_strength=0.48,
        lip_rosiness=0.76,
        iris_rgb_inner=(0.56, 0.36, 0.18),
        iris_rgb_outer=(0.24, 0.14, 0.08),
        lash_wing=1.0,
        brow_thickness=0.0044,
        brow_arch=0.0068,
        brow_mat="Mat_Hair",
    )

    body_parts, landmarks = build_sculpted_head_and_face("Lady", head_spec, mats, col)
    body_parts.extend(build_hair_lady(head_spec, mats, col))

    scarf_parts, sc0, sc1, sc2 = build_draped_scarf(
        "Lady", neck_z=1.368, chest_y_front=-0.148, collar_rx=0.088, collar_ry=0.084,
        tail_x=0.044, tail_top_z=1.350, tail_len=0.285, tail_width=0.072, mats=mats, col=col
    )
    body_parts.extend(scarf_parts)

    layout = RigLayout(
        hips_z=0.92, spine_z=1.04, chest_z=1.19, neck_z=1.355, head_z=1.415, head_top_z=1.648,
        jaw_pivot=landmarks["jaw_pivot"], jaw_tip=landmarks["chin"] + Vector((0.0, -0.010, 0.006)),
        eye_l=landmarks["eye_l"], eye_r=landmarks["eye_r"],
        shoulder_x=0.156, shoulder_z=1.298, arm_angle_deg=72.0,
        upper_arm_len=0.265, forearm_len=0.238, hand_len=0.098,
        hip_x=0.082, thigh_z=0.88, knee_z=0.47, ankle_z=0.11, foot_len=0.228,
        coat_start_z=0.98, coat_hem_z=0.095, coat_radius=0.285, scarf_pts=(sc0, sc1, sc2),
    )
    joints = compute_limb_joints(layout)

    lady_profile = [
        (1.360, 0.074, 0.072, 0.072, 0.000),
        (1.325, 0.160, 0.108, 0.102, 0.000),
        (1.225, 0.156, 0.138, 0.108, 0.000),
        (1.115, 0.124, 0.112, 0.096, 0.000),
        (1.015, 0.108, 0.096, 0.092, 0.001),
        (0.910, 0.168, 0.142, 0.175, 0.007),
        (0.740, 0.232, 0.198, 0.242, 0.013),
        (0.540, 0.282, 0.248, 0.292, 0.018),
        (0.320, 0.328, 0.294, 0.340, 0.022),
        (0.082, 0.368, 0.332, 0.380, 0.026),
    ]
    def lady_dress_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 28
        sa, ca = math.sin(a), math.cos(a)
        z, rx_c, ry_f, ry_b, pa = lady_profile[v_i]
        ry_use = ry_f if ca >= 0.0 else ry_b
        pleat = pa * (0.68 * math.sin(a * 11.0) + 0.32 * math.cos(a * 7.0 + 0.5))
        z_drop = -0.018 * (sa * sa) if v_i == 1 else 0.0
        hem_sweep = -0.014 * max(0.0, -ca) if v_i == len(lady_profile) - 1 else 0.0
        return Vector((sa * (rx_c + pleat), -ca * (ry_use + pleat), z + z_drop + hem_sweep))

    body_parts.append((build_lofted_shell("Lady_CoatDress", lady_dress_fn, 28, len(lady_profile), mats["Mat_Coat"], col, turn_under_bottom=0.032, subsurf=0), "SKIRT"))
    body_parts.append((build_fur_ring("Lady_SkirtFurHem", Vector((0.0, 0.024, 0.088)), 0.382, 0.372, 0.024, mats["Mat_FurTrim"], col, n_u=20, n_v=6, puff_amp=0.004), "SKIRT"))

    # Tailored Victorian fur-trimmed velvet shoulder pelerine (hugs collar & upper yoke cleanly, ZERO arm clipping!)
    cape_rings = [
        (1.362, 0.088, 0.086, 0.086),
        (1.340, 0.162, 0.120, 0.118),
        (1.295, 0.184, 0.146, 0.140),
        (1.258, 0.186, 0.154, 0.148),
    ]
    def cape_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 24
        sa, ca = math.sin(a), math.cos(a)
        z, rx_c, ry_f, ry_b = cape_rings[v_i]
        ry_use = ry_f if ca >= 0.0 else ry_b
        # Graceful scalloped dip over upper back & soft V-dip down front bodice, lifted neatly above sleeve hinge!
        t_v = v_i / 3.0
        dz = -0.042 * max(0.0, -ca) * t_v - 0.036 * (max(0.0, ca) ** 2.2) * t_v + 0.024 * (sa * sa) * t_v
        return Vector((sa * rx_c, -ca * ry_use, z + dz))
    body_parts.append((build_lofted_shell("Lady_Capelet", cape_fn, 24, len(cape_rings), mats["Mat_CoatSecondary"], col, turn_under_bottom=0.010, subsurf=0, uv_scale=2.5), "TORSO"))
    body_parts.append((build_fur_ring("Lady_CapeFur", Vector((0.0, 0.002, 1.258)), 0.188, 0.154, 0.012, mats["Mat_FurTrim"], col, n_u=22, n_v=6, puff_amp=0.0025, z_wave_fn=lambda u: -0.042 * max(0.0, -math.cos(u)) - 0.036 * (max(0.0, math.cos(u)) ** 2.2) + 0.024 * (math.sin(u) ** 2)), "TORSO"))

    def sash_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 20
        bulge = 0.009 if v_i in (1, 2) else 0.002
        return Vector((math.sin(a) * (0.114 + bulge), -math.cos(a) * (0.102 + bulge), lerp(0.985, 1.045, v_i / 3.0)))
    body_parts.append((build_lofted_shell("Lady_Sash", sash_fn, 20, 4, mats["Mat_CoatSecondary"], col, subsurf=0, uv_scale=3.5), "TORSO"))

    bm_bow = bmesh.new()
    bc = Vector((0.0, 0.114, 1.012))
    for sx in (-1.0, 1.0):
        build_tube_strand(bm_bow, [bc, bc + Vector((sx * 0.036, 0.022, 0.024)), bc + Vector((sx * 0.062, 0.032, 0.005)), bc + Vector((sx * 0.044, 0.024, -0.018)), bc], [(0.008, 0.012), (0.012, 0.019), (0.013, 0.021), (0.011, 0.017), (0.008, 0.012)], n_sides=6)
        build_tube_strand(bm_bow, [bc + Vector((sx * 0.012, 0.012, -0.008)), bc + Vector((sx * 0.036, 0.068, -0.105)), bc + Vector((sx * 0.054, 0.125, -0.240))], [(0.006, 0.014), (0.006, 0.018), (0.004, 0.016)], n_sides=6)
    body_parts.append((create_mesh_object("Lady_RearBow", bm_bow, mats["Mat_CoatSecondary"], col, subsurf=0, uv_scale=4.0), "SKIRT"))

    for side, sx in (("L", +1.0), ("R", -1.0)):
        sh, el, wr = joints[f"shoulder_{side}"], joints[f"elbow_{side}"], joints[f"wrist_{side}"]
        body_parts.append((build_continuous_sleeve(f"Lady_Sleeve_{side}", sh, el, wr, 0.058, 0.045, 0.037, sx, mats["Mat_Coat"], col), f"ARM_{side}"))
        arm_dir = (wr - el).normalized()
        q_rot = Vector((0.0, 0.0, 1.0)).rotation_difference(arm_dir).to_matrix().to_4x4()
        body_parts.append((build_fur_ring(f"Lady_WristCuff_{side}", wr - arm_dir * 0.012, 0.041, 0.041, 0.018, mats["Mat_FurTrim"], col, n_u=14, n_v=6, puff_amp=0.0035, axis_rot=q_rot), f"ARM_{side}"))
        body_parts.append((build_mitten_with_thumb(f"Lady_Mitten_{side}", wr, (joints[f"hand_tip_{side}"] - wr).normalized(), sx, 0.86, mats["Mat_Mittens"], col), f"HAND_{side}"))

    for side in ("L", "R"):
        hip, knee, ankle = joints[f"hip_{side}"], joints[f"knee_{side}"], joints[f"ankle_{side}"]
        body_parts.append((build_trouser_leg(f"Lady_Leg_{side}", hip, knee, ankle, 0.062, 0.048, 0.036, mats["Mat_Trousers"], col), f"LEG_{side}"))
        for b_obj in build_victorian_boot(f"Lady_Boot_{side}", ankle.x, ankle.y, 0.24, 0.228, 0.048, 0.034, mats["Mat_Boots"], col):
            body_parts.append((b_obj, f"LEG_{side}"))

    arm_obj, bone_segs = build_character_armature("Arch_Lady", layout, joints, col)
    body_obj, part_tags = join_objects_with_part_tags("Lady_Body", body_parts, col, has_vertex_colors=True)
    bind_skinned_mesh_analytical(body_obj, part_tags, arm_obj, bone_segs, layout, landmarks, joints, is_full_skirt=True)

    hat_bonnet = build_hat_bonnet(head_spec, mats, col)
    parent_object_to_head_bone(hat_bonnet, arm_obj, bone_segs["Head"][0])

    hat_furcap = build_hat_furcap("Hat_FurCap__Lady", head_spec, mats, col, tilted=True)
    parent_object_to_head_bone(hat_furcap, arm_obj, bone_segs["Head"][0])

    return {
        "armature": arm_obj, "layout": layout, "joints": joints, "landmarks": landmarks,
        "bone_segs": bone_segs, "skinned_meshes": [body_obj], "head_attachments": [hat_bonnet, hat_furcap],
    }


# -----------------------------------------------------------------------------
# ARCHETYPE 3: Arch_Gentleman (~1.77m, 1898 European Greatcoat Gentleman!)
# -----------------------------------------------------------------------------
def build_arch_gentleman(mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> Dict:
    head_spec = HeadSpec(
        neck_z=1.455,
        head_center_z=1.630,
        head_rx=0.104,
        head_ry=0.111,
        head_rz=0.123,
        jaw_width=0.86,
        chin_taper=0.78,
        chin_drop=0.03,
        cheek_fullness=0.0115,
        brow_strength=0.0110,
        nose_len=0.040,
        nose_proj=0.021,
        nose_width=0.0185,
        nose_upturn=0.001,
        eye_sep=0.036,
        eye_z_offset=0.008,
        eye_radius=0.0154,
        mouth_width=0.033,
        mouth_z_offset=-0.058,
        smile_lift=0.0084,
        lip_fullness=0.0070,
        blush_strength=0.36,
        lip_rosiness=0.50,
        iris_rgb_inner=(0.38, 0.56, 0.66),
        iris_rgb_outer=(0.16, 0.28, 0.38),
        brow_thickness=0.0066,
        brow_arch=0.0048,
        brow_mat="Mat_Hair",
    )

    body_parts, landmarks = build_sculpted_head_and_face("Gent", head_spec, mats, col)
    body_parts.extend(build_hair_gentleman(head_spec, mats, col))

    scarf_parts, sc0, sc1, sc2 = build_draped_scarf(
        "Gent", neck_z=1.462, chest_y_front=-0.145, collar_rx=0.098, collar_ry=0.094,
        tail_x=-0.026, tail_top_z=1.434, tail_len=0.295, tail_width=0.078, mats=mats, col=col
    )
    body_parts.extend(scarf_parts)

    layout = RigLayout(
        hips_z=0.94, spine_z=1.10, chest_z=1.28, neck_z=1.455, head_z=1.515, head_top_z=1.765,
        jaw_pivot=landmarks["jaw_pivot"], jaw_tip=landmarks["chin"] + Vector((0.0, -0.011, 0.006)),
        eye_l=landmarks["eye_l"], eye_r=landmarks["eye_r"],
        shoulder_x=0.194, shoulder_z=1.384, arm_angle_deg=72.0,
        upper_arm_len=0.295, forearm_len=0.265, hand_len=0.108,
        hip_x=0.094, thigh_z=0.90, knee_z=0.48, ankle_z=0.115, foot_len=0.258,
        coat_start_z=0.99, coat_hem_z=0.44, coat_radius=0.228, scarf_pts=(sc0, sc1, sc2),
    )
    joints = compute_limb_joints(layout)

    wc_rings = [
        (1.455, 0.090, 0.090, 0.088),
        (1.375, 0.168, 0.136, 0.122),
        (1.225, 0.172, 0.144, 0.124),
        (1.060, 0.158, 0.135, 0.118),
        (0.940, 0.164, 0.138, 0.122),
    ]
    def wc_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 18
        z, rx_c, ry_f, ry_b = wc_rings[v_i]
        return Vector((math.sin(a) * rx_c, -math.cos(a) * (ry_f if math.cos(a) >= 0.0 else ry_b), z))
    body_parts.append((build_lofted_shell("Gent_Waistcoat", wc_fn, 18, len(wc_rings), mats["Mat_Waistcoat"], col, subsurf=0, uv_scale=3.0), "TORSO"))

    coat_profile = [
        (1.464, 0.106, 0.102, 0.100, 0.62, 0.000),
        (1.444, 0.194, 0.138, 0.132, 0.52, 0.000),
        (1.408, 0.222, 0.152, 0.144, 0.44, 0.000),
        (1.310, 0.212, 0.158, 0.146, 0.34, 0.000),
        (1.150, 0.186, 0.152, 0.138, 0.14, 0.001),
        (1.020, 0.180, 0.150, 0.138, 0.04, 0.002),
        (0.860, 0.208, 0.174, 0.170, 0.08, 0.005),
        (0.650, 0.240, 0.202, 0.204, 0.18, 0.009),
        (0.440, 0.270, 0.230, 0.236, 0.26, 0.012),
    ]
    n_u_coat = 23
    def gent_coat_fn(u_i: int, v_i: int) -> Vector:
        z, rx_c, ry_f, ry_b, gap, pa = coat_profile[v_i]
        a = lerp(gap, 2.0 * math.pi - gap, u_i / (n_u_coat - 1))
        sa, ca = math.sin(a), math.cos(a)
        ry_use = ry_f if ca >= 0.0 else ry_b
        pleat = pa * (0.65 * math.sin(a * 7.0) + 0.35 * math.cos(a * 11.0))
        z_drop = -0.012 * (sa * sa) if v_i == 1 else (-0.016 * (sa * sa) if v_i == 2 else 0.0)
        return Vector((sa * (rx_c + pleat), -ca * (ry_use + pleat), z + z_drop))

    body_parts.append((build_thick_curved_panel("Gent_Greatcoat", gent_coat_fn, n_u_coat, len(coat_profile), 0.012, mats["Mat_Coat"], col, subsurf=0, uv_scale=2.0), "COAT"))

    bm_lap = bmesh.new()
    col_pts = [Vector((math.sin(a) * 0.118, -math.cos(a) * 0.112 + 0.008, 1.462 - 0.018 * max(0.0, math.cos(a)))) for a in (lerp(math.radians(55.0), math.radians(305.0), k / 12.0) for k in range(13))]
    build_tube_strand(bm_lap, col_pts, [(0.015, 0.024)] * len(col_pts), n_sides=7)
    for sx in (-1.0, 1.0):
        l_pts = [Vector((sx * 0.088, -0.098, 1.448)), Vector((sx * 0.112, -0.152, 1.350)), Vector((sx * 0.084, -0.164, 1.240)), Vector((sx * 0.032, -0.158, 1.135))]
        build_tube_strand(bm_lap, l_pts, [(0.012, 0.020), (0.014, 0.030), (0.012, 0.024), (0.009, 0.014)], n_sides=6)
    body_parts.append((create_mesh_object("Gent_Lapels", bm_lap, mats["Mat_CoatSecondary"], col, subsurf=0, uv_scale=3.5), "TORSO"))

    bm_btn = bmesh.new()
    for bz in (1.135, 1.045, 0.955):
        for sx in (-1.0, 1.0):
            bmesh.ops.create_icosphere(bm_btn, subdivisions=1, radius=0.0095, matrix=Matrix.Translation(Vector((sx * 0.044, -0.158, bz))))
    body_parts.append((create_mesh_object("Gent_Buttons", bm_btn, mats["Mat_Brass"], col, subsurf=0, uv_scale=8.0), "TORSO"))

    for side, sx in (("L", +1.0), ("R", -1.0)):
        sh, el, wr = joints[f"shoulder_{side}"], joints[f"elbow_{side}"], joints[f"wrist_{side}"]
        body_parts.append((build_continuous_sleeve(f"Gent_Sleeve_{side}", sh, el, wr, 0.072, 0.056, 0.045, sx, mats["Mat_Coat"], col), f"ARM_{side}"))
        arm_dir = (wr - el).normalized()
        q_rot = Vector((0.0, 0.0, 1.0)).rotation_difference(arm_dir).to_matrix().to_4x4()
        body_parts.append((build_fur_ring(f"Gent_Cuff_{side}", wr - arm_dir * 0.020, 0.048, 0.048, 0.012, mats["Mat_CoatSecondary"], col, n_u=14, n_v=6, puff_amp=0.001, axis_rot=q_rot), f"ARM_{side}"))
        body_parts.append((build_mitten_with_thumb(f"Gent_Glove_{side}", wr, (joints[f"hand_tip_{side}"] - wr).normalized(), sx, 0.98, mats["Mat_Mittens"], col), f"HAND_{side}"))

    for side in ("L", "R"):
        hip, knee, ankle = joints[f"hip_{side}"], joints[f"knee_{side}"], joints[f"ankle_{side}"]
        body_parts.append((build_trouser_leg(f"Gent_Trouser_{side}", hip, knee, ankle, 0.078, 0.062, 0.048, mats["Mat_Trousers"], col), f"LEG_{side}"))
        for b_obj in build_victorian_boot(f"Gent_Boot_{side}", ankle.x, ankle.y, 0.31, 0.258, 0.058, 0.026, mats["Mat_Boots"], col):
            body_parts.append((b_obj, f"LEG_{side}"))

    arm_obj, bone_segs = build_character_armature("Arch_Gentleman", layout, joints, col)
    body_obj, part_tags = join_objects_with_part_tags("Gentleman_Body", body_parts, col, has_vertex_colors=True)
    bind_skinned_mesh_analytical(body_obj, part_tags, arm_obj, bone_segs, layout, landmarks, joints, is_full_skirt=False)

    beard_obj = build_gentleman_beard(head_spec, landmarks, mats, col)
    bind_skinned_mesh_analytical(beard_obj, ["BEARD"] * len(beard_obj.data.vertices), arm_obj, bone_segs, layout, landmarks, joints)

    apron_rows = [
        (1.365, 0.100, -0.172, 0.018),
        (1.220, 0.120, -0.180, 0.024),
        (1.045, 0.146, -0.176, 0.036),
        (0.880, 0.196, -0.198, 0.068),
        (0.680, 0.228, -0.228, 0.092),
        (0.500, 0.255, -0.252, 0.112),
    ]
    n_aw = 11
    def apron_fn(u_i: int, v_i: int) -> Vector:
        z, hw, yf, bx = apron_rows[v_i]
        u = (u_i / (n_aw - 1)) * 2.0 - 1.0
        max_ang = math.radians(62.0 if z < 1.06 else 40.0)
        ang = u * max_ang
        px = math.sin(ang) * (hw / max(0.2, math.sin(max_ang)))
        py = yf + (1.0 - math.cos(ang)) * (0.14 + bx * 0.5)
        return Vector((px, py, z))
    ap_main = build_thick_curved_panel("AP_Main", apron_fn, n_aw, len(apron_rows), 0.0065, mats["Mat_Apron"], col, subsurf=0, uv_scale=2.5)

    def pkt_fn(u_i: int, v_i: int) -> Vector:
        u = (u_i / 5.0) * 2.0 - 1.0
        z = lerp(0.94, 0.80, v_i / 2.0)
        py = lerp(-0.205, -0.222, v_i / 2.0) + 0.010 * (u * u)
        return Vector((u * 0.072, py, z))
    ap_pkt = build_thick_curved_panel("AP_Pkt", pkt_fn, 6, 3, 0.006, mats["Mat_Apron"], col, subsurf=0, uv_scale=3.0)

    bm_str = bmesh.new()
    build_tube_strand(bm_str, [Vector((-0.094, -0.168, 1.362)), Vector((-0.096, -0.055, 1.466)), Vector((0.000, +0.106, 1.474)), Vector((+0.096, -0.055, 1.466)), Vector((+0.094, -0.168, 1.362))], [(0.008, 0.005)] * 5, n_sides=6)
    waist_pts = [Vector((math.sin(2.0 * math.pi * (k % 18) / 18.0) * 0.196, -math.cos(2.0 * math.pi * (k % 18) / 18.0) * (0.170 if math.cos(2.0 * math.pi * (k % 18) / 18.0) >= 0.0 else 0.154), 1.038)) for k in range(19)]
    build_tube_strand(bm_str, waist_pts, [(0.007, 0.014)] * len(waist_pts), n_sides=6, cap_start=False, cap_end=False)
    ap_straps = create_mesh_object("AP_Straps", bm_str, mats["Mat_Apron"], col, subsurf=0, uv_scale=3.5)

    apron_obj, ap_tags = join_objects_with_part_tags("Apron_Artisan", [(ap_main, "APRON"), (ap_pkt, "APRON"), (ap_straps, "APRON")], col)
    bind_skinned_mesh_analytical(apron_obj, ap_tags, arm_obj, bone_segs, layout, landmarks, joints, is_full_skirt=False)

    head_pos = bone_segs["Head"][0]
    hats = [
        build_hat_tophat(head_spec, mats, col),
        build_hat_bowler(head_spec, mats, col),
        build_hat_furcap("Hat_FurCap__Gentleman", head_spec, mats, col, tilted=False),
        build_hat_tyrolean(head_spec, mats, col),
        build_hat_chefcap(head_spec, mats, col),
        build_hat_conductorcap(head_spec, mats, col),
    ]
    for h_obj in hats:
        parent_object_to_head_bone(h_obj, arm_obj, head_pos)

    return {
        "armature": arm_obj, "layout": layout, "joints": joints, "landmarks": landmarks,
        "bone_segs": bone_segs, "skinned_meshes": [body_obj, beard_obj, apron_obj], "head_attachments": hats,
    }


# -----------------------------------------------------------------------------
# ARCHETYPE 4: Arch_Child (~1.24m, Adorable 1:5.3 Alpine Storybook Child!)
# -----------------------------------------------------------------------------
def build_arch_child(mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> Dict:
    head_spec = HeadSpec(
        neck_z=0.955,
        head_center_z=1.108,
        head_rx=0.102,
        head_ry=0.106,
        head_rz=0.114,
        jaw_width=0.84,
        chin_taper=0.76,
        chin_drop=-0.02,
        cheek_fullness=0.0195,
        brow_strength=0.0040,
        nose_len=0.029,
        nose_proj=0.0126,
        nose_width=0.0146,
        nose_upturn=0.0064,
        eye_sep=0.036,
        eye_z_offset=-0.004,
        eye_radius=0.0176,
        mouth_width=0.031,
        mouth_z_offset=-0.054,
        smile_lift=0.0096,
        lip_fullness=0.0078,
        blush_strength=0.64,
        lip_rosiness=0.70,
        iris_rgb_inner=(0.32, 0.68, 0.88),
        iris_rgb_outer=(0.12, 0.34, 0.58),
        brow_thickness=0.0046,
        brow_arch=0.0072,
        brow_mat="Mat_Hair",
    )

    body_parts, landmarks = build_sculpted_head_and_face("Child", head_spec, mats, col)
    body_parts.extend(build_hair_child(head_spec, mats, col))

    scarf_parts, sc0, sc1, sc2 = build_draped_scarf(
        "Child", neck_z=0.966, chest_y_front=-0.140, collar_rx=0.090, collar_ry=0.088,
        tail_x=0.036, tail_top_z=0.950, tail_len=0.220, tail_width=0.068, mats=mats, col=col
    )
    body_parts.extend(scarf_parts)

    layout = RigLayout(
        hips_z=0.63, spine_z=0.73, chest_z=0.84, neck_z=0.955, head_z=1.000, head_top_z=1.232,
        jaw_pivot=landmarks["jaw_pivot"], jaw_tip=landmarks["chin"] + Vector((0.0, -0.010, 0.006)),
        eye_l=landmarks["eye_l"], eye_r=landmarks["eye_r"],
        shoulder_x=0.138, shoulder_z=0.902, arm_angle_deg=72.0,
        upper_arm_len=0.185, forearm_len=0.168, hand_len=0.082,
        hip_x=0.070, thigh_z=0.60, knee_z=0.33, ankle_z=0.09, foot_len=0.185,
        coat_start_z=0.68, coat_hem_z=0.36, coat_radius=0.195, scarf_pts=(sc0, sc1, sc2),
    )
    joints = compute_limb_joints(layout)

    child_profile = [
        (0.960, 0.080, 0.080, 0.080, 0.000),
        (0.942, 0.126, 0.102, 0.100, 0.000),
        (0.910, 0.148, 0.116, 0.112, 0.000),
        (0.840, 0.150, 0.128, 0.120, 0.000),
        (0.720, 0.162, 0.142, 0.138, 0.003),
        (0.540, 0.196, 0.172, 0.170, 0.007),
        (0.365, 0.228, 0.200, 0.202, 0.010),
    ]
    def child_coat_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 22
        sa, ca = math.sin(a), math.cos(a)
        z, rx_c, ry_f, ry_b, pa = child_profile[v_i]
        ry_use = ry_f if ca >= 0.0 else ry_b
        pleat = pa * (0.65 * math.sin(a * 7.0) + 0.35 * math.cos(a * 9.0))
        z_drop = -0.008 * (sa * sa) if v_i == 1 else (-0.012 * (sa * sa) if v_i == 2 else 0.0)
        return Vector((sa * (rx_c + pleat), -ca * (ry_use + pleat), z + z_drop))

    body_parts.append((build_lofted_shell("Child_DuffleCoat", child_coat_fn, 22, len(child_profile), mats["Mat_Coat"], col, turn_under_bottom=0.024, subsurf=0, uv_scale=2.4), "COAT"))
    body_parts.append((build_fur_ring("Child_FurHem", Vector((0.0, 0.0, 0.365)), 0.230, 0.202, 0.026, mats["Mat_FurTrim"], col, n_u=22, n_v=6, puff_amp=0.0055), "COAT"))

    # Cozy resting hood draped cleanly on the child's UPPER BACK (never poking white fur over front shoulders!)
    bm_hood = bmesh.new()
    h_pts = [Vector((-0.072, +0.088, 0.916)), Vector((-0.092, +0.132, 0.884)), Vector((0.000, +0.170, 0.842)), Vector((+0.092, +0.132, 0.884)), Vector((+0.072, +0.088, 0.916))]
    build_tube_strand(bm_hood, h_pts, [(0.020, 0.018), (0.038, 0.032), (0.048, 0.038), (0.038, 0.032), (0.020, 0.018)], n_sides=8)
    body_parts.append((create_mesh_object("Child_Hood", bm_hood, mats["Mat_Coat"], col, subsurf=0, uv_scale=3.0), "TORSO"))

    bm_hf = bmesh.new()
    build_tube_strand(bm_hf, [p + Vector((0.0, 0.018, 0.010)) for p in h_pts], [(0.010, 0.010), (0.016, 0.016), (0.018, 0.018), (0.016, 0.016), (0.010, 0.010)], n_sides=6)
    body_parts.append((create_mesh_object("Child_HoodFur", bm_hf, mats["Mat_FurTrim"], col, subsurf=0, uv_scale=4.0), "TORSO"))

    bm_tog = bmesh.new()
    for tz, ry_f in ((0.815, 0.130), (0.715, 0.146), (0.610, 0.164)):
        build_tube_strand(bm_tog, [Vector((-0.024, -ry_f - 0.010, tz)), Vector((0.0, -ry_f - 0.014, tz)), Vector((+0.024, -ry_f - 0.010, tz))], [(0.006, 0.006), (0.0095, 0.0095), (0.006, 0.006)], n_sides=6)
        build_tube_strand(bm_tog, [Vector((-0.050, -ry_f - 0.004, tz)), Vector((+0.050, -ry_f - 0.004, tz))], [(0.004, 0.004), (0.004, 0.004)], n_sides=5)
    body_parts.append((create_mesh_object("Child_Toggles", bm_tog, mats["Mat_CoatSecondary"], col, subsurf=0, uv_scale=6.0), "COAT"))

    for side, sx in (("L", +1.0), ("R", -1.0)):
        sh, el, wr = joints[f"shoulder_{side}"], joints[f"elbow_{side}"], joints[f"wrist_{side}"]
        body_parts.append((build_continuous_sleeve(f"Child_Sleeve_{side}", sh, el, wr, 0.054, 0.044, 0.038, sx, mats["Mat_Coat"], col), f"ARM_{side}"))
        arm_dir = (wr - el).normalized()
        q_rot = Vector((0.0, 0.0, 1.0)).rotation_difference(arm_dir).to_matrix().to_4x4()
        body_parts.append((build_fur_ring(f"Child_WristCuff_{side}", wr - arm_dir * 0.010, 0.042, 0.042, 0.018, mats["Mat_FurTrim"], col, n_u=14, n_v=6, puff_amp=0.0038, axis_rot=q_rot), f"ARM_{side}"))
        body_parts.append((build_mitten_with_thumb(f"Child_Mitten_{side}", wr, (joints[f"hand_tip_{side}"] - wr).normalized(), sx, 0.76, mats["Mat_Mittens"], col), f"HAND_{side}"))

    for side in ("L", "R"):
        hip, knee, ankle = joints[f"hip_{side}"], joints[f"knee_{side}"], joints[f"ankle_{side}"]
        body_parts.append((build_trouser_leg(f"Child_Leg_{side}", hip, knee, ankle, 0.054, 0.044, 0.036, mats["Mat_Trousers"], col), f"LEG_{side}"))
        for b_obj in build_victorian_boot(f"Child_Boot_{side}", ankle.x, ankle.y, 0.25, 0.185, 0.049, 0.018, mats["Mat_Boots"], col, add_cuff_mat=mats["Mat_FurTrim"], cuff_radius_boost=1.30):
            body_parts.append((b_obj, f"LEG_{side}"))

    arm_obj, bone_segs = build_character_armature("Arch_Child", layout, joints, col)
    body_obj, part_tags = join_objects_with_part_tags("Child_Body", body_parts, col, has_vertex_colors=True)
    bind_skinned_mesh_analytical(body_obj, part_tags, arm_obj, bone_segs, layout, landmarks, joints, is_full_skirt=False)

    head_pos = bone_segs["Head"][0]
    hat_beanie = build_hat_beanie(head_spec, mats, col)
    parent_object_to_head_bone(hat_beanie, arm_obj, head_pos)

    hat_furcap = build_hat_furcap("Hat_FurCap__Child", head_spec, mats, col, tilted=False)
    parent_object_to_head_bone(hat_furcap, arm_obj, head_pos)

    return {
        "armature": arm_obj, "layout": layout, "joints": joints, "landmarks": landmarks,
        "bone_segs": bone_segs, "skinned_meshes": [body_obj], "head_attachments": [hat_beanie, hat_furcap],
    }


# =============================================================================
# 5. GLB EXPORT, EXACT NODE-NAME RESTORATION & INVENTORY VERIFICATION
# =============================================================================

def restore_exact_glb_node_names(glb_path: Path) -> Dict:
    raw = glb_path.read_bytes()
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    assert magic == 0x46546C67 and version == 2, "Invalid GLB header!"

    json_len, json_type = struct.unpack_from("<II", raw, 12)
    assert json_type == 0x4E4F534A, "First chunk is not JSON!"
    json_bytes = raw[20 : 20 + json_len]
    bin_rest = raw[20 + json_len :]

    gltf = json.loads(json_bytes.decode("utf-8"))
    rename_count = 0
    for node in gltf.get("nodes", []):
        name = node.get("name", "")
        if "__" in name and name.startswith("Hat_"):
            node["name"] = name.split("__", 1)[0]
            rename_count += 1
    for mesh in gltf.get("meshes", []):
        name = mesh.get("name", "")
        if "__" in name and name.startswith("Hat_"):
            mesh["name"] = name.split("__", 1)[0]

    new_json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(new_json_bytes) % 4)) % 4
    new_json_bytes += b" " * pad

    new_total_len = 12 + 8 + len(new_json_bytes) + len(bin_rest)
    out_bytes = (
        struct.pack("<III", magic, version, new_total_len)
        + struct.pack("<II", len(new_json_bytes), json_type)
        + new_json_bytes
        + bin_rest
    )
    glb_path.write_bytes(out_bytes)
    print(f"[Characters] Restored {rename_count} exact switchable hat node names in {glb_path.name}.")
    return gltf


def print_glb_inventory(glb_path: Path, gltf: Dict, archetypes: Dict[str, Dict]) -> None:
    size_mb = glb_path.stat().st_size / (1024.0 * 1024.0)
    print("=" * 76)
    print(f"GLB VERIFICATION INVENTORY: {glb_path}  ({size_mb:.3f} MB)")
    print("=" * 76)

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    skins = gltf.get("skins", [])
    mats = gltf.get("materials", [])
    print(f"Total glTF nodes: {len(nodes)} | meshes: {len(meshes)} | skins: {len(skins)} | materials: {len(mats)}")
    print("Materials:", [m["name"] for m in mats])

    total_tris = 0
    for arch_name, info in archetypes.items():
        arm = info["armature"]
        layout: RigLayout = info["layout"]
        body_tris = 0
        opt_skin_tris = 0
        min_z, max_z = 999.0, -999.0
        min_y, max_y = 999.0, -999.0
        for idx_o, obj in enumerate(info["skinned_meshes"]):
            mesh = obj.data
            mesh.calc_loop_triangles()
            nt = len(mesh.loop_triangles)
            if idx_o == 0:
                body_tris += nt
            else:
                opt_skin_tris += nt
            for v in mesh.vertices:
                min_z = min(min_z, v.co.z)
                max_z = max(max_z, v.co.z)
                min_y = min(min_y, v.co.y)
                max_y = max(max_y, v.co.y)
        att_tris = 0
        for obj in info["head_attachments"]:
            obj.data.calc_loop_triangles()
            att_tris += len(obj.data.loop_triangles)
        total_tris += body_tris + opt_skin_tris + att_tris
        bones = [b.name for b in arm.data.bones]
        print(f"\n[{arch_name}]")
        print(f"  Bones ({len(bones)}): {bones}")
        print(f"  Core SkinnedMesh: {info['skinned_meshes'][0].name} ({body_tris:,} tris) | Optional skinned: {[o.name for o in info['skinned_meshes'][1:]]} ({opt_skin_tris:,} tris)")
        print(f"  Head attachments: {[o.name.split('__')[0] for o in info['head_attachments']]} ({att_tris:,} tris)")
        print(f"  Ground Z (glTF Y): min={min_z:.4f}m, max={max_z:.4f}m | Facing -Y (glTF +Z): front={-min_y:.3f}m, back={max_y:.3f}m")
        ntip = info["landmarks"]["nose_tip"]
        print(f"  Nose tip glTF Y-up: ({ntip.x:.4f}, {ntip.z:.4f}, {-ntip.y:.4f})")
        print(f"  A-pose arm angle: {layout.arm_angle_deg:.1f} deg below horizontal | Eye_L glTF: ({layout.eye_l.x:.4f}, {layout.eye_l.z:.4f}, {-layout.eye_l.y:.4f})")

    has_color0 = sum(1 for m in meshes for p in m["primitives"] if "COLOR_0" in p.get("attributes", {}))
    has_skin = sum(1 for m in meshes for p in m["primitives"] if "JOINTS_0" in p.get("attributes", {}) and "WEIGHTS_0" in p.get("attributes", {}))
    print(f"\nTotal triangles (all 4 archetypes + all switchable hats/apron/beard): {total_tris:,}")
    print(f"glTF primitives with COLOR_0: {has_color0} | with JOINTS_0+WEIGHTS_0: {has_skin}")
    print("=" * 76)


# =============================================================================
# 6. CYCLES STUDIO VERIFICATION RENDERER
# =============================================================================

def apply_preview_costume_tints(archetypes: Dict[str, Dict]) -> None:
    palette = {
        "Arch_Santa": {
            "Mat_Coat": (0.64, 0.06, 0.07),
            "Mat_Hat": (0.64, 0.06, 0.07),
            "Mat_HatBand": (0.10, 0.34, 0.14),
            "Mat_Mittens": (0.14, 0.24, 0.16),
            "Mat_Trousers": (0.34, 0.05, 0.06),
            "Mat_Beard": (0.97, 0.96, 0.93),
        },
        "Arch_Lady": {
            "Mat_Coat": (0.12, 0.28, 0.22),
            "Mat_CoatSecondary": (0.38, 0.08, 0.14),
            "Mat_Scarf": (0.76, 0.24, 0.18),
            "Mat_Hair": (0.28, 0.14, 0.07),
            "Mat_Hat": (0.38, 0.08, 0.14),
            "Mat_HatBand": (0.76, 0.58, 0.24),
            "Mat_Mittens": (0.38, 0.08, 0.14),
        },
        "Arch_Gentleman": {
            "Mat_Coat": (0.14, 0.18, 0.26),
            "Mat_CoatSecondary": (0.09, 0.11, 0.17),
            "Mat_Waistcoat": (0.56, 0.36, 0.15),
            "Mat_Scarf": (0.68, 0.14, 0.14),
            "Mat_Hair": (0.18, 0.12, 0.08),
            "Mat_Beard": (0.18, 0.12, 0.08),
            "Mat_Hat": (0.10, 0.10, 0.12),
            "Mat_HatBand": (0.60, 0.10, 0.12),
            "Mat_Mittens": (0.24, 0.14, 0.09),
        },
        "Arch_Child": {
            "Mat_Coat": (0.18, 0.34, 0.56),
            "Mat_CoatSecondary": (0.36, 0.22, 0.12),
            "Mat_Scarf": (0.78, 0.18, 0.16),
            "Mat_Hair": (0.48, 0.30, 0.12),
            "Mat_Hat": (0.74, 0.16, 0.16),
            "Mat_HatBand": (0.92, 0.88, 0.78),
            "Mat_Mittens": (0.74, 0.16, 0.16),
        },
    }
    for arch_name, info in archetypes.items():
        tint_map = palette.get(arch_name, {})
        all_objs = info["skinned_meshes"] + info["head_attachments"]
        cloned_cache: Dict[str, bpy.types.Material] = {}
        for obj in all_objs:
            for slot_i, m in enumerate(obj.data.materials):
                if m is not None and m.name in tint_map:
                    if m.name not in cloned_cache:
                        cm = m.copy()
                        cm.name = f"Preview_{arch_name}_{m.name}"
                        cm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = rgb_srgb(*tint_map[m.name])
                        cloned_cache[m.name] = cm
                    obj.data.materials[slot_i] = cloned_cache[m.name]


def setup_studio_cycles(samples: int = 48) -> Tuple[bpy.types.Object, bpy.types.Object]:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    if not world.node_tree:
        world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = rgb_srgb(0.16, 0.19, 0.25)
    bg.inputs["Strength"].default_value = 0.65

    bpy.ops.mesh.primitive_plane_add(size=22.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "Preview_Floor"
    fmat = bpy.data.materials.new("Preview_FloorMat")
    if not fmat.node_tree:
        fmat.use_nodes = True
    fmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = rgb_srgb(0.24, 0.26, 0.30)
    fmat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.72
    floor.data.materials.append(fmat)

    def add_area_light(name: str, loc: Tuple[float, float, float], target: Tuple[float, float, float], energy: float, color: Tuple[float, float, float], size: float):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        bpy.context.scene.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    add_area_light("KeyLight", (-2.8, -4.6, 3.2), (0.0, 0.0, 1.1), 580.0, (1.0, 0.91, 0.80), 2.4)
    add_area_light("FillLight", (3.4, -3.8, 2.2), (0.0, 0.0, 1.1), 240.0, (0.76, 0.88, 1.0), 3.0)
    add_area_light("RimLight", (0.4, 4.0, 3.0), (0.0, 0.0, 1.3), 380.0, (1.0, 0.94, 0.86), 2.6)

    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.lens = 45.0
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    target_empty = bpy.data.objects.new("CamTarget", None)
    scene.collection.objects.link(target_empty)
    cns = cam_obj.constraints.new(type="TRACK_TO")
    cns.target = target_empty
    cns.track_axis = "TRACK_NEGATIVE_Z"
    cns.up_axis = "UP_Y"
    return cam_obj, target_empty


def render_preview_suite(archetypes: Dict[str, Dict], preview_dir: Path, samples: int = 48) -> None:
    preview_dir.mkdir(parents=True, exist_ok=True)
    apply_preview_costume_tints(archetypes)
    cam, target = setup_studio_cycles(samples=samples)
    scene = bpy.context.scene

    def set_preview_visibility(show_hats: bool = True, show_gent_beard: bool = False, show_apron: bool = False) -> None:
        for o in archetypes["Arch_Lady"]["head_attachments"]:
            o.hide_render = not (show_hats and o.name == "Hat_Bonnet")
        for o in archetypes["Arch_Gentleman"]["head_attachments"]:
            o.hide_render = not (show_hats and o.name == "Hat_TopHat")
        for o in archetypes["Arch_Gentleman"]["skinned_meshes"]:
            if o.name == "FacialHair_Beard":
                o.hide_render = not show_gent_beard
            elif o.name == "Apron_Artisan":
                o.hide_render = not show_apron
        for o in archetypes["Arch_Child"]["head_attachments"]:
            o.hide_render = not (show_hats and o.name == "Hat_Beanie")

    # Clean spacious lineup spacing so hands don't touch!
    lineup_x = {
        "Arch_Santa": -1.68,
        "Arch_Lady": -0.52,
        "Arch_Gentleman": +0.62,
        "Arch_Child": +1.58,
    }
    for name, x_pos in lineup_x.items():
        arm = archetypes[name]["armature"]
        arm.location = (x_pos, 0.0, 0.0)
        arm.rotation_euler = (0.0, 0.0, math.radians(-14.0))
    bpy.context.view_layer.update()

    # 1. preview_lineup.png (ALL 4 full-body cleanly separated in 3/4 view!)
    set_preview_visibility(show_hats=True, show_gent_beard=False, show_apron=False)
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 920
    cam.data.lens = 44.0
    cam.location = (-0.02, -6.15, 1.15)
    target.location = (-0.02, 0.0, 0.98)
    scene.render.filepath = str(preview_dir / "preview_lineup.png")
    print(f"[Preview] Rendering {scene.render.filepath} ...")
    bpy.ops.render.render(write_still=True)

    # 2. preview_faces_closeup.png (ALL 4 complete faces framed cleanly edge-to-edge!)
    set_preview_visibility(show_hats=False, show_gent_beard=False, show_apron=False)
    face_x = {
        "Arch_Santa": -0.56,
        "Arch_Lady": -0.17,
        "Arch_Gentleman": +0.19,
        "Arch_Child": +0.55,
    }
    target_face_z = 1.63
    for name, x_pos in face_x.items():
        arm = archetypes[name]["armature"]
        cur_head_z = archetypes[name]["landmarks"]["head_center"].z
        arm.location = (x_pos, 0.0, target_face_z - cur_head_z)
        arm.rotation_euler = (0.0, 0.0, math.radians(-10.0))
    bpy.context.view_layer.update()

    scene.render.resolution_x = 1600
    scene.render.resolution_y = 580
    cam.data.lens = 58.0
    cam.location = (0.0, -2.55, target_face_z + 0.01)
    target.location = (0.0, 0.0, target_face_z - 0.01)
    scene.render.filepath = str(preview_dir / "preview_faces_closeup.png")
    print(f"[Preview] Rendering {scene.render.filepath} ...")
    bpy.ops.render.render(write_still=True)

    # 3. preview_posed_test.png (Walk stride + genuine upward cheerful waves + open laughing Jaw + closed Eyelid blink!)
    set_preview_visibility(show_hats=True, show_gent_beard=True, show_apron=True)
    for name, x_pos in lineup_x.items():
        arm = archetypes[name]["armature"]
        arm.location = (x_pos, 0.0, 0.0)
        arm.rotation_euler = (0.0, 0.0, math.radians(-16.0))
        for pb in arm.pose.bones:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = (0.0, 0.0, 0.0)

    def pose_bone(arch_name: str, bone_name: str, rx_deg: float, ry_deg: float, rz_deg: float) -> None:
        pb = archetypes[arch_name]["armature"].pose.bones.get(bone_name)
        if pb is not None:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = (math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg))

    # Santa: Hearty open-Jaw "Ho-Ho-Ho!" laugh + genuine UPWARD Left-arm wave + HatTail bounce + stride!
    pose_bone("Arch_Santa", "Spine", -4, 6, 0)
    pose_bone("Arch_Santa", "Head", -6, -8, 4)
    pose_bone("Arch_Santa", "Jaw", +24, 0, 0)
    pose_bone("Arch_Santa", "HatTail_1", 10, 0, 14)
    pose_bone("Arch_Santa", "HatTail_2", 14, 0, 18)
    pose_bone("Arch_Santa", "Shoulder_L", 0, 0, +10)
    pose_bone("Arch_Santa", "UpperArm_L", -26, 0, -78)  # Raised UPWARD joyful wave!
    pose_bone("Arch_Santa", "Forearm_L", -36, 0, -18)
    pose_bone("Arch_Santa", "UpperArm_R", +22, 0, +12)
    pose_bone("Arch_Santa", "Forearm_R", -28, 0, 0)
    pose_bone("Arch_Santa", "Thigh_L", -24, 0, 0)
    pose_bone("Arch_Santa", "Shin_L", +18, 0, 0)
    pose_bone("Arch_Santa", "Thigh_R", +20, 0, 0)
    pose_bone("Arch_Santa", "Shin_R", +12, 0, 0)
    pose_bone("Arch_Santa", "CoatFront", -14, 0, 0)
    pose_bone("Arch_Santa", "CoatBack", +14, 0, 0)

    # Lady: Graceful walking promenade stride + CLOSED EYELID BLINK TEST (+56X) + Scarf flutter!
    pose_bone("Arch_Lady", "Spine", 3, -6, 0)
    pose_bone("Arch_Lady", "Head", 4, 10, -4)
    pose_bone("Arch_Lady", "Eyelid_L", +56, 0, 0)
    pose_bone("Arch_Lady", "Eyelid_R", +56, 0, 0)
    pose_bone("Arch_Lady", "Scarf_1", -12, 0, 8)
    pose_bone("Arch_Lady", "Scarf_2", -18, 0, 14)
    pose_bone("Arch_Lady", "UpperArm_L", -22, 0, +18)
    pose_bone("Arch_Lady", "Forearm_L", -32, 0, 0)
    pose_bone("Arch_Lady", "UpperArm_R", +24, 0, -18)
    pose_bone("Arch_Lady", "Forearm_R", -22, 0, 0)
    pose_bone("Arch_Lady", "Thigh_L", -24, 0, 0)
    pose_bone("Arch_Lady", "Shin_L", +14, 0, 0)
    pose_bone("Arch_Lady", "Thigh_R", +22, 0, 0)
    pose_bone("Arch_Lady", "Shin_R", +16, 0, 0)
    pose_bone("Arch_Lady", "CoatFront", -16, 0, 0)
    pose_bone("Arch_Lady", "CoatBack", +18, 0, 0)

    # Gentleman (with full sculpted Beard, Artisan Apron & TopHat!): Singing/chatting Jaw + brisk stride!
    pose_bone("Arch_Gentleman", "Spine", 4, 8, 0)
    pose_bone("Arch_Gentleman", "Head", -3, -10, 3)
    pose_bone("Arch_Gentleman", "Jaw", +20, 0, 0)
    pose_bone("Arch_Gentleman", "Scarf_1", -10, 0, -10)
    pose_bone("Arch_Gentleman", "Scarf_2", -14, 0, -16)
    pose_bone("Arch_Gentleman", "UpperArm_L", +22, 0, +18)
    pose_bone("Arch_Gentleman", "Forearm_L", -26, 0, 0)
    pose_bone("Arch_Gentleman", "UpperArm_R", -38, 0, +16)
    pose_bone("Arch_Gentleman", "Forearm_R", -42, 0, +12)
    pose_bone("Arch_Gentleman", "Thigh_L", +22, 0, 0)
    pose_bone("Arch_Gentleman", "Shin_L", +16, 0, 0)
    pose_bone("Arch_Gentleman", "Thigh_R", -26, 0, 0)
    pose_bone("Arch_Gentleman", "Shin_R", +14, 0, 0)
    pose_bone("Arch_Gentleman", "CoatFront", -16, 0, 0)
    pose_bone("Arch_Gentleman", "CoatBack", +18, 0, 0)

    # Child: Joyful UPWARD excited Right-arm wave + happy open laugh + bouncy skip stride!
    pose_bone("Arch_Child", "Spine", -4, -8, 4)
    pose_bone("Arch_Child", "Head", -5, 12, -5)
    pose_bone("Arch_Child", "Jaw", +20, 0, 0)
    pose_bone("Arch_Child", "Scarf_1", -16, 0, 12)
    pose_bone("Arch_Child", "Scarf_2", -22, 0, 20)
    pose_bone("Arch_Child", "UpperArm_R", -26, 0, +82)  # Excited UPWARD wave!
    pose_bone("Arch_Child", "Forearm_R", -30, 0, +18)
    pose_bone("Arch_Child", "UpperArm_L", +22, 0, +18)
    pose_bone("Arch_Child", "Forearm_L", -26, 0, 0)
    pose_bone("Arch_Child", "Thigh_L", -28, 0, 0)
    pose_bone("Arch_Child", "Shin_L", +24, 0, 0)
    pose_bone("Arch_Child", "Thigh_R", +24, 0, 0)
    pose_bone("Arch_Child", "Shin_R", +22, 0, 0)
    pose_bone("Arch_Child", "CoatFront", -16, 0, 0)
    pose_bone("Arch_Child", "CoatBack", +16, 0, 0)

    bpy.context.view_layer.update()

    scene.render.resolution_x = 1600
    scene.render.resolution_y = 920
    cam.data.lens = 44.0
    cam.location = (-0.02, -6.15, 1.15)
    target.location = (-0.02, 0.0, 0.98)
    scene.render.filepath = str(preview_dir / "preview_posed_test.png")
    print(f"[Preview] Rendering {scene.render.filepath} ...")
    bpy.ops.render.render(write_still=True)

    # 4. Bonus verification: check ALL remaining switchable hats across Lady, Gentleman & Child!
    for name, x_pos in lineup_x.items():
        arm = archetypes[name]["armature"]
        arm.location = (x_pos, 0.0, 0.0)
        arm.rotation_euler = (0.0, 0.0, math.radians(-14.0))
        for pb in arm.pose.bones:
            pb.rotation_euler = (0.0, 0.0, 0.0)
    # Show alternate switchable hats: Lady -> Hat_FurCap, Gentleman -> Hat_ConductorCap + Beard, Child -> Hat_FurCap
    for o in archetypes["Arch_Lady"]["head_attachments"]:
        o.hide_render = o.name != "Hat_FurCap__Lady"
    for o in archetypes["Arch_Gentleman"]["head_attachments"]:
        o.hide_render = o.name != "Hat_ConductorCap"
    for o in archetypes["Arch_Gentleman"]["skinned_meshes"]:
        if o.name == "Apron_Artisan":
            o.hide_render = True
        elif o.name == "FacialHair_Beard":
            o.hide_render = False
    for o in archetypes["Arch_Child"]["head_attachments"]:
        o.hide_render = o.name != "Hat_FurCap__Child"
    bpy.context.view_layer.update()
    scene.render.filepath = str(preview_dir / "preview_alt_hats.png")
    print(f"[Preview] Rendering {scene.render.filepath} ...")
    bpy.ops.render.render(write_still=True)


# =============================================================================
# 7. MAIN ENTRYPOINT
# =============================================================================

def main() -> None:
    t0 = time.time()
    args = parse_args()

    print("=" * 76)
    print(f"Wintermarkt 1898 — Sculpted Character Pipeline (Blender {bpy.app.version_string})")
    print("=" * 76)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.context.scene.collection

    mats = create_materials()
    print("[Characters] Sculpting & rigging Arch_Santa...")
    santa = build_arch_santa(mats, col)
    print("[Characters] Sculpting & rigging Arch_Lady...")
    lady = build_arch_lady(mats, col)
    print("[Characters] Sculpting & rigging Arch_Gentleman...")
    gent = build_arch_gentleman(mats, col)
    print("[Characters] Sculpting & rigging Arch_Child...")
    child = build_arch_child(mats, col)

    archetypes = {
        "Arch_Santa": santa,
        "Arch_Lady": lady,
        "Arch_Gentleman": gent,
        "Arch_Child": child,
    }

    for info in archetypes.values():
        arm = info["armature"]
        arm.location = (0.0, 0.0, 0.0)
        arm.rotation_euler = (0.0, 0.0, 0.0)
        arm.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    OUT_GLB.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Characters] Exporting {OUT_GLB} ...")
    bpy.ops.export_scene.gltf(
        filepath=str(OUT_GLB),
        export_format="GLB",
        export_yup=True,
        export_apply=False,
        export_vertex_color="NAME",
        export_vertex_color_name="Color",
        export_draco_mesh_compression_enable=True,
        export_draco_mesh_compression_level=6,
        export_materials="EXPORT",
        export_texcoords=True,
        export_normals=True,
        export_skins=True,
        export_def_bones=False,
        export_animations=False,
    )

    gltf = restore_exact_glb_node_names(OUT_GLB)
    print_glb_inventory(OUT_GLB, gltf, archetypes)

    if args.render_previews:
        render_preview_suite(archetypes, Path(args.render_previews), samples=args.samples)

    print(f"[Characters] Completed in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    main()
