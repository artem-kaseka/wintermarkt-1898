#!/usr/bin/env python3
"""
Wintermarkt 1898 — Realistic 1898 European Sculpted & Rigged Character Pipeline
===============================================================================
Blender 5.2.2 LTS procedural character sculpting, analytical smooth skinning,
and Draco-compressed glTF 2.0 binary (`public/models/characters.glb`) generator.

Generates all 4 fully rigged `SkinnedMesh` character archetypes in one GLB
(~42k–44k total tris across all 4 bodies + switchable hats/apron/beard):
  1. `Arch_Santa`      (~1.84m, 1:7.4 Father Christmas in crimson velvet belted
                        coat, continuous shearling collar->placket->hem trim,
                        billowing snow-white beard/mustache, brass spectacles,
                        2-bone drooping velvet cap + holly)
  2. `Arch_Lady`       (~1.66m, 1:7.35 1898 Victorian promenade bodice, fur-
                        trimmed velvet pelerine, full pleated skirt, chignon
                        bun, 2-bone knotted scarf, Hat_Bonnet & Hat_FurCap)
  3. `Arch_Gentleman`  (~1.76m, 1:7.3 tailored Ulster greatcoat with folded
                        notched lapels, hip pocket flaps & brocade waistcoat,
                        2-bone scarf, 6 switchable hats, FacialHair_Beard &
                        Apron_Artisan)
  4. `Arch_Child`      (~1.22m, 1:5.85 Alpine winter child in toggle duffle
                        coat with leather-tab horn toggles & resting hood,
                        tousled hair, 2-bone scarf, Hat_Beanie & Hat_FurCap)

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


def generate_cylindrical_head_uvs(mesh: bpy.types.Mesh, center: Vector, scale: float = 3.0) -> None:
    """Seam-free front-face cylindrical UVs (seam cleanly at back +Y) for crisp micro-pore skin normals."""
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data
    verts = mesh.vertices
    for poly in mesh.polygons:
        # Unwrap azimuth around -Y (front = 0, back = +/-pi) cleanly per face to prevent wraparound stretch
        angs: List[float] = []
        v_coords: List[float] = []
        for loop_idx in poly.loop_indices:
            p = verts[mesh.loops[loop_idx].vertex_index].co - center
            ang = math.atan2(p.x, -p.y)  # 0 at front (-Y), +/-pi at back (+Y)
            angs.append(ang)
            v_coords.append(p.z)
        if max(angs) - min(angs) > math.pi:
            angs = [a + 2.0 * math.pi if a < 0.0 else a for a in angs]
        for loop_idx, ang, z_rel in zip(poly.loop_indices, angs, v_coords):
            # ~0.10m average head radius -> arc-length in meters scaled isotropically
            uv_layer[loop_idx].uv = (ang * 0.10 * scale, z_rel * scale)


def assign_quad_grid_uvs(
    bm: bmesh.types.BMesh,
    faces_grid: List[List[bmesh.types.BMFace]],
    grid: Sequence[Sequence[bmesh.types.BMVert]],
    closed_u: bool,
    uv_scale: float = 2.0,
) -> None:
    """Assign isotropic arc-length UVs along a lofted/panel quad grid (zero 45-deg seam or cloth stretch)."""
    uv_layer = bm.loops.layers.uv.verify()
    n_rows = len(grid)
    n_u = len(grid[0])
    u_steps = n_u if closed_u else (n_u - 1)

    # Cumulative vertical arc-length V per row (meters)
    v_arc = [0.0] * n_rows
    for r in range(1, n_rows):
        avg_d = sum((grid[r][u].co - grid[r - 1][u].co).length for u in range(n_u)) / max(1, n_u)
        v_arc[r] = v_arc[r - 1] + avg_d

    # Cumulative horizontal arc-length U per row (meters), using average row perimeter for clean quad alignment
    u_arc: List[List[float]] = []
    for r in range(n_rows):
        row_u = [0.0]
        for u in range(u_steps):
            un = (u + 1) % n_u
            row_u.append(row_u[-1] + (grid[r][un].co - grid[r][u].co).length)
        u_arc.append(row_u)

    for r, f_row in enumerate(faces_grid):
        for u, face in enumerate(f_row):
            u0_a, u1_a = u_arc[r][u] * uv_scale, u_arc[r][u + 1] * uv_scale
            u0_b, u1_b = u_arc[r + 1][u] * uv_scale, u_arc[r + 1][u + 1] * uv_scale
            va, vb = v_arc[r] * uv_scale, v_arc[r + 1] * uv_scale
            # Face vertex winding: (grid[r][u], grid[r+1][u], grid[r+1][un], grid[r][un])
            corners = ((u0_a, va), (u0_b, vb), (u1_b, vb), (u1_a, va))
            for loop, uv_val in zip(face.loops, corners):
                loop[uv_layer].uv = uv_val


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
    preserve_uvs: bool = False,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    has_bm_uv = bool(bm.loops.layers.uv)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if mesh.uv_layers:
        mesh.uv_layers[0].name = "UVMap"
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    if mat is not None:
        mesh.materials.append(mat)
    set_smooth_shading(mesh)
    if subsurf > 0:
        apply_subsurf_to_mesh(obj, levels=subsurf)
    if not (preserve_uvs and has_bm_uv and len(obj.data.uv_layers) > 0):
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
    brow_thickness: float = 0.0044
    brow_arch: float = 0.0040
    brow_mat: str = "Mat_Hair"
    jaw_squareness: float = 0.45
    stubble_tint: float = 0.0
    eyelid_rest_deg: float = 17.5


# =============================================================================
# 1. REALISTIC 1898 EUROPEAN SCULPTED HUMAN HEAD
#    Anatomical 20x15 Face-Loop Cage + Subsurf L1 (~2.9k tris, Crisp Features!)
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
    # Seat eyeballs realistically inside the orbital socket behind the brow & malar rim
    eye_y = -(ry * 0.822)
    eye_center_l = Vector((+eye_x, eye_y, eye_z))
    eye_center_r = Vector((-eye_x, eye_y, eye_z))

    nose_tip_z = eye_z - spec.nose_len
    subnasale_z = nose_tip_z - 0.0072 * (rz / 0.118)
    mouth_z = cz + spec.mouth_z_offset
    chin_z = cz - rz * (0.94 + spec.chin_drop)
    jaw_pivot = Vector((0.0, -ry * 0.14, cz - rz * 0.28))

    # -------------------------------------------------------------------------
    # A. ANATOMICAL 20x15 QUAD HEAD CAGE -> SUBSURF LEVEL 1 (~2,900 tris!)
    #    Landmark-locked facial loops across brow, eyes, nose, lips & jaw!
    # -------------------------------------------------------------------------
    bm = bmesh.new()

    half_angles_deg = [0.0, 9.0, 21.0, 29.5, 39.5, 52.0, 68.0, 89.0, 120.0, 150.0, 180.0]
    phis: List[float] = [math.radians(d) for d in half_angles_deg] + [
        math.radians(-d) for d in reversed(half_angles_deg[1:-1])
    ]
    nu = len(phis)  # 20 columns

    # Lock every horizontal facial loop directly to this archetype's exact anatomical landmarks!
    zf_eye = clamp((eye_z - cz) / rz, -0.10, 0.14)
    zf_nose = clamp((nose_tip_z - cz) / rz, -0.40, -0.18)
    zf_subn = clamp((subnasale_z - cz) / rz, -0.46, zf_nose - 0.045)
    zf_mouth = clamp((mouth_z - cz) / rz, -0.66, zf_subn - 0.11)
    zf_ulip = min(zf_subn - 0.030, zf_mouth + 0.068)
    zf_llip = max(-0.84, zf_mouth - 0.076)

    row_z_fracs = [
        0.92,                               # 0  crown ring
        0.65,                               # 1  upper forehead / hairline
        0.39,                               # 2  mid forehead / frontal eminence
        zf_eye + 0.165,                     # 3  supraorbital brow ridge / glabella
        zf_eye + 0.068,                     # 4  upper orbital crease
        zf_eye,                             # 5  exact eye midline / recessed orbit
        lerp(zf_eye, zf_nose, 0.48),        # 6  lower orbital rim / mid nasal dorsum
        zf_nose,                            # 7  exact nasal tip & cheekbone apex
        zf_subn,                            # 8  exact subnasale / nostril base
        zf_ulip,                            # 9  exact upper lip vermilion border
        zf_llip,                            # 10 exact lower lip vermilion border
        lerp(zf_llip, -0.95, 0.50),         # 11 labiomental fold / lower cheek
        -0.95,                              # 12 chin (mentum) & mandibular jawline (gonion)
        -1.12,                              # 13 submental under-chin shelf / throat
        -1.66,                              # 14 neck base
    ]
    nv = len(row_z_fracs)

    eye_phi = math.atan2(spec.eye_sep, ry * 0.90)

    def eval_cage_pt(phi: float, r_idx: int) -> Vector:
        zf = row_z_fracs[r_idx]
        s_phi = math.sin(phi)
        c_phi = math.cos(phi)
        front = max(0.0, c_phi)
        back = max(0.0, -c_phi)
        abs_phi = abs(phi)
        side_sign = 1.0 if s_phi >= 0.0 else -1.0

        if r_idx <= 12:
            z = cz + zf * rz
            # Real human skull rises smoothly from chin back to mandibular angle (gonion) & occipital base
            if r_idx == 12:
                z -= spec.chin_drop * rz * (front ** 1.7)
                z += rz * 0.14 * smoothstep(0.55, 1.35, abs_phi)
                z += rz * 0.24 * (back ** 1.25)
            elif r_idx == 11:
                z += rz * 0.08 * smoothstep(0.65, 1.45, abs_phi)
                z += rz * 0.15 * (back ** 1.35)
            elif r_idx == 10:
                z += rz * 0.07 * (back ** 1.4)

            t_sph = clamp(zf, -0.97, 0.97)
            rad_env = math.sqrt(max(0.12, 1.0 - t_sph * t_sph * 0.86))

            parietal_boost = 1.0 + 0.052 * gauss(zf - 0.36, 0.34) * (0.45 + 0.55 * smoothstep(0.5, 1.5, abs_phi))
            occip_boost = 1.0 + 0.105 * back * gauss(zf - 0.06, 0.44)
            temple_hollow = -0.042 * gauss(abs_phi - 0.92, 0.28) * gauss(zf - 0.22, 0.26)

            below_eye = smoothstep(0.04, -0.95, zf)
            gonion_w = 1.0 + 0.085 * spec.jaw_squareness * gauss(abs_phi - 1.08, 0.34) * gauss(zf + 0.72, 0.28)
            jaw_w = lerp(1.0, spec.jaw_width, below_eye) * gonion_w
            chin_narrow = 1.0 - (1.0 - spec.chin_taper) * (below_eye ** 1.25) * (front ** 1.8) * 0.24

            x_rad = rx * rad_env * (parietal_boost + temple_hollow) * jaw_w * chin_narrow
            y_rad = ry * rad_env * parietal_boost * occip_boost
            y_rad *= 1.0 - 0.050 * (front ** 2.4) * gauss(zf - 0.04, 0.52)
            y_rad *= lerp(1.0, 0.91, below_eye * front)
            y_rad *= lerp(1.0, 0.58, smoothstep(-0.42, -0.95, zf) * back)

            x = s_phi * x_rad
            y = -c_phi * y_rad

            # 1. Forehead & Supraorbital Brow Ridge
            if r_idx == 2:
                y -= 0.0028 * gauss(abs_phi, 0.52) * front
            if r_idx == 3:
                brow_b = spec.brow_strength * (0.72 * gauss(abs_phi, 0.18) + 1.15 * gauss(abs_phi - 0.34, 0.26)) * front
                y -= brow_b
                z += brow_b * 0.16

            # 2. Recessed Orbital Sockets (rows 4, 5, 6) + Crisp Narrow Nasal Bridge
            if r_idx in (4, 5, 6):
                sock_w = {4: 0.56, 5: 1.00, 6: 0.42}[r_idx]
                w_eye = gauss(abs_phi - eye_phi, 0.18) * sock_w
                y += 0.0150 * w_eye
                br_w = {4: 0.34, 5: 0.52, 6: 0.88}[r_idx]
                w_br = gauss(abs_phi, 0.095) * br_w
                y -= spec.nose_proj * w_br

            # 3. Sculpted Nose Tip (row 7) & Clean Subnasale Step-In (row 8)
            if r_idx == 7:
                w_tip = gauss(abs_phi, 0.105)
                y -= spec.nose_proj * 1.24 * w_tip
                z += spec.nose_upturn * 0.72 * w_tip
                w_ala = gauss(abs_phi - 0.185, 0.068)
                y -= spec.nose_proj * 0.36 * w_ala
                w_zyg = gauss(abs_phi - 0.62, 0.26)
                y -= spec.cheek_fullness * 1.05 * w_zyg
                x += side_sign * spec.cheek_fullness * 0.75 * w_zyg if abs_phi > 0.06 else 0.0
                z += spec.cheek_fullness * 0.24 * w_zyg

            if r_idx == 6:
                w_mal = gauss(abs_phi - 0.58, 0.26)
                y -= spec.cheek_fullness * 0.64 * w_mal
                x += side_sign * spec.cheek_fullness * 0.45 * w_mal if abs_phi > 0.06 else 0.0

            if r_idx == 8:
                w_subn = gauss(abs_phi, 0.12)
                y += 0.0022 * w_subn
                w_chm = gauss(abs_phi - 0.64, 0.26)
                y -= spec.cheek_fullness * 0.68 * w_chm
                x += side_sign * spec.cheek_fullness * 0.46 * w_chm if abs_phi > 0.06 else 0.0

            # 4. Dental Barrel / Mouth Region (rows 9, 10) + Labiomental Fold (row 11) + Chin (row 12)
            if r_idx == 9:
                w_muz = gauss(abs_phi, 0.34)
                y -= (0.0070 + spec.lip_fullness * 0.54) * w_muz
            elif r_idx == 10:
                w_muz = gauss(abs_phi, 0.30)
                y -= (0.0048 + spec.lip_fullness * 0.46) * w_muz
            elif r_idx == 11:
                w_sulc = gauss(abs_phi, 0.22)
                y += 0.0038 * w_sulc
                w_jowl = gauss(abs_phi - 0.74, 0.28)
                x += side_sign * spec.cheek_fullness * 0.25 * w_jowl if abs_phi > 0.06 else 0.0
            elif r_idx == 12:
                w_ch = gauss(abs_phi, 0.26)
                y -= (0.0068 + spec.jaw_squareness * 0.0040) * w_ch
                if abs_phi > 0.05:
                    x += side_sign * 0.0034 * spec.jaw_squareness * gauss(abs_phi - 0.24, 0.16)

        elif r_idx == 13:
            z = lerp(chin_z - rz * 0.06, cz - rz * 0.88, smoothstep(0.32, 1.48, abs_phi))
            neck_rx, neck_ry = rx * 0.46, ry * 0.43
            x_rad = lerp(neck_rx * 1.06, rx * spec.jaw_width * 0.60, front * 0.58)
            y_rad = lerp(neck_ry * 1.06, ry * 0.50, front * 0.64)
            x = s_phi * x_rad
            y = -c_phi * y_rad + ry * 0.15
        else:
            z = spec.neck_z - 0.036
            x = s_phi * (rx * 0.54)
            y = -c_phi * (ry * 0.49) + ry * 0.15

        return Vector((x, y, z))

    grid = [[bm.verts.new(eval_cage_pt(phis[u_i], r_i)) for u_i in range(nu)] for r_i in range(nv)]

    mouth_faces: List[bmesh.types.BMFace] = []
    # Mouth spans central 4 columns (-16.5°..+16.5°) across landmark-locked row 9 -> row 10!
    mouth_col_set = {nu - 2, nu - 1, 0, 1}
    for r_i in range(nv - 1):
        for u_i in range(nu):
            un = (u_i + 1) % nu
            f = bm.faces.new((grid[r_i][u_i], grid[r_i + 1][u_i], grid[r_i + 1][un], grid[r_i][un]))
            if r_i == 9 and u_i in mouth_col_set:
                mouth_faces.append(f)

    # Close top crown cleanly
    crown_ring = grid[0]
    crown_inner = [bm.verts.new(Vector((v.co.x * 0.46, v.co.y * 0.46, cz + rz * 1.005))) for v in crown_ring]
    for u_i in range(nu):
        un = (u_i + 1) % nu
        bm.faces.new((crown_inner[u_i], crown_ring[u_i], crown_ring[un], crown_inner[un]))
    v_top = bm.verts.new(Vector((0.0, 0.0, cz + rz * 1.024)))
    for u_i in range(nu):
        bm.faces.new((v_top, crown_inner[u_i], crown_inner[(u_i + 1) % nu]))

    # Close neck bottom cap
    neck_ring = grid[-1]
    v_bot = bm.verts.new(sum((v.co for v in neck_ring), Vector((0, 0, 0))) / nu)
    for u_i in range(nu):
        bm.faces.new((neck_ring[u_i], v_bot, neck_ring[(u_i + 1) % nu]))

    # -------------------------------------------------------------------------
    # NATURALISTIC HUMAN LIPS + SEALED OPENABLE MOUTH CAVITY (ZERO CORNER ARTIFACTS!)
    # -------------------------------------------------------------------------
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    def smile_z_at(x_val: float) -> float:
        nx_f = clamp(abs(x_val) / max(0.01, spec.mouth_width), 0.0, 1.30)
        return mouth_z + spec.smile_lift * 1.10 * (nx_f * nx_f)

    # Ring 1: Gentle organic vermilion cushion loop (NO harsh protruding box ledge!)
    bmesh.ops.inset_region(
        bm, faces=mouth_faces, thickness=0.0028, depth=0.0009, use_boundary=True, use_even_offset=True
    )
    # Softly lift ONLY outer smile corners & tuck them gently back along cheek curvature!
    ring1_verts = {v for f in mouth_faces for v in f.verts}
    for v in ring1_verts:
        nx_f = clamp(abs(v.co.x) / max(0.01, spec.mouth_width), 0.0, 1.25)
        if nx_f > 0.55:
            t_c = smoothstep(0.55, 1.05, nx_f)
            v.co.z += spec.smile_lift * 0.65 * t_c
            v.co.y += 0.0024 * t_c

    # Ring 2: Inner lip roll-in seam pinched cleanly closed into an almond smile line!
    bmesh.ops.inset_region(
        bm, faces=mouth_faces, thickness=0.0020, depth=-0.0017, use_boundary=True, use_even_offset=True
    )
    inner_mouth_verts = {v for f in mouth_faces for v in f.verts}
    for v in inner_mouth_verts:
        nx_f = clamp(abs(v.co.x) / max(0.01, spec.mouth_width), 0.0, 1.25)
        sz = smile_z_at(v.co.x)
        corner_pinch = 1.0 - smoothstep(0.38, 0.96, nx_f)
        is_upper = v.co.z >= sz
        v.co.z = sz + (0.0005 if is_upper else -0.0005) * corner_pinch
        v.co.y += 0.0018 + 0.0024 * (nx_f * nx_f)

    # Single lean recessed inner mouth pocket — tag strictly interior cavity verts via deform layer!
    deform_layer = bm.verts.layers.deform.verify()
    ext1 = bmesh.ops.extrude_face_region(bm, geom=mouth_faces)
    ext1_verts = [e for e in ext1["geom"] if isinstance(e, bmesh.types.BMVert)]
    for v in ext1_verts:
        sz = smile_z_at(v.co.x)
        is_upper = v.co.z >= sz
        v.co.x *= 0.80
        v.co.y += 0.022
        v.co.z = sz + (0.0052 if is_upper else -0.0052)
        v[deform_layer][0] = 1.0

    # Create head object with temporary "_cavity" vertex group so Catmull-Clark Subsurf interpolates it cleanly!
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    head_mesh_raw = bpy.data.meshes.new(f"{prefix}_HeadMesh")
    bm.to_mesh(head_mesh_raw)
    bm.free()
    head_obj = bpy.data.objects.new(f"{prefix}_HeadMesh", head_mesh_raw)
    col.objects.link(head_obj)
    head_mesh_raw.materials.append(mats["Mat_Skin"])
    head_obj.vertex_groups.new(name="_cavity")
    set_smooth_shading(head_mesh_raw)
    apply_subsurf_to_mesh(head_obj, levels=1)

    # Read exact interpolated cavity weights (1.0 strictly inside mouth pocket, 0.0 on all exterior skin!)
    hmesh = head_obj.data
    cavity_vg_idx = head_obj.vertex_groups["_cavity"].index
    cavity_weights: List[float] = []
    for v in hmesh.vertices:
        cw = 0.0
        for g in v.groups:
            if g.group == cavity_vg_idx:
                cw = g.weight
                break
        cavity_weights.append(cw)
    head_obj.vertex_groups.clear()

    # -------------------------------------------------------------------------
    # STAGE 2: HIGH-PRECISION ANATOMICAL SCULPT POLISH ON SUBSURF L1 VERTICES
    # -------------------------------------------------------------------------
    nose_tip_pos = Vector((0.0, -(ry * 0.98 + spec.nose_proj), nose_tip_z))

    for vi, v in enumerate(hmesh.vertices):
        p = v.co.copy()
        sz_cur = smile_z_at(p.x)
        in_cavity = cavity_weights[vi] > 0.20
        if p.y < 0.0 and not in_cavity:
            # 1. Precision Anatomical Orbital Socket + Hugged Lower Eyelid Rim + Tear Trough
            for sx, ec in ((+1.0, eye_center_l), (-1.0, eye_center_r)):
                dv = p - ec
                d_xz = math.hypot(dv.x, dv.z)
                if d_xz < spec.eye_radius * 1.65 and p.y < ec.y + spec.eye_radius * 0.80:
                    w_sock = gauss2(dv.x, dv.z, spec.eye_radius * 0.88, spec.eye_radius * 0.72)
                    target_y = ec.y + spec.eye_radius * 0.24
                    if p.y < target_y:
                        p.y = lerp(p.y, target_y, w_sock * 0.90)
                    w_upfold = gauss2(dv.x, dv.z - spec.eye_radius * 0.88, spec.eye_radius * 0.96, spec.eye_radius * 0.30)
                    p.y -= 0.0038 * w_upfold
                    arch_z = -spec.eye_radius * (0.56 - 0.18 * clamp((dv.x / (spec.eye_radius * 1.05)) ** 2, 0.0, 1.0))
                    w_lowlid = gauss2(dv.x, dv.z - arch_z, spec.eye_radius * 0.92, spec.eye_radius * 0.25)
                    lid_target_y = ec.y - spec.eye_radius * 0.86
                    if p.y > lid_target_y:
                        p.y = lerp(p.y, lid_target_y, w_lowlid * 0.65)
                    p.y -= 0.0022 * w_lowlid
                    p.z += 0.0012 * w_lowlid

            # 2. Refined Human Nasal Anatomy (Crisp Narrow Bridge, Sculpted Tip, Tucked Alae!)
            if nose_tip_z - 0.004 < p.z < eye_z + 0.010:
                t_b = clamp((p.z - nose_tip_z) / max(0.01, (eye_z - nose_tip_z)), 0.0, 1.0)
                bridge_sigma = spec.nose_width * lerp(0.42, 0.28, t_b)
                dorsal_profile = math.sin(clamp(t_b * 0.94 + 0.06, 0.0, 1.0) * math.pi)
                w_br = gauss(p.x, bridge_sigma) * dorsal_profile
                p.y -= spec.nose_proj * 0.40 * w_br

            w_ntip = gauss2(p.x, p.z - nose_tip_z, spec.nose_width * 0.43, spec.nose_width * 0.36)
            p.y -= spec.nose_proj * 0.50 * w_ntip
            p.z += spec.nose_upturn * 0.55 * w_ntip

            w_under = gauss2(p.x, p.z - subnasale_z, spec.nose_width * 0.52, 0.0040)
            p.y += spec.nose_proj * 0.22 * w_under

            for sx in (-1.0, 1.0):
                ala_x = sx * spec.nose_width * 0.62
                w_ala = gauss2(p.x - ala_x, p.z - (nose_tip_z - 0.0024), spec.nose_width * 0.25, spec.nose_width * 0.20)
                p.y -= spec.nose_proj * 0.24 * w_ala
                p.x += sx * spec.nose_width * 0.09 * w_ala
                w_crease = gauss2(p.x - sx * spec.nose_width * 0.85, p.z - (nose_tip_z - 0.0010), 0.0028, 0.0042)
                p.y += 0.0021 * w_crease

            # 3. Naturalistic Human Lips (Smooth Cupid's Bow, Philtrum, Soft Lower Lip Pillow!)
            nx_m = clamp(abs(p.x) / max(0.01, spec.mouth_width), 0.0, 1.3)
            lip_taper_u = (1.0 - smoothstep(0.46, 1.02, nx_m)) ** 0.82
            lip_taper_l = (1.0 - smoothstep(0.36, 0.92, nx_m)) ** 0.86

            w_phil = gauss2(p.x, p.z - (mouth_z + 0.0105), 0.0032, 0.0046)
            p.y += 0.0015 * w_phil
            for sx in (-1.0, 1.0):
                w_pcol = gauss2(p.x - sx * 0.0052, p.z - (mouth_z + 0.010), 0.0024, 0.0045)
                p.y -= 0.0008 * w_pcol

            cupid_z = 0.0008 * gauss(abs(p.x) - 0.0058, 0.0036) - 0.0006 * gauss(p.x, 0.0030)
            w_ulip = gauss(p.z - (sz_cur + 0.0038 + cupid_z), 0.0032) * lip_taper_u
            cupid_proj = 1.0 + 0.14 * gauss(p.x, 0.0038) + 0.10 * gauss(abs(p.x) - 0.0060, 0.0038)
            p.y -= spec.lip_fullness * 0.44 * w_ulip * cupid_proj

            w_llip = gauss(p.z - (sz_cur - 0.0044), 0.0038) * lip_taper_l
            p.y -= spec.lip_fullness * 0.48 * w_llip

            for sx in (-1.0, 1.0):
                w_corn = gauss2(p.x - sx * spec.mouth_width * 0.96, p.z - sz_cur, 0.0078, 0.0058)
                p.z += spec.smile_lift * 0.30 * w_corn
                p.y += 0.0020 * w_corn

            for sx in (-1.0, 1.0):
                t_nl = clamp((nose_tip_z - p.z) / max(0.01, (nose_tip_z - mouth_z + 0.010)), 0.0, 1.0)
                if 0.05 < t_nl < 0.95:
                    nl_x = sx * lerp(spec.nose_width * 0.85, spec.mouth_width * 1.16, t_nl)
                    w_nl = gauss(p.x - nl_x, 0.0052) * math.sin(t_nl * math.pi)
                    p.y += 0.0012 * w_nl

        v.co = p

    hmesh.update()
    generate_cylindrical_head_uvs(hmesh, Vector((0.0, 0.0, cz)), scale=3.2)
    set_smooth_shading(hmesh)

    # -------------------------------------------------------------------------
    # STAGE 3: NATURALISTIC 1898 PORTRAIT VERTEX-COLOR SHADING ON `Mat_Skin`
    # -------------------------------------------------------------------------
    ca = ensure_color_attribute(hmesh, (1.0, 1.0, 1.0, 1.0))

    col_neutral = (1.00, 0.99, 0.98, 1.0)
    col_forehead_warm = rgb_srgb(1.00, 0.96, 0.90)
    col_blush = rgb_srgb(0.96, 0.74, 0.70)
    col_nose_rosy = rgb_srgb(0.96, 0.78, 0.74)
    col_lip_upper = rgb_srgb(0.72, 0.40, 0.41)
    col_lip_lower = rgb_srgb(0.83, 0.51, 0.50)
    col_lip_crease = rgb_srgb(0.50, 0.24, 0.24)
    col_mouth_inner = rgb_srgb(0.28, 0.09, 0.11)
    col_ao_warm = rgb_srgb(0.74, 0.61, 0.57)
    col_nostril_ao = rgb_srgb(0.54, 0.40, 0.38)
    col_stubble = rgb_srgb(0.80, 0.78, 0.77)

    v_colors: List[Tuple[float, float, float, float]] = []
    for vi, v in enumerate(hmesh.vertices):
        p = v.co
        c = col_neutral
        sz_cur = smile_z_at(p.x)

        cw = cavity_weights[vi]
        if cw > 0.35:
            depth_t = smoothstep(0.35, 0.92, cw)
            c = mix_rgba(col_lip_upper, col_mouth_inner, depth_t)
            v_colors.append(c)
            continue

        if p.y < ry * 0.25:
            # 0. Subtle warm golden forehead + subtle temple/cheekbone sculptural contour
            w_fh = smoothstep(eye_z + 0.008, eye_z + 0.055, p.z) * smoothstep(0.0, -ry * 0.65, p.y)
            c = mix_rgba(c, col_forehead_warm, w_fh * 0.32)

            # Soft sculptural shading along sides of nasal bridge & temples for 3D portrait readability
            for sx in (-1.0, 1.0):
                if nose_tip_z - 0.002 < p.z < eye_z + 0.006:
                    w_nside = gauss(p.x - sx * spec.nose_width * 0.62, 0.0048) * smoothstep(-ry * 0.65, -ry * 0.92, p.y)
                    c = mix_rgba(c, col_ao_warm, w_nside * 0.16)
                w_hollow = gauss2(p.x - sx * rx * 0.68, p.z - (mouth_z + 0.006), rx * 0.24, rz * 0.22) * smoothstep(0.05, -ry * 0.55, p.y)
                c = mix_rgba(c, col_ao_warm, w_hollow * 0.15)

            # 1. Natural winter-air rosy flush across cheekbones
            for sx in (-1.0, 1.0):
                w_blush = gauss2(p.x - sx * rx * 0.52, p.z - (nose_tip_z + 0.002), rx * 0.32, rz * 0.20)
                w_blush *= smoothstep(0.02, -ry * 0.55, p.y)
                c = mix_rgba(c, col_blush, w_blush * spec.blush_strength * 0.80)

            # 2. Delicate cold-air warmth on nose tip
            w_nrosy = gauss2(p.x, p.z - nose_tip_z, spec.nose_width * 0.68, spec.nose_width * 0.62)
            w_nrosy *= smoothstep(-ry * 0.78, -ry * 1.00, p.y)
            c = mix_rgba(c, col_nose_rosy, w_nrosy * spec.blush_strength * 0.44)

            # 3. Realistic nostril underside occlusion
            for sx in (-1.0, 1.0):
                w_nost = gauss2(p.x - sx * spec.nose_width * 0.35, p.z - (subnasale_z + 0.0018), spec.nose_width * 0.22, 0.0025)
                w_nost *= smoothstep(-ry * 0.78, -ry * 0.96, p.y)
                c = mix_rgba(c, col_nostril_ao, w_nost * 0.54)

            # 4. Natural sculpted lip vermilion (smooth fade at corners — ZERO dark vertical slashes!)
            if p.y < -(ry * 0.65):
                nx_m = clamp(abs(p.x) / max(0.01, spec.mouth_width), 0.0, 1.3)
                lip_x_u = smoothstep(1.04, 0.42, nx_m)
                lip_x_l = smoothstep(0.95, 0.36, nx_m)
                cupid_c = 0.0008 * gauss(abs(p.x) - 0.0058, 0.0036) - 0.0006 * gauss(p.x, 0.0030)
                w_ulip = gauss(p.z - (sz_cur + 0.0038 + cupid_c), 0.0034) * lip_x_u
                w_llip = gauss(p.z - (sz_cur - 0.0045), 0.0042) * lip_x_l
                c = mix_rgba(c, col_lip_upper, w_ulip * spec.lip_rosiness)
                c = mix_rgba(c, col_lip_lower, w_llip * spec.lip_rosiness * 0.90)
                w_seam = gauss(p.z - sz_cur, 0.0016) * smoothstep(1.02, 0.52, nx_m)
                c = mix_rgba(c, col_lip_crease, w_seam * 0.45)

            # 5. Subtle male jaw/chin undertone
            if spec.stubble_tint > 0.0:
                w_stub = smoothstep(nose_tip_z - 0.004, mouth_z - 0.008, p.z) * smoothstep(chin_z - 0.025, chin_z + 0.005, p.z)
                w_stub *= smoothstep(rx * 0.92, rx * 0.55, abs(p.x)) * smoothstep(0.0, -ry * 0.50, p.y)
                c = mix_rgba(c, col_stubble, w_stub * spec.stubble_tint)

            # 6. Soft anatomical orbital socket & inner-canthus occlusion
            for ec in (eye_center_l, eye_center_r):
                d_sock = math.hypot((p.x - ec.x) / (spec.eye_radius * 1.24), (p.z - (ec.z + 0.004)) / (spec.eye_radius * 0.98))
                w_eye_ao = gauss(d_sock, 0.68) * smoothstep(-ry * 0.58, -ry * 0.84, p.y)
                c = mix_rgba(c, col_ao_warm, w_eye_ao * 0.38)

            # 7. Subtle under-nose & labiomental shadow
            w_unose = gauss2(p.x, p.z - (subnasale_z - 0.002), spec.nose_width * 0.58, 0.0032)
            c = mix_rgba(c, col_ao_warm, w_unose * 0.28)
            w_lm = gauss2(p.x, p.z - (mouth_z - 0.013), spec.mouth_width * 0.60, 0.0038)
            c = mix_rgba(c, col_ao_warm, w_lm * 0.22)

        # Gentle under-chin & neck AO
        w_chin_ao = smoothstep(chin_z + 0.008, chin_z - 0.032, p.z) * smoothstep(spec.neck_z - 0.01, chin_z - 0.014, p.z)
        c = mix_rgba(c, col_ao_warm, w_chin_ao * 0.46)
        v_colors.append(c)

    for poly in hmesh.polygons:
        for li in poly.loop_indices:
            ca.data[li].color = v_colors[hmesh.loops[li].vertex_index]

    parts.append((head_obj, "HEAD"))

    # -------------------------------------------------------------------------
    # B. ANATOMICAL EARS (Natural Helix/Concha/Lobe, Lean ~144 tris total!)
    # -------------------------------------------------------------------------
    ear_z = eye_z - spec.nose_len * 0.42
    ear_y = ry * 0.08
    ear_x_base = rx * 0.94

    for side, sx in (("L", +1.0), ("R", -1.0)):
        bm_e = bmesh.new()
        ear_h, ear_d, ear_w = rz * 0.245, ry * 0.130, rx * 0.115
        bmesh.ops.create_uvsphere(bm_e, u_segments=8, v_segments=6, radius=1.0)
        for v in bm_e.verts:
            ux, uy, uz = v.co.x, v.co.y, v.co.z
            lobe_taper = lerp(0.72, 1.08, smoothstep(-1.0, 0.6, uz))
            px, py, pz = ux * ear_w, uy * ear_d * lobe_taper, uz * ear_h
            if sx * ux > 0.0:
                concha = gauss2(uy + 0.10, uz - 0.04, 0.54, 0.54)
                px -= sx * ear_w * 0.62 * concha
                px += sx * ear_w * 0.28 * smoothstep(0.45, 0.92, math.hypot(uy, uz))
            py += 0.0055 * (uz + 0.35)
            px += sx * 0.0035 * smoothstep(-0.3, 0.9, uy)
            v.co = Vector((sx * ear_x_base + px, ear_y + py, ear_z + pz))
        ear_obj = create_mesh_object(f"{prefix}_Ear_{side}", bm_e, mats["Mat_Skin"], col, subsurf=0, uv_scale=4.0)
        ca_e = ensure_color_attribute(ear_obj.data, col_neutral)
        for poly in ear_obj.data.polygons:
            for li in poly.loop_indices:
                vp = ear_obj.data.vertices[ear_obj.data.loops[li].vertex_index].co
                d_con = math.hypot((vp.y - (ear_y - 0.002)) / (ear_d * 0.58), (vp.z - ear_z) / (ear_h * 0.54))
                ce = mix_rgba(col_neutral, col_ao_warm, gauss(d_con, 0.72) * 0.56)
                ce = mix_rgba(ce, col_blush, smoothstep(ear_z, ear_z - ear_h, vp.z) * spec.blush_strength * 0.40)
                ca_e.data[li].color = ce
        parts.append((ear_obj, "HEAD"))

    # -------------------------------------------------------------------------
    # C. REALISTIC HUMAN EYEBALLS (`Mat_Eyes`: Natural Sclera-to-Iris Ratio!)
    #    ~29 deg iris half-angle, ~12 deg pupil, fibrous stroma + rich limbus!
    # -------------------------------------------------------------------------
    col_sclera = rgb_srgb(0.95, 0.93, 0.90)
    col_sclera_corner = rgb_srgb(0.84, 0.71, 0.69)
    col_sclera_ao = rgb_srgb(0.71, 0.66, 0.67)
    col_iris_in = rgb_srgb(*spec.iris_rgb_inner)
    col_iris_out = rgb_srgb(*spec.iris_rgb_outer)
    col_collarette = rgb_srgb(
        clamp(spec.iris_rgb_inner[0] * 1.18 + 0.08, 0.0, 0.95),
        clamp(spec.iris_rgb_inner[1] * 1.08 + 0.04, 0.0, 0.95),
        clamp(spec.iris_rgb_inner[2] * 0.85, 0.0, 0.95),
    )
    col_limbal = rgb_srgb(
        spec.iris_rgb_outer[0] * 0.18,
        spec.iris_rgb_outer[1] * 0.18,
        spec.iris_rgb_outer[2] * 0.22,
    )
    col_pupil = rgb_srgb(0.010, 0.012, 0.018)

    for side, sx, ec in (("L", +1.0, eye_center_l), ("R", -1.0, eye_center_r)):
        bm_eye = bmesh.new()
        n_seg = 12
        rot_gaze = Matrix.Rotation(sx * math.radians(2.2), 4, "Z")
        thetas_deg = [0.0, 7.6, 12.0, 15.8, 22.0, 27.2, 30.2, 33.2, 56.0, 92.0, 128.0]
        rings: List[List[bmesh.types.BMVert]] = []
        pole_front = bm_eye.verts.new(ec + (rot_gaze @ Vector((0.0, -spec.eye_radius * 1.028, 0.0))))
        for td in thetas_deg[1:]:
            th = math.radians(td)
            r_sin = math.sin(th) * spec.eye_radius
            y_cos = -math.cos(th) * spec.eye_radius
            if td < 32.0:
                y_cos -= 0.0006 * math.cos(th * 2.7)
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
                az_rad = math.atan2(lp.z, lp.x)
                fibers = 0.5 + 0.5 * (0.60 * math.sin(az_rad * 6.0 + 0.4) + 0.40 * math.cos(az_rad * 10.0 - 0.7))
                if ang < 12.2:
                    ce = col_pupil
                elif ang < 15.2:
                    ce = mix_rgba(col_pupil, col_collarette, smoothstep(12.2, 15.2, ang))
                elif ang < 26.8:
                    t_ir = smoothstep(15.2, 26.8, ang)
                    base_ir = mix_rgba(col_iris_in, col_iris_out, clamp(t_ir + (fibers - 0.5) * 0.30, 0.0, 1.0))
                    if lp.z > 0.0:
                        base_ir = mix_rgba(base_ir, col_limbal, clamp(lp.z / spec.eye_radius * 0.64, 0.0, 0.46))
                    else:
                        base_ir = mix_rgba(base_ir, (0.98, 0.94, 0.84, 1.0), clamp(-lp.z / spec.eye_radius * 0.34, 0.0, 0.24))
                    ce = base_ir
                elif ang < 30.2:
                    ce = mix_rgba(col_iris_out, col_limbal, smoothstep(26.2, 29.4, ang))
                elif ang < 33.4:
                    ce = mix_rgba(col_limbal, col_sclera, smoothstep(30.2, 33.4, ang))
                else:
                    corner_t = smoothstep(42.0, 82.0, ang) * 0.44
                    ao_t = smoothstep(52.0, 96.0, ang) * 0.52
                    top_ao = smoothstep(0.0, spec.eye_radius * 0.72, lp.z) * 0.30
                    ce = mix_rgba(col_sclera, col_sclera_corner, corner_t)
                    ce = mix_rgba(ce, col_sclera_ao, clamp(ao_t + top_ao, 0.0, 0.72))
                ca_eye.data[li].color = ce
        parts.append((eye_obj, "HEAD"))

    # -------------------------------------------------------------------------
    # D. SLEEK ANATOMICAL UPPER EYELID SHELLS (Thin Realistic Fold & Blink!)
    #    Centered at eyeball center -> +0.76 rad (~43.5 deg) closes smoothly!
    # -------------------------------------------------------------------------
    col_lash = rgb_srgb(0.11, 0.07, 0.06)
    for side, sx, ec in (("L", +1.0, eye_center_l), ("R", -1.0, eye_center_r)):
        bm_lid = bmesh.new()
        r_in = spec.eye_radius + 0.0007
        r_out = spec.eye_radius + 0.0020
        n_az, n_el = 9, 4
        az_min, az_max = math.radians(-58.0), math.radians(+58.0)
        el_rest_bottom = math.radians(spec.eyelid_rest_deg)
        el_top = math.radians(106.0)

        outer_grid, inner_grid = [], []
        for j in range(n_el):
            tf = j / (n_el - 1)
            row_o, row_i = [], []
            for i in range(n_az):
                uf = i / (n_az - 1)
                az = lerp(az_min, az_max, uf)
                u_centered = (2.0 * uf - 1.0) + (0.10 if sx > 0 else -0.10)
                arch_drop = math.radians(21.0) * (u_centered ** 2)
                outer_t = smoothstep(0.62, 1.0, uf if sx > 0 else (1.0 - uf))
                wing_lift = spec.lash_wing * math.radians(4.5) * outer_t
                el_bot = el_rest_bottom - arch_drop + wing_lift
                el = lerp(el_bot, el_top, tf)

                lash_flare = 0.0006 * (1.0 - smoothstep(0.0, 0.25, tf))
                if outer_t > 0.25 and j == 0:
                    lash_flare += spec.lash_wing * 0.0009 * outer_t

                dir_v = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
                ro = r_in + (r_out - r_in) * lerp(1.0, 0.35, smoothstep(0.35, 1.0, tf)) + lash_flare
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
                u_norm = clamp(az_deg / 58.0, -1.0, 1.0) + (0.10 if sx > 0 else -0.10)
                rim_target = spec.eyelid_rest_deg - 21.0 * (u_norm ** 2)
                w_lash = smoothstep(rim_target + 7.5, rim_target + 1.0, el_deg)
                w_crease = gauss(el_deg - (spec.eyelid_rest_deg + 32.0), 10.0) * 0.36
                cl = mix_rgba(col_neutral, col_ao_warm, w_crease)
                cl = mix_rgba(cl, col_lash, w_lash * (0.90 if spec.lash_wing > 0.2 else 0.78))
                ca_lid.data[li].color = cl
        parts.append((lid_obj, f"EYELID_{side}"))

    # -------------------------------------------------------------------------
    # E. SLEEK ANATOMICAL EYEBROWS (Flat Contoured Ribbon Hugging Brow Bone!)
    # -------------------------------------------------------------------------
    brow_mat = mats[spec.brow_mat]
    for side, sx, ec in (("L", +1.0, eye_center_l), ("R", -1.0, eye_center_r)):
        bm_b = bmesh.new()
        n_seg = 8
        brow_rings = []
        brow_base_z = ec.z + spec.eye_radius * 1.48
        for i in range(n_seg):
            t = i / (n_seg - 1)
            bx = sx * lerp(spec.eye_sep * 0.36, spec.eye_sep * 1.56, t)
            # Authentic human brow arch: rises subtly to lateral third (~t=0.65), tapers cleanly to temple
            arch = spec.brow_arch * math.sin(math.pi * (t ** 0.80))
            bz = brow_base_z + arch - 0.0022 * (t ** 2.2)
            # Hug tightly against supraorbital bone curvature (ZERO floating caterpillars!)
            by = -(ry * 0.962) + 0.022 * ((bx / rx) ** 2) - spec.brow_strength * 0.70
            rad_z = spec.brow_thickness * lerp(0.95, 0.28, smoothstep(0.45, 1.0, t)) * (0.60 + 0.40 * math.sin(math.pi * clamp(t * 1.08, 0.0, 1.0)))
            # Flattened ribbon profile along Y so brows sit cleanly on skin!
            rad_y = rad_z * 0.44
            if i == 0:
                rad_z *= 0.65
                rad_y *= 0.55
            elif i == n_seg - 1:
                rad_z *= 0.30
                rad_y *= 0.35
            brow_rings.append([
                bm_b.verts.new(Vector((bx, by + math.cos(2.0 * math.pi * k / 5) * rad_y, bz + math.sin(2.0 * math.pi * k / 5) * rad_z)))
                for k in range(5)
            ])
        for i in range(n_seg - 1):
            for k in range(5):
                kn = (k + 1) % 5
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
        "mouth_center": Vector((0.0, -(ry * 0.90), mouth_z)),
        "nose_tip": nose_tip_pos,
        "chin": Vector((0.0, -(ry * 0.85), chin_z)),
        "crown": Vector((0.0, 0.0, cz + rz * 1.024)),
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
    uv_scale: float = 0.0,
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

    faces_grid: List[List[bmesh.types.BMFace]] = []
    for i in range(len(rings) - 1):
        f_row: List[bmesh.types.BMFace] = []
        for k in range(n_sides):
            kn = (k + 1) % n_sides
            f_row.append(bm.faces.new((rings[i][k], rings[i + 1][k], rings[i + 1][kn], rings[i][kn])))
        faces_grid.append(f_row)

    if uv_scale > 0.0:
        assign_quad_grid_uvs(bm, faces_grid, rings, closed_u=True, uv_scale=uv_scale)

    if cap_start:
        f_s = bm.faces.new(list(reversed(rings[0])))
        if uv_scale > 0.0:
            uv_layer = bm.loops.layers.uv.verify()
            for lp in f_s.loops:
                lp[uv_layer].uv = (lp.vert.co.x * uv_scale, lp.vert.co.y * uv_scale)
    if cap_end:
        f_e = bm.faces.new(list(rings[-1]))
        if uv_scale > 0.0:
            uv_layer = bm.loops.layers.uv.verify()
            for lp in f_e.loops:
                lp[uv_layer].uv = (lp.vert.co.x * uv_scale, lp.vert.co.y * uv_scale)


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
            inner_row.append(bm.verts.new(v.co + dir_in * turn_under_bottom + Vector((0, 0, 0.024))))
        grid.append(lip_row)
        grid.append(inner_row)

    u_count = n_u if closed_u else (n_u - 1)
    faces_grid: List[List[bmesh.types.BMFace]] = []
    for v_i in range(len(grid) - 1):
        f_row: List[bmesh.types.BMFace] = []
        for u_i in range(u_count):
            u_n = (u_i + 1) % n_u
            f_row.append(bm.faces.new((grid[v_i][u_i], grid[v_i + 1][u_i], grid[v_i + 1][u_n], grid[v_i][u_n])))
        faces_grid.append(f_row)

    assign_quad_grid_uvs(bm, faces_grid, grid, closed_u=closed_u, uv_scale=uv_scale)
    uv_layer = bm.loops.layers.uv.verify()

    if cap_top and closed_u:
        vt = bm.verts.new(sum((v.co for v in grid[0]), Vector((0, 0, 0))) / n_u)
        for u_i in range(n_u):
            ft = bm.faces.new((vt, grid[0][u_i], grid[0][(u_i + 1) % n_u]))
            for lp in ft.loops:
                lp[uv_layer].uv = (lp.vert.co.x * uv_scale, lp.vert.co.y * uv_scale)
    if cap_bottom and closed_u:
        vb = bm.verts.new(sum((v.co for v in grid[-1]), Vector((0, 0, 0))) / n_u)
        for u_i in range(n_u):
            fb = bm.faces.new((grid[-1][u_i], vb, grid[-1][(u_i + 1) % n_u]))
            for lp in fb.loops:
                lp[uv_layer].uv = (lp.vert.co.x * uv_scale, lp.vert.co.y * uv_scale)

    return create_mesh_object(name, bm, mat, col, subsurf=subsurf, uv_scale=uv_scale, preserve_uvs=True)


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
    inward_dir_fn: Optional[Callable[[Vector], Vector]] = None,
) -> bpy.types.Object:
    bm = bmesh.new()
    outer_grid, inner_grid = [], []
    for v_i in range(n_v):
        o_row, i_row = [], []
        for u_i in range(n_u):
            p = pt_fn(u_i, v_i)
            if inward_dir_fn is not None:
                in_dir = inward_dir_fn(p)
            else:
                rad = Vector((p.x, p.y, 0.0))
                in_dir = -rad.normalized() if rad.length > 1e-5 else Vector((0.0, 1.0, 0.0))
            o_row.append(bm.verts.new(p))
            i_row.append(bm.verts.new(p + in_dir * thickness))
        outer_grid.append(o_row)
        inner_grid.append(i_row)

    outer_faces: List[List[bmesh.types.BMFace]] = []
    inner_faces: List[List[bmesh.types.BMFace]] = []
    edge_faces: List[bmesh.types.BMFace] = []

    for v_i in range(n_v - 1):
        of_row, if_row = [], []
        for u_i in range(n_u - 1):
            of_row.append(bm.faces.new((outer_grid[v_i][u_i], outer_grid[v_i + 1][u_i], outer_grid[v_i + 1][u_i + 1], outer_grid[v_i][u_i + 1])))
            if_row.append(bm.faces.new((inner_grid[v_i][u_i], inner_grid[v_i][u_i + 1], inner_grid[v_i + 1][u_i + 1], inner_grid[v_i + 1][u_i])))
        outer_faces.append(of_row)
        inner_faces.append(if_row)
        edge_faces.append(bm.faces.new((outer_grid[v_i][0], inner_grid[v_i][0], inner_grid[v_i + 1][0], outer_grid[v_i + 1][0])))
        edge_faces.append(bm.faces.new((outer_grid[v_i][-1], outer_grid[v_i + 1][-1], inner_grid[v_i + 1][-1], inner_grid[v_i][-1])))
    for u_i in range(n_u - 1):
        edge_faces.append(bm.faces.new((outer_grid[0][u_i], outer_grid[0][u_i + 1], inner_grid[0][u_i + 1], inner_grid[0][u_i])))
        edge_faces.append(bm.faces.new((outer_grid[-1][u_i], inner_grid[-1][u_i], inner_grid[-1][u_i + 1], outer_grid[-1][u_i + 1])))

    assign_quad_grid_uvs(bm, outer_faces, outer_grid, closed_u=False, uv_scale=uv_scale)
    uv_layer = bm.loops.layers.uv.verify()
    # Mirror clean UVs onto inner panel face and perimeter thickness edges
    for v_i, if_row in enumerate(inner_faces):
        for u_i, f_in in enumerate(if_row):
            f_out = outer_faces[v_i][u_i]
            out_uvs = [lp[uv_layer].uv.copy() for lp in f_out.loops]
            # inner winding reverses u/v diagonals: match corners cleanly
            in_uvs = (out_uvs[0], out_uvs[3], out_uvs[2], out_uvs[1])
            for lp, uv_val in zip(f_in.loops, in_uvs):
                lp[uv_layer].uv = uv_val
    for f_e in edge_faces:
        for lp in f_e.loops:
            lp[uv_layer].uv = ((lp.vert.co.x + lp.vert.co.y) * uv_scale, lp.vert.co.z * uv_scale)

    return create_mesh_object(name, bm, mat, col, subsurf=subsurf, uv_scale=uv_scale, preserve_uvs=True)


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
    puff_upper: float = 1.0,
) -> bpy.types.Object:
    """Smoothly tailored organic sleeve tucked flush into sloped coat shoulder contour (ZERO step block or raised-arm crease!)."""
    bm = bmesh.new()
    inner_anchor = shoulder_pt + Vector((-side_sign * 0.062, 0.0, -0.18 * r_shoulder))
    deltoid_top = shoulder_pt + Vector((-side_sign * 0.018, 0.0, -0.26 * r_shoulder))

    arm_dir = (wrist_pt - elbow_pt).normalized()
    spine_pts = [
        inner_anchor,
        deltoid_top,
        lerp_vec(shoulder_pt, elbow_pt, 0.08) + Vector((0.0, 0.0, -0.18 * r_shoulder)),
        lerp_vec(shoulder_pt, elbow_pt, 0.22),
        lerp_vec(shoulder_pt, elbow_pt, 0.48),
        lerp_vec(shoulder_pt, elbow_pt, 0.76),
        elbow_pt,
        lerp_vec(elbow_pt, wrist_pt, 0.36),
        lerp_vec(elbow_pt, wrist_pt, 0.70),
        wrist_pt - arm_dir * 0.006,
        wrist_pt - arm_dir * 0.002,
    ]
    radii_list = [
        (r_shoulder * 0.72, r_shoulder * 0.74),
        (r_shoulder * 0.88 * puff_upper, r_shoulder * 0.90 * puff_upper),
        (r_shoulder * 0.96 * puff_upper, r_shoulder * 0.96 * puff_upper),
        (r_shoulder * 0.95 * puff_upper, r_shoulder * 0.95 * puff_upper),
        (lerp(r_shoulder * lerp(1.0, puff_upper, 0.45), r_elbow, 0.48), lerp(r_shoulder * lerp(1.0, puff_upper, 0.45), r_elbow, 0.48)),
        (lerp(r_shoulder, r_elbow, 0.76), lerp(r_shoulder, r_elbow, 0.76)),
        (r_elbow * 1.02, r_elbow * 0.98),
        (lerp(r_elbow, r_wrist, 0.36), lerp(r_elbow, r_wrist, 0.36)),
        (lerp(r_elbow, r_wrist, 0.70), lerp(r_elbow, r_wrist, 0.70)),
        (r_wrist * 0.98, r_wrist * 0.98),
        (r_wrist * 0.54, r_wrist * 0.54),
    ]
    build_tube_strand(bm, spine_pts, radii_list, n_sides=10, cap_start=True, cap_end=True, uv_scale=2.5)
    return create_mesh_object(name, bm, mat, col, subsurf=0, uv_scale=2.5, preserve_uvs=True)


def build_mitten_with_thumb(
    name: str,
    wrist_pt: Vector,
    hand_dir: Vector,
    side_sign: float,
    scale: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    is_glove: bool = True,
) -> bpy.types.Object:
    """Sleek tailored 1898 winter leather glove (or plump dome-tipped knit wool mitten) with anatomical thumb."""
    bm = bmesh.new()
    fwd = hand_dir.normalized()
    palm_in = Vector((-side_sign * 0.80, -0.60, 0.0))
    palm_in = (palm_in - fwd * palm_in.dot(fwd)).normalized()
    thumb_side = fwd.cross(palm_in).normalized()
    if thumb_side.y > 0.0:
        thumb_side = -thumb_side

    # Keep palm center cleanly aligned with HAND_PALM_OFFSET_Y (~0.058 * scale along hand_dir!)
    if is_glove:
        # Tailored 1898 winter glove: slim wrist, structured knuckles, graceful rounded tapered fingers
        pouch_len = 0.114 * scale
        pouch_pts = [
            wrist_pt - fwd * (0.014 * scale),
            wrist_pt + fwd * (0.012 * scale),
            wrist_pt + fwd * (0.044 * scale) + palm_in * (0.004 * scale),
            wrist_pt + fwd * (0.072 * scale) + palm_in * (0.011 * scale),
            wrist_pt + fwd * (0.098 * scale) + palm_in * (0.020 * scale),
            wrist_pt + fwd * pouch_len + palm_in * (0.025 * scale),
        ]
        w_list = [0.026, 0.032, 0.036, 0.033, 0.026, 0.015]
        t_list = [0.021, 0.019, 0.017, 0.014, 0.011, 0.007]
    else:
        # Cozy rounded Alpine knit wool mitten for Child: snug wrist, plump rounded hemispherical fingertip dome!
        pouch_len = 0.104 * scale
        pouch_pts = [
            wrist_pt - fwd * (0.014 * scale),
            wrist_pt + fwd * (0.012 * scale),
            wrist_pt + fwd * (0.042 * scale) + palm_in * (0.004 * scale),
            wrist_pt + fwd * (0.068 * scale) + palm_in * (0.009 * scale),
            wrist_pt + fwd * (0.089 * scale) + palm_in * (0.014 * scale),
            wrist_pt + fwd * pouch_len + palm_in * (0.017 * scale),
        ]
        w_list = [0.029, 0.036, 0.040, 0.038, 0.031, 0.019]
        t_list = [0.025, 0.026, 0.025, 0.023, 0.019, 0.012]

    n_sides = 10
    rings: List[List[bmesh.types.BMVert]] = []
    for r_idx, (p, rw, rt) in enumerate(zip(pouch_pts, w_list, t_list)):
        row: List[bmesh.types.BMVert] = []
        for k in range(n_sides):
            ang = 2.0 * math.pi * k / n_sides
            ca, sa = math.cos(ang), math.sin(ang)
            # Subtle palmar cup hollow & slightly flatter dorsal knuckle plane on gloves
            cup = -0.0018 * scale * max(0.0, sa) if (is_glove and r_idx in (2, 3)) else 0.0
            pt = p + thumb_side * (ca * rw * scale) + palm_in * ((sa * rt * scale) + cup)
            row.append(bm.verts.new(pt))
        rings.append(row)

    faces_grid: List[List[bmesh.types.BMFace]] = []
    for i in range(len(rings) - 1):
        f_row = []
        for k in range(n_sides):
            kn = (k + 1) % n_sides
            f_row.append(bm.faces.new((rings[i][k], rings[i + 1][k], rings[i + 1][kn], rings[i][kn])))
        faces_grid.append(f_row)
    assign_quad_grid_uvs(bm, faces_grid, rings, closed_u=True, uv_scale=4.0)

    tip_ext = 0.0042 if is_glove else 0.0035
    v_tip = bm.verts.new(pouch_pts[-1] + fwd * (tip_ext * scale) + palm_in * (0.002 * scale))
    uv_layer = bm.loops.layers.uv.verify()
    for k in range(n_sides):
        ft = bm.faces.new((rings[-1][k], v_tip, rings[-1][(k + 1) % n_sides]))
        for lp in ft.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 4.0, lp.vert.co.z * 4.0)
    f_cap = bm.faces.new(list(reversed(rings[0])))
    for lp in f_cap.loops:
        lp[uv_layer].uv = (lp.vert.co.x * 4.0, lp.vert.co.z * 4.0)

    # Anatomical opposable thumb emerging from thenar pad, gently curled inward for natural prop grip!
    thumb_base = wrist_pt + fwd * (0.022 * scale) + thumb_side * ((0.018 if is_glove else 0.021) * scale) + palm_in * (0.006 * scale)
    thumb_dir_1 = (fwd * 0.72 + thumb_side * 0.54 + palm_in * 0.40).normalized()
    thumb_dir_2 = (fwd * 0.84 + thumb_side * 0.22 + palm_in * 0.48).normalized()
    t1 = thumb_base + thumb_dir_1 * (0.022 * scale)
    t2 = t1 + thumb_dir_2 * (0.020 * scale)
    t3 = t2 + (fwd * 0.88 + palm_in * 0.46).normalized() * ((0.016 if is_glove else 0.013) * scale)
    thumb_pts = [thumb_base - thumb_dir_1 * (0.006 * scale), t1, t2, t3]
    th_r = 0.0135 if is_glove else 0.0160
    th_tip = 0.50 if is_glove else 0.66
    build_tube_strand(
        bm, thumb_pts,
        [(th_r * scale, th_r * 0.90 * scale), (th_r * 0.92 * scale, th_r * 0.86 * scale), (th_r * 0.82 * scale, th_r * 0.78 * scale), (th_r * th_tip * scale, th_r * (th_tip * 0.92) * scale)],
        n_sides=7, uv_scale=4.0,
    )
    return create_mesh_object(name, bm, mat, col, subsurf=0, uv_scale=4.0, preserve_uvs=True)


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
    """Tailored 1898 Victorian lace-up heeled leather boot with sculpted vamp, welt lip, arch waist & stacked heel at z=0.000m."""
    objs: List[bpy.types.Object] = []
    bm = bmesh.new()

    n_u = 14
    sc_l = foot_len / 0.24
    z_ankle = 0.112 * sc_l
    z_sole_top = 0.016 * sc_l
    shaft_r = foot_w * 0.78

    # Refined profile with crisp ankle taper, sculpted vamp instep, projecting sole welt rim & arch cutout
    ring_specs = [
        (shaft_top_z, shaft_r * 1.12, shaft_r * 1.14, shaft_r * 1.10, 0.0),
        (lerp(shaft_top_z, z_ankle, 0.42), shaft_r * 1.00, shaft_r * 1.02, shaft_r * 1.00, 0.0),
        (lerp(shaft_top_z, z_ankle, 0.78), shaft_r * 0.92, shaft_r * 0.96, shaft_r * 0.96, -foot_len * 0.015),
        (z_ankle, shaft_r * 0.93, shaft_r * 1.16, shaft_r * 1.04, -foot_len * 0.045),
        (z_ankle * 0.58, foot_w * 0.93, foot_len * 0.64, foot_len * 0.29, -foot_len * 0.095),
        (z_sole_top * 2.15, foot_w * 0.96, foot_len * 0.75, foot_len * 0.29, -foot_len * 0.115),
        # Projecting Victorian leather welt lip (+6% width & length step right above sole!)
        (z_sole_top, foot_w * 1.04, foot_len * 0.79, foot_len * 0.30, -foot_len * 0.115),
        (0.0, foot_w * 1.00, foot_len * 0.76, foot_len * 0.28, -foot_len * 0.115),
    ]

    grid: List[List[bmesh.types.BMVert]] = []
    for r_i, (z, r_x, ry_f, ry_b, yc) in enumerate(ring_specs):
        row = []
        for u_i in range(n_u):
            a = 2.0 * math.pi * u_i / n_u
            sa, ca = math.sin(a), math.cos(a)
            ry_use = ry_f if ca >= 0.0 else ry_b
            # Refined almond-shaped Victorian leather toe-box taper (NOT wide rubber welly!)
            toe_taper = 1.0 - 0.24 * (max(0.0, ca) ** 2.4) if r_i >= 4 else 1.0
            # Subtle waist-arch narrowing between ball of foot & heel on lower sole rings
            waist_pinch = 1.0 - 0.12 * gauss(ca + 0.18, 0.28) if r_i >= 5 else 1.0
            # Subtle front lacing tongue / eyestay ridge up the vamp & ankle
            lace_ridge = 0.0032 * sc_l * (max(0.0, ca) ** 8.0) if 1 <= r_i <= 4 else 0.0
            px = ankle_x + sa * r_x * toe_taper * waist_pinch
            py = ankle_y + yc - ca * ry_use - lace_ridge
            pz = z
            if r_i == len(ring_specs) - 1:
                # Clear recessed arch cutout between forefoot tread and stacked heel block!
                pz = heel_h * 0.72 * gauss(ca + 0.18, 0.26)
                if ca > 0.78:
                    pz += 0.004 * smoothstep(0.78, 1.0, ca)
            elif r_i == 4 and ca > 0.15:
                # Sleek vamp instep downward slope toward toe box
                pz -= z_ankle * 0.22 * (ca ** 1.35)
            row.append(bm.verts.new(Vector((px, py, pz))))
        grid.append(row)

    faces_grid: List[List[bmesh.types.BMFace]] = []
    for r_i in range(len(grid) - 1):
        f_row = []
        for u_i in range(n_u):
            un = (u_i + 1) % n_u
            f_row.append(bm.faces.new((grid[r_i][u_i], grid[r_i + 1][u_i], grid[r_i + 1][un], grid[r_i][un])))
        faces_grid.append(f_row)
    assign_quad_grid_uvs(bm, faces_grid, grid, closed_u=True, uv_scale=3.5)

    uv_layer = bm.loops.layers.uv.verify()
    vt = bm.verts.new(sum((v.co for v in grid[0]), Vector((0, 0, 0))) / n_u)
    vb_pos = sum((v.co for v in grid[-1]), Vector((0, 0, 0))) / n_u
    vb_pos.z = heel_h * 0.48
    vb = bm.verts.new(vb_pos)
    for u_i in range(n_u):
        un = (u_i + 1) % n_u
        ft = bm.faces.new((vt, grid[0][u_i], grid[0][un]))
        fb = bm.faces.new((grid[-1][u_i], vb, grid[-1][un]))
        for f_cap in (ft, fb):
            for lp in f_cap.loops:
                lp[uv_layer].uv = (lp.vert.co.x * 3.5, lp.vert.co.y * 3.5)

    # Distinct stacked leather heel block planted cleanly at z = 0.000m!
    heel_y = ankle_y + foot_len * 0.095
    heel_rx, heel_ry = foot_w * 0.66, foot_len * 0.165
    heel_rings = [
        [bm.verts.new(Vector((ankle_x + math.sin(2.0 * math.pi * k / 8) * heel_rx * sc, heel_y - math.cos(2.0 * math.pi * k / 8) * heel_ry * sc, hz))) for k in range(8)]
        for hz, sc in ((heel_h + 0.010, 1.03), (0.0, 0.92))
    ]
    heel_faces: List[List[bmesh.types.BMFace]] = [[]]
    for k in range(8):
        kn = (k + 1) % 8
        heel_faces[0].append(bm.faces.new((heel_rings[0][k], heel_rings[1][k], heel_rings[1][kn], heel_rings[0][kn])))
    assign_quad_grid_uvs(bm, heel_faces, heel_rings, closed_u=True, uv_scale=3.5)
    for f_hcap in (bm.faces.new(list(heel_rings[-1])), bm.faces.new(list(reversed(heel_rings[0])))):
        for lp in f_hcap.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 3.5, lp.vert.co.y * 3.5)

    boot_obj = create_mesh_object(name, bm, mat, col, subsurf=0, uv_scale=3.5, preserve_uvs=True)
    min_z = min(v.co.z for v in boot_obj.data.vertices)
    if abs(min_z) > 1e-5:
        for v in boot_obj.data.vertices:
            v.co.z -= min_z
        boot_obj.data.update()
    objs.append(boot_obj)

    if add_cuff_mat is not None:
        cuff_obj = build_fur_ring(
            f"{name}_Cuff",
            Vector((ankle_x, ankle_y, shaft_top_z - 0.012)),
            shaft_r * cuff_radius_boost, shaft_r * (cuff_radius_boost + 0.02),
            tube_r=0.020 * sc_l,
            mat=add_cuff_mat, col=col, n_u=14, n_v=6, puff_amp=0.0038,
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
    n_sides: int = 8,
) -> bpy.types.Object:
    bm = bmesh.new()
    pts = [
        hip_pt + Vector((0.0, 0.0, 0.05)),
        hip_pt,
        lerp_vec(hip_pt, knee_pt, 0.50),
        knee_pt,
        lerp_vec(knee_pt, ankle_pt, 0.48),
        ankle_pt,
    ]
    radii = [
        (r_hip * 1.04, r_hip * 1.04),
        (r_hip, r_hip * 1.04),
        (lerp(r_hip, r_knee, 0.50), lerp(r_hip, r_knee, 0.50)),
        (r_knee, r_knee * 1.02),
        (lerp(r_knee, r_ankle, 0.48), lerp(r_knee, r_ankle, 0.48)),
        (r_ankle * 0.88, r_ankle * 0.88),
    ]
    build_tube_strand(bm, pts, radii, n_sides=n_sides, cap_start=True, cap_end=True, uv_scale=2.2)
    return create_mesh_object(name, bm, mat, col, subsurf=0, uv_scale=2.2, preserve_uvs=True)


def build_fur_ring(
    name: str,
    center: Vector,
    rx: float,
    ry: float,
    tube_r: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    n_u: int = 16,
    n_v: int = 6,
    puff_amp: float = 0.0045,
    axis_rot: Optional[Matrix] = None,
    z_wave_fn: Optional[Callable[[float], float]] = None,
    z_scale: float = 1.15,
) -> bpy.types.Object:
    """Lean smooth analytical plush fur/collar torus (no redundant 4x subsurf bloat, clean torus UVs!)."""
    bm = bmesh.new()
    rings: List[List[bmesh.types.BMVert]] = []
    nu_use = max(12, min(26, n_u))
    nv_use = max(5, min(8, n_v))
    for i in range(nu_use):
        u = 2.0 * math.pi * i / nu_use
        cu, su = math.cos(u), math.sin(u)
        dz_u = z_wave_fn(u) if z_wave_fn is not None else 0.0
        ring_c = Vector((su * rx, -cu * ry, dz_u))
        rad_dir = Vector((su, -cu, 0.0)).normalized()
        up_dir = Vector((0.0, 0.0, 1.0))
        puff_u = 1.0 + (puff_amp / max(1e-4, tube_r)) * (0.62 * math.sin(u * 5.0) + 0.38 * math.cos(u * 9.0 + 0.7))
        row: List[bmesh.types.BMVert] = []
        for j in range(nv_use):
            v = 2.0 * math.pi * j / nv_use
            local_r = tube_r * puff_u * (1.0 + 0.07 * math.sin(u * 5.0 + v * 3.0))
            pt = ring_c + rad_dir * (math.cos(v) * local_r) + up_dir * (math.sin(v) * local_r * z_scale)
            if axis_rot is not None:
                pt = axis_rot @ pt
            row.append(bm.verts.new(center + pt))
        rings.append(row)

    uv_layer = bm.loops.layers.uv.verify()
    circ_u = math.pi * (rx + ry)
    circ_v = 2.0 * math.pi * tube_r * (0.5 + 0.5 * z_scale)
    uv_scale = 3.5
    for i in range(nu_use):
        inext = (i + 1) % nu_use
        u0 = (i / nu_use) * circ_u * uv_scale
        u1 = ((i + 1) / nu_use) * circ_u * uv_scale
        for j in range(nv_use):
            jn = (j + 1) % nv_use
            v0 = (j / nv_use) * circ_v * uv_scale
            v1 = ((j + 1) / nv_use) * circ_v * uv_scale
            f = bm.faces.new((rings[i][j], rings[inext][j], rings[inext][jn], rings[i][jn]))
            for lp, uv_val in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                lp[uv_layer].uv = uv_val
    return create_mesh_object(name, bm, mat, col, subsurf=0, uv_scale=uv_scale, preserve_uvs=True)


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
    """Knitted scarf with soft double neck wrap, sculpted front drape knot & contoured cloth tail (ZERO floating board!)."""
    parts: List[Tuple[bpy.types.Object, str]] = []
    sc_r = collar_rx / 0.095
    wrap_lo = build_fur_ring(
        f"{prefix}_ScarfWrapLo", Vector((0.0, 0.010, neck_z + 0.002)),
        rx=collar_rx * 0.90, ry=collar_ry * 0.88, tube_r=0.017 * sc_r,
        mat=mats["Mat_Scarf"], col=col, n_u=16, n_v=6, puff_amp=0.0018, z_scale=1.32,
        z_wave_fn=lambda u: -0.011 * math.cos(u) + 0.004 * math.sin(u * 2.0),
    )
    parts.append((wrap_lo, "SCARF_NECK"))

    wrap_hi = build_fur_ring(
        f"{prefix}_ScarfWrapHi", Vector((0.0, 0.012, neck_z + 0.022)),
        rx=collar_rx * 0.80, ry=collar_ry * 0.78, tube_r=0.014 * sc_r,
        mat=mats["Mat_Scarf"], col=col, n_u=16, n_v=6, puff_amp=0.0014, z_scale=1.22,
        z_wave_fn=lambda u: -0.006 * math.cos(u) - 0.004 * math.sin(u),
    )
    parts.append((wrap_hi, "SCARF_NECK"))

    # Soft folded knitted throat knot-band wrapping seamlessly into the draped scarf tail (ZERO protruding tube step!)
    bm_knot = bmesh.new()
    knot_y = -collar_ry * 0.94
    knot_z = neck_z - 0.002
    sx_t = 1.0 if tail_x >= 0.0 else -1.0
    knot_pts = [
        Vector((-sx_t * 0.032 * sc_r, knot_y + 0.016, knot_z + 0.018)),
        Vector((tail_x * 0.42, knot_y - 0.008, knot_z + 0.008)),
        Vector((tail_x * 0.88, lerp(knot_y - 0.006, chest_y_front - 0.004, 0.50), knot_z - 0.008)),
        Vector((tail_x * 0.96, chest_y_front - 0.006, knot_z - 0.022)),
    ]
    knot_rads = [
        (0.011 * sc_r, 0.015 * sc_r),
        (0.013 * sc_r, 0.024 * sc_r),
        (0.010 * sc_r, tail_width * 0.36),
        (0.006 * sc_r, tail_width * 0.34),
    ]
    build_tube_strand(bm_knot, knot_pts, knot_rads, n_sides=8, uv_scale=4.0)
    knot_obj = create_mesh_object(f"{prefix}_ScarfKnot", bm_knot, mats["Mat_Scarf"], col, subsurf=0, uv_scale=4.0, preserve_uvs=True)
    parts.append((knot_obj, "SCARF_NECK"))

    # Organic softly draped cloth scarf tail emerging seamlessly from inside the knot & hugging chest contour!
    bm = bmesh.new()
    n_len, n_w = 10, 5
    tail_start_z = knot_z + 0.002
    total_drop = max(0.14, tail_start_z - (tail_top_z - tail_len))
    tail_pts: List[Vector] = []
    for i in range(n_len):
        t = i / (n_len - 1)
        x_sway = tail_x * lerp(0.90, 1.04, smoothstep(0.0, 0.30, t)) + 0.010 * math.sin(t * 2.6) + 0.004 * (t ** 1.6)
        y_throat = lerp(knot_y - 0.006, chest_y_front - 0.009, smoothstep(0.0, 0.25, t))
        y_chest_swell = -0.009 * math.sin(t * math.pi * 0.85) + 0.004 * (t ** 1.8)
        z_cur = tail_start_z - total_drop * t
        tail_pts.append(Vector((x_sway, y_throat + y_chest_swell, z_cur)))

    thick = 0.0085 * (tail_width / 0.082)
    grid_front, grid_back = [], []
    for i, c_pt in enumerate(tail_pts):
        t = i / (n_len - 1)
        hw = tail_width * 0.5 * lerp(0.62, 1.08, smoothstep(0.0, 0.82, t))
        rf, rb = [], []
        for j in range(n_w):
            u = (j / (n_w - 1)) * 2.0 - 1.0
            pleat_fold = 0.0030 * math.cos(u * math.pi) * smoothstep(0.08, 0.88, t)
            dy_curve = 0.0052 * (u * u) - pleat_fold
            rf.append(bm.verts.new(Vector((c_pt.x + u * hw, c_pt.y - thick * 0.5 + dy_curve, c_pt.z))))
            rb.append(bm.verts.new(Vector((c_pt.x + u * hw, c_pt.y + thick * 0.5 + dy_curve, c_pt.z))))
        grid_front.append(rf)
        grid_back.append(rb)

    front_faces: List[List[bmesh.types.BMFace]] = []
    back_faces: List[List[bmesh.types.BMFace]] = []
    edge_faces: List[bmesh.types.BMFace] = []
    for i in range(n_len - 1):
        ff_row, bf_row = [], []
        for j in range(n_w - 1):
            ff_row.append(bm.faces.new((grid_front[i][j], grid_front[i + 1][j], grid_front[i + 1][j + 1], grid_front[i][j + 1])))
            bf_row.append(bm.faces.new((grid_back[i][j], grid_back[i][j + 1], grid_back[i + 1][j + 1], grid_back[i + 1][j])))
        front_faces.append(ff_row)
        back_faces.append(bf_row)
        edge_faces.append(bm.faces.new((grid_front[i][0], grid_back[i][0], grid_back[i + 1][0], grid_front[i + 1][0])))
        edge_faces.append(bm.faces.new((grid_front[i][-1], grid_front[i + 1][-1], grid_back[i + 1][-1], grid_back[i][-1])))
    for j in range(n_w - 1):
        edge_faces.append(bm.faces.new((grid_front[0][j], grid_front[0][j + 1], grid_back[0][j + 1], grid_back[0][j])))
        edge_faces.append(bm.faces.new((grid_front[-1][j], grid_back[-1][j], grid_back[-1][j + 1], grid_front[-1][j + 1])))

    assign_quad_grid_uvs(bm, front_faces, grid_front, closed_u=False, uv_scale=4.0)
    uv_layer = bm.loops.layers.uv.verify()
    for i, bf_row in enumerate(back_faces):
        for j, fb in enumerate(bf_row):
            out_uvs = [lp[uv_layer].uv.copy() for lp in front_faces[i][j].loops]
            for lp, uv_val in zip(fb.loops, (out_uvs[0], out_uvs[3], out_uvs[2], out_uvs[1])):
                lp[uv_layer].uv = uv_val
    for fe in edge_faces:
        for lp in fe.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 4.0, lp.vert.co.z * 4.0)

    end_c = tail_pts[-1]
    hw_end = tail_width * 0.52
    for f_i in range(5):
        fu = (f_i / 4.0) * 2.0 - 1.0
        fx = end_c.x + fu * hw_end
        build_tube_strand(
            bm, [Vector((fx, end_c.y + 0.002 * (fu * fu), end_c.z + 0.003)), Vector((fx + 0.004 * fu, end_c.y - 0.001, end_c.z - 0.025))],
            [(0.0032, 0.0032), (0.0017, 0.0017)], n_sides=4, uv_scale=4.0,
        )

    tail_obj = create_mesh_object(f"{prefix}_ScarfTail", bm, mats["Mat_Scarf"], col, subsurf=0, uv_scale=4.0, preserve_uvs=True)
    parts.append((tail_obj, "SCARF_TAIL"))
    return parts, tail_pts[1], tail_pts[len(tail_pts) // 2], tail_pts[-1] + Vector((0.0, 0.0, -0.022))


# =============================================================================
# VOLUMETRIC LAYERED HAIRSTYLES (SOFT ROMANTIC CONTOURS, TOUSLED CHILD FRINGE!)
# =============================================================================

def build_hair_cap_base(
    name: str,
    spec: HeadSpec,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    offset_scale: float = 1.045,
    front_hairline_z_frac: float = 0.44,
    back_nape_z_frac: float = -0.58,
    part_x: float = 0.0,
    wave_amp: float = 0.0032,
    temple_recess: float = 0.0,
    side_puff: float = 0.0,
) -> bpy.types.Object:
    """Silky-smooth spherical-cosine sculpted hair cap with realistic hairline & strand flow (ZERO crown facets!)."""
    bm = bmesh.new()
    cz = spec.head_center_z
    rx, ry, rz = spec.head_rx * offset_scale, spec.head_ry * offset_scale, spec.head_rz * offset_scale
    nu, nv = 24, 10

    grid: List[List[bmesh.types.BMVert]] = []
    for vi in range(nv):
        tv = vi / (nv - 1)
        row: List[bmesh.types.BMVert] = []
        for ui in range(nu):
            phi = 2.0 * math.pi * ui / nu
            sp, cp = math.sin(phi), math.cos(phi)
            abs_phi = abs(math.atan2(sp, cp))
            front = max(0.0, cp)
            side_t = smoothstep(0.36, 1.42, abs_phi)
            bottom_zf = lerp(front_hairline_z_frac, back_nape_z_frac, side_t)
            if front > 0.25:
                bottom_zf += 0.072 * gauss(sp - part_x, 0.22) * front
                if temple_recess > 0.0:
                    bottom_zf += temple_recess * gauss(abs_phi - 0.68, 0.24) * front

            # Use smooth polar-angle spacing from crown so top dome is 100% round (NEVER octagonal!)
            th_top = 0.14
            th_bot = math.acos(clamp(bottom_zf, -0.94, 0.94))
            th = lerp(th_top, th_bot, tv)
            zf = math.cos(th)
            rad_env = math.sin(th) * (1.0 + 0.055 * (1.0 - zf * zf))

            strand_wave = wave_amp * (0.65 * math.sin(phi * 8.0 + tv * 2.2) + 0.35 * math.cos(phi * 13.0 - tv * 1.8)) * math.sin(tv * math.pi)
            part_groove = -0.0036 * gauss(sp - part_x, 0.13) * smoothstep(0.05, 0.55, tv) * front
            puff_s = side_puff * gauss(abs_phi - 1.28, 0.55) * math.sin(tv * math.pi)

            if vi == nv - 1:
                r_mod = 0.942
            elif vi == nv - 2:
                r_mod = 1.016
            else:
                r_mod = 1.0 + 0.036 * math.sin(tv * math.pi)

            px = sp * (rx * rad_env * r_mod + strand_wave + part_groove + puff_s)
            py = -cp * (ry * rad_env * r_mod + strand_wave + part_groove)
            if cp < 0.0:
                py += (-cp) * 0.014 * math.sin(tv * math.pi)
            pz = cz + zf * rz + 0.006 * (1.0 - tv)
            row.append(bm.verts.new(Vector((px, py, pz))))
        grid.append(row)

    faces_grid: List[List[bmesh.types.BMFace]] = []
    for vi in range(nv - 1):
        f_row = []
        for ui in range(nu):
            un = (ui + 1) % nu
            f_row.append(bm.faces.new((grid[vi][ui], grid[vi + 1][ui], grid[vi + 1][un], grid[vi][un])))
        faces_grid.append(f_row)
    assign_quad_grid_uvs(bm, faces_grid, grid, closed_u=True, uv_scale=3.8)

    uv_layer = bm.loops.layers.uv.verify()
    vt = bm.verts.new(Vector((0.0, 0.0, cz + rz * 1.012)))
    for ui in range(nu):
        fc = bm.faces.new((vt, grid[0][ui], grid[0][(ui + 1) % nu]))
        for lp in fc.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 3.8, lp.vert.co.y * 3.8)
    return create_mesh_object(name, bm, mat, col, subsurf=0, uv_scale=3.8, preserve_uvs=True)


def build_hair_lady(
    spec: HeadSpec,
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> List[Tuple[bpy.types.Object, str]]:
    """Refined 1898 Victorian center-parted Gibson waves & braided nape chignon bun (soft organic flow!)."""
    parts: List[Tuple[bpy.types.Object, str]] = []
    mat = mats["Mat_Hair"]
    cz, rx, ry, rz = spec.head_center_z, spec.head_rx, spec.head_ry, spec.head_rz

    parts.append((
        build_hair_cap_base(
            "Lady_HairCap", spec, mat, col,
            offset_scale=1.046, front_hairline_z_frac=0.45, back_nape_z_frac=-0.56,
            part_x=0.0, wave_amp=0.0026, side_puff=0.0085,
        ),
        "HEAD",
    ))

    bm = bmesh.new()
    for sx in (-1.0, 1.0):
        pts_u = [
            Vector((sx * rx * 0.07, -ry * 0.72, cz + rz * 0.78)),
            Vector((sx * rx * 0.44, -ry * 0.80, cz + rz * 0.56)),
            Vector((sx * rx * 0.80, -ry * 0.54, cz + rz * 0.30)),
            Vector((sx * rx * 1.00, -ry * 0.02, cz + rz * 0.06)),
            Vector((sx * rx * 0.86, +ry * 0.64, cz - rz * 0.14)),
            Vector((sx * rx * 0.42, +ry * 1.02, cz - rz * 0.22)),
            Vector((sx * rx * 0.10, +ry * 1.12, cz - rz * 0.18)),
        ]
        build_tube_strand(
            bm, pts_u,
            [(0.004, 0.008), (0.009, 0.015), (0.011, 0.018), (0.012, 0.019), (0.011, 0.017), (0.010, 0.015), (0.007, 0.010)],
            n_sides=7, uv_scale=4.0,
        )

        # Lower soft temple wave tucking cleanly above the ear back into the nape chignon (ZERO jaw poke!)
        pts_l = [
            Vector((sx * rx * 0.58, -ry * 0.68, cz + rz * 0.36)),
            Vector((sx * rx * 0.94, -ry * 0.28, cz + rz * 0.10)),
            Vector((sx * rx * 0.98, +ry * 0.22, cz - rz * 0.12)),
            Vector((sx * rx * 0.70, +ry * 0.78, cz - rz * 0.28)),
            Vector((sx * rx * 0.26, +ry * 1.06, cz - rz * 0.28)),
            Vector((sx * rx * 0.08, +ry * 1.12, cz - rz * 0.22)),
        ]
        build_tube_strand(
            bm, pts_l,
            [(0.004, 0.007), (0.009, 0.014), (0.010, 0.015), (0.010, 0.014), (0.008, 0.012), (0.006, 0.009)],
            n_sides=6, uv_scale=4.0,
        )

    bun_c = Vector((0.0, ry * 1.14, cz - rz * 0.20))
    n_prev = len(bm.verts)
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=7, radius=1.0)
    bm.verts.ensure_lookup_table()
    for v in bm.verts[n_prev:]:
        v.co = Vector((v.co.x * 0.048, v.co.y * 0.036, v.co.z * 0.042)) + bun_c

    braid_pts, braid_rad = [], []
    for k in range(15):
        t = k / 14.0
        ang = t * 2.0 * math.pi * 1.35
        r_ring = lerp(0.042, 0.018, t)
        braid_pts.append(bun_c + Vector((math.cos(ang) * r_ring, 0.018 * (1.0 - 0.35 * t) + 0.004 * math.sin(ang * 4.0), math.sin(ang) * r_ring * 0.88)))
        braid_rad.append((0.010 * (1.0 - 0.22 * t), 0.009 * (1.0 - 0.22 * t)))
    build_tube_strand(bm, braid_pts, braid_rad, n_sides=6, twist_rate=0.35, uv_scale=4.5)

    parts.append((create_mesh_object("Lady_HairLocks", bm, mat, col, subsurf=0, uv_scale=4.0), "HEAD"))
    return parts


def build_hair_gentleman(
    spec: HeadSpec,
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> List[Tuple[bpy.types.Object, str]]:
    """Refined 1898 European gentleman's side-parted coiffure & neat tapered sideburns."""
    parts: List[Tuple[bpy.types.Object, str]] = []
    mat = mats["Mat_Hair"]
    cz, rx, ry, rz = spec.head_center_z, spec.head_rx, spec.head_ry, spec.head_rz

    parts.append((
        build_hair_cap_base(
            "Gent_HairCap", spec, mat, col,
            offset_scale=1.036, front_hairline_z_frac=0.47, back_nape_z_frac=-0.56,
            part_x=0.36, wave_amp=0.0022, temple_recess=0.095,
        ),
        "HEAD",
    ))

    bm = bmesh.new()
    wave_pts = [
        Vector((rx * 0.36, -ry * 0.72, cz + rz * 0.76)),
        Vector((rx * 0.08, -ry * 0.86, cz + rz * 0.64)),
        Vector((-rx * 0.30, -ry * 0.85, cz + rz * 0.56)),
        Vector((-rx * 0.66, -ry * 0.68, cz + rz * 0.42)),
        Vector((-rx * 0.92, -ry * 0.32, cz + rz * 0.24)),
        Vector((-rx * 0.98, +ry * 0.14, cz + rz * 0.10)),
    ]
    build_tube_strand(
        bm, wave_pts,
        [(0.004, 0.007), (0.008, 0.013), (0.009, 0.015), (0.009, 0.014), (0.007, 0.011), (0.005, 0.008)],
        n_sides=7, uv_scale=4.0,
    )

    wave_l = [
        Vector((rx * 0.42, -ry * 0.74, cz + rz * 0.68)),
        Vector((rx * 0.74, -ry * 0.58, cz + rz * 0.46)),
        Vector((rx * 0.94, -ry * 0.22, cz + rz * 0.24)),
        Vector((rx * 0.98, +ry * 0.16, cz + rz * 0.08)),
    ]
    build_tube_strand(
        bm, wave_l,
        [(0.004, 0.007), (0.008, 0.012), (0.007, 0.010), (0.005, 0.007)],
        n_sides=6, uv_scale=4.0,
    )

    for sx in (-1.0, 1.0):
        sb_pts = [
            Vector((sx * rx * 0.94, -ry * 0.10, cz + rz * 0.16)),
            Vector((sx * rx * 0.93, -ry * 0.15, cz - rz * 0.08)),
            Vector((sx * rx * 0.87, -ry * 0.18, cz - rz * 0.32)),
        ]
        build_tube_strand(bm, sb_pts, [(0.005, 0.010), (0.005, 0.009), (0.0025, 0.005)], n_sides=6, uv_scale=4.5)

    parts.append((create_mesh_object("Gent_HairLocks", bm, mat, col, subsurf=0, uv_scale=4.0), "HEAD"))
    return parts


def build_hair_child(
    spec: HeadSpec,
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> List[Tuple[bpy.types.Object, str]]:
    """Natural 1898 Alpine child's tousled winter crop & wispy side-swept fringe (smooth tucked nape!)."""
    parts: List[Tuple[bpy.types.Object, str]] = []
    mat = mats["Mat_Hair"]
    cz, rx, ry, rz = spec.head_center_z, spec.head_rx, spec.head_ry, spec.head_rz

    parts.append((
        build_hair_cap_base(
            "Child_HairCap", spec, mat, col,
            offset_scale=1.044, front_hairline_z_frac=0.41, back_nape_z_frac=-0.60,
            part_x=-0.30, wave_amp=0.0030, side_puff=0.0040,
        ),
        "HEAD",
    ))

    bm = bmesh.new()
    fringe_locks = [
        (
            [
                Vector((-rx * 0.34, -ry * 0.68, cz + rz * 0.76)),
                Vector((-rx * 0.06, -ry * 0.90, cz + rz * 0.56)),
                Vector((+rx * 0.28, -ry * 0.92, cz + rz * 0.42)),
                Vector((+rx * 0.64, -ry * 0.74, cz + rz * 0.32)),
            ],
            [(0.004, 0.008), (0.008, 0.015), (0.008, 0.014), (0.004, 0.007)],
        ),
        (
            [
                Vector((-rx * 0.22, -ry * 0.74, cz + rz * 0.72)),
                Vector((+rx * 0.10, -ry * 0.94, cz + rz * 0.46)),
                Vector((+rx * 0.44, -ry * 0.85, cz + rz * 0.32)),
                Vector((+rx * 0.76, -ry * 0.58, cz + rz * 0.18)),
            ],
            [(0.004, 0.007), (0.007, 0.013), (0.007, 0.012), (0.0035, 0.006)],
        ),
        (
            [
                Vector((-rx * 0.38, -ry * 0.70, cz + rz * 0.72)),
                Vector((-rx * 0.68, -ry * 0.66, cz + rz * 0.48)),
                Vector((-rx * 0.92, -ry * 0.34, cz + rz * 0.18)),
                Vector((-rx * 0.94, +ry * 0.08, cz - rz * 0.14)),
            ],
            [(0.004, 0.007), (0.008, 0.013), (0.008, 0.013), (0.004, 0.007)],
        ),
    ]
    for pts, rads in fringe_locks:
        build_tube_strand(bm, pts, rads, n_sides=6, uv_scale=4.0)

    # Soft tucked temple/nape winter locks curving neatly inward behind ears (ZERO pointy spikes!)
    for side_deg in (-84.0, -114.0, -146.0, 180.0, 146.0, 114.0, 84.0):
        a = math.radians(side_deg)
        pts = [
            Vector((math.sin(a) * rx * 0.96, -math.cos(a) * ry * 0.96, cz + rz * 0.08)),
            Vector((math.sin(a) * rx * 1.00, -math.cos(a) * ry * 1.00, cz - rz * 0.24)),
            Vector((math.sin(a + 0.06) * rx * 0.86, -math.cos(a + 0.06) * ry * 0.88, cz - rz * 0.52)),
        ]
        build_tube_strand(bm, pts, [(0.007, 0.010), (0.009, 0.012), (0.004, 0.006)], n_sides=6, uv_scale=4.0)

    parts.append((create_mesh_object("Child_HairCurls", bm, mat, col, subsurf=0, uv_scale=4.0), "HEAD"))
    return parts


def build_santa_hair_and_beard(
    spec: HeadSpec,
    landmarks: Dict[str, Vector],
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> List[Tuple[bpy.types.Object, str]]:
    """Rich layered snow-white Father Christmas coiffure, silky billowing beard & lush mustache (ZERO celery tubes!)."""
    parts: List[Tuple[bpy.types.Object, str]] = []
    mat = mats["Mat_Beard"]
    cz, rx, ry, rz = spec.head_center_z, spec.head_rx, spec.head_ry, spec.head_rz
    mouth_z = landmarks["mouth_center"].z
    nose_z = landmarks["nose_tip"].z

    # Continuous flowing collar-length snow-white back & temple hair curtain
    def santa_hair_fn(u_i: int, v_i: int) -> Vector:
        uf = u_i / 16.0
        tv = v_i / 5.0
        ang = lerp(math.radians(68.0), math.radians(292.0), uf)
        sa, ca = math.sin(ang), math.cos(ang)
        z_top = cz + rz * 0.42
        z_bot = cz - rz * lerp(0.74, 0.96, smoothstep(0.0, 1.0, max(0.0, -ca)))
        z = lerp(z_top, z_bot, tv)
        r_swell = 1.0 + 0.13 * math.sin(tv * math.pi) + 0.03 * math.sin(ang * 7.0 + tv * 2.5) * math.sin(tv * math.pi)
        return Vector((sa * rx * 1.04 * r_swell, -ca * ry * 1.04 * r_swell + 0.006 * tv, z))

    parts.append((
        build_thick_curved_panel("Santa_WhiteHair", santa_hair_fn, 17, 6, 0.017, mat, col, subsurf=0, uv_scale=3.8),
        "HEAD",
    ))

    # Silky billowing Father Christmas beard: lean 13x6 anatomical cage -> Catmull-Clark Subsurf L1 (~780 tris, ZERO ridges!)
    bm_b = bmesh.new()
    nu, nv = 13, 6
    grid, grid_back = [], []
    for vi in range(nv):
        tv = vi / (nv - 1)
        row, row_b = [], []
        for ui in range(nu):
            uf = ui / (nu - 1)
            ang = lerp(-math.radians(92.0), +math.radians(92.0), uf)
            sa, ca = math.sin(ang), math.cos(ang)
            ca_pos = max(0.0, ca)
            w_env = math.sin(math.pi * clamp(0.18 + 0.78 * tv, 0.0, 1.0)) ** 0.46
            if tv > 0.60:
                w_env *= lerp(1.0, 0.28, smoothstep(0.60, 1.0, tv))
            bx = sa * rx * 1.16 * w_env

            top_z = lerp(cz - rz * 0.12, mouth_z - 0.012, ca_pos ** 1.35)
            # Gentle organic cascading beard scallop along lower chest silhouette
            scallop = 0.014 * math.cos(ang * 3.0) * (tv ** 1.35)
            bot_z = lerp(cz - rz * 1.32, cz - rz * 2.24, ca_pos ** 1.22) - scallop
            bz = lerp(top_z, bot_z, tv)

            # Soft billowing 3D cloud-like beard waves (natural diagonal/cascading flow, ZERO harsh vertical bars!)
            puff = 0.048 * math.sin(tv * math.pi) * (0.50 + 0.50 * ca_pos)
            wave = 0.0065 * math.sin(ang * 3.5 + tv * 4.2) * math.sin(tv * math.pi)
            by = -(ry * lerp(0.92, 0.76, tv) * ca + puff + wave) - 0.014 * (1.0 - tv) * (ca_pos ** 2)
            row.append(bm_b.verts.new(Vector((bx, by, bz))))
            thick = 0.038 * math.sin(clamp(0.14 + 0.84 * tv, 0.0, 1.0) * math.pi) + 0.011
            row_b.append(bm_b.verts.new(Vector((bx * 0.86, by + thick, bz + 0.006))))
        grid.append(row)
        grid_back.append(row_b)

    front_faces: List[List[bmesh.types.BMFace]] = []
    back_faces: List[List[bmesh.types.BMFace]] = []
    edge_faces: List[bmesh.types.BMFace] = []
    for vi in range(nv - 1):
        ff_r, bf_r = [], []
        for ui in range(nu - 1):
            ff_r.append(bm_b.faces.new((grid[vi][ui], grid[vi + 1][ui], grid[vi + 1][ui + 1], grid[vi][ui + 1])))
            bf_r.append(bm_b.faces.new((grid_back[vi][ui], grid_back[vi][ui + 1], grid_back[vi + 1][ui + 1], grid_back[vi + 1][ui])))
        front_faces.append(ff_r)
        back_faces.append(bf_r)
        edge_faces.append(bm_b.faces.new((grid[vi][0], grid_back[vi][0], grid_back[vi + 1][0], grid[vi + 1][0])))
        edge_faces.append(bm_b.faces.new((grid[vi][-1], grid[vi + 1][-1], grid_back[vi + 1][-1], grid_back[vi][-1])))
    for ui in range(nu - 1):
        edge_faces.append(bm_b.faces.new((grid[0][ui], grid[0][ui + 1], grid_back[0][ui + 1], grid_back[0][ui])))
        edge_faces.append(bm_b.faces.new((grid[-1][ui], grid_back[-1][ui], grid_back[-1][ui + 1], grid[-1][ui + 1])))
    assign_quad_grid_uvs(bm_b, front_faces, grid, closed_u=False, uv_scale=3.8)
    uv_layer = bm_b.loops.layers.uv.verify()
    for vi, bf_r in enumerate(back_faces):
        for ui, fb in enumerate(bf_r):
            out_uvs = [lp[uv_layer].uv.copy() for lp in front_faces[vi][ui].loops]
            for lp, uv_val in zip(fb.loops, (out_uvs[0], out_uvs[3], out_uvs[2], out_uvs[1])):
                lp[uv_layer].uv = uv_val
    for fe in edge_faces:
        for lp in fe.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 3.8, lp.vert.co.z * 3.8)

    parts.append((create_mesh_object("Santa_Beard", bm_b, mat, col, subsurf=1, uv_scale=3.8, preserve_uvs=True), "BEARD"))

    # Lush parted natural Father Christmas mustache (smooth curved sweeping wings!)
    bm_m = bmesh.new()
    for sx in (-1.0, 1.0):
        m_pts = [
            Vector((sx * 0.002, -ry * 0.99 - 0.010, (nose_z + mouth_z) * 0.5 + 0.002)),
            Vector((sx * 0.018, -ry * 0.98 - 0.018, mouth_z + 0.012)),
            Vector((sx * 0.042, -ry * 0.93 - 0.017, mouth_z + 0.007)),
            Vector((sx * 0.068, -ry * 0.82 - 0.008, mouth_z - 0.002)),
            Vector((sx * 0.088, -ry * 0.68 + 0.002, mouth_z - 0.005)),
            Vector((sx * 0.100, -ry * 0.58 + 0.006, mouth_z + 0.005)),
        ]
        build_tube_strand(
            bm_m, m_pts,
            [(0.010, 0.009), (0.015, 0.013), (0.016, 0.013), (0.013, 0.011), (0.009, 0.008), (0.004, 0.004)],
            n_sides=8, uv_scale=5.0,
        )
    parts.append((create_mesh_object("Santa_Mustache", bm_m, mat, col, subsurf=0, uv_scale=5.0, preserve_uvs=True), "HEAD"))
    return parts


def build_gentleman_beard(
    spec: HeadSpec,
    landmarks: Dict[str, Vector],
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Refined 1898 European groomed full Victorian beard & sculpted handlebar mustache (~760 tris)."""
    bm = bmesh.new()
    cz, rx, ry, rz = spec.head_center_z, spec.head_rx, spec.head_ry, spec.head_rz
    mouth_z = landmarks["mouth_center"].z
    nose_z = landmarks["nose_tip"].z

    nu, nv = 22, 8
    grid, grid_back = [], []
    for vi in range(nv):
        tv = vi / (nv - 1)
        row, row_b = [], []
        for ui in range(nu):
            uf = ui / (nu - 1)
            ang = lerp(-math.radians(86.0), +math.radians(86.0), uf)
            sa, ca = math.sin(ang), math.cos(ang)
            ca_pos = max(0.0, ca)
            w_env = lerp(1.0, 0.54, smoothstep(0.42, 1.0, tv))
            bx = sa * rx * 0.99 * w_env
            top_z = lerp(cz - rz * 0.14, mouth_z - 0.011, ca_pos ** 1.45)
            bot_z = lerp(cz - rz * 0.92, cz - rz * 1.32, ca_pos ** 1.18)
            bz = lerp(top_z, bot_z, tv)
            puff = 0.015 * math.sin(tv * math.pi) * (0.50 + 0.50 * ca_pos)
            wave = 0.0030 * math.sin(ang * 8.0 + tv * 2.8) * math.sin(tv * math.pi)
            by = -(ry * lerp(0.91, 0.79, tv) * ca + puff + wave) - 0.008 * (1.0 - tv) * (ca_pos ** 2)
            row.append(bm.verts.new(Vector((bx, by, bz))))
            thick = 0.018 * math.sin(clamp(0.14 + 0.82 * tv, 0.0, 1.0) * math.pi) + 0.007
            row_b.append(bm.verts.new(Vector((bx * 0.85, by + thick, bz + 0.005))))
        grid.append(row)
        grid_back.append(row_b)

    front_faces: List[List[bmesh.types.BMFace]] = []
    back_faces: List[List[bmesh.types.BMFace]] = []
    edge_faces: List[bmesh.types.BMFace] = []
    for vi in range(nv - 1):
        ff_r, bf_r = [], []
        for ui in range(nu - 1):
            ff_r.append(bm.faces.new((grid[vi][ui], grid[vi + 1][ui], grid[vi + 1][ui + 1], grid[vi][ui + 1])))
            bf_r.append(bm.faces.new((grid_back[vi][ui], grid_back[vi][ui + 1], grid_back[vi + 1][ui + 1], grid_back[vi + 1][ui])))
        front_faces.append(ff_r)
        back_faces.append(bf_r)
        edge_faces.append(bm.faces.new((grid[vi][0], grid_back[vi][0], grid_back[vi + 1][0], grid[vi + 1][0])))
        edge_faces.append(bm.faces.new((grid[vi][-1], grid[vi + 1][-1], grid_back[vi + 1][-1], grid_back[vi][-1])))
    for ui in range(nu - 1):
        edge_faces.append(bm.faces.new((grid[0][ui], grid[0][ui + 1], grid_back[0][ui + 1], grid_back[0][ui])))
        edge_faces.append(bm.faces.new((grid[-1][ui], grid_back[-1][ui], grid_back[-1][ui + 1], grid[-1][ui + 1])))
    assign_quad_grid_uvs(bm, front_faces, grid, closed_u=False, uv_scale=4.0)
    uv_layer = bm.loops.layers.uv.verify()
    for vi, bf_r in enumerate(back_faces):
        for ui, fb in enumerate(bf_r):
            out_uvs = [lp[uv_layer].uv.copy() for lp in front_faces[vi][ui].loops]
            for lp, uv_val in zip(fb.loops, (out_uvs[0], out_uvs[3], out_uvs[2], out_uvs[1])):
                lp[uv_layer].uv = uv_val
    for fe in edge_faces:
        for lp in fe.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 4.0, lp.vert.co.z * 4.0)

    for sx in (-1.0, 1.0):
        m_pts = [
            Vector((sx * 0.002, -ry * 0.99 - 0.007, (nose_z + mouth_z) * 0.5 + 0.001)),
            Vector((sx * 0.020, -ry * 0.97 - 0.011, mouth_z + 0.008)),
            Vector((sx * 0.044, -ry * 0.86 - 0.006, mouth_z + 0.001)),
            Vector((sx * 0.064, -ry * 0.72 + 0.002, mouth_z - 0.002)),
        ]
        build_tube_strand(bm, m_pts, [(0.007, 0.006), (0.010, 0.008), (0.009, 0.007), (0.004, 0.004)], n_sides=6, uv_scale=4.5)

    return create_mesh_object("FacialHair_Beard", bm, mats["Mat_Beard"], col, subsurf=0, uv_scale=4.0, preserve_uvs=True)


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
    lens_y = eye_l.y - spec.eye_radius * 1.82
    lens_z = eye_l.z - 0.0015
    lens_r = spec.eye_radius * 1.44
    wire_r = 0.0014

    bm_f = bmesh.new()
    for sx, ec in ((+1.0, eye_l), (-1.0, eye_r)):
        rim_pts = [Vector((ec.x + math.cos(2.0 * math.pi * (k % 12) / 12.0) * lens_r, lens_y, lens_z + math.sin(2.0 * math.pi * (k % 12) / 12.0) * lens_r)) for k in range(13)]
        build_tube_strand(bm_f, rim_pts, [(wire_r, wire_r)] * len(rim_pts), n_sides=4, cap_start=False, cap_end=False)
        arm_pts = [
            Vector((ec.x + sx * lens_r, lens_y, lens_z + 0.002)),
            Vector((sx * spec.head_rx * 1.04, lens_y + 0.044, lens_z + 0.003)),
            Vector((sx * spec.head_rx * 1.04, spec.head_ry * 0.06, lens_z + 0.004)),
            Vector((sx * spec.head_rx * 0.98, spec.head_ry * 0.22, lens_z - 0.015)),
        ]
        build_tube_strand(bm_f, arm_pts, [(wire_r, wire_r)] * 4, n_sides=4)

    br_pts = [
        Vector((-eye_l.x + lens_r, lens_y, lens_z + 0.002)),
        Vector((0.0, lens_y - 0.005, lens_z + 0.008)),
        Vector((+eye_l.x - lens_r, lens_y, lens_z + 0.002)),
    ]
    build_tube_strand(bm_f, br_pts, [(wire_r * 1.1, wire_r * 1.1)] * 3, n_sides=4)
    frame_obj = create_mesh_object("Santa_SpecFrame", bm_f, mats["Mat_Brass"], col, subsurf=0, uv_scale=10.0)

    bm_g = bmesh.new()
    for ec in (eye_l, eye_r):
        center_v = bm_g.verts.new(Vector((ec.x, lens_y - 0.0018, lens_z)))
        ring_v = [bm_g.verts.new(Vector((ec.x + math.cos(2.0 * math.pi * k / 12.0) * (lens_r * 0.96), lens_y, lens_z + math.sin(2.0 * math.pi * k / 12.0) * (lens_r * 0.96)))) for k in range(12)]
        for k in range(12):
            bm_g.faces.new((center_v, ring_v[(k + 1) % 12], ring_v[k]))
    glass_obj = create_mesh_object("Santa_SpecGlass", bm_g, mats["Mat_Glass"], col, subsurf=0, uv_scale=10.0)

    spec_obj, _ = join_objects_with_part_tags("Santa_Spectacles", [(frame_obj, "HEAD"), (glass_obj, "HEAD")], col)
    return spec_obj


def build_hat_tophat(spec: HeadSpec, mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> bpy.types.Object:
    z0 = spec.head_center_z + spec.head_rz * 0.56
    rx, ry = spec.head_rx * 1.10, spec.head_ry * 1.08
    hat_ring_data = [
        (0.020, 1.50, 1.44, 0.024),
        (0.000, 1.24, 1.22, 0.005),
        (0.004, 1.01, 1.01, 0.000),
        (0.056, 0.95, 0.96, 0.000),
        (0.132, 1.01, 1.02, 0.000),
        (0.184, 1.08, 1.08, 0.000),
        (0.190, 0.94, 0.94, 0.000),
    ]
    def ring_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 18
        sa, ca = math.sin(a), math.cos(a)
        zo, s_x, s_y, cz_s = hat_ring_data[v_i]
        return Vector((sa * rx * s_x, -ca * ry * s_y, z0 + zo + cz_s * (sa * sa) - cz_s * 0.35 * (ca * ca)))

    main_obj = build_lofted_shell("TH_Main", ring_fn, 18, len(hat_ring_data), mats["Mat_Hat"], col, cap_bottom=True, subsurf=0, uv_scale=3.0)
    def band_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 18
        zo = 0.004 if v_i == 0 else 0.042
        sc = 1.032 if v_i == 0 else 0.985
        return Vector((math.sin(a) * rx * sc, -math.cos(a) * ry * sc, z0 + zo))
    band_obj = build_lofted_shell("TH_Band", band_fn, 18, 2, mats["Mat_HatBand"], col, subsurf=0, uv_scale=4.0)
    hat_obj, _ = join_objects_with_part_tags("Hat_TopHat", [(main_obj, "H"), (band_obj, "H")], col)
    return hat_obj


def build_hat_bowler(spec: HeadSpec, mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> bpy.types.Object:
    z0 = spec.head_center_z + spec.head_rz * 0.54
    rx, ry = spec.head_rx * 1.10, spec.head_ry * 1.08
    rings = [
        (0.018, 1.32, 1.30, 0.018),
        (0.000, 1.18, 1.18, 0.004),
        (0.005, 1.02, 1.02, 0.000),
        (0.052, 1.00, 1.00, 0.000),
        (0.098, 0.88, 0.88, 0.000),
        (0.128, 0.62, 0.62, 0.000),
        (0.142, 0.24, 0.24, 0.000),
    ]
    def ring_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 18
        sa, ca = math.sin(a), math.cos(a)
        zo, sx, sy, cs = rings[v_i]
        return Vector((sa * rx * sx, -ca * ry * sy, z0 + zo + cs * (sa * sa)))

    main_obj = build_lofted_shell("BW_Main", ring_fn, 18, len(rings), mats["Mat_Hat"], col, cap_bottom=True, subsurf=0, uv_scale=3.0)
    def band_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 18
        return Vector((math.sin(a) * rx * 1.04, -math.cos(a) * ry * 1.04, z0 + (0.005 if v_i == 0 else 0.032)))
    band_obj = build_lofted_shell("BW_Band", band_fn, 18, 2, mats["Mat_HatBand"], col, subsurf=0, uv_scale=4.0)
    hat_obj, _ = join_objects_with_part_tags("Hat_Bowler", [(main_obj, "H"), (band_obj, "H")], col)
    return hat_obj


def build_hat_furcap(
    name: str,
    spec: HeadSpec,
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
    tilted: bool = False,
) -> bpy.types.Object:
    z0 = spec.head_center_z + spec.head_rz * 0.52
    rx, ry = spec.head_rx * 1.13, spec.head_ry * 1.10
    rot = Matrix.Rotation(math.radians(-6.0 if tilted else 0.0), 4, "Y")
    center = Vector((0.0, 0.004, z0 + 0.028))

    cuff_obj = build_fur_ring(
        f"{name}_FurCuff", center, rx=rx * 1.03, ry=ry * 1.03,
        tube_r=0.032 * (rx / 0.10), mat=mats["Mat_FurTrim"], col=col,
        n_u=16, n_v=6, puff_amp=0.005, axis_rot=rot, z_scale=1.22,
    )
    def crown_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 16
        tv = v_i / 4.0
        r_sc = lerp(0.96, 0.18, tv ** 1.4)
        pt = Vector((math.sin(a) * rx * r_sc, -math.cos(a) * ry * r_sc, lerp(0.014, 0.084, math.sin(tv * math.pi * 0.5))))
        return center + (rot @ pt)
    crown_obj = build_lofted_shell(f"{name}_Crown", crown_fn, 16, 5, mats["Mat_Hat"], col, cap_bottom=True, subsurf=0, uv_scale=3.2)
    hat_obj, _ = join_objects_with_part_tags(name, [(cuff_obj, "H"), (crown_obj, "H")], col)
    return hat_obj


def build_hat_bonnet(spec: HeadSpec, mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> bpy.types.Object:
    cz, rx, ry, rz = spec.head_center_z, spec.head_rx * 1.16, spec.head_ry * 1.12, spec.head_rz
    z0 = cz + rz * 0.44

    def bonnet_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 18
        sa, ca = math.sin(a), math.cos(a)
        rings = [
            (0.000, 1.38, 1.32, -0.020),
            (0.012, 1.14, 1.14, -0.005),
            (0.046, 1.04, 1.04, +0.005),
            (0.092, 0.86, 0.88, +0.011),
            (0.120, 0.48, 0.50, +0.013),
            (0.130, 0.14, 0.14, +0.013),
        ]
        zo, sx, sy, yc = rings[v_i]
        brim_arch = 0.026 * max(0.0, ca) if v_i == 0 else (0.011 * max(0.0, ca) if v_i == 1 else 0.0)
        return Vector((sa * rx * sx, -ca * ry * sy + yc - 0.010, z0 + zo + brim_arch + 0.018 * ca))

    main_obj = build_lofted_shell("BN_Main", bonnet_fn, 18, 6, mats["Mat_Hat"], col, cap_bottom=True, subsurf=0, uv_scale=3.2)

    bm_f = bmesh.new()
    fur_pts = [
        Vector((math.sin(a) * rx * 1.33, -math.cos(a) * ry * 1.28 - 0.028, z0 + 0.007 + 0.041 * max(0.0, math.cos(a))))
        for a in (lerp(-math.radians(104.0), +math.radians(104.0), k / 10.0) for k in range(11))
    ]
    build_tube_strand(bm_f, fur_pts, [(0.012, 0.012)] * len(fur_pts), n_sides=6, uv_scale=4.0)
    fur_obj = create_mesh_object("BN_Fur", bm_f, mats["Mat_FurTrim"], col, subsurf=0, uv_scale=4.0, preserve_uvs=True)

    def band_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 18
        return Vector((math.sin(a) * rx * 1.10, -math.cos(a) * ry * 1.10 - 0.011, z0 + (0.013 if v_i == 0 else 0.036) + 0.016 * math.cos(a)))
    band_obj = build_lofted_shell("BN_Band", band_fn, 18, 2, mats["Mat_HatBand"], col, subsurf=0, uv_scale=4.0)

    bm_bow = bmesh.new()
    bow_c = Vector((rx * 1.10, -ry * 0.24, z0 + 0.034))
    for dir_y in (-1.0, 1.0):
        b_pts = [
            bow_c,
            bow_c + Vector((0.020, dir_y * 0.022, 0.014)),
            bow_c + Vector((0.024, dir_y * 0.030, 0.002)),
            bow_c + Vector((0.015, dir_y * 0.016, -0.010)),
            bow_c,
        ]
        build_tube_strand(bm_bow, b_pts, [(0.005, 0.008), (0.007, 0.012), (0.008, 0.013), (0.006, 0.010), (0.005, 0.008)], n_sides=5)
    bow_obj = create_mesh_object("BN_Bow", bm_bow, mats["Mat_HatBand"], col, subsurf=0, uv_scale=5.0)

    hat_obj, _ = join_objects_with_part_tags("Hat_Bonnet", [(main_obj, "H"), (fur_obj, "H"), (band_obj, "H"), (bow_obj, "H")], col)
    return hat_obj


def build_hat_tyrolean(spec: HeadSpec, mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> bpy.types.Object:
    z0 = spec.head_center_z + spec.head_rz * 0.54
    rx, ry = spec.head_rx * 1.10, spec.head_ry * 1.08
    rings = [
        (0.005, 1.44, 1.46),
        (0.000, 1.20, 1.22),
        (0.006, 1.02, 1.02),
        (0.066, 0.92, 0.98),
        (0.114, 0.68, 0.86),
        (0.140, 0.22, 0.52),
    ]
    def ring_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 18
        sa, ca = math.sin(a), math.cos(a)
        zo, sx, sy = rings[v_i]
        snap = (-0.018 * ca) if v_i == 0 else (-0.007 * ca if v_i == 1 else 0.0)
        crease = -0.014 * (1.0 - abs(sa)) if v_i == len(rings) - 1 else 0.0
        return Vector((sa * rx * sx, -ca * ry * sy, z0 + zo + snap + crease))

    main_obj = build_lofted_shell("TY_Main", ring_fn, 18, len(rings), mats["Mat_Hat"], col, cap_bottom=True, subsurf=0, uv_scale=3.0)
    cord_obj = build_fur_ring("TY_Cord", Vector((0.0, 0.0, z0 + 0.019)), rx * 1.04, ry * 1.04, 0.0075, mats["Mat_HatBand"], col, n_u=16, n_v=5, puff_amp=0.0010)
    bm_f = bmesh.new()
    f_pts = [Vector((rx * 1.02, -ry * 0.08, z0 + 0.022)), Vector((rx * 1.12, +ry * 0.06, z0 + 0.082)), Vector((rx * 1.22, +ry * 0.24, z0 + 0.142)), Vector((rx * 1.28, +ry * 0.40, z0 + 0.186))]
    build_tube_strand(bm_f, f_pts, [(0.004, 0.004), (0.004, 0.013), (0.003, 0.014), (0.002, 0.005)], n_sides=5)
    feather_obj = create_mesh_object("TY_Feather", bm_f, mats["Mat_FurTrim"], col, subsurf=0, uv_scale=6.0)
    hat_obj, _ = join_objects_with_part_tags("Hat_Tyrolean", [(main_obj, "H"), (cord_obj, "H"), (feather_obj, "H")], col)
    return hat_obj


def build_hat_chefcap(spec: HeadSpec, mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> bpy.types.Object:
    z0 = spec.head_center_z + spec.head_rz * 0.56
    rx, ry = spec.head_rx * 1.10, spec.head_ry * 1.08
    rings = [
        (0.000, 1.02, 1.02, 0.000),
        (0.054, 1.04, 1.04, 0.000),
        (0.080, 1.26, 1.26, 0.012),
        (0.142, 1.42, 1.40, 0.016),
        (0.205, 1.22, 1.20, 0.013),
        (0.248, 0.72, 0.72, 0.006),
        (0.262, 0.20, 0.20, 0.000),
    ]
    def ring_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 20
        sa, ca = math.sin(a), math.cos(a)
        zo, sx, sy, pl = rings[v_i]
        pleat = pl * math.sin(a * 10.0)
        return Vector((sa * (rx * sx + pleat), -ca * (ry * sy + pleat) + 0.008 * (v_i / 6.0), z0 + zo))
    return build_lofted_shell("Hat_ChefCap", ring_fn, 20, len(rings), mats["Mat_Hat"], col, cap_bottom=True, subsurf=0, uv_scale=3.0)


def build_hat_conductorcap(spec: HeadSpec, mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> bpy.types.Object:
    z0 = spec.head_center_z + spec.head_rz * 0.54
    rx, ry = spec.head_rx * 1.10, spec.head_ry * 1.08
    rings = [
        (0.000, 1.02, 1.02, 0.000),
        (0.038, 1.04, 1.04, 0.000),
        (0.092, 1.20, 1.24, -0.012),
        (0.112, 1.12, 1.16, -0.010),
        (0.114, 0.62, 0.64, -0.005),
        (0.112, 0.16, 0.16, 0.000),
    ]
    def ring_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 18
        sa, ca = math.sin(a), math.cos(a)
        zo, sx, sy, yc = rings[v_i]
        return Vector((sa * rx * sx, -ca * ry * sy + yc, z0 + zo + (0.020 * max(0.0, ca) if v_i >= 2 else 0.0)))

    main_obj = build_lofted_shell("CC_Main", ring_fn, 18, len(rings), mats["Mat_Hat"], col, cap_bottom=True, subsurf=0, uv_scale=3.2)
    def band_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 18
        return Vector((math.sin(a) * rx * 1.05, -math.cos(a) * ry * 1.05, z0 + (0.004 if v_i == 0 else 0.036)))
    band_obj = build_lofted_shell("CC_Band", band_fn, 18, 2, mats["Mat_HatBand"], col, subsurf=0, uv_scale=4.0)

    def visor_fn(u_i: int, v_i: int) -> Vector:
        a = lerp(-math.radians(74.0), +math.radians(74.0), u_i / 9.0)
        sa, ca = math.sin(a), math.cos(a)
        ext = 0.066 * (ca ** 1.15)
        t = v_i / 2.0
        return Vector((sa * rx * lerp(1.03, 0.98, t), -ca * ry * 1.03 - ext * t, z0 + lerp(0.004, -0.021, t)))
    visor_obj = build_thick_curved_panel("CC_Visor", visor_fn, 10, 3, 0.0045, mats["Mat_Boots"], col, subsurf=0, uv_scale=5.0)

    bm_b = bmesh.new()
    badge_c = Vector((0.0, -ry * 1.16, z0 + 0.064))
    bmesh.ops.create_uvsphere(bm_b, u_segments=8, v_segments=5, radius=1.0)
    for v in bm_b.verts:
        v.co = Vector((v.co.x * 0.021, v.co.y * 0.007, v.co.z * 0.016)) + badge_c
    for sx in (-1.0, 1.0):
        build_tube_strand(bm_b, [badge_c + Vector((sx * 0.015, 0.001, 0.0)), badge_c + Vector((sx * 0.042, 0.008, 0.006))], [(0.004, 0.007), (0.002, 0.003)], n_sides=4)
    badge_obj = create_mesh_object("CC_Badge", bm_b, mats["Mat_Brass"], col, subsurf=0, uv_scale=8.0)

    hat_obj, _ = join_objects_with_part_tags("Hat_ConductorCap", [(main_obj, "H"), (band_obj, "H"), (visor_obj, "H"), (badge_obj, "H")], col)
    return hat_obj


def build_hat_beanie(spec: HeadSpec, mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> bpy.types.Object:
    z0 = spec.head_center_z + spec.head_rz * 0.42
    rx, ry = spec.head_rx * 1.12, spec.head_ry * 1.10

    cuff_obj = build_fur_ring("BN_Cuff", Vector((0.0, 0.005, z0 + 0.015)), rx * 1.03, ry * 1.03, 0.019, mats["Mat_HatBand"], col, n_u=16, n_v=6, puff_amp=0.0018, z_wave_fn=lambda u: 0.013 * math.cos(u))
    def dome_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 18
        sa, ca = math.sin(a), math.cos(a)
        tv = v_i / 5.0
        r_sc = math.cos(tv * math.pi * 0.48) * 1.05
        rib = 0.0030 * math.sin(a * 9.0) * math.sin(tv * math.pi)
        return Vector((sa * (rx * r_sc + rib), -ca * (ry * r_sc + rib) + 0.020 * (tv ** 1.4), z0 + 0.020 + 0.106 * math.sin(tv * math.pi * 0.5) + 0.011 * ca * (1.0 - tv)))
    dome_obj = build_lofted_shell("BN_Dome", dome_fn, 18, 6, mats["Mat_Hat"], col, cap_bottom=True, subsurf=0, uv_scale=3.5)

    bm_p = bmesh.new()
    pom_c = Vector((0.0, 0.024, z0 + 0.140))
    bmesh.ops.create_icosphere(bm_p, subdivisions=2, radius=0.032)
    for v in bm_p.verts:
        v.co = v.co * (1.0 + 0.13 * pseudo_noise(v.co.x * 3.0, v.co.y * 3.0, v.co.z * 3.0)) + pom_c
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
                # Silky wide C1 Chest -> Shoulder -> UpperArm deltoid blend (ZERO raised-arm crease!)
                t_torso = smoothstep(-0.032, 0.070, inward_x) * smoothstep(0.44, 0.0, t_ua)
                t_sh = smoothstep(0.48, 0.0, t_ua) * (1.0 - t_torso * 0.45)
                t_el = smoothstep(0.60, 1.0, t_ua)
                w["Chest"] = t_torso * 0.56
                w[f"Shoulder_{side}"] = t_torso * 0.30 + t_sh * 0.34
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
                    if abs(p.x) > layout.shoulder_x * 0.62 and p.z > layout.shoulder_z - 0.11:
                        side = "L" if p.x > 0 else "R"
                        t_sh = smoothstep(layout.shoulder_x * 0.62, layout.shoulder_x * 1.04, abs(p.x))
                        t_z_arm = smoothstep(layout.shoulder_z - 0.11, layout.shoulder_z + 0.02, p.z)
                        w_sh = t_sh * 0.38 * (0.45 + 0.55 * t_z_arm)
                        w_ua = smoothstep(layout.shoulder_x * 0.82, layout.shoulder_x * 1.12, abs(p.x)) * t_z_arm * 0.18
                        w[f"Shoulder_{side}"] = w_sh
                        if w_ua > 0.001:
                            w[f"UpperArm_{side}"] = w_ua
                        w["Chest"] *= max(0.20, 1.0 - w_sh - w_ua)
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
# 4. THE FOUR 1898 REALISTIC EUROPEAN ARCHETYPE BUILDERS
# =============================================================================

# -----------------------------------------------------------------------------
# ARCHETYPE 1: Arch_Santa (~1.84m, Realistic 1:7.4 Father Christmas!)
# -----------------------------------------------------------------------------
def build_arch_santa(mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> Dict:
    head_spec = HeadSpec(
        neck_z=1.505,
        head_center_z=1.674,
        head_rx=0.102,
        head_ry=0.112,
        head_rz=0.121,
        jaw_width=0.90,
        chin_taper=0.84,
        chin_drop=0.02,
        cheek_fullness=0.0135,
        brow_strength=0.0110,
        nose_len=0.039,
        nose_proj=0.0225,
        nose_width=0.0182,
        nose_upturn=0.0012,
        eye_sep=0.0335,
        eye_z_offset=0.005,
        eye_radius=0.0138,
        mouth_width=0.029,
        mouth_z_offset=-0.064,
        smile_lift=0.0068,
        lip_fullness=0.0068,
        blush_strength=0.54,
        lip_rosiness=0.46,
        iris_rgb_inner=(0.24, 0.48, 0.74),
        iris_rgb_outer=(0.10, 0.22, 0.42),
        brow_thickness=0.0072,
        brow_arch=0.0046,
        brow_mat="Mat_Beard",
        jaw_squareness=0.65,
        eyelid_rest_deg=18.5,
    )

    body_parts, landmarks = build_sculpted_head_and_face("Santa", head_spec, mats, col)
    body_parts.extend(build_santa_hair_and_beard(head_spec, landmarks, mats, col))

    hat_tail_pts = (
        Vector((0.036, 0.035, 1.836)),
        Vector((0.154, 0.075, 1.782)),
        Vector((0.232, 0.095, 1.658)),
    )
    layout = RigLayout(
        hips_z=0.90,
        spine_z=1.08,
        chest_z=1.28,
        neck_z=1.505,
        head_z=1.560,
        head_top_z=1.805,
        jaw_pivot=landmarks["jaw_pivot"],
        jaw_tip=landmarks["chin"] + Vector((0.0, -0.011, 0.006)),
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
        (1.505, 0.106, 0.102, 0.102, 0.000),
        (1.482, 0.184, 0.138, 0.134, 0.000),
        (1.448, 0.222, 0.160, 0.150, 0.000),
        (1.360, 0.232, 0.194, 0.164, 0.000),
        (1.220, 0.244, 0.244, 0.174, 0.001),
        (1.060, 0.252, 0.264, 0.184, 0.003),
        (0.995, 0.236, 0.240, 0.176, 0.003),
        (0.860, 0.268, 0.252, 0.210, 0.008),
        (0.680, 0.304, 0.278, 0.252, 0.013),
        (0.515, 0.336, 0.304, 0.286, 0.016),
    ]
    def santa_coat_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 26
        sa, ca = math.sin(a), math.cos(a)
        z, rx_c, ry_f, ry_b, pa = coat_profile[v_i]
        ry_use = ry_f if ca >= 0.0 else ry_b
        # Rich heavy velvet drapery folds deepening cleanly below the belt!
        pleat = pa * (0.62 * math.sin(a * 7.0 + 0.3) + 0.38 * math.cos(a * 11.0))
        z_drop = -0.014 * (sa * sa) if v_i == 1 else (-0.020 * (sa * sa) if v_i == 2 else 0.0)
        return Vector((sa * (rx_c + pleat), -ca * (ry_use + pleat), z + z_drop))

    body_parts.append((
        build_lofted_shell("Santa_Coat", santa_coat_fn, 26, len(coat_profile), mats["Mat_Coat"], col, turn_under_bottom=0.028, subsurf=0, uv_scale=2.2),
        "COAT",
    ))

    # Royal plush shearling fur collar -> softly contoured front placket -> flared bottom hem!
    body_parts.append((
        build_fur_ring("Santa_FurCollar", Vector((0.0, 0.005, 1.494)), 0.140, 0.130, 0.034, mats["Mat_FurTrim"], col, n_u=26, n_v=8, puff_amp=0.0036, z_wave_fn=lambda u: -0.032 * max(0.0, math.cos(u))),
        "COAT",
    ))

    bm_pl = bmesh.new()
    pl_pts = [Vector((0.0, -(ry_f + (0.003 if v_i == 6 else 0.014)), z)) for v_i, (z, _, ry_f, _, _) in enumerate(coat_profile) if v_i > 0]
    pl_rads = [((0.030 if v_i == 6 else 0.042), (0.011 if v_i == 6 else 0.019)) for v_i in range(1, len(coat_profile))]
    build_tube_strand(bm_pl, pl_pts, pl_rads, n_sides=8, uv_scale=3.5)
    body_parts.append((create_mesh_object("Santa_FurPlacket", bm_pl, mats["Mat_FurTrim"], col, subsurf=0, uv_scale=3.5, preserve_uvs=True), "COAT"))

    body_parts.append((
        build_fur_ring("Santa_FurHem", Vector((0.0, -0.009, 0.514)), 0.340, 0.302, 0.040, mats["Mat_FurTrim"], col, n_u=24, n_v=7, puff_amp=0.0060),
        "COAT",
    ))

    # Heavy sculpted black calfskin belt + leather keeper loop + ornate beveled brass buckle!
    def belt_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 22
        sa, ca = math.sin(a), math.cos(a)
        ry_use = 0.250 if ca >= 0.0 else 0.184
        bulge = 0.012 if v_i in (1, 2) else 0.003
        return Vector((sa * (0.244 + bulge), -ca * (ry_use + bulge), lerp(0.952, 1.044, v_i / 3.0)))
    body_parts.append((build_lofted_shell("Santa_Belt", belt_fn, 22, 4, mats["Mat_Boots"], col, subsurf=0, uv_scale=3.0), "TORSO"))

    bm_bk = bmesh.new()
    bk_y, bk_z, bw, bh = -0.264, 0.998, 0.060, 0.056
    frame_loop = [
        Vector((-bw, bk_y + 0.008, bk_z - bh)), Vector((0.0, bk_y - 0.004, bk_z - bh)),
        Vector((+bw, bk_y + 0.008, bk_z - bh)), Vector((+bw, bk_y + 0.008, bk_z)),
        Vector((+bw, bk_y + 0.008, bk_z + bh)), Vector((0.0, bk_y - 0.004, bk_z + bh)),
        Vector((-bw, bk_y + 0.008, bk_z + bh)), Vector((-bw, bk_y + 0.008, bk_z)),
        Vector((-bw, bk_y + 0.008, bk_z - bh)),
    ]
    build_tube_strand(bm_bk, frame_loop, [(0.011, 0.012)] * len(frame_loop), n_sides=6, cap_start=False, cap_end=False)
    build_tube_strand(bm_bk, [Vector((-bw * 0.65, bk_y + 0.002, bk_z)), Vector((+bw * 0.28, bk_y - 0.005, bk_z))], [(0.0055, 0.0055), (0.0045, 0.0045)], n_sides=5)
    body_parts.append((create_mesh_object("Santa_Buckle", bm_bk, mats["Mat_Brass"], col, subsurf=0, uv_scale=6.0), "TORSO"))

    for side, sx in (("L", +1.0), ("R", -1.0)):
        sh, el, wr = joints[f"shoulder_{side}"], joints[f"elbow_{side}"], joints[f"wrist_{side}"]
        body_parts.append((build_continuous_sleeve(f"Santa_Sleeve_{side}", sh, el, wr, 0.074, 0.061, 0.048, sx, mats["Mat_Coat"], col), f"ARM_{side}"))
        arm_dir = (wr - el).normalized()
        q_rot = Vector((0.0, 0.0, 1.0)).rotation_difference(arm_dir).to_matrix().to_4x4()
        body_parts.append((build_fur_ring(f"Santa_WristCuff_{side}", wr - arm_dir * 0.014, 0.050, 0.050, 0.019, mats["Mat_FurTrim"], col, n_u=14, n_v=6, puff_amp=0.0034, axis_rot=q_rot), f"ARM_{side}"))
        body_parts.append((build_mitten_with_thumb(f"Santa_Mitten_{side}", wr, (joints[f"hand_tip_{side}"] - wr).normalized(), sx, 1.08, mats["Mat_Mittens"], col, is_glove=True), f"HAND_{side}"))

    # Lean tucked velvet trousers cleanly inside Santa's fur-cuffed Victorian leather boots!
    for side in ("L", "R"):
        hip, knee, ankle = joints[f"hip_{side}"], joints[f"knee_{side}"], joints[f"ankle_{side}"]
        body_parts.append((build_trouser_leg(f"Santa_Trouser_{side}", hip, knee, ankle, 0.074, 0.050, 0.038, mats["Mat_Trousers"], col, n_sides=7), f"LEG_{side}"))
        for b_obj in build_victorian_boot(f"Santa_Boot_{side}", ankle.x, ankle.y, 0.39, 0.265, 0.068, 0.028, mats["Mat_Boots"], col, add_cuff_mat=mats["Mat_FurTrim"], cuff_radius_boost=1.34):
            body_parts.append((b_obj, f"LEG_{side}"))

    # Silky Smooth Drooping Velvet Santa Cap (13 smooth spline steps, 24-seg plush fur brim, ZERO facets!)
    cap_z0 = head_spec.head_center_z + head_spec.head_rz * 0.44
    body_parts.append((build_fur_ring("Santa_HatBrim", Vector((0.0, 0.005, cap_z0 + 0.020)), head_spec.head_rx * 1.14, head_spec.head_ry * 1.13, 0.033, mats["Mat_FurTrim"], col, n_u=24, n_v=7, puff_amp=0.0045, z_wave_fn=lambda u: 0.015 * math.cos(u)), "SANTA_HAT"))

    bm_cap = bmesh.new()
    cap_pts = [
        Vector((0.000, 0.004, cap_z0 + 0.014)),
        Vector((0.008, 0.012, cap_z0 + 0.080)),
        Vector((0.036, 0.028, cap_z0 + 0.136)),
        Vector((0.088, 0.047, cap_z0 + 0.156)),
        Vector((0.144, 0.064, cap_z0 + 0.126)),
        Vector((0.188, 0.078, cap_z0 + 0.064)),
        Vector((0.216, 0.088, cap_z0 - 0.004)),
        hat_tail_pts[2],
    ]
    cap_rads = [
        (head_spec.head_rx * 1.12, head_spec.head_ry * 1.11),
        (head_spec.head_rx * 1.02, head_spec.head_ry * 1.01),
        (0.084, 0.084),
        (0.065, 0.065),
        (0.046, 0.046),
        (0.030, 0.030),
        (0.019, 0.019),
        (0.012, 0.012),
    ]
    build_tube_strand(bm_cap, cap_pts, cap_rads, n_sides=8, uv_scale=2.8)
    body_parts.append((create_mesh_object("Santa_HatVelvet", bm_cap, mats["Mat_Hat"], col, subsurf=1, uv_scale=2.8, preserve_uvs=True), "SANTA_HAT"))

    bm_pom = bmesh.new()
    bmesh.ops.create_icosphere(bm_pom, subdivisions=2, radius=0.044)
    for v in bm_pom.verts:
        v.co = v.co * (1.0 + 0.14 * pseudo_noise(v.co.x * 3.0, v.co.y * 3.0, v.co.z * 3.0)) + hat_tail_pts[2] + Vector((0.010, 0.005, -0.020))
    body_parts.append((create_mesh_object("Santa_HatPom", bm_pom, mats["Mat_FurTrim"], col, subsurf=0, uv_scale=5.0), "SANTA_HAT"))

    holly_base = Vector((0.086, -0.094, cap_z0 + 0.044))
    bm_hl = bmesh.new()
    for leaf_ang, leaf_pitch in ((math.radians(30), 0.35), (math.radians(-35), 0.15)):
        rot_l = Matrix.Rotation(leaf_ang, 4, "Z") @ Matrix.Rotation(leaf_pitch, 4, "X")
        l_pts = [holly_base + (rot_l @ p) for p in (Vector((0, 0, 0)), Vector((0.018, -0.006, 0.012)), Vector((0.042, -0.010, 0.022)), Vector((0.056, -0.008, 0.024)))]
        build_tube_strand(bm_hl, l_pts, [(0.003, 0.004), (0.004, 0.013), (0.003, 0.011), (0.002, 0.003)], n_sides=5)
    body_parts.append((create_mesh_object("Santa_HollyLeaves", bm_hl, mats["Mat_HatBand"], col, subsurf=0, uv_scale=8.0), "HEAD"))

    bm_hb = bmesh.new()
    for off in (Vector((0.0, -0.008, 0.004)), Vector((0.011, -0.009, -0.004)), Vector((-0.009, -0.010, -0.005))):
        bmesh.ops.create_icosphere(bm_hb, subdivisions=1, radius=0.0082, matrix=Matrix.Translation(holly_base + off))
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
# ARCHETYPE 2: Arch_Lady (~1.66m, Realistic 1:7.35 Victorian Promenade Lady!)
# -----------------------------------------------------------------------------
def build_arch_lady(mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> Dict:
    head_spec = HeadSpec(
        neck_z=1.358,
        head_center_z=1.522,
        head_rx=0.090,
        head_ry=0.100,
        head_rz=0.112,
        jaw_width=0.83,
        chin_taper=0.80,
        chin_drop=0.005,
        cheek_fullness=0.0112,
        brow_strength=0.0052,
        nose_len=0.036,
        nose_proj=0.0175,
        nose_width=0.0142,
        nose_upturn=0.0022,
        eye_sep=0.0315,
        eye_z_offset=0.004,
        eye_radius=0.0132,
        mouth_width=0.0255,
        mouth_z_offset=-0.062,
        smile_lift=0.0062,
        lip_fullness=0.0078,
        blush_strength=0.46,
        lip_rosiness=0.72,
        iris_rgb_inner=(0.48, 0.30, 0.14),
        iris_rgb_outer=(0.18, 0.10, 0.05),
        lash_wing=0.85,
        brow_thickness=0.0036,
        brow_arch=0.0054,
        brow_mat="Mat_Hair",
        jaw_squareness=0.18,
        eyelid_rest_deg=18.5,
    )

    body_parts, landmarks = build_sculpted_head_and_face("Lady", head_spec, mats, col)
    body_parts.extend(build_hair_lady(head_spec, mats, col))

    scarf_parts, sc0, sc1, sc2 = build_draped_scarf(
        "Lady", neck_z=1.368, chest_y_front=-0.146, collar_rx=0.080, collar_ry=0.078,
        tail_x=0.042, tail_top_z=1.352, tail_len=0.285, tail_width=0.068, mats=mats, col=col
    )
    body_parts.extend(scarf_parts)

    layout = RigLayout(
        hips_z=0.92, spine_z=1.04, chest_z=1.19, neck_z=1.358, head_z=1.415, head_top_z=1.642,
        jaw_pivot=landmarks["jaw_pivot"], jaw_tip=landmarks["chin"] + Vector((0.0, -0.010, 0.006)),
        eye_l=landmarks["eye_l"], eye_r=landmarks["eye_r"],
        shoulder_x=0.156, shoulder_z=1.298, arm_angle_deg=72.0,
        upper_arm_len=0.265, forearm_len=0.238, hand_len=0.098,
        hip_x=0.082, thigh_z=0.88, knee_z=0.47, ankle_z=0.11, foot_len=0.228,
        coat_start_z=0.98, coat_hem_z=0.095, coat_radius=0.285, scarf_pts=(sc0, sc1, sc2),
    )
    joints = compute_limb_joints(layout)

    lady_profile = [
        (1.362, 0.070, 0.068, 0.068, 0.000),
        (1.325, 0.158, 0.106, 0.100, 0.000),
        (1.225, 0.154, 0.138, 0.108, 0.000),
        (1.115, 0.122, 0.110, 0.096, 0.000),
        (1.015, 0.106, 0.095, 0.092, 0.002),
        (0.910, 0.168, 0.140, 0.178, 0.008),
        (0.740, 0.230, 0.194, 0.244, 0.014),
        (0.540, 0.278, 0.242, 0.292, 0.018),
        (0.320, 0.322, 0.286, 0.338, 0.020),
        (0.084, 0.358, 0.320, 0.372, 0.020),
    ]
    def lady_dress_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 30
        sa, ca = math.sin(a), math.cos(a)
        z, rx_c, ry_f, ry_b, pa = lady_profile[v_i]
        ry_use = ry_f if ca >= 0.0 else ry_b
        # Authentic 1898 Victorian pleated gored wool drapery (richer vertical folds deeper toward back!)
        back_pleat_boost = 1.0 + 0.35 * max(0.0, -ca)
        pleat = pa * back_pleat_boost * (0.64 * math.sin(a * 10.0) + 0.36 * math.cos(a * 6.0 + 0.5))
        z_drop = -0.018 * (sa * sa) if v_i == 1 else 0.0
        hem_sweep = -0.014 * max(0.0, -ca) if v_i == len(lady_profile) - 1 else 0.0
        return Vector((sa * (rx_c + pleat), -ca * (ry_use + pleat), z + z_drop + hem_sweep))

    body_parts.append((build_lofted_shell("Lady_CoatDress", lady_dress_fn, 30, len(lady_profile), mats["Mat_Coat"], col, turn_under_bottom=0.036, subsurf=0, uv_scale=2.2), "SKIRT"))
    # Aligned 100% to skirt hem radius + rear train sweep (ZERO green skirt poke-through!)
    body_parts.append((build_fur_ring("Lady_SkirtFurHem", Vector((0.0, 0.026, 0.082)), 0.368, 0.356, 0.029, mats["Mat_FurTrim"], col, n_u=24, n_v=7, puff_amp=0.0038, z_wave_fn=lambda u: -0.014 * max(0.0, -math.cos(u))), "SKIRT"))

    # Tailored Victorian fur-trimmed velvet shoulder pelerine (soft shoulder drapery pleats, ZERO arm clipping!)
    cape_rings = [
        (1.364, 0.084, 0.082, 0.082),
        (1.340, 0.160, 0.118, 0.116),
        (1.294, 0.184, 0.146, 0.140),
        (1.254, 0.186, 0.154, 0.148),
    ]
    def cape_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 24
        sa, ca = math.sin(a), math.cos(a)
        z, rx_c, ry_f, ry_b = cape_rings[v_i]
        ry_use = ry_f if ca >= 0.0 else ry_b
        t_v = v_i / 3.0
        pleat = 0.0055 * t_v * math.sin(a * 8.0)
        dz = -0.044 * max(0.0, -ca) * t_v - 0.036 * (max(0.0, ca) ** 2.2) * t_v + 0.024 * (sa * sa) * t_v
        return Vector((sa * (rx_c + pleat), -ca * (ry_use + pleat), z + dz))
    body_parts.append((build_lofted_shell("Lady_Capelet", cape_fn, 24, len(cape_rings), mats["Mat_CoatSecondary"], col, turn_under_bottom=0.010, subsurf=0, uv_scale=2.6), "TORSO"))
    body_parts.append((build_fur_ring("Lady_CapeFur", Vector((0.0, 0.002, 1.254)), 0.188, 0.154, 0.0125, mats["Mat_FurTrim"], col, n_u=20, n_v=6, puff_amp=0.0022, z_wave_fn=lambda u: -0.044 * max(0.0, -math.cos(u)) - 0.036 * (max(0.0, math.cos(u)) ** 2.2) + 0.024 * (math.sin(u) ** 2)), "TORSO"))

    def sash_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 20
        bulge = 0.009 if v_i in (1, 2) else 0.002
        return Vector((math.sin(a) * (0.112 + bulge), -math.cos(a) * (0.100 + bulge), lerp(0.985, 1.045, v_i / 3.0)))
    body_parts.append((build_lofted_shell("Lady_Sash", sash_fn, 20, 4, mats["Mat_CoatSecondary"], col, subsurf=0, uv_scale=3.5), "TORSO"))

    bm_bow = bmesh.new()
    bc = Vector((0.0, 0.112, 1.012))
    for sx in (-1.0, 1.0):
        build_tube_strand(bm_bow, [bc, bc + Vector((sx * 0.034, 0.022, 0.022)), bc + Vector((sx * 0.058, 0.032, 0.005)), bc + Vector((sx * 0.042, 0.024, -0.016)), bc], [(0.007, 0.011), (0.011, 0.018), (0.012, 0.020), (0.010, 0.016), (0.007, 0.011)], n_sides=5, uv_scale=4.0)
        build_tube_strand(bm_bow, [bc + Vector((sx * 0.012, 0.012, -0.008)), bc + Vector((sx * 0.034, 0.066, -0.105)), bc + Vector((sx * 0.052, 0.122, -0.235))], [(0.005, 0.013), (0.005, 0.017), (0.004, 0.015)], n_sides=5, uv_scale=4.0)
    body_parts.append((create_mesh_object("Lady_RearBow", bm_bow, mats["Mat_CoatSecondary"], col, subsurf=0, uv_scale=4.0, preserve_uvs=True), "SKIRT"))

    for side, sx in (("L", +1.0), ("R", -1.0)):
        sh, el, wr = joints[f"shoulder_{side}"], joints[f"elbow_{side}"], joints[f"wrist_{side}"]
        # Subtle authentic 1898 Victorian upper-sleeve poise tapering neatly to fur wrist cuff
        body_parts.append((build_continuous_sleeve(f"Lady_Sleeve_{side}", sh, el, wr, 0.057, 0.044, 0.036, sx, mats["Mat_Coat"], col, puff_upper=1.08), f"ARM_{side}"))
        arm_dir = (wr - el).normalized()
        q_rot = Vector((0.0, 0.0, 1.0)).rotation_difference(arm_dir).to_matrix().to_4x4()
        body_parts.append((build_fur_ring(f"Lady_WristCuff_{side}", wr - arm_dir * 0.012, 0.040, 0.040, 0.017, mats["Mat_FurTrim"], col, n_u=14, n_v=6, puff_amp=0.0030, axis_rot=q_rot), f"ARM_{side}"))
        body_parts.append((build_mitten_with_thumb(f"Lady_Mitten_{side}", wr, (joints[f"hand_tip_{side}"] - wr).normalized(), sx, 0.86, mats["Mat_Mittens"], col, is_glove=True), f"HAND_{side}"))

    # Ultra-lean inner legs under full floor-length Victorian skirt + sculpted heeled Victorian ladies' boots!
    for side in ("L", "R"):
        hip, knee, ankle = joints[f"hip_{side}"], joints[f"knee_{side}"], joints[f"ankle_{side}"]
        body_parts.append((build_trouser_leg(f"Lady_Leg_{side}", hip, knee, ankle, 0.060, 0.046, 0.035, mats["Mat_Trousers"], col, n_sides=6), f"LEG_{side}"))
        for b_obj in build_victorian_boot(f"Lady_Boot_{side}", ankle.x, ankle.y, 0.24, 0.228, 0.047, 0.034, mats["Mat_Boots"], col):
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
# ARCHETYPE 3: Arch_Gentleman (~1.77m, Realistic 1:7.35 Victorian Gentleman!)
# -----------------------------------------------------------------------------
def build_arch_gentleman(mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> Dict:
    head_spec = HeadSpec(
        neck_z=1.458,
        head_center_z=1.630,
        head_rx=0.096,
        head_ry=0.107,
        head_rz=0.120,
        jaw_width=0.88,
        chin_taper=0.82,
        chin_drop=0.02,
        cheek_fullness=0.0085,
        brow_strength=0.0115,
        nose_len=0.041,
        nose_proj=0.0225,
        nose_width=0.0165,
        nose_upturn=0.0002,
        eye_sep=0.0330,
        eye_z_offset=0.005,
        eye_radius=0.0136,
        mouth_width=0.0285,
        mouth_z_offset=-0.067,
        smile_lift=0.0056,
        lip_fullness=0.0064,
        blush_strength=0.32,
        lip_rosiness=0.44,
        iris_rgb_inner=(0.28, 0.44, 0.56),
        iris_rgb_outer=(0.11, 0.20, 0.30),
        brow_thickness=0.0052,
        brow_arch=0.0036,
        brow_mat="Mat_Hair",
        jaw_squareness=0.72,
        stubble_tint=0.22,
        eyelid_rest_deg=18.5,
    )

    body_parts, landmarks = build_sculpted_head_and_face("Gent", head_spec, mats, col)
    body_parts.extend(build_hair_gentleman(head_spec, mats, col))

    scarf_parts, sc0, sc1, sc2 = build_draped_scarf(
        "Gent", neck_z=1.464, chest_y_front=-0.148, collar_rx=0.088, collar_ry=0.086,
        tail_x=-0.020, tail_top_z=1.438, tail_len=0.268, tail_width=0.070, mats=mats, col=col
    )
    body_parts.extend(scarf_parts)

    layout = RigLayout(
        hips_z=0.94, spine_z=1.10, chest_z=1.28, neck_z=1.458, head_z=1.515, head_top_z=1.758,
        jaw_pivot=landmarks["jaw_pivot"], jaw_tip=landmarks["chin"] + Vector((0.0, -0.011, 0.006)),
        eye_l=landmarks["eye_l"], eye_r=landmarks["eye_r"],
        shoulder_x=0.194, shoulder_z=1.384, arm_angle_deg=72.0,
        upper_arm_len=0.295, forearm_len=0.265, hand_len=0.108,
        hip_x=0.094, thigh_z=0.90, knee_z=0.48, ankle_z=0.115, foot_len=0.258,
        coat_start_z=0.99, coat_hem_z=0.44, coat_radius=0.228, scarf_pts=(sc0, sc1, sc2),
    )
    joints = compute_limb_joints(layout)

    # Tailored brocade Victorian waistcoat visible inside greatcoat lapel V-opening
    wc_rings = [
        (1.455, 0.086, 0.086, 0.084),
        (1.375, 0.166, 0.135, 0.120),
        (1.225, 0.170, 0.143, 0.122),
        (1.060, 0.156, 0.134, 0.116),
        (0.940, 0.162, 0.137, 0.120),
    ]
    def wc_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 16
        z, rx_c, ry_f, ry_b = wc_rings[v_i]
        return Vector((math.sin(a) * rx_c, -math.cos(a) * (ry_f if math.cos(a) >= 0.0 else ry_b), z))
    body_parts.append((build_lofted_shell("Gent_Waistcoat", wc_fn, 16, len(wc_rings), mats["Mat_Waistcoat"], col, subsurf=0, uv_scale=3.2), "TORSO"))

    # Tailored 1898 Ulster double-breasted greatcoat with structured waist & organic lower folds!
    coat_profile = [
        (1.464, 0.102, 0.100, 0.098, 0.60, 0.000),
        (1.444, 0.194, 0.138, 0.132, 0.50, 0.000),
        (1.408, 0.222, 0.152, 0.144, 0.42, 0.000),
        (1.310, 0.212, 0.158, 0.146, 0.32, 0.000),
        (1.150, 0.184, 0.152, 0.138, 0.13, 0.001),
        (1.020, 0.178, 0.150, 0.138, 0.04, 0.002),
        (0.860, 0.208, 0.174, 0.170, 0.08, 0.006),
        (0.650, 0.240, 0.202, 0.204, 0.18, 0.010),
        (0.440, 0.268, 0.228, 0.236, 0.26, 0.013),
    ]
    n_u_coat = 27
    def gent_coat_fn(u_i: int, v_i: int) -> Vector:
        z, rx_c, ry_f, ry_b, gap, pa = coat_profile[v_i]
        a = lerp(gap, 2.0 * math.pi - gap, u_i / (n_u_coat - 1))
        sa, ca = math.sin(a), math.cos(a)
        ry_use = ry_f if ca >= 0.0 else ry_b
        pleat = pa * (0.65 * math.sin(a * 7.0) + 0.35 * math.cos(a * 11.0))
        z_drop = -0.012 * (sa * sa) if v_i == 1 else (-0.016 * (sa * sa) if v_i == 2 else 0.0)
        return Vector((sa * (rx_c + pleat), -ca * (ry_use + pleat), z + z_drop))

    body_parts.append((build_thick_curved_panel("Gent_Greatcoat", gent_coat_fn, n_u_coat, len(coat_profile), 0.011, mats["Mat_Coat"], col, subsurf=0, uv_scale=2.2), "COAT"))

    # Structured 1898 Ulster folded turn-down coat collar hugging smoothly around scarf into notched lapels!
    def collar_fn(u_i: int, v_i: int) -> Vector:
        a = lerp(math.radians(52.0), math.radians(308.0), u_i / 18.0)
        sa, ca = math.sin(a), math.cos(a)
        # Folded turn-down profile: rises smoothly at neck, then rolls gently outward & down over shoulders!
        r_out, z_base = ((1.02, 1.460), (1.12, 1.474), (1.20, 1.468), (1.27, 1.452))[v_i]
        z_cur = z_base - 0.018 * max(0.0, ca)
        return Vector((sa * 0.106 * r_out, -ca * 0.102 * r_out + 0.008, z_cur))
    body_parts.append((build_thick_curved_panel("Gent_Collar", collar_fn, 19, 4, 0.007, mats["Mat_CoatSecondary"], col, subsurf=0, uv_scale=3.5), "TORSO"))

    # Real folded flat notched Victorian lapels hugging the coat chest cleanly (ZERO floating grey tubes!)
    lapel_rows = [
        # (z, x_inner_abs, x_outer_abs, y_inner, y_outer)
        (1.452, 0.066, 0.092, -0.094, -0.105),
        (1.418, 0.090, 0.130, -0.136, -0.132),
        (1.368, 0.086, 0.144, -0.152, -0.141),  # crisp tailored lapel peak/notch!
        (1.275, 0.064, 0.116, -0.160, -0.150),
        (1.148, 0.024, 0.044, -0.158, -0.154),  # tapers smoothly into top double-breasted button!
    ]
    for side, sx in (("L", +1.0), ("R", -1.0)):
        def make_lapel_fn(s_x: float):
            def lapel_fn(u_i: int, v_i: int) -> Vector:
                z, xi, xo, yi, yo = lapel_rows[v_i]
                tu = u_i / 2.0
                # Order left->right cleanly so outer face normals point consistently forward (-Y)
                px = s_x * lerp(xi, xo, tu if s_x > 0 else (1.0 - tu))
                py = lerp(yi, yo, tu if s_x > 0 else (1.0 - tu)) - 0.003 * math.sin(tu * math.pi)
                return Vector((px, py, z))
            return lapel_fn
        body_parts.append((
            build_thick_curved_panel(
                f"Gent_Lapel_{side}", make_lapel_fn(sx), 3, len(lapel_rows), 0.0075,
                mats["Mat_CoatSecondary"], col, subsurf=0, uv_scale=3.8,
                inward_dir_fn=lambda _p: Vector((0.0, 1.0, 0.0)),
            ),
            "TORSO",
        ))

    # Tailored hip welt pocket flaps on left & right of greatcoat!
    for side, sx in (("L", +1.0), ("R", -1.0)):
        def make_pkt_fn(s_x: float):
            def gpkt_fn(u_i: int, v_i: int) -> Vector:
                tu = u_i / 3.0
                ang = s_x * lerp(math.radians(36.0), math.radians(66.0), tu if s_x > 0 else (1.0 - tu))
                z = 0.895 if v_i == 0 else 0.858
                r_x = 0.214 if v_i == 0 else 0.220
                r_y = 0.180 if v_i == 0 else 0.186
                return Vector((math.sin(ang) * r_x, -math.cos(ang) * r_y, z))
            return gpkt_fn
        body_parts.append((build_thick_curved_panel(f"Gent_PocketFlap_{side}", make_pkt_fn(sx), 4, 2, 0.006, mats["Mat_CoatSecondary"], col, subsurf=0, uv_scale=4.0), "COAT"))

    # Double-breasted brass greatcoat buttons (6) + waistcoat buttons (3)
    bm_btn = bmesh.new()
    for bz, by in ((1.135, -0.158), (1.045, -0.156), (0.955, -0.165)):
        for sx in (-1.0, 1.0):
            bmesh.ops.create_icosphere(bm_btn, subdivisions=1, radius=0.0085, matrix=Matrix.Translation(Vector((sx * 0.044, by, bz))))
    for wz in (1.285, 1.225, 1.165):
        bmesh.ops.create_icosphere(bm_btn, subdivisions=1, radius=0.0055, matrix=Matrix.Translation(Vector((0.0, -0.145, wz))))
    body_parts.append((create_mesh_object("Gent_Buttons", bm_btn, mats["Mat_Brass"], col, subsurf=0, uv_scale=8.0), "TORSO"))

    for side, sx in (("L", +1.0), ("R", -1.0)):
        sh, el, wr = joints[f"shoulder_{side}"], joints[f"elbow_{side}"], joints[f"wrist_{side}"]
        body_parts.append((build_continuous_sleeve(f"Gent_Sleeve_{side}", sh, el, wr, 0.072, 0.055, 0.044, sx, mats["Mat_Coat"], col), f"ARM_{side}"))
        arm_dir = (wr - el).normalized()
        q_rot = Vector((0.0, 0.0, 1.0)).rotation_difference(arm_dir).to_matrix().to_4x4()
        cuff_center = wr - arm_dir * 0.028
        # Crisp flat tailored Victorian turn-back wool sleeve cuff (NOT a puffy donut!)
        def make_cuff_fn(cc: Vector, qr: Matrix):
            def cuff_fn(u_i: int, v_i: int) -> Vector:
                a = 2.0 * math.pi * u_i / 12
                z_off, rad = ((-0.026, 0.049), (0.000, 0.050), (0.024, 0.047))[v_i]
                return cc + (qr @ Vector((math.sin(a) * rad, -math.cos(a) * rad, z_off)))
            return cuff_fn
        body_parts.append((build_lofted_shell(f"Gent_Cuff_{side}", make_cuff_fn(cuff_center, q_rot), 12, 3, mats["Mat_CoatSecondary"], col, subsurf=0, uv_scale=3.5), f"ARM_{side}"))
        body_parts.append((build_mitten_with_thumb(f"Gent_Glove_{side}", wr, (joints[f"hand_tip_{side}"] - wr).normalized(), sx, 0.96, mats["Mat_Mittens"], col, is_glove=True), f"HAND_{side}"))

    for side in ("L", "R"):
        hip, knee, ankle = joints[f"hip_{side}"], joints[f"knee_{side}"], joints[f"ankle_{side}"]
        body_parts.append((build_trouser_leg(f"Gent_Trouser_{side}", hip, knee, ankle, 0.076, 0.060, 0.047, mats["Mat_Trousers"], col, n_sides=9), f"LEG_{side}"))
        for b_obj in build_victorian_boot(f"Gent_Boot_{side}", ankle.x, ankle.y, 0.31, 0.258, 0.057, 0.026, mats["Mat_Boots"], col):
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
    n_aw = 9
    def apron_fn(u_i: int, v_i: int) -> Vector:
        z, hw, yf, bx = apron_rows[v_i]
        u = (u_i / (n_aw - 1)) * 2.0 - 1.0
        max_ang = math.radians(62.0 if z < 1.06 else 40.0)
        ang = u * max_ang
        px = math.sin(ang) * (hw / max(0.2, math.sin(max_ang)))
        py = yf + (1.0 - math.cos(ang)) * (0.14 + bx * 0.5)
        return Vector((px, py, z))
    ap_main = build_thick_curved_panel("AP_Main", apron_fn, n_aw, len(apron_rows), 0.006, mats["Mat_Apron"], col, subsurf=0, uv_scale=2.5)

    def pkt_fn(u_i: int, v_i: int) -> Vector:
        u = (u_i / 4.0) * 2.0 - 1.0
        z = lerp(0.94, 0.80, v_i / 2.0)
        py = lerp(-0.205, -0.222, v_i / 2.0) + 0.010 * (u * u)
        return Vector((u * 0.072, py, z))
    ap_pkt = build_thick_curved_panel("AP_Pkt", pkt_fn, 5, 3, 0.0055, mats["Mat_Apron"], col, subsurf=0, uv_scale=3.0)

    bm_str = bmesh.new()
    build_tube_strand(bm_str, [Vector((-0.094, -0.168, 1.362)), Vector((-0.096, -0.055, 1.466)), Vector((0.000, +0.106, 1.474)), Vector((+0.096, -0.055, 1.466)), Vector((+0.094, -0.168, 1.362))], [(0.007, 0.004)] * 5, n_sides=5, uv_scale=3.5)
    waist_pts = [Vector((math.sin(2.0 * math.pi * (k % 16) / 16.0) * 0.194, -math.cos(2.0 * math.pi * (k % 16) / 16.0) * (0.168 if math.cos(2.0 * math.pi * (k % 16) / 16.0) >= 0.0 else 0.154), 1.038)) for k in range(17)]
    build_tube_strand(bm_str, waist_pts, [(0.006, 0.012)] * len(waist_pts), n_sides=5, cap_start=False, cap_end=False, uv_scale=3.5)
    ap_straps = create_mesh_object("AP_Straps", bm_str, mats["Mat_Apron"], col, subsurf=0, uv_scale=3.5, preserve_uvs=True)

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
# ARCHETYPE 4: Arch_Child (~1.24m, Realistic 1:5.85 Alpine Winter Child!)
# -----------------------------------------------------------------------------
def build_arch_child(mats: Dict[str, bpy.types.Material], col: bpy.types.Collection) -> Dict:
    head_spec = HeadSpec(
        neck_z=0.962,
        head_center_z=1.106,
        head_rx=0.091,
        head_ry=0.098,
        head_rz=0.105,
        jaw_width=0.84,
        chin_taper=0.78,
        chin_drop=-0.01,
        cheek_fullness=0.0142,
        brow_strength=0.0040,
        nose_len=0.029,
        nose_proj=0.0135,
        nose_width=0.0135,
        nose_upturn=0.0036,
        eye_sep=0.0305,
        eye_z_offset=-0.004,
        eye_radius=0.0134,
        mouth_width=0.0245,
        mouth_z_offset=-0.056,
        smile_lift=0.0068,
        lip_fullness=0.0070,
        blush_strength=0.52,
        lip_rosiness=0.60,
        iris_rgb_inner=(0.28, 0.54, 0.76),
        iris_rgb_outer=(0.12, 0.28, 0.46),
        brow_thickness=0.0036,
        brow_arch=0.0052,
        brow_mat="Mat_Hair",
        jaw_squareness=0.16,
        eyelid_rest_deg=18.5,
    )

    body_parts, landmarks = build_sculpted_head_and_face("Child", head_spec, mats, col)
    body_parts.extend(build_hair_child(head_spec, mats, col))

    scarf_parts, sc0, sc1, sc2 = build_draped_scarf(
        "Child", neck_z=0.970, chest_y_front=-0.136, collar_rx=0.082, collar_ry=0.080,
        tail_x=0.034, tail_top_z=0.956, tail_len=0.220, tail_width=0.064, mats=mats, col=col
    )
    body_parts.extend(scarf_parts)

    layout = RigLayout(
        hips_z=0.63, spine_z=0.73, chest_z=0.84, neck_z=0.962, head_z=1.005, head_top_z=1.220,
        jaw_pivot=landmarks["jaw_pivot"], jaw_tip=landmarks["chin"] + Vector((0.0, -0.010, 0.006)),
        eye_l=landmarks["eye_l"], eye_r=landmarks["eye_r"],
        shoulder_x=0.134, shoulder_z=0.886, arm_angle_deg=72.0,
        upper_arm_len=0.185, forearm_len=0.168, hand_len=0.082,
        hip_x=0.070, thigh_z=0.60, knee_z=0.33, ankle_z=0.09, foot_len=0.185,
        coat_start_z=0.68, coat_hem_z=0.36, coat_radius=0.195, scarf_pts=(sc0, sc1, sc2),
    )
    joints = compute_limb_joints(layout)

    # Organic dome-sloped wool duffle coat shoulder silhouette (ZERO squared boxy shelf corners!)
    child_profile = [
        (0.964, 0.074, 0.076, 0.076, 0.000),
        (0.950, 0.106, 0.094, 0.092, 0.000),
        (0.928, 0.130, 0.108, 0.105, 0.000),
        (0.896, 0.142, 0.118, 0.114, 0.000),
        (0.838, 0.148, 0.126, 0.119, 0.001),
        (0.720, 0.162, 0.142, 0.138, 0.005),
        (0.540, 0.194, 0.172, 0.170, 0.009),
        (0.365, 0.224, 0.198, 0.200, 0.012),
    ]
    def child_coat_fn(u_i: int, v_i: int) -> Vector:
        a = 2.0 * math.pi * u_i / 28
        sa, ca = math.sin(a), math.cos(a)
        z, rx_c, ry_f, ry_b, pa = child_profile[v_i]
        ry_use = ry_f if ca >= 0.0 else ry_b
        pleat = pa * (0.65 * math.sin(a * 7.0) + 0.35 * math.cos(a * 9.0))
        z_drop = -0.010 * (sa * sa) if v_i == 1 else (-0.016 * (sa * sa) if v_i == 2 else (-0.014 * (sa * sa) if v_i == 3 else 0.0))
        return Vector((sa * (rx_c + pleat), -ca * (ry_use + pleat), z + z_drop))

    body_parts.append((build_lofted_shell("Child_DuffleCoat", child_coat_fn, 28, len(child_profile), mats["Mat_Coat"], col, turn_under_bottom=0.024, subsurf=0, uv_scale=2.5), "COAT"))
    body_parts.append((build_fur_ring("Child_FurHem", Vector((0.0, 0.0, 0.365)), 0.229, 0.201, 0.025, mats["Mat_FurTrim"], col, n_u=22, n_v=7, puff_amp=0.0042), "COAT"))

    # Neat folded resting duffle hood draped organically on the child's UPPER BACK (ZERO shoulder poke!)
    bm_hood = bmesh.new()
    h_pts = [Vector((-0.070, +0.086, 0.920)), Vector((-0.090, +0.130, 0.888)), Vector((0.000, +0.168, 0.846)), Vector((+0.090, +0.130, 0.888)), Vector((+0.070, +0.086, 0.920))]
    build_tube_strand(bm_hood, h_pts, [(0.018, 0.016), (0.036, 0.030), (0.046, 0.036), (0.036, 0.030), (0.018, 0.016)], n_sides=8, uv_scale=3.0)
    body_parts.append((create_mesh_object("Child_Hood", bm_hood, mats["Mat_Coat"], col, subsurf=0, uv_scale=3.0, preserve_uvs=True), "TORSO"))

    bm_hf = bmesh.new()
    build_tube_strand(bm_hf, [p + Vector((0.0, 0.016, 0.009)) for p in h_pts], [(0.009, 0.009), (0.015, 0.015), (0.017, 0.017), (0.015, 0.015), (0.009, 0.009)], n_sides=6, uv_scale=4.0)
    body_parts.append((create_mesh_object("Child_HoodFur", bm_hf, mats["Mat_FurTrim"], col, subsurf=0, uv_scale=4.0, preserve_uvs=True), "TORSO"))

    # Authentic duffle-coat horn toggles with leather patch tabs & rope cord loops (NO floating toothpicks!)
    bm_tog = bmesh.new()
    for tz, ry_f in ((0.815, 0.130), (0.715, 0.146), (0.610, 0.164)):
        # Sculpted curved horn toggle
        build_tube_strand(bm_tog, [Vector((-0.022, -ry_f - 0.010, tz - 0.002)), Vector((0.0, -ry_f - 0.015, tz)), Vector((+0.022, -ry_f - 0.010, tz - 0.002))], [(0.0045, 0.0045), (0.0085, 0.0085), (0.0045, 0.0045)], n_sides=6)
        # Rope loop & stitched leather patch tabs anchoring left & right sides onto coat front!
        build_tube_strand(bm_tog, [Vector((-0.048, -ry_f - 0.001, tz)), Vector((0.0, -ry_f - 0.008, tz)), Vector((+0.048, -ry_f - 0.001, tz))], [(0.0035, 0.0035), (0.0035, 0.0035), (0.0035, 0.0035)], n_sides=4)
        for sx in (-1.0, 1.0):
            build_tube_strand(bm_tog, [Vector((sx * 0.044, -ry_f - 0.001, tz - 0.010)), Vector((sx * 0.044, -ry_f - 0.002, tz + 0.010))], [(0.004, 0.010), (0.004, 0.010)], n_sides=4)
    body_parts.append((create_mesh_object("Child_Toggles", bm_tog, mats["Mat_CoatSecondary"], col, subsurf=0, uv_scale=6.0), "COAT"))

    for side, sx in (("L", +1.0), ("R", -1.0)):
        sh, el, wr = joints[f"shoulder_{side}"], joints[f"elbow_{side}"], joints[f"wrist_{side}"]
        body_parts.append((build_continuous_sleeve(f"Child_Sleeve_{side}", sh, el, wr, 0.045, 0.040, 0.033, sx, mats["Mat_Coat"], col), f"ARM_{side}"))
        arm_dir = (wr - el).normalized()
        q_rot = Vector((0.0, 0.0, 1.0)).rotation_difference(arm_dir).to_matrix().to_4x4()
        body_parts.append((build_fur_ring(f"Child_WristCuff_{side}", wr - arm_dir * 0.014, 0.036, 0.036, 0.0135, mats["Mat_FurTrim"], col, n_u=14, n_v=6, puff_amp=0.0022, axis_rot=q_rot, z_scale=1.12), f"ARM_{side}"))
        body_parts.append((build_mitten_with_thumb(f"Child_Mitten_{side}", wr, (joints[f"hand_tip_{side}"] - wr).normalized(), sx, 0.80, mats["Mat_Mittens"], col, is_glove=False), f"HAND_{side}"))

    for side in ("L", "R"):
        hip, knee, ankle = joints[f"hip_{side}"], joints[f"knee_{side}"], joints[f"ankle_{side}"]
        body_parts.append((build_trouser_leg(f"Child_Leg_{side}", hip, knee, ankle, 0.053, 0.043, 0.035, mats["Mat_Trousers"], col, n_sides=7), f"LEG_{side}"))
        for b_obj in build_victorian_boot(f"Child_Boot_{side}", ankle.x, ankle.y, 0.25, 0.185, 0.048, 0.018, mats["Mat_Boots"], col, add_cuff_mat=mats["Mat_FurTrim"], cuff_radius_boost=1.30):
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
    pose_bone("Arch_Santa", "Jaw", +18, 0, 0)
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

    # Lady: Graceful walking promenade stride + CLOSED EYELID BLINK TEST (+44X = runtime 0.76 rad) + Scarf flutter!
    pose_bone("Arch_Lady", "Spine", 3, -6, 0)
    pose_bone("Arch_Lady", "Head", 4, 10, -4)
    pose_bone("Arch_Lady", "Eyelid_L", +44, 0, 0)
    pose_bone("Arch_Lady", "Eyelid_R", +44, 0, 0)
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
    pose_bone("Arch_Child", "Jaw", +15, 0, 0)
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
