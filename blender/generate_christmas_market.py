#!/usr/bin/env python3
"""
Wintermarkt 1898 — Standalone Headless Blender 5.2.2 LTS Scene & Asset Pipeline
================================================================================
Generates:
  - public/models/christmas_market.glb  (60m x 60m Alpine Christmas market square)
  - public/models/steam_train.glb       (0-4-0T locomotive + coal tender + passenger carriage)
  - public/models/track_spline.json     (Three.js Y-up closed narrow-gauge track spline)

Usage:
  blender --background --python blender/generate_christmas_market.py
  blender --background --python blender/generate_christmas_market.py -- --high-res

Coordinate Contract (glTF export_yup=True):
  Blender (bx, by, bz) -> Three.js (tx, ty, tz) = (bx, bz, -by)
  Three.js (tx, ty, tz) -> Blender (bx, by, bz) = (tx, -tz, ty)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector


# =============================================================================
# CLI & GLOBAL CONFIGURATION
# =============================================================================

def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Wintermarkt 1898 Blender Pipeline")
    parser.add_argument(
        "--high-res",
        action="store_true",
        help="Generate 2048px PBR textures & higher-sample Cycles AO bake",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1898,
        help="Deterministic random seed (default: 1898)",
    )
    return parser.parse_args(argv)


ARGS = parse_args()
BAKE_RES = 2048 if ARGS.high_res else 1024
DETAIL_RES = 1024 if ARGS.high_res else 512
AO_SAMPLES = 32 if ARGS.high_res else 28
RNG = random.Random(ARGS.seed)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "public" / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MARKET_GLB = OUT_DIR / "christmas_market.glb"
TRAIN_GLB = OUT_DIR / "steam_train.glb"
TRACK_JSON = OUT_DIR / "track_spline.json"

TRACK_GAUGE = 0.75
RAIL_HEIGHT = 0.16
STATION_POS = (12.5, RAIL_HEIGHT, 18.5)
WHEEL_RADIUS = 0.42
CRANK_RADIUS = 0.20

# Canonical stall placements in Three.js Y-up coordinates (tx, ty, tz)
STALL_SPECS = [
    ("Stall_1_Gluhwein", (-11.5, 0.0, -5.5), (0.0, 0.0, 0.0)),
    ("Stall_2_Glasblaeserei", (-7.5, 0.0, -12.5), (0.0, 0.0, 0.0)),
    ("Stall_3_WoodToys", (7.5, 0.0, -12.5), (0.0, 0.0, 0.0)),
    ("Stall_4_Bakery", (11.5, 0.0, -5.5), (0.0, 0.0, 0.0)),
    ("Stall_5_Lanterns", (-11.0, 0.0, 7.0), (0.0, 0.0, 0.0)),
    ("Stall_6_Winterbahn", (12.5, 0.0, 13.5), (12.5, 0.0, 18.5)),
]

FIRE_BASKET_POSITIONS = [
    (-6.2, 0.0, -2.6),
    (6.2, 0.0, -2.6),
    (-5.8, 0.0, 5.4),
    (6.0, 0.0, 8.2),
]

BRAZIER_STALL4_POS = (8.9, 0.0, -4.2)


# =============================================================================
# COORDINATE CONVERSION HELPERS
# =============================================================================

def to_blender(tx: float, ty: float, tz: float) -> Vector:
    """Convert Three.js Y-up (tx, ty, tz) to Blender Z-up (bx, by, bz)."""
    return Vector((float(tx), float(-tz), float(ty)))


def to_three(vec: Sequence[float]) -> tuple[float, float, float]:
    """Convert Blender Z-up (bx, by, bz) to Three.js Y-up (tx, ty, tz)."""
    return (float(vec[0]), float(vec[2]), float(-vec[1]))


def yaw_towards(tx: float, tz: float, target_x: float, target_z: float) -> float:
    """
    Yaw angle around vertical axis (+Z in Blender / +Y in Three.js) so that
    local forward (+Z Three.js / -Y Blender) points from (tx, tz) to (target_x, target_z).
    """
    return math.atan2(target_x - tx, target_z - tz)


# =============================================================================
# BLENDER SCENE & COLLECTION HELPERS
# =============================================================================

def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    if scene.world is None:
        world = bpy.data.worlds.new("WintermarktWorld")
        scene.world = world
    scene.world.light_settings.distance = 3.5


def get_collection(name: str, parent: bpy.types.Collection | None = None) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        target_parent = parent if parent is not None else bpy.context.scene.collection
        target_parent.children.link(col)
    return col


def link_obj(obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    if obj.name not in col.objects:
        col.objects.link(obj)
    return obj


def create_empty(
    name: str,
    location: Vector,
    col: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    display_size: float = 0.25,
) -> bpy.types.Object:
    empty = bpy.data.objects.new(name, None)
    empty.empty_display_type = "PLAIN_AXES"
    empty.empty_display_size = display_size
    empty.location = location
    empty.rotation_euler = Euler(rotation, "XYZ")
    if parent is not None:
        empty.parent = parent
    link_obj(empty, col)
    return empty


# =============================================================================
# BMESH GEOMETRY & UV HELPERS
# =============================================================================

def apply_box_uv(bm: bmesh.types.BMesh, scale: float = 1.0) -> None:
    """Triplanar / box projection UV mapping with uniform world-metric tiling."""
    uv_layer = bm.loops.layers.uv.verify()
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                u, v = co.x * scale, co.y * scale
            elif ax >= ay and ax >= az:
                u, v = co.y * scale, co.z * scale
            else:
                u, v = co.x * scale, co.z * scale
            loop[uv_layer].uv = (u, v)


def apply_face_unit_uv(face: bmesh.types.BMFace, uv_layer) -> None:
    """Map a quad face cleanly to [0, 1] x [0, 1] (ideal for frosted windows/signs)."""
    coords = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for i, loop in enumerate(face.loops):
        loop[uv_layer].uv = coords[i % 4]


def finalize_mesh(
    bm: bmesh.types.BMesh,
    name: str,
    materials: Sequence[bpy.types.Material] | bpy.types.Material | None = None,
    uv_scale: float = 0.5,
    smooth_angle_deg: float | None = 36.0,
    keep_existing_uv: bool = False,
) -> bpy.types.Mesh:
    """Recalculate normals, assign UVs, split sharp edges cleanly for Blender 5.2."""
    if len(bm.verts) > 0:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if not keep_existing_uv:
        apply_box_uv(bm, scale=uv_scale)
    else:
        bm.loops.layers.uv.verify()

    if smooth_angle_deg is not None and len(bm.edges) > 0:
        thresh = math.radians(smooth_angle_deg)
        for f in bm.faces:
            f.smooth = True
        sharp_edges = [
            e
            for e in bm.edges
            if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > thresh
        ]
        if sharp_edges:
            bmesh.ops.split_edges(bm, edges=sharp_edges)
    else:
        for f in bm.faces:
            f.smooth = False

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    if materials is not None:
        if isinstance(materials, bpy.types.Material):
            mesh.materials.append(materials)
        else:
            for m in materials:
                mesh.materials.append(m)
    return mesh


def create_mesh_object(
    name: str,
    bm: bmesh.types.BMesh,
    col: bpy.types.Collection,
    materials: Sequence[bpy.types.Material] | bpy.types.Material | None = None,
    location: Vector | tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent: bpy.types.Object | None = None,
    uv_scale: float = 0.5,
    smooth_angle_deg: float | None = 36.0,
    keep_existing_uv: bool = False,
) -> bpy.types.Object:
    mesh = finalize_mesh(
        bm,
        name=name,
        materials=materials,
        uv_scale=uv_scale,
        smooth_angle_deg=smooth_angle_deg,
        keep_existing_uv=keep_existing_uv,
    )
    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(location)
    obj.rotation_euler = Euler(rotation, "XYZ")
    if parent is not None:
        obj.parent = parent
    link_obj(obj, col)
    return obj


def bm_add_box(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mat_idx: int = 0,
    bevel: float = 0.0,
) -> list[bmesh.types.BMFace]:
    """Add an oriented box of full dimensions (sx, sy, sz) centered at center."""
    mat = (
        Matrix.Translation(Vector(center))
        @ Euler(rot, "XYZ").to_matrix().to_4x4()
        @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    )
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = res["verts"]
    faces = list({f for v in verts for f in v.link_faces})
    if bevel > 0.0:
        edges = list({e for f in faces for e in f.edges})
        bev = bmesh.ops.bevel(
            bm,
            geom=edges,
            offset=bevel,
            segments=1,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )
        faces = list(set(faces) | set(bev.get("faces", [])))
    for f in faces:
        if f.is_valid:
            f.material_index = mat_idx
    return [f for f in faces if f.is_valid]


def bm_add_bar(
    bm: bmesh.types.BMesh,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    width: float = 0.04,
    thickness: float = 0.04,
    mat_idx: int = 0,
) -> list[bmesh.types.BMFace]:
    """Add a solid rectangular strut connecting exact 3D endpoints p0 -> p1."""
    v0, v1 = Vector(p0), Vector(p1)
    d = v1 - v0
    length = d.length
    if length < 1e-6:
        return []
    z_axis = d / length
    ref = Vector((0.0, 0.0, 1.0)) if abs(z_axis.z) < 0.92 else Vector((1.0, 0.0, 0.0))
    x_axis = ref.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()
    rot_m = Matrix((
        (x_axis.x, y_axis.x, z_axis.x, 0.0),
        (x_axis.y, y_axis.y, z_axis.y, 0.0),
        (x_axis.z, y_axis.z, z_axis.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    mid = (v0 + v1) * 0.5
    mat = Matrix.Translation(mid) @ rot_m @ Matrix.Diagonal((width, thickness, length, 1.0))
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    faces = list({f for v in res["verts"] for f in v.link_faces})
    for f in faces:
        f.material_index = mat_idx
    return faces


def bm_add_cylinder(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    radius1: float,
    radius2: float,
    depth: float,
    segments: int = 16,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mat_idx: int = 0,
    cap_ends: bool = True,
    scale: tuple[float, float, float] | None = None,
) -> list[bmesh.types.BMFace]:
    if scale is not None:
        mat = (
            Matrix.Translation(Vector(center))
            @ Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))
            @ Euler(rot, "XYZ").to_matrix().to_4x4()
        )
    else:
        mat = Matrix.Translation(Vector(center)) @ Euler(rot, "XYZ").to_matrix().to_4x4()
    res = bmesh.ops.create_cone(
        bm,
        cap_ends=cap_ends,
        cap_tris=False,
        segments=segments,
        radius1=radius1,
        radius2=radius2,
        depth=depth,
        matrix=mat,
    )
    verts = res["verts"]
    faces = list({f for v in verts for f in v.link_faces})
    for f in faces:
        f.material_index = mat_idx
    return faces


def bm_add_sphere(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    radius: float,
    u_segs: int = 14,
    v_segs: int = 10,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    mat_idx: int = 0,
) -> list[bmesh.types.BMFace]:
    mat = Matrix.Translation(Vector(center)) @ Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))
    res = bmesh.ops.create_uvsphere(
        bm,
        u_segments=u_segs,
        v_segments=v_segs,
        radius=radius,
        matrix=mat,
    )
    verts = res["verts"]
    faces = list({f for v in verts for f in v.link_faces})
    for f in faces:
        f.material_index = mat_idx
    return faces


def bm_add_lathe(
    bm: bmesh.types.BMesh,
    profile_rz: Sequence[tuple[float, float]],
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    segments: int = 20,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mat_idx: int = 0,
    cap_bottom: bool = True,
    cap_top: bool = True,
) -> list[bmesh.types.BMFace]:
    """Revolve a 2D (radius, z) profile around local Z."""
    xform = Matrix.Translation(Vector(center)) @ Euler(rot, "XYZ").to_matrix().to_4x4()
    rings: list[list[bmesh.types.BMVert]] = []
    for r, z in profile_rz:
        ring = []
        rr = max(r, 1e-4)
        for i in range(segments):
            ang = 2.0 * math.pi * i / segments
            p = xform @ Vector((rr * math.cos(ang), rr * math.sin(ang), z))
            ring.append(bm.verts.new(p))
        rings.append(ring)

    faces: list[bmesh.types.BMFace] = []
    for j in range(len(rings) - 1):
        r0, r1 = rings[j], rings[j + 1]
        for i in range(segments):
            ni = (i + 1) % segments
            f = bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
            f.material_index = mat_idx
            faces.append(f)

    if cap_bottom and profile_rz[0][0] > 1e-4:
        f = bm.faces.new(list(reversed(rings[0])))
        f.material_index = mat_idx
        faces.append(f)
    if cap_top and profile_rz[-1][0] > 1e-4:
        f = bm.faces.new(rings[-1])
        f.material_index = mat_idx
        faces.append(f)
    return faces


def bm_add_tube_along_points(
    bm: bmesh.types.BMesh,
    pts: Sequence[Vector],
    radius: float | Sequence[float],
    segments: int = 8,
    closed: bool = False,
    mat_idx: int = 0,
    cap_ends: bool = True,
) -> list[bmesh.types.BMFace]:
    """Sweep a circular cross-section cleanly along a 3D polyline."""
    n = len(pts)
    if n < 2:
        return []
    radii = [radius] * n if isinstance(radius, (int, float)) else list(radius)
    rings: list[list[bmesh.types.BMVert]] = []

    up_ref = Vector((0.0, 0.0, 1.0))
    for i in range(n):
        if closed:
            t = (pts[(i + 1) % n] - pts[(i - 1) % n]).normalized()
        elif i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == n - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        if t.length < 1e-6:
            t = Vector((1.0, 0.0, 0.0))
        ref = up_ref if abs(t.dot(up_ref)) < 0.95 else Vector((1.0, 0.0, 0.0))
        side = t.cross(ref).normalized()
        up = side.cross(t).normalized()
        r = radii[i]
        ring = []
        for s in range(segments):
            ang = 2.0 * math.pi * s / segments
            offset = (side * math.cos(ang) + up * math.sin(ang)) * r
            ring.append(bm.verts.new(pts[i] + offset))
        rings.append(ring)

    faces: list[bmesh.types.BMFace] = []
    pair_count = n if closed else n - 1
    for i in range(pair_count):
        r0 = rings[i]
        r1 = rings[(i + 1) % n]
        for s in range(segments):
            ns = (s + 1) % segments
            f = bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
            f.material_index = mat_idx
            faces.append(f)

    if cap_ends and not closed:
        f0 = bm.faces.new(list(reversed(rings[0])))
        f0.material_index = mat_idx
        f1 = bm.faces.new(rings[-1])
        f1.material_index = mat_idx
        faces.extend([f0, f1])
    return faces


def bm_add_extruded_profile(
    bm: bmesh.types.BMesh,
    pts: Sequence[Vector],
    tangents: Sequence[Vector],
    profile_2d: Sequence[tuple[float, float]],
    closed: bool = True,
    mat_idx: int = 0,
    uv_scale_u: float = 1.0,
    uv_scale_v: float = 1.0,
) -> list[bmesh.types.BMFace]:
    """
    Sweep a 2D profile [(right_offset, z_offset), ...] along a horizontal 3D curve.
    right_offset is perpendicular to tangent in Blender XY plane; z_offset is Blender +Z.
    """
    uv_layer = bm.loops.layers.uv.verify()
    n_pts = len(pts)
    n_prof = len(profile_2d)
    rings: list[list[bmesh.types.BMVert]] = []
    arc_s = [0.0] * n_pts
    for i in range(1, n_pts):
        arc_s[i] = arc_s[i - 1] + (pts[i] - pts[i - 1]).length

    for i in range(n_pts):
        t = Vector((tangents[i].x, tangents[i].y, 0.0)).normalized()
        right = Vector((t.y, -t.x, 0.0))  # perpendicular in XY
        ring = []
        for ox, oz in profile_2d:
            p = pts[i] + right * ox + Vector((0.0, 0.0, oz))
            ring.append(bm.verts.new(p))
        rings.append(ring)

    prof_s = [0.0]
    for k in range(1, n_prof):
        dx = profile_2d[k][0] - profile_2d[k - 1][0]
        dz = profile_2d[k][1] - profile_2d[k - 1][1]
        prof_s.append(prof_s[-1] + math.hypot(dx, dz))
    prof_total = max(prof_s[-1], 1e-4)

    faces: list[bmesh.types.BMFace] = []
    loop_count = n_pts if closed else n_pts - 1
    total_len = arc_s[-1] + ((pts[0] - pts[-1]).length if closed else 0.0)
    for i in range(loop_count):
        ni = (i + 1) % n_pts
        s0 = arc_s[i]
        s1 = total_len if (closed and i == n_pts - 1) else arc_s[ni]
        r0, r1 = rings[i], rings[ni]
        for k in range(n_prof):
            nk = (k + 1) % n_prof
            try:
                f = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
            except ValueError:
                continue
            f.material_index = mat_idx
            v0 = (prof_s[k] / prof_total) * uv_scale_v
            v1 = ((prof_s[nk] if nk > k else prof_total) / prof_total) * uv_scale_v
            u0 = s0 * uv_scale_u
            u1 = s1 * uv_scale_u
            uvs = [(u0, v0), (u0, v1), (u1, v1), (u1, v0)]
            for idx, lp in enumerate(f.loops):
                lp[uv_layer].uv = uvs[idx]
            faces.append(f)
    return faces


def bm_add_snowdrift_bank(
    bm: bmesh.types.BMesh,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    width: float = 0.65,
    height: float = 0.34,
    outward_dir: tuple[float, float] = (0.0, -1.0),
    segments: int = 10,
    seed: int = 1,
    mat_idx: int = 0,
) -> list[bmesh.types.BMFace]:
    """
    Sculpt an organic, smoothly rounded wind-drifted snow pillow bank nestled along a wall/plinth
    segment p0 -> p1, extending outward along outward_dir and tucking beneath z = -0.06m so there
    is never a harsh CG box intersection or floating gap.
    """
    v0, v1 = Vector(p0), Vector(p1)
    out = Vector((outward_dir[0], outward_dir[1], 0.0))
    if out.length < 1e-6:
        return []
    out.normalize()

    # Cross-section profile (out_frac, z_frac) forming a closed softly pillowed drift cushion
    prof = [
        (-0.08, -0.06),
        (-0.04, 0.88),
        (0.24, 1.00),
        (0.56, 0.58),
        (0.84, 0.16),
        (1.02, -0.06),
    ]
    n_p = len(prof)
    rings: list[list[bmesh.types.BMVert]] = []
    for i in range(segments + 1):
        u = i / segments
        base = v0.lerp(v1, u)
        # Taper softly at ends into rounded pillow toes
        end_env = 0.18 + 0.82 * (math.sin(math.pi * u) ** 0.44)
        h_mod = 1.0 + 0.18 * math.sin(u * 9.2 + seed * 1.3) + 0.09 * math.cos(u * 17.5 - seed * 0.7)
        w_mod = 1.0 + 0.15 * math.cos(u * 7.4 + seed * 0.9)
        loc_h = max(0.06, height * end_env * h_mod)
        loc_w = max(0.14, width * (0.45 + 0.55 * end_env) * w_mod)
        ring: list[bmesh.types.BMVert] = []
        for of, zf in prof:
            z_off = zf if zf < 0.0 else zf * loc_h
            pt = base + out * (of * loc_w) + Vector((0.0, 0.0, z_off))
            ring.append(bm.verts.new(pt))
        rings.append(ring)

    faces: list[bmesh.types.BMFace] = []
    for i in range(segments):
        r0, r1 = rings[i], rings[i + 1]
        for k in range(n_p):
            nk = (k + 1) % n_p
            try:
                f = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
                f.material_index = mat_idx
                faces.append(f)
            except ValueError:
                pass
    for cap in (list(reversed(rings[0])), rings[-1]):
        try:
            f = bm.faces.new(cap)
            f.material_index = mat_idx
            faces.append(f)
        except ValueError:
            pass
    return faces


def bm_add_snowdrift_mound(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    rx: float,
    ry: float,
    rz: float,
    u_segs: int = 12,
    v_segs: int = 6,
    seed: int = 1,
    mat_idx: int = 0,
) -> list[bmesh.types.BMFace]:
    """Sculpt an organic wind-drifted snow pillow mound tucked cleanly into the ground."""
    cx, cy, cz = center
    top_v = bm.verts.new(Vector((cx, cy, cz + rz)))
    rings: list[list[bmesh.types.BMVert]] = []
    for vi in range(1, v_segs + 1):
        phi = (vi / v_segs) * (math.pi * 0.56)
        sin_p = math.sin(phi)
        cos_p = math.cos(phi)
        ring: list[bmesh.types.BMVert] = []
        for ui in range(u_segs):
            ang = 2.0 * math.pi * ui / u_segs
            wobble = 1.0 + 0.14 * math.sin(ang * 2.0 + seed * 1.1) + 0.08 * math.cos(ang * 3.0 - seed * 0.8)
            x = cx + rx * sin_p * math.cos(ang) * wobble
            y = cy + ry * sin_p * math.sin(ang) * wobble
            z = cz + rz * cos_p - (0.04 if vi == v_segs else 0.0)
            ring.append(bm.verts.new(Vector((x, y, z))))
        rings.append(ring)

    faces: list[bmesh.types.BMFace] = []
    # Top cap fan
    first = rings[0]
    for ui in range(u_segs):
        nu = (ui + 1) % u_segs
        f = bm.faces.new((top_v, first[ui], first[nu]))
        f.material_index = mat_idx
        faces.append(f)
    # Quads down to buried rim
    for vi in range(len(rings) - 1):
        r0, r1 = rings[vi], rings[vi + 1]
        for ui in range(u_segs):
            nu = (ui + 1) % u_segs
            f = bm.faces.new((r0[ui], r1[ui], r1[nu], r0[nu]))
            f.material_index = mat_idx
            faces.append(f)
    # Close base
    try:
        bf = bm.faces.new(list(reversed(rings[-1])))
        bf.material_index = mat_idx
        faces.append(bf)
    except ValueError:
        pass
    return faces


def bm_add_snow_blanket_slope(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    width: float,
    slope_len: float,
    thickness: float = 0.21,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    eave_dir: float = -1.0,
    nx: int = 14,
    ny: int = 5,
    seed: int = 1,
    mat_idx: int = 0,
) -> list[bmesh.types.BMFace]:
    """
    Build a thick, pillowy overhanging roof snow blanket with softly rolled C-curve scalloped
    cornice eaves (no harsh boxy cut edges!) and gentle rounded verge rollovers on the sides.
    eave_dir = -1.0 places the drooping rolled snow cornice at local y = -slope_len/2;
    eave_dir = +1.0 places it at local y = +slope_len/2.
    """
    xf = Matrix.Translation(Vector(center)) @ Euler(rot, "XYZ").to_matrix().to_4x4()
    hw = width * 0.5
    hl = slope_len * 0.5

    top_grid: list[list[bmesh.types.BMVert]] = []
    bot_grid: list[list[bmesh.types.BMVert]] = []
    eave_lip_row: list[bmesh.types.BMVert] = []
    eave_j = 0 if eave_dir < 0.0 else ny

    for j in range(ny + 1):
        vy = j / ny  # 0 -> -hl, 1 -> +hl
        dist_eave = vy if eave_dir < 0.0 else (1.0 - vy)  # 0 at eave, 1 at ridge
        eave_zone = max(0.0, 1.0 - dist_eave / 0.34)
        eave_curve = eave_zone * eave_zone
        top_row: list[bmesh.types.BMVert] = []
        bot_row: list[bmesh.types.BMVert] = []
        for i in range(nx + 1):
            ux = i / nx
            x = -hw + width * ux
            # Scalloped wind-sculpted eave projection & organic pillow thickness
            scallop = 0.5 + 0.5 * math.sin(ux * math.pi * 7.0 + seed * 1.4) * math.cos(ux * math.pi * 3.0 - seed * 0.6)
            drift = 0.14 * math.sin(ux * 11.0 + vy * 5.0 + seed) + 0.08 * math.cos(ux * 19.0 - vy * 8.0 + seed * 1.7)
            edge_x = math.sin(math.pi * ux) ** 0.34
            # Taper cornice overhang gently to zero at gable side verges so corners stay plump & rounded (no spiky flaps!)
            corner_soft = math.sin(math.pi * ux) ** 0.55
            ridge_soft = 0.78 + 0.22 * (math.sin(math.pi * vy) ** 0.32)
            # Soft rounded droop along gable side verges (ux near 0 or 1)
            verge_drop = -0.028 * ((1.0 - edge_x) ** 1.4)

            y_over = eave_dir * eave_curve * corner_soft * (0.075 + 0.105 * scallop)
            y = -hl + slope_len * vy + y_over

            # Droop the scalloped snow cornice smoothly downward past the shingle eave
            z_droop = -eave_curve * (0.045 + 0.070 * scallop * corner_soft) + verge_drop
            t_local = thickness * (0.68 + 0.32 * edge_x) * ridge_soft * (1.0 + drift) + eave_curve * corner_soft * (0.045 * scallop)

            if j == eave_j:
                # Top rolls down toward cornice crest, underside tucks cleanly back under shingle eave
                p_top = xf @ Vector((x, y - eave_dir * 0.018, z_droop + t_local * 0.90))
                p_lip = xf @ Vector((x, y + eave_dir * (0.042 + 0.026 * scallop) * (0.35 + 0.65 * corner_soft), z_droop + t_local * 0.42 - 0.018))
                p_bot = xf @ Vector((x, y - eave_dir * (0.055 + 0.020 * scallop), z_droop - 0.022))
                top_row.append(bm.verts.new(p_top))
                eave_lip_row.append(bm.verts.new(p_lip))
                bot_row.append(bm.verts.new(p_bot))
            else:
                p_top = xf @ Vector((x, y, z_droop + t_local))
                p_bot = xf @ Vector((x, y, z_droop - 0.015))
                top_row.append(bm.verts.new(p_top))
                bot_row.append(bm.verts.new(p_bot))
        top_grid.append(top_row)
        bot_grid.append(bot_row)

    faces: list[bmesh.types.BMFace] = []
    # Top pillow surface & underside
    for j in range(ny):
        for i in range(nx):
            ft = bm.faces.new((top_grid[j][i], top_grid[j][i + 1], top_grid[j + 1][i + 1], top_grid[j + 1][i]))
            ft.material_index = mat_idx
            faces.append(ft)
            fb = bm.faces.new((bot_grid[j][i], bot_grid[j + 1][i], bot_grid[j + 1][i + 1], bot_grid[j][i + 1]))
            fb.material_index = mat_idx
            faces.append(fb)

    # Stitch front & back rims (rolled 2-band curved snow cornice on the eave edge!)
    for i in range(nx):
        for j, rev in ((0, False), (ny, True)):
            if j == eave_j:
                q_up = (
                    (eave_lip_row[i], eave_lip_row[i + 1], top_grid[j][i + 1], top_grid[j][i])
                    if not rev
                    else (top_grid[j][i], top_grid[j][i + 1], eave_lip_row[i + 1], eave_lip_row[i])
                )
                q_lo = (
                    (bot_grid[j][i], bot_grid[j][i + 1], eave_lip_row[i + 1], eave_lip_row[i])
                    if not rev
                    else (eave_lip_row[i], eave_lip_row[i + 1], bot_grid[j][i + 1], bot_grid[j][i])
                )
                for quad in (q_up, q_lo):
                    f = bm.faces.new(quad)
                    f.material_index = mat_idx
                    faces.append(f)
            else:
                quad = (
                    (bot_grid[j][i], bot_grid[j][i + 1], top_grid[j][i + 1], top_grid[j][i])
                    if not rev
                    else (top_grid[j][i], top_grid[j][i + 1], bot_grid[j][i + 1], bot_grid[j][i])
                )
                f = bm.faces.new(quad)
                f.material_index = mat_idx
                faces.append(f)
    # Stitch left & right gable verge sides cleanly (including rolled eave end-cap triangle!)
    for j in range(ny):
        for i, rev in ((0, True), (nx, False)):
            quad = (
                (bot_grid[j][i], bot_grid[j + 1][i], top_grid[j + 1][i], top_grid[j][i])
                if not rev
                else (top_grid[j][i], top_grid[j + 1][i], bot_grid[j + 1][i], bot_grid[j][i])
            )
            f = bm.faces.new(quad)
            f.material_index = mat_idx
            faces.append(f)
    for i_end, flip_end in ((0, eave_dir > 0.0), (nx, eave_dir < 0.0)):
        tri = (
            (bot_grid[eave_j][i_end], top_grid[eave_j][i_end], eave_lip_row[i_end])
            if not flip_end
            else (bot_grid[eave_j][i_end], eave_lip_row[i_end], top_grid[eave_j][i_end])
        )
        fe = bm.faces.new(tri)
        fe.material_index = mat_idx
        faces.append(fe)
    return faces


def bm_add_rivet_stud(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    radius: float = 0.012,
    mat_idx: int = 0,
) -> None:
    """Ultra-lean 8-triangle domed octahedral rivet stud (5x leaner than UV spheres for small bolts/rivets)."""
    cx, cy, cz = center
    r = radius
    v_xp = bm.verts.new(Vector((cx + r, cy, cz)))
    v_xm = bm.verts.new(Vector((cx - r, cy, cz)))
    v_yp = bm.verts.new(Vector((cx, cy + r, cz)))
    v_ym = bm.verts.new(Vector((cx, cy - r, cz)))
    v_zp = bm.verts.new(Vector((cx, cy, cz + r)))
    v_zm = bm.verts.new(Vector((cx, cy, cz - r)))
    for tri in (
        (v_xp, v_yp, v_zp), (v_yp, v_xm, v_zp), (v_xm, v_ym, v_zp), (v_ym, v_xp, v_zp),
        (v_yp, v_xp, v_zm), (v_xm, v_yp, v_zm), (v_ym, v_xm, v_zm), (v_xp, v_ym, v_zm),
    ):
        f = bm.faces.new(tri)
        f.material_index = mat_idx


def bm_add_aframe_chalkboard(
    bm: bmesh.types.BMesh,
    uv_layer,
    center: tuple[float, float, float],
    yaw: float = 0.0,
    mat_wood: int = 0,
    mat_dark: int = 1,
    mat_chalk: int = 2,
    mat_brass: int = 3,
    mat_iron: int = 4,
    mat_snow: int | None = None,
) -> list[bmesh.types.BMFace]:
    """
    Build a detailed hinged 1898 wooden A-frame chalkboard menu easel with BOTH front (-Y local)
    and rear (+Y local) slate faces mapped to exact [0, 1] x [0, 1] CanvasTexture (flipY=True) UVs!
    Returns the list of chalkboard slate faces so callers can protect their UVs from box-UV overwrites.
    """
    cx, cy, cz = center
    xf = Matrix.Translation(Vector((cx, cy, cz))) @ Euler((0.0, 0.0, yaw), "XYZ").to_matrix().to_4x4()

    board_w = 0.70
    board_h = 1.08
    slate_w = 0.56
    slate_h = 0.84
    tilt = 0.19  # ~11 deg outward splay per leaf
    top_z = 1.08
    chalk_faces: list[bmesh.types.BMFace] = []

    def add_local_box(loc: Vector, size: tuple[float, float, float], rx: float, mat_i: int) -> None:
        m = xf @ Matrix.Translation(loc) @ Euler((rx, 0.0, 0.0), "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
        res = bmesh.ops.create_cube(bm, size=1.0, matrix=m)
        for f in {fc for v in res["verts"] for fc in v.link_faces}:
            f.material_index = mat_i

    # Build both hinged leaves: side=-1 faces front (-Y local -> visitors), side=+1 faces rear (+Y local)
    for side in (-1.0, 1.0):
        # Hinge pivot sits at (0, 0, top_z); leaf extends downward to ground with leg extensions
        rx = side * tilt  # side=-1 -> -0.19 tilts bottom toward -Y; side=+1 -> +0.19 tilts bottom toward +Y
        rot_leaf = Euler((rx, 0.0, 0.0), "XYZ").to_matrix().to_4x4()
        leaf_xf = xf @ Matrix.Translation(Vector((0.0, 0.0, top_z))) @ rot_leaf

        # Wooden outer mortised stiles (left & right legs extending 0.14m below frame to ground)
        for sx in (-1.0, 1.0):
            m_leg = leaf_xf @ Matrix.Translation(Vector((sx * (board_w * 0.5 - 0.035), side * 0.022, -board_h * 0.5))) @ Matrix.Diagonal((0.068, 0.044, board_h, 1.0))
            res_l = bmesh.ops.create_cube(bm, size=1.0, matrix=m_leg)
            for f in {fc for v in res_l["verts"] for fc in v.link_faces}:
                f.material_index = mat_dark

        # Top & bottom cross-rails + recessed spruce backing board
        for rz_loc, rh in [(-0.045, 0.072), (-0.915, 0.075)]:
            m_r = leaf_xf @ Matrix.Translation(Vector((0.0, side * 0.022, rz_loc))) @ Matrix.Diagonal((board_w - 0.04, 0.044, rh, 1.0))
            res_r = bmesh.ops.create_cube(bm, size=1.0, matrix=m_r)
            for f in {fc for v in res_r["verts"] for fc in v.link_faces}:
                f.material_index = mat_dark

        m_back = leaf_xf @ Matrix.Translation(Vector((0.0, side * 0.014, -0.48))) @ Matrix.Diagonal((slate_w + 0.02, 0.018, slate_h + 0.02, 1.0))
        res_b = bmesh.ops.create_cube(bm, size=1.0, matrix=m_back)
        for f in {fc for v in res_b["verts"] for fc in v.link_faces}:
            f.material_index = mat_wood

        # Closed 3D Manifold Slate Slab (0.012m thick, outer face at side * 0.050 -> proud of frame & backing!)
        # Being a closed manifold solid guarantees `recalc_face_normals` ALWAYS points the front face strictly OUTWARD
        # (zero backface culling in WebGPU FrontSide!). Exact [0,1]x[0,1] CanvasTexture (flipY=True) UVs on outward face!
        hw_s = slate_w * 0.5
        z_bot = -0.48 - slate_h * 0.5
        z_top = -0.48 + slate_h * 0.5
        y_out = side * 0.050
        y_in = side * 0.038

        if side < 0.0:
            # Front (-Y local): viewer facing +Y sees -X on left, +X on right; CCW outward face = -Y
            o_bl = bm.verts.new(leaf_xf @ Vector((-hw_s, y_out, z_bot)))
            o_br = bm.verts.new(leaf_xf @ Vector((hw_s, y_out, z_bot)))
            o_tr = bm.verts.new(leaf_xf @ Vector((hw_s, y_out, z_top)))
            o_tl = bm.verts.new(leaf_xf @ Vector((-hw_s, y_out, z_top)))
            i_bl = bm.verts.new(leaf_xf @ Vector((-hw_s, y_in, z_bot)))
            i_br = bm.verts.new(leaf_xf @ Vector((hw_s, y_in, z_bot)))
            i_tr = bm.verts.new(leaf_xf @ Vector((hw_s, y_in, z_top)))
            i_tl = bm.verts.new(leaf_xf @ Vector((-hw_s, y_in, z_top)))
        else:
            # Rear (+Y local): viewer facing -Y sees +X on left, -X on right; CCW outward face = +Y
            o_bl = bm.verts.new(leaf_xf @ Vector((hw_s, y_out, z_bot)))
            o_br = bm.verts.new(leaf_xf @ Vector((-hw_s, y_out, z_bot)))
            o_tr = bm.verts.new(leaf_xf @ Vector((-hw_s, y_out, z_top)))
            o_tl = bm.verts.new(leaf_xf @ Vector((hw_s, y_out, z_top)))
            i_bl = bm.verts.new(leaf_xf @ Vector((hw_s, y_in, z_bot)))
            i_br = bm.verts.new(leaf_xf @ Vector((-hw_s, y_in, z_bot)))
            i_tr = bm.verts.new(leaf_xf @ Vector((-hw_s, y_in, z_top)))
            i_tl = bm.verts.new(leaf_xf @ Vector((hw_s, y_in, z_top)))

        f_front = bm.faces.new((o_bl, o_br, o_tr, o_tl))
        f_back = bm.faces.new((i_tl, i_tr, i_br, i_bl))
        f_s0 = bm.faces.new((o_bl, i_bl, i_br, o_br))
        f_s1 = bm.faces.new((o_br, i_br, i_tr, o_tr))
        f_s2 = bm.faces.new((o_tr, i_tr, i_tl, o_tl))
        f_s3 = bm.faces.new((o_tl, i_tl, i_bl, o_bl))
        slab_faces = [f_front, f_back, f_s0, f_s1, f_s2, f_s3]
        for sf in slab_faces:
            sf.material_index = mat_chalk
        # Blender UV v -> glTF (1 - v); CanvasTexture (flipY=True) puts canvas top at glTF v=1 -> Blender v=0!
        cb_uvs = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]
        for li, lp in enumerate(f_front.loops):
            lp[uv_layer].uv = cb_uvs[li]
        # Map thin 1.2cm slate edges & hidden back face to clean dark slate corner UV (no stretched chalk text!)
        for sf in slab_faces[1:]:
            for lp in sf.loops:
                lp[uv_layer].uv = (0.08, 0.08)
        chalk_faces.extend(slab_faces)

    # Top brass hinges & side forged-iron folding spreader chain links
    for hx in (-0.24, 0.24):
        add_local_box(Vector((hx, 0.0, top_z + 0.01)), (0.065, 0.055, 0.025), 0.0, mat_brass)
    for sx in (-1.0, 1.0):
        p0 = xf @ Vector((sx * (board_w * 0.5 - 0.02), -0.14, 0.36))
        p1 = xf @ Vector((sx * (board_w * 0.5 - 0.02), 0.14, 0.36))
        bm_add_bar(bm, (p0.x, p0.y, p0.z), (p1.x, p1.y, p1.z), width=0.012, thickness=0.012, mat_idx=mat_iron)

    # Optional subtle rounded snow cap resting atop the wooden hinge ridge
    if mat_snow is not None:
        add_local_box(Vector((0.0, 0.0, top_z + 0.035)), (board_w - 0.04, 0.09, 0.04), 0.0, mat_snow)

    return chalk_faces


def bm_add_icicle_cluster(
    bm: bmesh.types.BMesh,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    num_clusters: int = 8,
    seed: int = 1,
    mat_idx: int = 0,
    min_len: float = 0.14,
    max_len: float = 0.44,
    max_rad: float = 0.022,
) -> list[bmesh.types.BMFace]:
    """
    Generate natural clusters of slender, tapering translucent crystalline hanging icicles
    along line p0 -> p1. Uses crisp 4-sided 2-ring melt-tapered crystal spears (12 tris/spear)
    for photorealistic silhouette variety at 3x lower triangle cost!
    """
    rng = random.Random(seed)
    v0, v1 = Vector(p0), Vector(p1)
    span = (v1 - v0).length
    if span < 0.1 or num_clusters <= 0:
        return []
    tangent = (v1 - v0) / span
    faces: list[bmesh.types.BMFace] = []

    for ci in range(num_clusters):
        u_base = (ci + 0.5) / num_clusters + rng.uniform(-0.28, 0.28) / num_clusters
        u_base = max(0.03, min(0.97, u_base))
        c_pos = v0.lerp(v1, u_base)
        n_spears = rng.choice([2, 2, 3])
        hero_len = rng.uniform(min_len + (max_len - min_len) * 0.38, max_len)

        for si in range(n_spears):
            if si == 0:
                offset = 0.0
                ic_len = hero_len
                ic_r = rng.uniform(max_rad * 0.68, max_rad)
            else:
                side = -1.0 if si == 1 else 1.0
                offset = side * rng.uniform(0.032, 0.078)
                ic_len = hero_len * rng.uniform(0.35, 0.72)
                ic_r = max_rad * rng.uniform(0.42, 0.68)

            pos = c_pos + tangent * offset
            # Slender crystalline 2-ring tapered icicle (broad frozen collar -> pinched waist -> needle tip)
            ang0 = rng.uniform(0.0, math.pi * 0.5)
            r_top = []
            r_mid = []
            for k in range(4):
                a = ang0 + k * (math.pi * 0.5)
                ca, sa = math.cos(a), math.sin(a)
                r_top.append(bm.verts.new(Vector((pos.x + ic_r * ca, pos.y + ic_r * sa, pos.z + 0.022))))
                r_mid.append(bm.verts.new(Vector((pos.x + ic_r * 0.44 * ca, pos.y + ic_r * 0.44 * sa, pos.z - ic_len * 0.36))))
            v_tip = bm.verts.new(Vector((pos.x, pos.y, pos.z - ic_len)))
            for k in range(4):
                nk = (k + 1) % 4
                f0 = bm.faces.new((r_top[k], r_mid[k], r_mid[nk], r_top[nk]))
                f0.material_index = mat_idx
                f1 = bm.faces.new((r_mid[k], v_tip, r_mid[nk]))
                f1.material_index = mat_idx
                faces.extend((f0, f1))
    return faces


def bm_add_pine_wreath(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    radius: float = 0.30,
    tube_r: float = 0.068,
    facing: str = "-Y",
    seed: int = 1,
    mat_needles: int = 0,
    mat_bow: int = 1,
    mat_gold: int | None = None,
    mat_bulb: int | None = None,
) -> None:
    """
    Build a lush, feathered evergreen pine wreath with overlapping swept needle sprig tufts
    (zero blocky spheres!), a sculpted crimson velvet double-loop bow with notched tails,
    and delicate golden berries / warm fairy pips (~420 tris vs 1,520 tris previously!).
    facing: '-Y' (front chalet / smokebox), '+Y' (rear), '+X' (right gable), '-X' (left gable).
    """
    rng = random.Random(seed)
    c = Vector(center)
    if facing == "-Y":
        n_dir = Vector((0.0, -1.0, 0.0))
        u_dir = Vector((1.0, 0.0, 0.0))
        v_dir = Vector((0.0, 0.0, 1.0))
        bow_yaw = 0.0
    elif facing == "+Y":
        n_dir = Vector((0.0, 1.0, 0.0))
        u_dir = Vector((-1.0, 0.0, 0.0))
        v_dir = Vector((0.0, 0.0, 1.0))
        bow_yaw = math.pi
    elif facing == "+X":
        n_dir = Vector((1.0, 0.0, 0.0))
        u_dir = Vector((0.0, 1.0, 0.0))
        v_dir = Vector((0.0, 0.0, 1.0))
        bow_yaw = math.pi * 0.5
    else:  # "-X"
        n_dir = Vector((-1.0, 0.0, 0.0))
        u_dir = Vector((0.0, -1.0, 0.0))
        v_dir = Vector((0.0, 0.0, 1.0))
        bow_yaw = -math.pi * 0.5

    # Core evergreen bough ring with organic thickness ripple
    n_pts = 10
    ring_pts = []
    ring_rads = []
    for i in range(n_pts):
        ang = 2.0 * math.pi * i / n_pts
        rr = radius * (1.0 + 0.045 * math.sin(ang * 3.0 + seed))
        ring_pts.append(c + u_dir * (rr * math.cos(ang)) + v_dir * (rr * math.sin(ang)))
        ring_rads.append(tube_r * rng.uniform(0.84, 1.16))
    bm_add_tube_along_points(bm, ring_pts, radius=ring_rads, segments=4, closed=True, mat_idx=mat_needles)

    # 8 overlapping tangential swept feathery spruce sprig tufts around outer wreath silhouette
    n_tufts = 8
    for ti in range(n_tufts):
        ang = 2.0 * math.pi * ti / n_tufts + rng.uniform(-0.10, 0.10)
        rad_v = u_dir * math.cos(ang) + v_dir * math.sin(ang)
        tan_v = -u_dir * math.sin(ang) + v_dir * math.cos(ang)
        dir_s = (tan_v * 0.72 + rad_v * 0.62 + n_dir * 0.30).normalized()
        s_len = tube_r * 2.55
        s_w = tube_r * 0.66
        p_base = c + rad_v * (radius - tube_r * 0.15) + n_dir * (tube_r * 0.20)
        p_mid = p_base + dir_s * (s_len * 0.55)
        p_tip = p_base + dir_s * s_len
        side_v = dir_s.cross(n_dir)
        if side_v.length < 1e-4:
            side_v = rad_v
        else:
            side_v.normalize()
        v_b = bm.verts.new(p_base)
        v_m0 = bm.verts.new(p_mid + side_v * s_w)
        v_m1 = bm.verts.new(p_mid + n_dir * (s_w * 0.75))
        v_m2 = bm.verts.new(p_mid - side_v * s_w)
        v_m3 = bm.verts.new(p_mid - n_dir * (s_w * 0.55))
        v_t = bm.verts.new(p_tip)
        m_ring = [v_m0, v_m1, v_m2, v_m3]
        for k in range(4):
            nk = (k + 1) % 4
            f0 = bm.faces.new((v_b, m_ring[nk], m_ring[k]))
            f1 = bm.faces.new((m_ring[k], m_ring[nk], v_t))
            f0.material_index = mat_needles
            f1.material_index = mat_needles

    # Sculpted Crimson Velvet Double-Loop Bow + Center Knot + Flowing Ribbon Tails at bottom
    bow_c = c - v_dir * (radius * 0.94) + n_dir * (tube_r * 0.95)
    bw = radius * 0.44
    bm_add_rivet_stud(bm, (bow_c.x, bow_c.y, bow_c.z), bw * 0.25, mat_idx=mat_bow)
    for side in (-1.0, 1.0):
        lp = bow_c + u_dir * (side * bw * 0.58) + v_dir * (bw * 0.12)
        bm_add_box(
            bm,
            (lp.x, lp.y, lp.z),
            (bw * 0.92, bw * 0.30, bw * 0.48),
            rot=(0.0, side * -0.22, bow_yaw),
            mat_idx=mat_bow,
        )
        tail_p = bow_c + u_dir * (side * bw * 0.36) - v_dir * (bw * 0.85) + n_dir * 0.01
        bm_add_box(
            bm,
            (tail_p.x, tail_p.y, tail_p.z),
            (bw * 0.30, bw * 0.12, bw * 1.40),
            rot=(0.0, side * 0.24, bow_yaw),
            mat_idx=mat_bow,
        )

    # Delicate golden berries & warm micro fairy pips tucked into the pine boughs
    if mat_gold is not None:
        for gi in range(6):
            ga = gi * (math.pi / 3.0) + 0.35
            gp = c + (u_dir * math.cos(ga) + v_dir * math.sin(ga)) * radius + n_dir * (tube_r * 0.86)
            bm_add_rivet_stud(bm, (gp.x, gp.y, gp.z), max(0.022, tube_r * 0.42), mat_idx=mat_gold)
    if mat_bulb is not None:
        for bi in range(5):
            ba = bi * (2.0 * math.pi / 5.0) + 0.72
            bp = c + (u_dir * math.cos(ba) + v_dir * math.sin(ba)) * (radius * 0.96) + n_dir * (tube_r * 0.92)
            bm_add_rivet_stud(bm, (bp.x, bp.y, bp.z), max(0.016, tube_r * 0.30), mat_idx=mat_bulb)


def bm_add_scalloped_fascia(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    width: float,
    board_h: float = 0.22,
    thickness: float = 0.045,
    num_scallops: int = 16,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mat_idx: int = 0,
) -> None:
    """Bavarian carved scalloped wooden fascia valence board (solid rail + carved scallop drops)."""
    xf = Matrix.Translation(Vector(center)) @ Euler(rot, "XYZ").to_matrix().to_4x4()
    upper_h = board_h * 0.52
    c_up = xf @ Vector((0.0, 0.0, board_h * 0.24))
    bm_add_box(bm, (c_up.x, c_up.y, c_up.z), (width, thickness, upper_h), rot=rot, mat_idx=mat_idx)
    sc_w = width / max(1, num_scallops)
    sc_r = min(sc_w * 0.46, board_h * 0.48)
    for si in range(num_scallops):
        sx = -width * 0.5 + (si + 0.5) * sc_w
        sp = xf @ Vector((sx, 0.0, -board_h * 0.05))
        # Carved circular/octagonal scallop lobe aligned perpendicular to Y
        bm_add_cylinder(
            bm,
            (sp.x, sp.y, sp.z),
            sc_r,
            sc_r,
            thickness * 0.92,
            segments=8,
            rot=(math.pi * 0.5 + rot[0], rot[1], rot[2]),
            mat_idx=mat_idx,
        )


def bm_add_storm_lantern(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    scale: float = 1.0,
    mat_brass: int = 0,
    mat_bulb: int = 1,
    mat_iron: int = 2,
    hanging: bool = False,
) -> None:
    """
    Detailed vintage Victorian/Alpine brass storm lantern (stepped brass base, glowing tapered
    warm glass globe, 4 wrought-iron wire guard ribs, conical vented brass hood & bail ring).
    center is the bottom resting center (if hanging=False) or the globe center (if hanging=True).
    """
    cx, cy, cz = center
    s = scale
    z0 = cz - 0.20 * s if hanging else cz
    # Stepped antique brass base
    base_prof = [
        (0.105 * s, 0.0),
        (0.112 * s, 0.025 * s),
        (0.088 * s, 0.055 * s),
        (0.078 * s, 0.085 * s),
    ]
    bm_add_lathe(bm, base_prof, center=(cx, cy, z0), segments=12, mat_idx=mat_brass)
    # Glowing tapered warm glass lantern globe
    globe_prof = [
        (0.068 * s, 0.082 * s),
        (0.086 * s, 0.16 * s),
        (0.082 * s, 0.25 * s),
        (0.066 * s, 0.30 * s),
    ]
    bm_add_lathe(bm, globe_prof, center=(cx, cy, z0), segments=12, mat_idx=mat_bulb)
    # 4 protective cast-iron cage guard ribs around the glass globe
    for ri in range(4):
        ra = ri * math.pi * 0.5 + math.pi * 0.25
        gx = cx + 0.095 * s * math.cos(ra)
        gy = cy + 0.095 * s * math.sin(ra)
        bm_add_cylinder(bm, (gx, gy, z0 + 0.195 * s), 0.008 * s, 0.008 * s, 0.23 * s, segments=5, mat_idx=mat_iron)
    # Vented conical brass hood + chimney cowl + finial cap
    hood_prof = [
        (0.118 * s, 0.295 * s),
        (0.108 * s, 0.325 * s),
        (0.056 * s, 0.385 * s),
        (0.062 * s, 0.425 * s),
        (0.022 * s, 0.455 * s),
        (0.004 * s, 0.475 * s),
    ]
    bm_add_lathe(bm, hood_prof, center=(cx, cy, z0), segments=12, mat_idx=mat_brass)
    # Top hanging bail loop
    bail_pts = []
    for bi in range(9):
        ba = math.pi * (bi / 8.0)
        bail_pts.append(Vector((cx + 0.055 * s * math.cos(ba), cy, z0 + 0.455 * s + 0.055 * s * math.sin(ba))))
    bm_add_tube_along_points(bm, bail_pts, radius=0.008 * s, segments=5, closed=False, mat_idx=mat_iron)


def bm_add_wrought_iron_scroll(
    bm: bmesh.types.BMesh,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    bulge: tuple[float, float, float],
    radius: float = 0.016,
    steps: int = 12,
    s_curve: bool = True,
    mat_idx: int = 0,
) -> None:
    """Sweep an ornate wrought-iron S-scroll or C-scroll bracket curve between p0 and p1."""
    v0, v1, bv = Vector(p0), Vector(p1), Vector(bulge)
    pts: list[Vector] = []
    for i in range(steps + 1):
        u = i / steps
        if s_curve:
            wave = math.sin(u * 2.0 * math.pi)
        else:
            wave = math.sin(u * math.pi)
        pts.append(v0.lerp(v1, u) + bv * wave)
    bm_add_tube_along_points(bm, pts, radius=radius, segments=6, closed=False, mat_idx=mat_idx)


def bm_add_split_firewood_log(
    bm: bmesh.types.BMesh,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    radius: float = 0.068,
    inward_dir: tuple[float, float, float] | None = None,
    seed: int = 1,
    mat_bark: int = 2,
    mat_coal: int = 3,
    mat_ember: int = 1,
    ember_reach: float = 0.68,
) -> None:
    """
    Sculpt an authentic quarter-split burning firewood log (closed manifold) from hot end p0
    to cooler upper end p1: curved charred/bark exterior facing outward and glowing split
    heartwood ember faces oriented toward the fire core (inward_dir).
    """
    rng = random.Random(seed)
    v0, v1 = Vector(p0), Vector(p1)
    axis = v1 - v0
    length = axis.length
    if length < 1e-4:
        return
    z_ax = axis / length

    # Choose local +X to point toward fire core (so the split wedge faces inward into the flames!)
    if inward_dir is not None:
        in_v = Vector(inward_dir)
        in_v = in_v - z_ax * in_v.dot(z_ax)
        if in_v.length < 1e-4:
            in_v = Vector((1.0, 0.0, 0.0)) if abs(z_ax.x) < 0.8 else Vector((0.0, 1.0, 0.0))
            in_v = in_v - z_ax * in_v.dot(z_ax)
        x_ax = in_v.normalized()
    else:
        ref = Vector((0.0, 0.0, 1.0)) if abs(z_ax.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        x_ax = ref.cross(z_ax).normalized()
    y_ax = z_ax.cross(x_ax).normalized()

    # 6-point quarter-split wedge cross-section in local (x_inward, y_side):
    # v0 = sharp split heartwood spine (+X inward); v1..v5 wrap around split side -> curved bark -> split side
    wedge_prof = [
        (0.86, 0.00),    # 0: split inner apex (facing flames)
        (0.08, 0.84),    # 1: split corner R
        (-0.56, 0.72),   # 2: bark shoulder R
        (-0.92, 0.02),   # 3: bark spine (facing outward)
        (-0.54, -0.72),  # 4: bark shoulder L
        (0.06, -0.84),   # 5: split corner L
    ]
    n_seg = 4
    rings: list[list[bmesh.types.BMVert]] = []
    for si in range(n_seg + 1):
        u = si / n_seg
        # Slight organic log bend + taper + gnarled knot swell
        bend = math.sin(u * math.pi) * rng.uniform(-0.014, 0.014)
        r_loc = radius * (1.0 - 0.14 * u) * (1.0 + 0.10 * math.sin(u * 8.5 + seed))
        c_pt = v0.lerp(v1, u) + y_ax * bend
        ring: list[bmesh.types.BMVert] = []
        for pi, (lx, ly) in enumerate(wedge_prof):
            jit = 1.0 + 0.09 * math.sin(u * 11.0 + pi * 2.1 + seed)
            pt = c_pt + x_ax * (lx * r_loc * jit) + y_ax * (ly * r_loc * jit)
            # Slight axe-cut slant at ends
            if si == 0:
                pt += z_ax * (lx * 0.015)
            elif si == n_seg:
                pt += z_ax * (-lx * 0.020)
            ring.append(bm.verts.new(pt))
        rings.append(ring)

    # Assign per-face burning materials: glowing ember split faces facing fire, charred/bark outside!
    for si in range(n_seg):
        u_mid = (si + 0.5) / n_seg
        r0, r1 = rings[si], rings[si + 1]
        for k in range(6):
            nk = (k + 1) % 6
            f = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
            is_split_face = k in (0, 5)  # faces (0->1) and (5->0) are the split interior wood faces
            if is_split_face:
                f.material_index = mat_ember if u_mid < ember_reach else mat_coal
            else:
                f.material_index = mat_coal if u_mid < 0.34 else mat_bark

    # Cap ends cleanly (glowing lower end, charred/bark upper axe cut)
    f_bot = bm.faces.new(list(reversed(rings[0])))
    f_bot.material_index = mat_ember
    f_top = bm.faces.new(rings[-1])
    f_top.material_index = mat_coal if ember_reach > 0.72 else mat_bark


def bm_add_glowing_coal_bed(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    radius: float,
    heap_height: float,
    n_coals: int = 28,
    seed: int = 1,
    mat_ember: int = 1,
    mat_coal: int = 3,
) -> None:
    """
    Sculpt an irregular heaped bed of lumpy glowing coals & charred dark charcoal chunks
    (zero smooth geometric lava sphere!) so flames lick naturally out between hot crevices.
    """
    rng = random.Random(seed)
    cx, cy, cz = center

    # 1. Irregular faceted inner ember-ash mound (displaced radial grid, low profile!)
    n_rad = 10
    n_ring = 3
    peak_v = bm.verts.new(Vector((cx, cy, cz + heap_height * 0.82)))
    rings: list[list[bmesh.types.BMVert]] = []
    for ri in range(1, n_ring + 1):
        rf = ri / n_ring
        ring: list[bmesh.types.BMVert] = []
        for ai in range(n_rad):
            ang = 2.0 * math.pi * ai / n_rad + ri * 0.25
            r_wob = radius * rf * (0.88 + 0.20 * math.sin(ang * 3.0 + seed + ri * 1.4))
            h_drop = (1.0 - rf * rf) * heap_height * (0.72 + 0.28 * math.cos(ang * 4.0 - seed))
            z_v = cz + (h_drop if ri < n_ring else -0.025)
            ring.append(bm.verts.new(Vector((cx + r_wob * math.cos(ang), cy + r_wob * math.sin(ang), z_v))))
        rings.append(ring)

    # Cap top ember mound
    for ai in range(n_rad):
        na = (ai + 1) % n_rad
        f = bm.faces.new((peak_v, rings[0][ai], rings[0][na]))
        f.material_index = mat_ember
    for ri in range(n_ring - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for ai in range(n_rad):
            na = (ai + 1) % n_rad
            f = bm.faces.new((r0[ai], r1[ai], r1[na], r0[na]))
            f.material_index = mat_ember if (ri == 0 or (ai + seed) % 3 != 0) else mat_coal
    f_base = bm.faces.new(list(reversed(rings[-1])))
    f_base.material_index = mat_coal

    # 2. Heaped irregular lumpy coal chunks (faceted icospheres/deformed nuggets)
    #    Inner core nuggets glow hot mat_ember; outer rim & topmost crust nuggets are dark mat_coal!
    for ci in range(n_coals):
        u_r = math.sqrt((ci + 0.5) / n_coals)
        ang = ci * 2.39996323 + rng.uniform(-0.22, 0.22)
        cr = radius * 0.88 * u_r * rng.uniform(0.84, 1.06)
        dome_z = cz + heap_height * (1.0 - 0.78 * (u_r ** 1.7)) + rng.uniform(-0.02, 0.035)
        sx = rng.uniform(0.055, 0.115) * (1.05 - 0.25 * u_r)
        sy = rng.uniform(0.050, 0.105) * (1.05 - 0.25 * u_r)
        sz = rng.uniform(0.042, 0.088)
        is_hot = (u_r < 0.62 and rng.random() < 0.68) or (u_r >= 0.62 and rng.random() < 0.28)
        m_chunk = mat_ember if is_hot else mat_coal

        # Faceted irregular coal chunk built via subdivided low-poly icosahedron/box bevel
        rot_e = (rng.uniform(0.0, 3.14), rng.uniform(0.0, 3.14), rng.uniform(0.0, 3.14))
        xf = (
            Matrix.Translation(Vector((cx + cr * math.cos(ang), cy + cr * math.sin(ang), dome_z)))
            @ Euler(rot_e, "XYZ").to_matrix().to_4x4()
            @ Matrix.Diagonal((sx, sy, sz, 1.0))
        )
        res = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.58, matrix=xf)
        chunk_faces = list({f for v in res["verts"] for f in v.link_faces})
        for v in res["verts"]:
            # Subtle angular lump deformation per vertex
            v.co += Vector((rng.uniform(-0.012, 0.012), rng.uniform(-0.012, 0.012), rng.uniform(-0.010, 0.010)))
        for f in chunk_faces:
            f.material_index = m_chunk


# =============================================================================
# PROCEDURAL SEAMLESS PBR TEXTURE SYNTHESIZER (NUMPY)
# =============================================================================

def _periodic_value_noise(res: int, freq_x: int, freq_y: int, seed: int) -> np.ndarray:
    """Fast tileable periodic 2D bicubic-like smoothstep noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    grid = rng.random((freq_y, freq_x), dtype=np.float32)

    ys = np.linspace(0.0, freq_y, res, endpoint=False, dtype=np.float32)
    xs = np.linspace(0.0, freq_x, res, endpoint=False, dtype=np.float32)
    x0 = np.floor(xs).astype(np.int32) % freq_x
    y0 = np.floor(ys).astype(np.int32) % freq_y
    x1 = (x0 + 1) % freq_x
    y1 = (y0 + 1) % freq_y
    fx = xs - np.floor(xs)
    fy = ys - np.floor(ys)
    sx = fx * fx * (3.0 - 2.0 * fx)
    sy = fy * fy * (3.0 - 2.0 * fy)

    v00 = grid[np.ix_(y0, x0)]
    v10 = grid[np.ix_(y0, x1)]
    v01 = grid[np.ix_(y1, x0)]
    v11 = grid[np.ix_(y1, x1)]

    top = v00 * (1.0 - sx)[None, :] + v10 * sx[None, :]
    bot = v01 * (1.0 - sx)[None, :] + v11 * sx[None, :]
    return top * (1.0 - sy)[:, None] + bot * sy[:, None]


def fbm_periodic(
    res: int,
    base_fx: int,
    base_fy: int | None = None,
    octaves: int = 4,
    persistence: float = 0.5,
    seed: int = 100,
) -> np.ndarray:
    if base_fy is None:
        base_fy = base_fx
    out = np.zeros((res, res), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    for o in range(octaves):
        fx = min(res // 2, max(2, base_fx * (2**o)))
        fy = min(res // 2, max(2, base_fy * (2**o)))
        out += amp * _periodic_value_noise(res, fx, fy, seed + o * 37)
        norm += amp
        amp *= persistence
    return out / max(norm, 1e-6)


def voronoi_periodic(res: int, cells_x: int, cells_y: int, jitter: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Tileable 2D Worley/Voronoi returning (f1_dist, edge_dist, cell_id_float).
    Exact periodic tiling using 3x3 cell neighborhood.
    """
    rng = np.random.default_rng(seed)
    px = rng.random((cells_y, cells_x), dtype=np.float32) * jitter + (1.0 - jitter) * 0.5
    py = rng.random((cells_y, cells_x), dtype=np.float32) * jitter + (1.0 - jitter) * 0.5
    cid = rng.random((cells_y, cells_x), dtype=np.float32)

    gy, gx = np.mgrid[0:res, 0:res].astype(np.float32)
    gx = gx * (cells_x / res)
    gy = gy * (cells_y / res)
    ix = np.floor(gx).astype(np.int32)
    iy = np.floor(gy).astype(np.int32)
    fx = gx - ix
    fy = gy - iy

    f1 = np.full((res, res), 1e6, dtype=np.float32)
    f2 = np.full((res, res), 1e6, dtype=np.float32)
    best_id = np.zeros((res, res), dtype=np.float32)

    for dy in (-1, 0, 1):
        ny = (iy + dy) % cells_y
        for dx in (-1, 0, 1):
            nx = (ix + dx) % cells_x
            rx = dx + px[ny, nx] - fx
            ry = dy + py[ny, nx] - fy
            d = np.sqrt(rx * rx + ry * ry)
            closer = d < f1
            f2 = np.where(closer, f1, np.minimum(f2, d))
            f1 = np.where(closer, d, f1)
            best_id = np.where(closer, cid[ny, nx], best_id)

    edge = np.clip(f2 - f1, 0.0, 1.0)
    return f1, edge, best_id


def normal_from_height(height: np.ndarray, strength: float = 3.0) -> np.ndarray:
    """Convert periodic [0, 1] heightfield into tangent-space RGB normal map in [0, 1]."""
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nx = -gx
    ny = -gy
    nz = np.ones_like(height)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def numpy_to_blender_image(name: str, rgb: np.ndarray, is_data: bool = False) -> bpy.types.Image:
    """Create and pack a Blender image from HxWx3 float32 array in [0, 1]."""
    h, w, _ = rgb.shape
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "Non-Color" if is_data else "sRGB"
    rgba = np.empty((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    rgba[:, :, 3] = 1.0
    # Blender image pixels start bottom-left
    img.pixels.foreach_set(rgba[::-1, :, :].ravel())
    img.pack()
    return img


# -----------------------------------------------------------------------------
# Individual PBR Texture Set Generators -> (BaseColor_RGB, ORM_RGB, Normal_RGB)
# -----------------------------------------------------------------------------

def tex_cobblestone(res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """European granite cobblestone pavers with crisp stone chamfers, mica speckle & damp mortar."""
    rows, cols = 14, 10
    gy, gx = np.mgrid[0:res, 0:res].astype(np.float32) / res
    warp = (fbm_periodic(res, 8, 8, 3, 0.5, 11) - 0.5) * 0.018
    u = (gx + warp) * cols
    v = (gy + warp) * rows
    row_idx = np.floor(v).astype(np.int32)
    u_shift = u + (row_idx % 2) * 0.5
    fu = u_shift - np.floor(u_shift)
    fv = v - np.floor(v)

    # Crisp beveled stone pillow height per cobble block
    du = np.minimum(fu, 1.0 - fu)
    dv = np.minimum(fv, 1.0 - fv)
    edge = np.minimum(du * 2.0, dv * 2.0)
    stone_mask = np.clip((edge - 0.065) / 0.11, 0.0, 1.0)
    bevel_edge = np.clip((edge - 0.065) / 0.22, 0.0, 1.0)
    dome = np.sin(np.clip(fu, 0.0, 1.0) * math.pi) * np.sin(np.clip(fv, 0.0, 1.0) * math.pi)

    # Per-stone color & tilt variation
    rng = np.random.default_rng(1898)
    stone_tone = rng.uniform(0.0, 1.0, (rows + 2, cols + 2)).astype(np.float32)
    cid = stone_tone[row_idx % rows, np.floor(u_shift).astype(np.int32) % cols]

    micro = fbm_periodic(res, 24, 24, 4, 0.55, 22)
    mica = fbm_periodic(res, 64, 64, 3, 0.58, 29)
    height = stone_mask * (0.38 + 0.34 * dome + 0.14 * bevel_edge + 0.10 * micro + 0.06 * mica) + (1.0 - stone_mask) * (0.06 * micro)

    # Granite palette: cool slate grey, warm porphyry brown-grey, crisp mineral flecks, dark wet mortar
    speck = (mica - 0.5) * 0.10
    base_r = 0.27 + 0.15 * cid + 0.07 * (micro - 0.5) + speck
    base_g = 0.26 + 0.12 * cid + 0.06 * (micro - 0.5) + speck
    base_b = 0.29 + 0.10 * (1.0 - cid) + 0.06 * (micro - 0.5) + speck
    mortar = np.array([0.11, 0.105, 0.11], dtype=np.float32)
    stone_col = np.stack([base_r, base_g, base_b], axis=-1)
    col = stone_col * stone_mask[:, :, None] + mortar * (1.0 - stone_mask[:, :, None])

    ao = np.clip(0.36 + 0.64 * stone_mask * (0.86 + 0.14 * bevel_edge), 0.28, 1.0)
    rough = np.clip(0.34 + 0.38 * (1.0 - stone_mask) + 0.18 * (micro - 0.5) - 0.08 * dome, 0.20, 0.94)
    metal = np.zeros_like(ao)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(height, strength=6.2)
    return col, orm, nrm


def tex_snow(res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Soft wind-drifted snow with sastrugi micro-ripples, cool crevice tint & crystalline sparkle."""
    drift = fbm_periodic(res, 6, 4, 4, 0.52, 31)
    ripples = fbm_periodic(res, 18, 8, 3, 0.5, 35)
    grain = fbm_periodic(res, 56, 56, 3, 0.62, 39)
    rng = np.random.default_rng(42)
    sparkle = (rng.random((res, res), dtype=np.float32) > 0.978).astype(np.float32)

    height = 0.58 * drift + 0.22 * ripples + 0.20 * grain
    col = np.stack(
        [
            0.85 + 0.10 * drift + 0.02 * ripples + 0.05 * sparkle,
            0.89 + 0.08 * drift + 0.02 * ripples + 0.05 * sparkle,
            0.95 + 0.05 * drift + 0.01 * ripples + 0.04 * sparkle,
        ],
        axis=-1,
    )
    ao = np.clip(0.84 + 0.16 * drift, 0.74, 1.0)
    rough = np.clip(0.64 + 0.18 * grain - 0.46 * sparkle, 0.14, 0.92)
    metal = np.zeros_like(ao)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(height, strength=3.1)
    return col, orm, nrm


def tex_spruce_timber(res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warm aged Alpine spruce horizontal planks with beveled joints, organic knots & crisp grain."""
    planks = 8
    gy, gx = np.mgrid[0:res, 0:res].astype(np.float32) / res
    v = gy * planks
    pid = np.floor(v).astype(np.int32) % planks
    fv = v - np.floor(v)
    seam = np.minimum(fv, 1.0 - fv)
    plank_mask = np.clip((seam - 0.022) / 0.032, 0.0, 1.0)
    bevel = np.clip((seam - 0.022) / 0.09, 0.0, 1.0)

    rng = np.random.default_rng(55)
    plank_tone = rng.uniform(0.80, 1.18, planks).astype(np.float32)[pid]
    grain_warp = fbm_periodic(res, 6, 24, 4, 0.55, 61)

    # Organic elliptical wood knots warping nearby grain rings
    knot_field = np.zeros((res, res), dtype=np.float32)
    knot_rng = np.random.default_rng(18985)
    for _ in range(10):
        kx = float(knot_rng.uniform(0.05, 0.95))
        ky = float(knot_rng.uniform(0.05, 0.95))
        dx = ((gx - kx + 0.5) % 1.0) - 0.5
        dy = ((gy - ky + 0.5) % 1.0) - 0.5
        d = np.hypot(dx * 16.0, dy * 48.0)
        knot_field = np.maximum(knot_field, np.exp(-(d * d)))

    rings = 0.5 + 0.5 * np.sin((gy * 46.0 + grain_warp * 5.2 + knot_field * 2.4) * math.pi * 2.0)
    fine = fbm_periodic(res, 10, 72, 4, 0.52, 67)

    height = plank_mask * (0.48 + 0.14 * bevel + 0.20 * rings + 0.18 * fine - 0.12 * knot_field)
    knot_dark = 1.0 - 0.38 * knot_field
    r = (0.31 + 0.10 * rings + 0.05 * fine) * plank_tone * knot_dark * (0.30 + 0.70 * plank_mask)
    g = (0.19 + 0.065 * rings + 0.03 * fine) * plank_tone * knot_dark * (0.30 + 0.70 * plank_mask)
    b = (0.095 + 0.03 * rings + 0.02 * fine) * plank_tone * knot_dark * (0.30 + 0.70 * plank_mask)
    col = np.stack([r, g, b], axis=-1)

    ao = np.clip(0.30 + 0.70 * plank_mask * (0.82 + 0.18 * rings) * (1.0 - 0.20 * knot_field), 0.26, 1.0)
    rough = np.clip(0.64 + 0.20 * (1.0 - rings) + 0.14 * (1.0 - plank_mask), 0.42, 0.96)
    metal = np.zeros_like(ao)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(height, strength=5.0)
    return col, orm, nrm


def tex_shingle_roof(res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Overlapping weathered Alpine larch roof shingles with wood splits & frost-kissed edges."""
    rows, cols = 12, 10
    gy, gx = np.mgrid[0:res, 0:res].astype(np.float32) / res
    warp = (fbm_periodic(res, 10, 10, 3, 0.5, 79) - 0.5) * 0.008
    v = (gy + warp) * rows
    r_idx = np.floor(v).astype(np.int32)
    u = gx * cols + (r_idx % 2) * 0.5
    c_idx = np.floor(u).astype(np.int32)
    fu = u - np.floor(u)
    fv = v - np.floor(v)

    rng = np.random.default_rng(77)
    tone = rng.uniform(0.72, 1.22, (rows + 2, cols + 2)).astype(np.float32)
    tid = tone[r_idx % rows, c_idx % cols]
    grain = fbm_periodic(res, 48, 12, 4, 0.54, 83)
    splits = np.clip((fbm_periodic(res, 64, 6, 3, 0.5, 89) - 0.64) * 5.0, 0.0, 1.0)

    gap_u = np.clip((np.minimum(fu, 1.0 - fu) - 0.02) / 0.028, 0.0, 1.0)
    step_v = np.clip(fv, 0.0, 1.0)
    shadow_v = np.clip(fv / 0.24, 0.28, 1.0)
    frost_tip = np.clip((fv - 0.84) / 0.16, 0.0, 1.0) * np.clip(grain * 1.4 - 0.4, 0.0, 1.0) * 0.22

    height = gap_u * (0.22 + 0.58 * (1.0 - step_v) + 0.18 * grain - 0.16 * splits)
    base_mul = tid * shadow_v * (0.40 + 0.60 * gap_u) * (1.0 - 0.22 * splits)
    col = np.stack(
        [
            (0.22 + 0.075 * grain) * base_mul + frost_tip * 0.72,
            (0.15 + 0.052 * grain) * base_mul + frost_tip * 0.78,
            (0.11 + 0.040 * grain) * base_mul + frost_tip * 0.88,
        ],
        axis=-1,
    )
    ao = np.clip(shadow_v * (0.40 + 0.60 * gap_u) * (1.0 - 0.25 * splits), 0.24, 1.0)
    rough = np.clip(0.74 + 0.16 * grain - 0.12 * frost_tip, 0.52, 0.96)
    metal = np.zeros_like(ao)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(height, strength=5.8)
    return col, orm, nrm


def tex_fachwerk_plaster(res: int, tint: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lime-washed Bavarian Fachwerk stucco plaster with trowel marks."""
    broad = fbm_periodic(res, 6, 6, 4, 0.5, 91)
    trowel = fbm_periodic(res, 24, 24, 4, 0.55, 97)
    height = 0.55 * broad + 0.45 * trowel
    tr, tg, tb = tint
    mod = 0.86 + 0.22 * broad + 0.08 * (trowel - 0.5)
    col = np.stack([tr * mod, tg * mod, tb * mod], axis=-1)
    ao = np.clip(0.82 + 0.18 * height, 0.72, 1.0)
    rough = np.clip(0.78 + 0.15 * trowel, 0.62, 0.96)
    metal = np.zeros_like(ao)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(height, strength=2.4)
    return col, orm, nrm


def tex_frosted_window(res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warm amber multi-pane frosted glass window with crystalline edge frost."""
    gy, gx = np.mgrid[0:res, 0:res].astype(np.float32) / res
    frost = fbm_periodic(res, 16, 16, 4, 0.58, 111)
    # Distance to pane border (2x3 muntin grid)
    px = (gx * 2.0) % 1.0
    py = (gy * 3.0) % 1.0
    border = np.minimum(np.minimum(px, 1.0 - px), np.minimum(py, 1.0 - py))
    muntin = (border < 0.045).astype(np.float32)
    outer_edge = np.minimum(np.minimum(gx, 1.0 - gx), np.minimum(gy, 1.0 - gy))
    frost_band = np.clip((0.18 - border + 0.14 * (frost - 0.5)) * 4.5, 0.0, 1.0)
    warm_glow = np.clip(1.0 - 0.45 * np.hypot(gx - 0.5, gy - 0.45), 0.35, 1.0)

    # Warm candlelight gold interior -> frosty pale cream at pane edges -> dark timber muntin
    glass_r = (0.98 * warm_glow) * (1.0 - 0.15 * frost_band) + 0.85 * frost_band * 0.15
    glass_g = (0.68 * warm_glow) * (1.0 - 0.10 * frost_band) + 0.82 * frost_band * 0.20
    glass_b = (0.28 * warm_glow) * (1.0 - 0.25 * frost_band) + 0.92 * frost_band * 0.35

    r = glass_r * (1.0 - muntin) + 0.12 * muntin
    g = glass_g * (1.0 - muntin) + 0.08 * muntin
    b = glass_b * (1.0 - muntin) + 0.06 * muntin
    col = np.stack([r, g, b], axis=-1)

    ao = np.clip(1.0 - 0.3 * muntin - 0.15 * (outer_edge < 0.03), 0.5, 1.0)
    rough = np.clip(0.14 + 0.55 * frost_band + 0.60 * muntin, 0.10, 0.90)
    metal = np.zeros_like(ao)
    orm = np.stack([ao, rough, metal], axis=-1)
    height = 0.3 * frost * frost_band + 0.8 * muntin
    nrm = normal_from_height(height, strength=3.0)
    return col, orm, nrm


def tex_fir_bark(res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deeply furrowed dark Alpine Nordmann fir bark."""
    ridge = fbm_periodic(res, 18, 5, 4, 0.55, 127)
    fine = fbm_periodic(res, 40, 20, 3, 0.5, 131)
    cracks = np.clip((ridge - 0.35) * 2.1, 0.0, 1.0)
    height = 0.72 * cracks + 0.28 * fine
    col = np.stack(
        [
            0.14 + 0.12 * cracks + 0.04 * fine,
            0.10 + 0.08 * cracks + 0.03 * fine,
            0.07 + 0.05 * cracks + 0.02 * fine,
        ],
        axis=-1,
    )
    ao = np.clip(0.35 + 0.65 * cracks, 0.3, 1.0)
    rough = np.clip(0.80 + 0.15 * fine, 0.65, 0.98)
    metal = np.zeros_like(ao)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(height, strength=5.5)
    return col, orm, nrm


def tex_ballast(res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crushed granite railway ballast stones with dark interstitial shadows."""
    f1, edge, cid = voronoi_periodic(res, 22, 22, 0.88, 149)
    micro = fbm_periodic(res, 32, 32, 3, 0.5, 151)
    pebble = np.clip(edge * 2.8, 0.0, 1.0)
    height = pebble * (0.45 + 0.35 * (1.0 - f1) + 0.20 * micro)
    shade = 0.20 + 0.22 * cid + 0.08 * (micro - 0.5)
    col = np.stack([shade * 1.02, shade * 0.98, shade * 0.95], axis=-1) * (0.35 + 0.65 * pebble)[:, :, None]
    ao = np.clip(0.28 + 0.72 * pebble, 0.25, 1.0)
    rough = np.clip(0.78 + 0.16 * micro, 0.60, 0.98)
    metal = np.zeros_like(ao)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(height, strength=5.8)
    return col, orm, nrm


def tex_brushed_brass(res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fine anisotropic brushed antique brass."""
    streak = fbm_periodic(res, 4, 64, 4, 0.55, 163)
    patina = fbm_periodic(res, 8, 8, 3, 0.5, 167)
    col = np.stack(
        [
            0.78 + 0.10 * streak - 0.10 * patina,
            0.60 + 0.08 * streak - 0.09 * patina,
            0.24 + 0.05 * streak - 0.05 * patina,
        ],
        axis=-1,
    )
    ao = np.clip(0.86 + 0.14 * (1.0 - patina), 0.75, 1.0)
    rough = np.clip(0.20 + 0.16 * patina + 0.08 * streak, 0.14, 0.45)
    metal = np.full_like(ao, 0.94)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(streak * 0.6 + patina * 0.4, strength=1.4)
    return col, orm, nrm


def tex_cast_iron(res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sand-cast forged dark iron with pitted grain."""
    pit = fbm_periodic(res, 28, 28, 4, 0.55, 173)
    wear = fbm_periodic(res, 8, 8, 3, 0.5, 179)
    col = np.stack(
        [
            0.09 + 0.05 * wear + 0.03 * pit,
            0.09 + 0.05 * wear + 0.03 * pit,
            0.10 + 0.06 * wear + 0.03 * pit,
        ],
        axis=-1,
    )
    ao = np.clip(0.75 + 0.25 * pit, 0.65, 1.0)
    rough = np.clip(0.42 + 0.24 * pit - 0.12 * wear, 0.28, 0.75)
    metal = np.full_like(ao, 0.86)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(pit, strength=2.2)
    return col, orm, nrm


def tex_loco_boiler(res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deep Brunswick heritage-green lacquered locomotive boiler steel with double-row rivet seams."""
    gy, gx = np.mgrid[0:res, 0:res].astype(np.float32) / res
    oil = fbm_periodic(res, 10, 10, 4, 0.52, 191)
    fine_polish = fbm_periodic(res, 32, 8, 3, 0.5, 197)
    # Plate seam & double-row dome rivets along strap bands
    seam_x = np.abs(((gx * 4.0) % 1.0) - 0.5)
    seam_mask = (seam_x > 0.486).astype(np.float32)
    rv_y = ((gy * 36.0) % 1.0) - 0.5
    rv_x = np.abs(seam_x - 0.456)
    rivets = np.clip(1.0 - np.hypot(rv_x * 52.0, rv_y * 4.4), 0.0, 1.0) ** 1.3

    height = 0.50 + 0.05 * oil + 0.02 * fine_polish - 0.22 * seam_mask + 0.42 * rivets
    col = np.stack(
        [
            (0.042 + 0.025 * oil + 0.01 * fine_polish) * (1.0 - 0.38 * seam_mask),
            (0.185 + 0.060 * oil + 0.02 * fine_polish) * (1.0 - 0.38 * seam_mask),
            (0.105 + 0.038 * oil + 0.015 * fine_polish) * (1.0 - 0.38 * seam_mask),
        ],
        axis=-1,
    )
    ao = np.clip(0.88 - 0.38 * seam_mask + 0.10 * rivets, 0.46, 1.0)
    rough = np.clip(0.20 + 0.16 * oil + 0.06 * fine_polish + 0.22 * seam_mask - 0.06 * rivets, 0.14, 0.58)
    metal = np.full_like(ao, 0.76)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(height, strength=4.0)
    return col, orm, nrm


def tex_coal(res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Glistening faceted anthracite coal chunks."""
    f1, edge, cid = voronoi_periodic(res, 14, 14, 0.90, 211)
    micro = fbm_periodic(res, 24, 24, 3, 0.55, 223)
    facet = np.clip(edge * 2.5, 0.0, 1.0)
    height = facet * (0.55 + 0.35 * (1.0 - f1) + 0.10 * micro)
    c = 0.03 + 0.05 * cid * facet
    col = np.stack([c, c * 1.02, c * 1.08], axis=-1)
    ao = np.clip(0.25 + 0.75 * facet, 0.2, 1.0)
    rough = np.clip(0.22 + 0.32 * (1.0 - cid) + 0.18 * (1.0 - facet), 0.16, 0.75)
    metal = np.full_like(ao, 0.22)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(height, strength=6.5)
    return col, orm, nrm


def tex_copper(res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hand-hammered dimpled copper for Gluhwein cauldrons."""
    f1, _, _ = voronoi_periodic(res, 18, 18, 0.75, 229)
    patina = fbm_periodic(res, 8, 8, 3, 0.5, 233)
    height = 0.6 + 0.4 * f1
    col = np.stack(
        [
            0.78 - 0.12 * patina,
            0.39 - 0.08 * patina,
            0.22 - 0.05 * patina,
        ],
        axis=-1,
    )
    ao = np.clip(0.84 + 0.16 * f1, 0.75, 1.0)
    rough = np.clip(0.22 + 0.18 * patina, 0.16, 0.45)
    metal = np.full_like(ao, 0.96)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(height, strength=2.5)
    return col, orm, nrm


def tex_oak_barrel(res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coopered dark oak barrel staves."""
    staves = 16
    gy, gx = np.mgrid[0:res, 0:res].astype(np.float32) / res
    u = gx * staves
    sid = np.floor(u).astype(np.int32) % staves
    fu = u - np.floor(u)
    mask = np.clip((np.minimum(fu, 1.0 - fu) - 0.03) / 0.04, 0.0, 1.0)
    rng = np.random.default_rng(241)
    tone = rng.uniform(0.80, 1.15, staves).astype(np.float32)[sid]
    grain = fbm_periodic(res, 48, 8, 3, 0.5, 251)
    height = mask * (0.60 + 0.40 * grain)
    col = np.stack(
        [
            (0.26 + 0.08 * grain) * tone * (0.35 + 0.65 * mask),
            (0.16 + 0.05 * grain) * tone * (0.35 + 0.65 * mask),
            (0.09 + 0.03 * grain) * tone * (0.35 + 0.65 * mask),
        ],
        axis=-1,
    )
    ao = np.clip(0.35 + 0.65 * mask, 0.3, 1.0)
    rough = np.clip(0.68 + 0.18 * grain, 0.48, 0.94)
    metal = np.zeros_like(ao)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(height, strength=4.0)
    return col, orm, nrm


def tex_arch_banner(width: int = 1024, height: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthesize a crisp carved dark-walnut & antique-gold-leaf banner texture reading
    'WINTERMARKT · 1898' with Alpine stars and double carved border.
    Returns (BaseColor_RGB, ORM_RGB, Normal_RGB, Emission_RGB).
    """
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = xx / float(width)
    v = yy / float(height)

    # Rich dark Alpine walnut plank grain background
    grain_base = 0.5 + 0.5 * np.sin((v * 28.0 + 0.35 * np.sin(u * 14.0 + v * 6.0)) * math.pi * 2.0)
    fine_grain = 0.5 + 0.5 * np.sin((v * 95.0 + 0.8 * np.cos(u * 23.0)) * math.pi * 2.0)
    plank_seam = np.abs(v - 0.5)
    seam_dip = np.clip((plank_seam - 0.008) / 0.014, 0.0, 1.0)
    wood_h = (0.35 + 0.12 * grain_base + 0.06 * fine_grain) * (0.45 + 0.55 * seam_dip)

    # Vector SDF stroke table in glyph-local [0,1] x [0,1] (y=0 top, y=1 bottom)
    glyphs: dict[str, list[tuple[float, float, float, float]]] = {
        "W": [(0.04, 0.02, 0.24, 0.98), (0.24, 0.98, 0.50, 0.34), (0.50, 0.34, 0.76, 0.98), (0.76, 0.98, 0.96, 0.02), (0.00, 0.02, 0.18, 0.02), (0.82, 0.02, 1.00, 0.02)],
        "I": [(0.50, 0.02, 0.50, 0.98), (0.20, 0.02, 0.80, 0.02), (0.20, 0.98, 0.80, 0.98)],
        "N": [(0.14, 0.98, 0.14, 0.02), (0.14, 0.02, 0.86, 0.98), (0.86, 0.98, 0.86, 0.02), (0.04, 0.98, 0.28, 0.98), (0.74, 0.02, 0.96, 0.02)],
        "T": [(0.06, 0.02, 0.94, 0.02), (0.50, 0.02, 0.50, 0.98), (0.28, 0.98, 0.72, 0.98)],
        "E": [(0.16, 0.02, 0.16, 0.98), (0.16, 0.02, 0.88, 0.02), (0.16, 0.48, 0.74, 0.48), (0.16, 0.98, 0.88, 0.98)],
        "R": [(0.16, 0.02, 0.16, 0.98), (0.16, 0.02, 0.66, 0.02), (0.66, 0.02, 0.84, 0.16), (0.84, 0.16, 0.84, 0.36), (0.84, 0.36, 0.66, 0.50), (0.66, 0.50, 0.16, 0.50), (0.50, 0.50, 0.88, 0.98)],
        "M": [(0.10, 0.98, 0.10, 0.02), (0.10, 0.02, 0.50, 0.60), (0.50, 0.60, 0.90, 0.02), (0.90, 0.02, 0.90, 0.98)],
        "A": [(0.10, 0.98, 0.50, 0.02), (0.50, 0.02, 0.90, 0.98), (0.24, 0.66, 0.76, 0.66), (0.02, 0.98, 0.22, 0.98), (0.78, 0.98, 0.98, 0.98)],
        "K": [(0.16, 0.02, 0.16, 0.98), (0.86, 0.02, 0.18, 0.54), (0.36, 0.42, 0.88, 0.98)],
        "1": [(0.54, 0.02, 0.54, 0.98), (0.24, 0.22, 0.54, 0.02), (0.22, 0.98, 0.84, 0.98)],
        "8": [
            (0.30, 0.02, 0.70, 0.02), (0.70, 0.02, 0.84, 0.18), (0.84, 0.18, 0.84, 0.34), (0.84, 0.34, 0.68, 0.48),
            (0.68, 0.48, 0.32, 0.48), (0.32, 0.48, 0.16, 0.34), (0.16, 0.34, 0.16, 0.18), (0.16, 0.18, 0.30, 0.02),
            (0.68, 0.48, 0.88, 0.64), (0.88, 0.64, 0.88, 0.82), (0.88, 0.82, 0.70, 0.98), (0.70, 0.98, 0.30, 0.98),
            (0.30, 0.98, 0.12, 0.82), (0.12, 0.82, 0.12, 0.64), (0.12, 0.64, 0.32, 0.48),
        ],
        "9": [
            (0.70, 0.02, 0.30, 0.02), (0.30, 0.02, 0.14, 0.18), (0.14, 0.18, 0.14, 0.38), (0.14, 0.38, 0.30, 0.52),
            (0.30, 0.52, 0.84, 0.52), (0.84, 0.18, 0.70, 0.02), (0.84, 0.18, 0.84, 0.72), (0.84, 0.72, 0.62, 0.98), (0.62, 0.98, 0.22, 0.98),
        ],
        ".": [(0.42, 0.44, 0.58, 0.56), (0.58, 0.44, 0.42, 0.56)],
    }

    text = "WINTERMARKT . 1898"
    char_w = 0.041
    char_gap = 0.0085
    space_w = 0.016
    # Compute total width in normalized U to center cleanly
    widths = [space_w if ch == " " else (0.024 if ch in ("I", ".") else char_w) for ch in text]
    total_w = sum(widths) + char_gap * (len(text) - 1)
    cur_x = 0.5 - total_w * 0.5
    y_top, y_bot = 0.25, 0.75
    char_h = y_bot - y_top

    # Distance field in pixel units for razor-sharp anti-aliased gilded strokes
    sdf = np.full((height, width), 1e6, dtype=np.float32)

    def add_seg(ax: float, ay: float, bx: float, by: float) -> None:
        x0, y0 = ax * width, ay * height
        x1, y1 = bx * width, by * height
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy + 1e-6
        t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / l2, 0.0, 1.0)
        px = x0 + t * dx
        py = y0 + t * dy
        d = np.hypot(xx - px, yy - py)
        np.minimum(sdf, d, out=sdf)

    for idx, ch in enumerate(text):
        cw = widths[idx]
        if ch in glyphs:
            for gx0, gy0, gx1, gy1 in glyphs[ch]:
                add_seg(cur_x + gx0 * cw, y_top + gy0 * char_h, cur_x + gx1 * cw, y_top + gy1 * char_h)
        cur_x += cw + char_gap

    # Flanking 8-pointed Alpine stars at left & right banner ends
    for sx in (0.056, 0.944):
        sy = 0.50
        for si in range(4):
            ang = si * (math.pi * 0.25)
            r_len = 0.028 if (si % 2 == 0) else 0.020
            dx_n = r_len * math.cos(ang)
            dy_n = r_len * (width / height) * math.sin(ang)
            add_seg(sx - dx_n, sy - dy_n, sx + dx_n, sy + dy_n)

    # Smooth stroke mask for raised gold-leaf lettering
    stroke_r = width * 0.0048  # ~4.9 px half-width
    text_mask = np.clip((stroke_r + 1.4 - sdf) / 2.8, 0.0, 1.0)
    text_bevel = np.clip((stroke_r - sdf) / max(stroke_r, 1.0), 0.0, 1.0)

    # Double gilded filigree border frame around banner edges
    ex = np.minimum(xx, width - 1 - xx)
    ey = np.minimum(yy, height - 1 - yy)
    ed = np.minimum(ex, ey)
    outer_border = np.clip(1.0 - np.abs(ed - 14.0) / 3.8, 0.0, 1.0)
    inner_border = np.clip(1.0 - np.abs(ed - 26.0) / 2.2, 0.0, 1.0)
    gold_mask = np.clip(np.maximum(text_mask, np.maximum(outer_border, inner_border * 0.85)), 0.0, 1.0)

    # BaseColor: deep carved espresso-walnut timber + luminous burnished 1898 gold leaf
    wood_r = (0.095 + 0.045 * grain_base + 0.02 * fine_grain) * (0.45 + 0.55 * seam_dip)
    wood_g = (0.058 + 0.028 * grain_base + 0.012 * fine_grain) * (0.45 + 0.55 * seam_dip)
    wood_b = (0.034 + 0.016 * grain_base + 0.008 * fine_grain) * (0.45 + 0.55 * seam_dip)
    gold_shimmer = 0.90 + 0.10 * fine_grain + 0.08 * text_bevel
    gold_r = np.clip(0.96 * gold_shimmer, 0.0, 1.0)
    gold_g = np.clip(0.76 * gold_shimmer, 0.0, 1.0)
    gold_b = np.clip(0.28 * gold_shimmer, 0.0, 1.0)

    col = np.stack(
        [
            wood_r * (1.0 - gold_mask) + gold_r * gold_mask,
            wood_g * (1.0 - gold_mask) + gold_g * gold_mask,
            wood_b * (1.0 - gold_mask) + gold_b * gold_mask,
        ],
        axis=-1,
    )
    ao = np.clip(0.78 + 0.22 * seam_dip + 0.12 * gold_mask, 0.45, 1.0)
    rough = np.clip(0.76 * (1.0 - gold_mask) + 0.22 * gold_mask, 0.16, 0.90)
    metal = np.clip(0.90 * gold_mask, 0.0, 1.0)
    orm = np.stack([ao, rough, metal], axis=-1)

    height_map = wood_h * (1.0 - gold_mask * 0.4) + gold_mask * (0.42 + 0.18 * text_bevel)
    nrm = normal_from_height(height_map, strength=3.6)

    # Warm candlelit gold-leaf emission strictly on letters, stars, and border
    emi = np.stack([gold_mask * 1.0, gold_mask * 0.78, gold_mask * 0.30], axis=-1)
    return col, orm, nrm, emi


# =============================================================================
# BLENDER 5.2 MATERIAL GRAPH FACTORY
# =============================================================================

def get_gltf_output_group() -> bpy.types.NodeTree:
    ng = bpy.data.node_groups.get("glTF Material Output")
    if ng is None:
        ng = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        ng.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    return ng


def make_textured_material(
    name: str,
    col_rgb: np.ndarray,
    orm_rgb: np.ndarray,
    nrm_rgb: np.ndarray,
    normal_strength: float = 1.0,
    emission_color: tuple[float, float, float] | None = None,
    emission_strength: float = 0.0,
    emission_from_albedo: bool = False,
    emission_rgb: np.ndarray | None = None,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.1,
    ior: float = 1.5,
    uv_scale_xy: tuple[float, float] = (1.0, 1.0),
) -> bpy.types.Material:
    """Create a Blender 5.2 Principled BSDF + glTF ORM material."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["IOR"].default_value = ior
    if coat_weight > 0.0:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness

    img_col = numpy_to_blender_image(f"Tex_{name}_BaseColor", col_rgb, is_data=False)
    img_orm = numpy_to_blender_image(f"Tex_{name}_ORM", orm_rgb, is_data=True)
    img_nrm = numpy_to_blender_image(f"Tex_{name}_Normal", nrm_rgb, is_data=True)

    n_col = nt.nodes.new("ShaderNodeTexImage")
    n_col.image = img_col
    n_orm = nt.nodes.new("ShaderNodeTexImage")
    n_orm.image = img_orm
    n_nrm = nt.nodes.new("ShaderNodeTexImage")
    n_nrm.image = img_nrm

    n_emi = None
    if emission_rgb is not None:
        img_emi = numpy_to_blender_image(f"Tex_{name}_Emission", emission_rgb, is_data=False)
        n_emi = nt.nodes.new("ShaderNodeTexImage")
        n_emi.image = img_emi

    if uv_scale_xy != (1.0, 1.0):
        n_uv = nt.nodes.new("ShaderNodeUVMap")
        n_uv.uv_map = "UVMap"
        n_map = nt.nodes.new("ShaderNodeMapping")
        n_map.inputs["Scale"].default_value = (uv_scale_xy[0], uv_scale_xy[1], 1.0)
        nt.links.new(n_uv.outputs["UV"], n_map.inputs["Vector"])
        tex_nodes = [n_col, n_orm, n_nrm] + ([n_emi] if n_emi is not None else [])
        for tex_node in tex_nodes:
            nt.links.new(n_map.outputs["Vector"], tex_node.inputs["Vector"])

    nt.links.new(n_col.outputs["Color"], bsdf.inputs["Base Color"])

    n_sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(n_orm.outputs["Color"], n_sep.inputs["Color"])
    nt.links.new(n_sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(n_sep.outputs["Blue"], bsdf.inputs["Metallic"])

    gltf_out = nt.nodes.new("ShaderNodeGroup")
    gltf_out.node_tree = get_gltf_output_group()
    nt.links.new(n_sep.outputs["Red"], gltf_out.inputs["Occlusion"])

    n_nmap = nt.nodes.new("ShaderNodeNormalMap")
    n_nmap.inputs["Strength"].default_value = normal_strength
    nt.links.new(n_nrm.outputs["Color"], n_nmap.inputs["Color"])
    nt.links.new(n_nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if n_emi is not None and emission_strength > 0.0:
        nt.links.new(n_emi.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    elif emission_from_albedo and emission_strength > 0.0:
        nt.links.new(n_col.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    elif emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*emission_color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    return mat


def make_pbr_material(
    name: str,
    base_color: tuple[float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.5,
    ior: float = 1.5,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.06,
    emission_color: tuple[float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = ior
    if coat_weight > 0.0:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*emission_color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def build_shared_textures() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Synthesize procedural PBR texture maps once in memory so both scenes reuse them."""
    t0 = time.time()
    print(f"[Wintermarkt] Synthesizing seamless procedural PBR textures (hero={BAKE_RES}px, detail={DETAIL_RES}px)...")
    cache = {
        "cobble": tex_cobblestone(BAKE_RES),
        "snow": tex_snow(BAKE_RES),
        "timber": tex_spruce_timber(BAKE_RES),
        "shingle": tex_shingle_roof(BAKE_RES),
        "fachwerk": tex_fachwerk_plaster(BAKE_RES, (0.88, 0.80, 0.66)),
        "fachwerk_ochre": tex_fachwerk_plaster(DETAIL_RES, (0.86, 0.72, 0.44)),
        "fachwerk_terracotta": tex_fachwerk_plaster(DETAIL_RES, (0.76, 0.46, 0.37)),
        "fachwerk_sage": tex_fachwerk_plaster(DETAIL_RES, (0.64, 0.72, 0.63)),
        "fachwerk_rose": tex_fachwerk_plaster(DETAIL_RES, (0.82, 0.66, 0.64)),
        "window": tex_frosted_window(DETAIL_RES),
        "bark": tex_fir_bark(DETAIL_RES),
        "ballast": tex_ballast(BAKE_RES),
        "brass": tex_brushed_brass(DETAIL_RES),
        "iron": tex_cast_iron(DETAIL_RES),
        "boiler": tex_loco_boiler(BAKE_RES),
        "coal": tex_coal(DETAIL_RES),
        "copper": tex_copper(DETAIL_RES),
        "oak": tex_oak_barrel(DETAIL_RES),
        "arch_banner": tex_arch_banner(1024, 256),
    }
    print(f"[Wintermarkt] Texture synthesis complete in {time.time() - t0:.2f}s.")
    return cache


def create_market_materials(tex_cache: dict[str, tuple]) -> dict[str, bpy.types.Material]:
    mats: dict[str, bpy.types.Material] = {}
    mats["Mat_PlazaGround"] = make_textured_material("Mat_PlazaGround", *tex_cache["cobble"], normal_strength=1.25)
    mats["Mat_Snow"] = make_textured_material("Mat_Snow", *tex_cache["snow"], normal_strength=0.92, coat_weight=0.22, coat_roughness=0.22)
    mats["Mat_SpruceTimber"] = make_textured_material("Mat_SpruceTimber", *tex_cache["timber"], normal_strength=1.12)
    mats["Mat_ShingleRoof"] = make_textured_material("Mat_ShingleRoof", *tex_cache["shingle"], normal_strength=1.22)
    ab_col, ab_orm, ab_nrm, ab_emi = tex_cache["arch_banner"]
    mats["Mat_Sign_WintermarktArch"] = make_textured_material(
        "Mat_Sign_WintermarktArch",
        ab_col,
        ab_orm,
        ab_nrm,
        normal_strength=0.95,
        emission_rgb=ab_emi,
        emission_strength=1.45,
        coat_weight=0.25,
        coat_roughness=0.28,
    )
    mats["Mat_Fachwerk"] = make_textured_material("Mat_Fachwerk", *tex_cache["fachwerk"], normal_strength=0.8)
    mats["Mat_Fachwerk_Ochre"] = make_textured_material("Mat_Fachwerk_Ochre", *tex_cache["fachwerk_ochre"], normal_strength=0.8)
    mats["Mat_Fachwerk_Terracotta"] = make_textured_material("Mat_Fachwerk_Terracotta", *tex_cache["fachwerk_terracotta"], normal_strength=0.8)
    mats["Mat_Fachwerk_Sage"] = make_textured_material("Mat_Fachwerk_Sage", *tex_cache["fachwerk_sage"], normal_strength=0.8)
    mats["Mat_Fachwerk_Rose"] = make_textured_material("Mat_Fachwerk_Rose", *tex_cache["fachwerk_rose"], normal_strength=0.8)
    mats["Mat_FrostedWindow"] = make_textured_material(
        "Mat_FrostedWindow",
        *tex_cache["window"],
        normal_strength=0.65,
        emission_from_albedo=True,
        emission_strength=1.9,
        ior=1.52,
    )
    mats["Mat_CastIron"] = make_textured_material("Mat_CastIron", *tex_cache["iron"], normal_strength=0.85)
    mats["Mat_BrushedBrass"] = make_textured_material("Mat_BrushedBrass", *tex_cache["brass"], normal_strength=0.65)
    mats["Mat_FirBark"] = make_textured_material("Mat_FirBark", *tex_cache["bark"], normal_strength=1.25)
    mats["Mat_Ballast"] = make_textured_material("Mat_Ballast", *tex_cache["ballast"], normal_strength=1.25)
    mats["Mat_Copper"] = make_textured_material("Mat_Copper", *tex_cache["copper"], normal_strength=0.75)
    mats["Mat_OakBarrel"] = make_textured_material("Mat_OakBarrel", *tex_cache["oak"], normal_strength=1.0)

    # Specialized pure PBR materials
    mats["Mat_SteelRail"] = make_pbr_material("Mat_SteelRail", (0.72, 0.74, 0.78), metallic=0.92, roughness=0.22)
    mats["Mat_GlassBauble_Red"] = make_pbr_material(
        "Mat_GlassBauble_Red", (0.76, 0.05, 0.07), metallic=0.86, roughness=0.10, ior=1.52, coat_weight=0.95, coat_roughness=0.04
    )
    mats["Mat_GlassBauble_Gold"] = make_pbr_material(
        "Mat_GlassBauble_Gold", (0.94, 0.72, 0.18), metallic=0.92, roughness=0.12, ior=1.52, coat_weight=0.95, coat_roughness=0.04
    )
    mats["Mat_GlassBauble_Silver"] = make_pbr_material(
        "Mat_GlassBauble_Silver", (0.88, 0.91, 0.95), metallic=0.94, roughness=0.07, ior=1.52, coat_weight=0.95, coat_roughness=0.03
    )
    mats["Mat_GlassBauble_Emerald"] = make_pbr_material(
        "Mat_GlassBauble_Emerald", (0.06, 0.54, 0.24), metallic=0.85, roughness=0.14, ior=1.52, coat_weight=0.95, coat_roughness=0.04
    )
    mats["Mat_GlassBauble_Cobalt"] = make_pbr_material(
        "Mat_GlassBauble_Cobalt", (0.08, 0.22, 0.76), metallic=0.86, roughness=0.12, ior=1.52, coat_weight=0.95, coat_roughness=0.04
    )
    mats["Mat_Embers"] = make_pbr_material(
        "Mat_Embers", (0.16, 0.03, 0.01), metallic=0.0, roughness=0.85, emission_color=(1.0, 0.30, 0.04), emission_strength=6.5
    )
    mats["Mat_FirNeedles"] = make_pbr_material("Mat_FirNeedles", (0.06, 0.21, 0.09), metallic=0.0, roughness=0.72)
    mats["Mat_DarkTimber"] = make_pbr_material("Mat_DarkTimber", (0.13, 0.08, 0.05), metallic=0.0, roughness=0.78)
    mats["Mat_StonePlinth"] = make_pbr_material("Mat_StonePlinth", (0.34, 0.33, 0.31), metallic=0.0, roughness=0.86)
    mats["Mat_WarmBulb"] = make_pbr_material(
        "Mat_WarmBulb", (1.0, 0.88, 0.62), metallic=0.0, roughness=0.18, emission_color=(1.0, 0.76, 0.38), emission_strength=6.0
    )
    mats["Mat_StarGlow"] = make_pbr_material(
        "Mat_StarGlow", (1.0, 0.86, 0.45), metallic=0.55, roughness=0.16, emission_color=(1.0, 0.80, 0.34), emission_strength=4.5
    )
    mats["Mat_VelvetRed"] = make_pbr_material("Mat_VelvetRed", (0.48, 0.04, 0.07), metallic=0.0, roughness=0.88)
    mats["Mat_ToyRed"] = make_pbr_material("Mat_ToyRed", (0.72, 0.09, 0.08), metallic=0.0, roughness=0.35, coat_weight=0.4)
    mats["Mat_ToyBlue"] = make_pbr_material("Mat_ToyBlue", (0.10, 0.22, 0.56), metallic=0.0, roughness=0.35, coat_weight=0.4)
    mats["Mat_Gingerbread"] = make_pbr_material("Mat_Gingerbread", (0.45, 0.23, 0.09), metallic=0.0, roughness=0.75)
    mats["Mat_Icing"] = make_pbr_material("Mat_Icing", (0.95, 0.92, 0.88), metallic=0.0, roughness=0.42)
    mats["Mat_Beeswax"] = make_pbr_material("Mat_Beeswax", (0.88, 0.66, 0.24), metallic=0.0, roughness=0.44)
    mats["Mat_Chalkboard"] = make_pbr_material("Mat_Chalkboard", (0.06, 0.07, 0.07), metallic=0.0, roughness=0.90)
    mats["Mat_CeramicMug"] = make_pbr_material("Mat_CeramicMug", (0.58, 0.09, 0.11), metallic=0.0, roughness=0.18, coat_weight=0.7)
    mats["Mat_Orange"] = make_pbr_material("Mat_Orange", (0.92, 0.40, 0.04), metallic=0.0, roughness=0.50)
    mats["Mat_ShutterGreen"] = make_pbr_material("Mat_ShutterGreen", (0.11, 0.24, 0.16), metallic=0.0, roughness=0.62)
    mats["Mat_ChimneyBrick"] = make_pbr_material("Mat_ChimneyBrick", (0.44, 0.18, 0.13), metallic=0.0, roughness=0.84)
    mats["Mat_ClockDial"] = make_pbr_material(
        "Mat_ClockDial", (0.96, 0.92, 0.82), metallic=0.0, roughness=0.30, emission_color=(1.0, 0.88, 0.64), emission_strength=0.65
    )
    mats["Mat_Ice"] = make_pbr_material("Mat_Ice", (0.82, 0.92, 0.99), metallic=0.0, roughness=0.10, ior=1.31, coat_weight=0.9)
    mats["Mat_DarkWindow"] = make_pbr_material("Mat_DarkWindow", (0.06, 0.09, 0.14), metallic=0.15, roughness=0.12, ior=1.52, coat_weight=0.85)
    mats["Mat_Coal"] = make_pbr_material("Mat_Coal", (0.04, 0.04, 0.045), metallic=0.04, roughness=0.86)
    # Smooth deep Victorian charcoal-black matte felt for Snowmen top hats (distinct from cracked anthracite Mat_Coal!)
    mats["Mat_TopHatFelt"] = make_pbr_material("Mat_TopHatFelt", (0.022, 0.022, 0.028), metallic=0.0, roughness=0.88)
    # Untextured stall signboard placeholders — upgraded at runtime by MarketLoader to 1898 painted calligraphy!
    for si in range(1, 7):
        mats[f"Mat_Sign_Stall{si}"] = make_pbr_material(f"Mat_Sign_Stall{si}", (0.18, 0.08, 0.06), metallic=0.04, roughness=0.62)
    mats["Mat_Collider"] = make_pbr_material("Mat_Collider", (0.2, 0.8, 0.2), metallic=0.0, roughness=1.0)
    return mats


def create_train_materials(tex_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict[str, bpy.types.Material]:
    mats: dict[str, bpy.types.Material] = {}
    mats["Mat_LocoBoiler"] = make_textured_material("Mat_LocoBoiler", *tex_cache["boiler"], normal_strength=0.95, coat_weight=0.45, coat_roughness=0.18)
    mats["Mat_CastIron"] = make_textured_material("Mat_CastIron", *tex_cache["iron"], normal_strength=0.85)
    mats["Mat_BrushedBrass"] = make_textured_material("Mat_BrushedBrass", *tex_cache["brass"], normal_strength=0.65)
    mats["Mat_Coal"] = make_textured_material("Mat_Coal", *tex_cache["coal"], normal_strength=1.25)
    mats["Mat_SpruceTimber"] = make_textured_material("Mat_SpruceTimber", *tex_cache["timber"], normal_strength=0.95)
    mats["Mat_Snow"] = make_textured_material("Mat_Snow", *tex_cache["snow"], normal_strength=0.75)

    mats["Mat_SteelRail"] = make_pbr_material("Mat_SteelRail", (0.76, 0.78, 0.82), metallic=0.94, roughness=0.20)
    mats["Mat_LocoCrimson"] = make_pbr_material(
        "Mat_LocoCrimson", (0.58, 0.05, 0.06), metallic=0.25, roughness=0.26, coat_weight=0.65, coat_roughness=0.12
    )
    mats["Mat_Embers"] = make_pbr_material(
        "Mat_Embers", (0.18, 0.03, 0.01), metallic=0.0, roughness=0.85, emission_color=(1.0, 0.34, 0.05), emission_strength=8.0
    )
    mats["Mat_WarmBulb"] = make_pbr_material(
        "Mat_WarmBulb", (1.0, 0.90, 0.66), metallic=0.0, roughness=0.15, emission_color=(1.0, 0.78, 0.40), emission_strength=7.5
    )
    mats["Mat_FrostedWindow"] = make_pbr_material(
        "Mat_FrostedWindow", (0.98, 0.76, 0.36), metallic=0.0, roughness=0.22, ior=1.52, emission_color=(1.0, 0.68, 0.24), emission_strength=2.6
    )
    mats["Mat_VelvetRed"] = make_pbr_material("Mat_VelvetRed", (0.50, 0.05, 0.08), metallic=0.0, roughness=0.88)
    mats["Mat_FirNeedles"] = make_pbr_material("Mat_FirNeedles", (0.06, 0.22, 0.09), metallic=0.0, roughness=0.72)
    mats["Mat_GlassBauble_Gold"] = make_pbr_material(
        "Mat_GlassBauble_Gold", (0.94, 0.72, 0.18), metallic=0.92, roughness=0.10, ior=1.52, coat_weight=0.95
    )
    mats["Mat_GiftWrap_Red"] = make_pbr_material("Mat_GiftWrap_Red", (0.74, 0.08, 0.10), metallic=0.05, roughness=0.40)
    mats["Mat_GiftWrap_Green"] = make_pbr_material("Mat_GiftWrap_Green", (0.09, 0.42, 0.18), metallic=0.05, roughness=0.40)
    mats["Mat_GiftWrap_Blue"] = make_pbr_material("Mat_GiftWrap_Blue", (0.10, 0.24, 0.62), metallic=0.05, roughness=0.40)
    mats["Mat_GiftWrap_Gold"] = make_pbr_material("Mat_GiftWrap_Gold", (0.88, 0.68, 0.18), metallic=0.65, roughness=0.25)
    return mats


# =============================================================================
# CLOSED NARROW-GAUGE TRACK SPLINE (~47.2m x 37.0m KIDNEY-OVAL)
# =============================================================================

def _smoothstep5(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def generate_track_spline(num_control_points: int = 128) -> dict:
    """
    Generate a C^2 smooth closed narrow-gauge track loop in Three.js Y-up coordinates:
      - Bounds: x in [-23.6, +23.6], z in [-18.5, +18.5] (strictly within [-24, 24] x [-19, 19])
      - Dead straight at z = +18.5 for x in [4.5, 17.0] through Winterbahn Station (12.5, 0.16, 18.5)
      - Gentle scenic kidney sweep on the south-west and north-center, keeping >= 3.3m clear of all stalls
      - Uniform arc-length spacing with an exact control point at (12.5, 0.16, 18.5) so BOTH
        Three.js curve.getPoint(stationT) and curve.getPointAt(stationT) hit stationPosition exactly.
    """
    raw: list[tuple[float, float]] = []

    def add_line(p0: tuple[float, float], p1: tuple[float, float], n: int) -> None:
        for i in range(n):
            u = i / n
            raw.append((p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u))

    def add_arc(cx: float, cz: float, r: float, a0: float, a1: float, n: int) -> None:
        for i in range(n):
            a = a0 + (a1 - a0) * (i / n)
            raw.append((cx + r * math.cos(a), cz + r * math.sin(a)))

    # Counter-clockwise in (x, z) -> travels +X along south straight (z = +18.5)
    # 1. South station straight: x in [4.5, 17.0], z = +18.5 (exact straight through x=12.5)
    add_line((4.5, 18.5), (17.0, 18.5), 160)

    # 2. SE corner arc: (17.0, 18.5) -> (23.6, 11.9), center (17.0, 11.9), R = 6.6
    add_arc(17.0, 11.9, 6.6, math.pi * 0.5, 0.0, 120)

    # 3. East straight: x = +23.6, z from +11.9 to -11.5
    add_line((23.6, 11.9), (23.6, -11.5), 220)

    # 4. NE corner arc: (23.6, -11.5) -> (16.6, -18.5), center (16.6, -11.5), R = 7.0
    add_arc(16.6, -11.5, 7.0, 0.0, -math.pi * 0.5, 120)

    # 5. North scenic stretch: x from +16.6 to -16.6 with gentle 0.75m inward wave at open center
    n_north = 280
    for i in range(n_north):
        u = i / n_north
        x = 16.6 - 33.2 * u
        # Smooth bell localized in |x| < 5.2 (wide open gap between Stalls 2 & 3)
        if abs(x) < 5.2:
            bell = math.cos(math.pi * 0.5 * (x / 5.2)) ** 2
            z = -18.5 + 0.75 * bell
        else:
            z = -18.5
        raw.append((x, z))

    # 6. NW corner arc: (-16.6, -18.5) -> (-23.6, -11.5), center (-16.6, -11.5), R = 7.0
    add_arc(-16.6, -11.5, 7.0, -math.pi * 0.5, -math.pi, 120)

    # 7. West straight: x = -23.6, z from -11.5 to +10.2
    add_line((-23.6, -11.5), (-23.6, 10.2), 200)

    # 8. SW corner arc: (-23.6, +10.2) -> (-16.6, +17.2), center (-16.6, +10.2), R = 7.0
    add_arc(-16.6, 10.2, 7.0, math.pi, math.pi * 0.5, 120)

    # 9. South-West kidney blend: (-16.6, +17.2) -> (+4.5, +18.5), gentle inward dip around x=-9.5 (z=16.55)
    n_sw = 220
    for i in range(n_sw):
        u = i / n_sw
        x = -16.6 + (4.5 - (-16.6)) * u
        base_z = 17.2 + (18.5 - 17.2) * _smoothstep5(u)
        dip = -1.15 * (math.sin(math.pi * u) ** 2) * (1.0 - _smoothstep5((u - 0.55) / 0.45))
        raw.append((x, base_z + dip))

    # Compute dense cumulative arc length
    pts_dense = np.array(raw, dtype=np.float64)
    diffs = np.roll(pts_dense, -1, axis=0) - pts_dense
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_s[-1])

    # Find exact arc-length position of Winterbahn station (12.5, 18.5) on segment 1
    d_station = np.hypot(pts_dense[:, 0] - STATION_POS[0], pts_dense[:, 1] - STATION_POS[2])
    st_idx = int(np.argmin(d_station))
    # Refine along the local straight segment
    s_station = float(cum_s[st_idx] + (STATION_POS[0] - pts_dense[st_idx, 0]))

    # Choose k so station sits cleanly near t ~ 0.55 (away from seam 0/1)
    station_k = round(0.55 * num_control_points)
    ds = total_len / num_control_points
    s_start = (s_station - station_k * ds) % total_len

    def sample_at_s(s_val: float) -> tuple[float, float]:
        s_mod = s_val % total_len
        idx = int(np.searchsorted(cum_s, s_mod, side="right")) - 1
        idx = max(0, min(len(pts_dense) - 1, idx))
        s0 = cum_s[idx]
        sl = max(seg_lens[idx], 1e-12)
        a = (s_mod - s0) / sl
        p0 = pts_dense[idx]
        p1 = pts_dense[(idx + 1) % len(pts_dense)]
        return (float(p0[0] + (p1[0] - p0[0]) * a), float(p0[1] + (p1[1] - p0[1]) * a))

    control_pts: list[list[float]] = []
    for k in range(num_control_points):
        if k == station_k:
            control_pts.append([round(STATION_POS[0], 6), RAIL_HEIGHT, round(STATION_POS[2], 6)])
        else:
            x, z = sample_at_s(s_start + k * ds)
            control_pts.append([round(x, 6), RAIL_HEIGHT, round(z, 6)])

    station_t = round(station_k / num_control_points, 8)

    # Also build dense Three.js-space sample array for geometry & terrain queries
    dense_samples: list[tuple[float, float, float]] = []
    n_mesh = 256
    for i in range(n_mesh):
        x, z = sample_at_s(s_start + (i / n_mesh) * total_len)
        dense_samples.append((x, RAIL_HEIGHT, z))

    return {
        "closed": True,
        "gauge": TRACK_GAUGE,
        "railHeight": RAIL_HEIGHT,
        "stationT": station_t,
        "stationPosition": [STATION_POS[0], RAIL_HEIGHT, STATION_POS[2]],
        "points": control_pts,
        "_dense": dense_samples,
        "_total_len": total_len,
    }


def catmull_rom_closed_eval(points: Sequence[Sequence[float]], t: float) -> tuple[float, float, float]:
    """Exact centripetal/uniform Three.js CatmullRomCurve3 evaluation (default tension=0.5)."""
    n = len(points)
    p = (t % 1.0) * n
    i = int(math.floor(p)) % n
    w = p - math.floor(p)
    p0 = points[(i - 1) % n]
    p1 = points[i]
    p2 = points[(i + 1) % n]
    p3 = points[(i + 2) % n]
    w2 = w * w
    w3 = w2 * w
    res = []
    for c in range(3):
        v0 = (p2[c] - p0[c]) * 0.5
        v1 = (p3[c] - p1[c]) * 0.5
        val = (2.0 * p1[c] - 2.0 * p2[c] + v0 + v1) * w3 + (-3.0 * p1[c] + 3.0 * p2[c] - 2.0 * v0 - v1) * w2 + v0 * w + p1[c]
        res.append(val)
    return (res[0], res[1], res[2])


# =============================================================================
# TERRAIN HEIGHTFIELD & FOOTPATH / SPLATMAP MODEL
# =============================================================================

class PlazaField:
    """Analytical terrain height & snow/slush/cobblestone splatmap shared by ground & props."""

    def __init__(self, track_dense: Sequence[tuple[float, float, float]]):
        self.track_xz = np.array([(p[0], p[2]) for p in track_dense], dtype=np.float64)
        # Footpath segments connecting central tree promenade to all 6 stalls & platform
        self.segments = [
            # Spokes from tree ring to stall entrances
            ((0.0, 0.0), (-9.2, -4.4)),   # Stall 1
            ((0.0, 0.0), (-6.1, -10.1)),  # Stall 2
            ((0.0, 0.0), (6.1, -10.1)),   # Stall 3
            ((0.0, 0.0), (9.2, -4.4)),    # Stall 4
            ((0.0, 0.0), (-8.9, 5.6)),    # Stall 5
            ((0.0, 0.0), (11.5, 14.5)),   # Stall 6 / Winterbahn
            # Connecting promenade between stalls
            ((-9.2, -4.4), (-6.1, -10.1)),
            ((-6.1, -10.1), (6.1, -10.1)),
            ((6.1, -10.1), (9.2, -4.4)),
            ((-9.2, -4.4), (-8.9, 5.6)),
            ((-8.9, 5.6), (0.0, 6.5)),
            ((0.0, 6.5), (10.5, 14.2)),
            ((9.2, -4.4), (10.8, 12.2)),
            # South entry promenade from player spawn (0, 14.5) through South Entrance Archway (0, 11.2) to Hero Tree
            ((0.0, 4.9), (0.0, 15.2)),
            # Station platform forecourt
            ((7.5, 15.2), (17.5, 15.2)),
        ]
        self.heat_sources = [
            (BRAZIER_STALL4_POS[0], BRAZIER_STALL4_POS[2], 2.5),
            *[(p[0], p[2], 2.4) for p in FIRE_BASKET_POSITIONS],
        ]

    @staticmethod
    def _dist_seg(x: np.ndarray, z: np.ndarray, a: tuple[float, float], b: tuple[float, float]) -> np.ndarray:
        ax, az = a
        bx, bz = b
        dx, dz = bx - ax, bz - az
        l2 = dx * dx + dz * dz + 1e-9
        t = np.clip(((x - ax) * dx + (z - az) * dz) / l2, 0.0, 1.0)
        px = ax + t * dx
        pz = az + t * dz
        return np.hypot(x - px, z - pz)

    def evaluate_grid(self, xs: np.ndarray, zs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized evaluation -> (height_y, snow_R, slush_G, cobble_B)."""
        r = np.hypot(xs, zs)

        # Minimum distance to track centerline
        dx = xs[:, :, None] - self.track_xz[None, None, :, 0]
        dz = zs[:, :, None] - self.track_xz[None, None, :, 1]
        d_track = np.min(np.hypot(dx, dz), axis=2)

        # Minimum distance to worn footpath network + circular tree ring (r ~ 4.8m)
        d_ring = np.abs(r - 4.9)
        d_path = d_ring.copy()
        for a, b in self.segments:
            d_path = np.minimum(d_path, self._dist_seg(xs, zs, a, b))

        # Organic multi-frequency deterministic terrain/snow noise
        n1 = 0.5 + 0.5 * np.sin(xs * 0.27 + 0.4) * np.cos(zs * 0.23 - 0.7)
        n2 = 0.5 + 0.5 * np.sin(xs * 0.71 - zs * 0.63 + 1.2)
        n3 = 0.5 + 0.5 * np.cos(xs * 1.45 + zs * 1.31 - 0.5)
        noise = 0.55 * n1 + 0.30 * n2 + 0.15 * n3

        # 1. Drainage crown (+0.12m at center, smooth Gaussian falloff before track)
        crown = 0.12 * np.exp(-((r / 9.2) ** 2))

        # 2. Worn footpath channels (smooth -0.028m depression along heavily walked paths)
        path_factor = np.exp(-((d_path / 1.85) ** 2))
        footpath_dep = -0.028 * path_factor

        # 3. Gentle perimeter snowdrifts near walls & behind stalls (outside r > 20)
        edge_dist = np.maximum(np.abs(xs), np.abs(zs))
        drift_mask = np.clip((edge_dist - 22.8) / 4.2, 0.0, 1.0)
        snow_drift = (0.08 + 0.12 * noise) * drift_mask

        # 4. Flatten track corridor cleanly to y = 0.0 so ballast & rails sit perfectly level
        track_flat = np.clip((d_track - 1.15) / 1.25, 0.0, 1.0)
        height = (crown + footpath_dep + snow_drift) * track_flat
        # Keep exact +0.12m crown intact at center (far from track)
        height = np.where(r < 1.2, 0.12 * np.exp(-((r / 9.2) ** 2)), height)

        # Splatmap channels in [0, 1]:
        # R = snow depth, G = wet slush puddles / packed ice, B = cobblestone exposure
        heat = np.zeros_like(xs)
        for hx, hz, hr in self.heat_sources:
            heat = np.maximum(heat, np.exp(-((np.hypot(xs - hx, zs - hz) / hr) ** 2)))

        # Cobblestone exposure (B): high on footpaths, under cleared stall fronts, around tree ring
        cobble_b = np.clip(0.88 * path_factor + 0.35 * heat - 0.25 * drift_mask + 0.12 * (noise - 0.5), 0.0, 1.0)
        cobble_b = np.where(d_track < 0.95, 0.15, cobble_b)

        # Wet slush / packed ice (G): footpath shoulders, melted rings around fire baskets & puddles
        shoulder = np.exp(-(((d_path - 1.55) / 0.85) ** 2))
        puddle_noise = np.clip((n2 * 0.6 + n3 * 0.4 - 0.55) * 2.5, 0.0, 1.0)
        slush_g = np.clip(0.55 * shoulder + 0.78 * heat + 0.42 * path_factor * puddle_noise, 0.0, 1.0)

        # Snow depth (R): deep away from paths & heat, zero on cleared cobbles & warm fire rings
        snow_r = np.clip(0.92 * (1.0 - 0.92 * path_factor) * (1.0 - 0.85 * heat) + 0.20 * drift_mask + 0.10 * (noise - 0.5), 0.0, 1.0)
        snow_r = np.where(d_track < 0.75, 0.12 * noise, snow_r)

        return height, snow_r, slush_g, cobble_b

    def height_at(self, tx: float, tz: float) -> float:
        h, _, _, _ = self.evaluate_grid(np.array([[tx]]), np.array([[tz]]))
        return float(h[0, 0])


# =============================================================================
# PART 1: PLAZA GROUND
# =============================================================================

def build_plaza_ground(field: PlazaField, mats: dict[str, bpy.types.Material], col: bpy.types.Collection) -> bpy.types.Object:
    n = 56
    half = 30.6
    xs_1d = np.linspace(-half, half, n + 1)
    zs_1d = np.linspace(-half, half, n + 1)
    xs, zs = np.meshgrid(xs_1d, zs_1d)  # shape (n+1, n+1)
    hs, snow_r, slush_g, cobble_b = field.evaluate_grid(xs, zs)

    bm = bmesh.new()
    verts_grid: list[list[bmesh.types.BMVert]] = []
    for j in range(n + 1):
        row = []
        for i in range(n + 1):
            co = to_blender(xs[j, i], hs[j, i], zs[j, i])
            row.append(bm.verts.new(co))
        verts_grid.append(row)

    uv_tile = bm.loops.layers.uv.new("UVMap")
    uv_ao = bm.loops.layers.uv.new("UV_AO")
    tile_repeat = 18.0

    for j in range(n):
        for i in range(n):
            v00 = verts_grid[j][i]
            v10 = verts_grid[j][i + 1]
            v11 = verts_grid[j + 1][i + 1]
            v01 = verts_grid[j + 1][i]
            # Winding so normal points +Z in Blender (+Y in Three.js)
            f = bm.faces.new((v00, v01, v11, v10))
            f.smooth = True
            f.material_index = 0
            idx_list = [(j, i), (j + 1, i), (j + 1, i + 1), (j, i + 1)]
            for k, lp in enumerate(f.loops):
                jj, ii = idx_list[k]
                u = ii / n
                v = jj / n
                lp[uv_tile].uv = (u * tile_repeat, v * tile_repeat)
                lp[uv_ao].uv = (u, v)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("PlazaGround")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    mesh.materials.append(mats["Mat_PlazaGround"])

    # Float vertex color attribute "Color" -> COLOR_0 in glTF
    # R = snow depth, G = wet slush puddles / packed ice, B = cobblestone exposure
    ca = mesh.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="CORNER")
    mesh.color_attributes.active_color = ca
    mesh.color_attributes.render_color_index = 0

    # Fast lookup from vertex index -> (j, i)
    r_flat = snow_r.ravel()
    g_flat = slush_g.ravel()
    b_flat = cobble_b.ravel()
    n_loops = len(mesh.loops)
    v_indices = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", v_indices)
    rgba = np.empty((n_loops, 4), dtype=np.float32)
    rgba[:, 0] = r_flat[v_indices]
    rgba[:, 1] = g_flat[v_indices]
    rgba[:, 2] = b_flat[v_indices]
    rgba[:, 3] = 1.0
    ca.data.foreach_set("color", rgba.ravel())

    obj = bpy.data.objects.new("PlazaGround", mesh)
    link_obj(obj, col)
    return obj


# =============================================================================
# PART 2: NARROW-GAUGE TRACK (BALLAST, SLEEPERS, TWIN I-PROFILE RAILS)
# =============================================================================

def build_track(track_data: dict, mats: dict[str, bpy.types.Material], col: bpy.types.Collection) -> None:
    dense_three = track_data["_dense"]
    n = len(dense_three)
    pts_b = [to_blender(p[0], 0.0, p[2]) for p in dense_three]
    tangents_b: list[Vector] = []
    for i in range(n):
        t = (pts_b[(i + 1) % n] - pts_b[(i - 1) % n]).normalized()
        tangents_b.append(t)

    # 1. Gravel Ballast Bed (trapezoidal cross-section y=0.0..0.055; 128 smooth segments)
    bm_bal = bmesh.new()
    ballast_profile = [
        (-0.84, -0.02),
        (-0.58, 0.055),
        (0.58, 0.055),
        (0.84, -0.02),
    ]
    pts_bal = pts_b[::2]
    tans_bal = tangents_b[::2]
    bm_add_extruded_profile(bm_bal, pts_bal, tans_bal, ballast_profile, closed=True, mat_idx=0, uv_scale_u=0.6, uv_scale_v=1.5)
    create_mesh_object(
        "TrackBallast",
        bm_bal,
        col,
        materials=mats["Mat_Ballast"],
        smooth_angle_deg=42.0,
        keep_existing_uv=True,
    )

    # 2. Timber Sleepers + Iron Tie-Plates (spaced ~0.86m along closed loop)
    bm_slp = bmesh.new()
    total_len = track_data["_total_len"]
    num_sleepers = int(round(total_len / 0.86))
    # Build cumulative lengths along pts_b
    cum = [0.0]
    for i in range(n):
        cum.append(cum[-1] + (pts_b[(i + 1) % n] - pts_b[i]).length)
    full_l = cum[-1]

    for k in range(num_sleepers):
        s_target = (k / num_sleepers) * full_l
        # Binary search segment
        lo, hi = 0, n - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cum[mid + 1] < s_target:
                lo = mid + 1
            else:
                hi = mid
        seg_l = max(cum[lo + 1] - cum[lo], 1e-9)
        a = (s_target - cum[lo]) / seg_l
        p0, p1 = pts_b[lo], pts_b[(lo + 1) % n]
        pos = p0.lerp(p1, a)
        tan = (p1 - p0).normalized()
        yaw = math.atan2(tan.y, tan.x)
        # Sleeper timber: length 1.18m perpendicular to track (local Y), width 0.16m along track (local X)
        bm_add_box(bm_slp, (pos.x, pos.y, 0.062), (0.155, 1.18, 0.066), rot=(0.0, 0.0, yaw), mat_idx=0)
        # Twin cast-iron rail tie plates at +-half_gauge (on alternate sleepers to stay lean)
        if k % 2 == 0:
            right = Vector((tan.y, -tan.x, 0.0))
            for side_s in (-1.0, 1.0):
                tp = pos + right * (side_s * TRACK_GAUGE * 0.5)
                bm_add_box(bm_slp, (tp.x, tp.y, 0.098), (0.11, 0.095, 0.010), rot=(0.0, 0.0, yaw), mat_idx=1)

    create_mesh_object(
        "TrackSleepers",
        bm_slp,
        col,
        materials=[mats["Mat_SpruceTimber"], mats["Mat_CastIron"]],
        uv_scale=0.8,
        smooth_angle_deg=25.0,
    )

    # 3. Twin Extruded Steel I-Profile (Vignoles) Rails at exact gauge 0.75m, railhead top y = 0.160m
    bm_rails = bmesh.new()
    # Lean 6-vertex Vignoles rail profile (exact 0.75m gauge, railhead top exact 0.160m)
    rail_cross = [
        (-0.028, 0.095),
        (-0.010, 0.118),
        (-0.016, 0.160),
        (0.016, 0.160),
        (0.010, 0.118),
        (0.028, 0.095),
    ]
    half_g = TRACK_GAUGE * 0.5
    # 192 smooth spline segments for rails (still exact 0.75m gauge & 0.160m railhead contact!)
    n_rail = 192
    pts_r = []
    for ri in range(n_rail):
        f_idx = (ri / n_rail) * n
        i0 = int(f_idx) % n
        i1 = (i0 + 1) % n
        pts_r.append(pts_b[i0].lerp(pts_b[i1], f_idx - int(f_idx)))
    tans_r = [(pts_r[(ri + 1) % n_rail] - pts_r[(ri - 1) % n_rail]).normalized() for ri in range(n_rail)]
    for side_s in (-1.0, 1.0):
        offset_prof = [(ox + side_s * half_g, oz) for ox, oz in rail_cross]
        bm_add_extruded_profile(bm_rails, pts_r, tans_r, offset_prof, closed=True, mat_idx=0, uv_scale_u=1.0, uv_scale_v=1.0)

    create_mesh_object(
        "TrackRails",
        bm_rails,
        col,
        materials=mats["Mat_SteelRail"],
        smooth_angle_deg=35.0,
        keep_existing_uv=True,
    )


# =============================================================================
# PART 3: PERIMETER HALF-TIMBERED ALPINE FACHWERK FACADES (ALL 4 SIDES)
# =============================================================================

def _build_fachwerk_house_bm(
    width: float,
    depth: float,
    stories: int,
    gable_front: bool,
    plaster_idx: int,
    seed: int,
) -> bmesh.types.BMesh:
    """
    Build one multi-story Alpine Fachwerk building in local Blender coordinates:
      - Front street face at local y = -depth/2 (facing -Y Blender / +Z Three.js)
      - Base sits at z = -0.25 (sunk into ground) up to ridge height.
    Material indices:
      0: plaster (Mat_Fachwerk or variant)
      1: Mat_DarkTimber (Fachwerk beams/frames)
      2: Mat_StonePlinth
      3: Mat_ShingleRoof
      4: Mat_Snow
      5: Mat_FrostedWindow
      6: Mat_ShutterGreen
      7: Mat_ChimneyBrick
      8: Mat_SpruceTimber (doors/eaves)
      9: Mat_Ice (icicles)
    """
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()

    h_ground = 2.95
    h_story = 2.65
    wall_top = h_ground + (stories - 1) * h_story
    fy = -depth * 0.5  # front street wall Y in Blender

    # Ground-floor rusticated stone base
    bm_add_box(bm, (0.0, 0.0, h_ground * 0.5 - 0.12), (width, depth, h_ground + 0.24), mat_idx=2)

    # Ground-floor arched/framed timber door & shopfront shutters
    door_x = rng.uniform(-width * 0.26, width * 0.26)
    bm_add_box(bm, (door_x, fy - 0.06, 1.15), (1.32, 0.14, 2.30), mat_idx=1)
    bm_add_box(bm, (door_x, fy - 0.04, 1.12), (1.06, 0.10, 2.15), mat_idx=8)
    # Stone lintel, snowy door awning + crystalline door-awning icicles
    bm_add_box(bm, (door_x, fy - 0.32, 2.40), (1.65, 0.65, 0.10), rot=(0.22, 0.0, 0.0), mat_idx=3)
    bm_add_snow_blanket_slope(
        bm,
        center=(door_x, fy - 0.34, 2.44),
        width=1.68,
        slope_len=0.68,
        thickness=0.11,
        rot=(0.22, 0.0, 0.0),
        eave_dir=-1.0,
        nx=3,
        ny=2,
        seed=seed + 3,
        mat_idx=4,
    )

    # Banked organic snowdrifts tucked along stone foundation plinth (leaving shoveled clearing at door)
    left_end = door_x - 0.85
    if left_end > -width * 0.46 + 0.45:
        bm_add_snowdrift_bank(
            bm,
            (-width * 0.49, fy - 0.02, 0.02),
            (left_end, fy - 0.02, 0.02),
            width=rng.uniform(0.72, 0.94),
            height=rng.uniform(0.36, 0.52),
            outward_dir=(0.0, -1.0),
            segments=3,
            seed=seed + 11,
            mat_idx=4,
        )
    right_start = door_x + 0.85
    if right_start < width * 0.46 - 0.45:
        bm_add_snowdrift_bank(
            bm,
            (right_start, fy - 0.02, 0.02),
            (width * 0.49, fy - 0.02, 0.02),
            width=rng.uniform(0.72, 0.94),
            height=rng.uniform(0.36, 0.52),
            outward_dir=(0.0, -1.0),
            segments=3,
            seed=seed + 17,
            mat_idx=4,
        )

    # Upper jettied plaster stories (+0.24m overhang)
    jet = 0.24
    upper_w = width + 0.04
    upper_d = depth + jet
    upper_cy = -jet * 0.5
    upper_fy = upper_cy - upper_d * 0.5
    upper_h = max(0.5, wall_top - h_ground)
    bm_add_box(bm, (0.0, upper_cy, h_ground + upper_h * 0.5), (upper_w, upper_d, upper_h), mat_idx=plaster_idx)

    # Corbel brackets under overhang
    n_corbels = max(3, int(width // 2.3) + 1)
    for ci in range(n_corbels):
        cx = -width * 0.45 + (width * 0.90) * (ci / max(1, n_corbels - 1))
        bm_add_box(bm, (cx, fy - 0.12, h_ground - 0.16), (0.16, 0.32, 0.32), rot=(0.45, 0.0, 0.0), mat_idx=1)

    # Helper for recessed wooden window frames, 3D mullions, projecting drip lintel & rounded snow-sill ledge!
    def _add_recessed_window(
        wx: float,
        wall_y: float,
        wz: float,
        win_w: float,
        win_h: float,
        is_lit: bool,
        add_shutters: bool = True,
        full_mullions: bool = False,
    ) -> None:
        hw, hh = win_w * 0.5, win_h * 0.5
        fr_t = 0.090
        frame_y = wall_y - 0.070
        frame_d = 0.150
        # Unified recessed timber header drip-lintel + left/right casing jambs + projecting wooden sill (real shadow depth!)
        bm_add_box(bm, (wx, wall_y - 0.095, wz + hh + fr_t * 0.55), (win_w + 0.28, 0.20, fr_t * 1.15), mat_idx=1)
        bm_add_box(bm, (wx - hw - fr_t * 0.5, frame_y, wz), (fr_t, frame_d, win_h), mat_idx=1)
        bm_add_box(bm, (wx + hw + fr_t * 0.5, frame_y, wz), (fr_t, frame_d, win_h), mat_idx=1)
        bm_add_box(bm, (wx, wall_y - 0.105, wz - hh - fr_t * 0.55), (win_w + 0.28, 0.22, fr_t * 1.15), mat_idx=8)
        # Soft rounded snow-ledge cushion resting atop the projecting wooden sill
        bm_add_cylinder(
            bm,
            (wx, wall_y - 0.135, wz - hh - fr_t * 0.02),
            0.052,
            0.046,
            win_w + 0.18,
            segments=5 if full_mullions else 4,
            rot=(0.0, math.pi * 0.5, 0.0),
            mat_idx=4,
        )
        # Crisp 3D dark-timber casement cross-mullions on close-up ground shopfront windows (upper panes use TSL muntins!)
        if full_mullions:
            mull_y = wall_y - 0.052
            bm_add_box(bm, (wx, mull_y, wz), (0.046, 0.045, win_h), mat_idx=1)
            bm_add_box(bm, (wx, mull_y, wz + hh * 0.24), (win_w, 0.045, 0.046), mat_idx=1)
        # Recessed frosted glowing (or quiet twilight) glass pane cleanly inside casing (zero z-fighting!)
        q_y = wall_y - 0.028
        v0 = bm.verts.new(Vector((wx - hw, q_y, wz - hh)))
        v1 = bm.verts.new(Vector((wx + hw, q_y, wz - hh)))
        v2 = bm.verts.new(Vector((wx + hw, q_y, wz + hh)))
        v3 = bm.verts.new(Vector((wx - hw, q_y, wz + hh)))
        wf = bm.faces.new((v0, v1, v2, v3))
        wf.material_index = 5 if is_lit else 10
        apply_face_unit_uv(wf, uv_layer)
        # Framed open green wooden shutters flanking upper windows
        if add_shutters:
            sh_w = win_w * 0.43
            for ss in (-1.0, 1.0):
                sh_cx = wx + ss * (hw + sh_w * 0.5 + 0.10)
                bm_add_box(bm, (sh_cx, wall_y - 0.06, wz), (sh_w, 0.05, win_h), mat_idx=6)

    # Protruding 3D Fachwerk half-timbering on front face
    beam_d = 0.10
    beam_w = 0.16
    bays = max(2, int(round(width / 2.65)))
    for st in range(stories - 1):
        z0 = h_ground + st * h_story
        z1 = z0 + h_story
        bm_add_box(bm, (0.0, upper_fy - 0.02, z0 + 0.07), (upper_w + 0.04, beam_d, beam_w), mat_idx=1)
        bm_add_box(bm, (0.0, upper_fy - 0.02, z1 - 0.07), (upper_w + 0.04, beam_d, beam_w), mat_idx=1)
        for bi in range(bays + 1):
            px = -upper_w * 0.5 + upper_w * (bi / bays)
            bm_add_box(bm, (px, upper_fy - 0.02, (z0 + z1) * 0.5), (beam_w, beam_d, h_story), mat_idx=1)
        bay_w = upper_w / bays
        spandrel_h = 0.72
        spandrel_cz = z0 + 0.45
        for side_s in (-1.0, 1.0):
            bx = side_s * (upper_w * 0.5 - bay_w * 0.5)
            diag_len = math.hypot(bay_w * 0.82, spandrel_h)
            ang = math.atan2(spandrel_h, bay_w * 0.82)
            bm_add_box(bm, (bx, upper_fy - 0.015, spandrel_cz), (diag_len, beam_d * 0.85, 0.11), rot=(0.0, ang, 0.0), mat_idx=1)
            bm_add_box(bm, (bx, upper_fy - 0.015, spandrel_cz), (diag_len, beam_d * 0.85, 0.11), rot=(0.0, -ang, 0.0), mat_idx=1)

        # Warm frosted mullioned windows with recessed frames, sill snow ledges & framed shutters
        for bi in range(bays):
            wx = -upper_w * 0.5 + (bi + 0.5) * bay_w
            wz = z0 + 1.48
            win_w = min(1.12, bay_w * 0.50)
            _add_recessed_window(wx, upper_fy, wz, win_w, 1.28, is_lit=(rng.random() < 0.82), add_shutters=True, full_mullions=False)

    # Ground floor shopfront lit mullioned window(s) away from door
    for side_s in (-1.0, 1.0):
        gwx = side_s * width * 0.28
        if abs(gwx - door_x) > 1.45:
            _add_recessed_window(gwx, fy, 1.50, 1.45, 1.35, is_lit=True, add_shutters=False, full_mullions=True)

    # Steeply pitched roof + sculpted pillowy snowdrifts + refined dormers + chimneys
    roof_h = rng.uniform(3.4, 4.8)
    eave_over = 0.65
    if gable_front:
        g_y0, g_y1 = upper_fy, upper_cy + upper_d * 0.5
        hw = upper_w * 0.5
        fv0 = bm.verts.new(Vector((-hw, g_y0, wall_top)))
        fv1 = bm.verts.new(Vector((hw, g_y0, wall_top)))
        fv2 = bm.verts.new(Vector((0.0, g_y0, wall_top + roof_h)))
        bv0 = bm.verts.new(Vector((-hw, g_y1, wall_top)))
        bv1 = bm.verts.new(Vector((hw, g_y1, wall_top)))
        bv2 = bm.verts.new(Vector((0.0, g_y1, wall_top + roof_h)))
        for verts_f in [(fv0, fv1, fv2), (bv1, bv0, bv2), (fv1, bv1, bv2, fv2), (bv0, fv0, fv2, bv2)]:
            f = bm.faces.new(verts_f)
            f.material_index = plaster_idx
        # Gable Fachwerk framing + bargeboard timber beams + recessed mullioned attic window
        bm_add_box(bm, (0.0, g_y0 - 0.03, wall_top + roof_h * 0.45), (0.16, 0.08, roof_h * 0.85), mat_idx=1)
        bm_add_box(bm, (0.0, g_y0 - 0.03, wall_top + roof_h * 0.54), (upper_w * 0.48, 0.08, 0.15), mat_idx=1)
        _add_recessed_window(0.0, g_y0, wall_top + roof_h * 0.34, 0.86, 0.96, is_lit=True, add_shutters=False)

        # Two pitched roof slopes + sculpted pillowy snowdrifts + rounded snow ridge + front bargeboards & icicles
        slope_len = math.hypot(hw + eave_over, roof_h + 0.25)
        slope_ang = math.atan2(roof_h, hw)
        roof_depth = upper_d + eave_over * 1.4
        front_gable_y = upper_cy - roof_depth * 0.5 + 0.06
        for side_s in (-1.0, 1.0):
            cx = side_s * (hw * 0.5 + 0.12)
            cz = wall_top + roof_h * 0.5 + 0.02
            bm_add_box(bm, (cx, upper_cy, cz), (slope_len, roof_depth, 0.18), rot=(0.0, side_s * slope_ang, 0.0), mat_idx=3)
            bm_add_snow_blanket_slope(
                bm,
                center=(cx, upper_cy, cz + 0.11),
                width=roof_depth + 0.06,
                slope_len=slope_len + 0.08,
                thickness=0.18,
                rot=(slope_ang, 0.0, math.pi * 0.5 if side_s > 0 else -math.pi * 0.5),
                eave_dir=-1.0,
                nx=4,
                ny=2,
                seed=seed + (31 if side_s > 0 else 47),
                mat_idx=4,
            )
            # Carved dark-timber front gable bargeboards
            p_peak = (side_s * 0.16, front_gable_y, wall_top + roof_h + 0.02)
            p_eave = (side_s * (hw + eave_over * 0.78), front_gable_y, wall_top - 0.22)
            bm_add_bar(bm, p_peak, p_eave, width=0.14, thickness=0.18, mat_idx=1)
            bm_add_icicle_cluster(
                bm,
                (side_s * 0.26, front_gable_y - 0.06, wall_top + roof_h - 0.08),
                (side_s * (hw + eave_over * 0.68), front_gable_y - 0.06, wall_top - 0.24),
                num_clusters=1,
                seed=seed + (31 if side_s > 0 else 47),
                mat_idx=9,
                min_len=0.18,
                max_len=0.44,
                max_rad=0.022,
            )
        # Soft rounded snow ridge roll & turned gable peak finial
        bm_add_cylinder(bm, (0.0, upper_cy, wall_top + roof_h + 0.22), 0.20, 0.20, roof_depth + 0.06, segments=6, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=4)
        bm_add_cylinder(bm, (0.0, front_gable_y, wall_top + roof_h + 0.42), 0.06, 0.02, 0.65, segments=6, mat_idx=1)
    else:
        # Eave-front pitched roof (ridge parallel to street X)
        hd = upper_d * 0.5
        slope_len = math.hypot(hd + eave_over, roof_h + 0.25)
        slope_ang = math.atan2(roof_h, hd)
        roof_w = upper_w + 0.55
        for side_s in (-1.0, 1.0):
            sx = side_s * (upper_w * 0.5)
            v0 = bm.verts.new(Vector((sx, upper_cy - hd, wall_top)))
            v1 = bm.verts.new(Vector((sx, upper_cy + hd, wall_top)))
            v2 = bm.verts.new(Vector((sx, upper_cy, wall_top + roof_h)))
            f = bm.faces.new((v0, v1, v2) if side_s > 0 else (v1, v0, v2))
            f.material_index = plaster_idx
        for side_s in (-1.0, 1.0):
            cy = upper_cy + side_s * (hd * 0.5 + 0.12)
            cz = wall_top + roof_h * 0.5 + 0.02
            bm_add_box(bm, (0.0, cy, cz), (roof_w, slope_len, 0.18), rot=(-side_s * slope_ang, 0.0, 0.0), mat_idx=3)
            if side_s < 0.0:
                bm_add_snow_blanket_slope(
                    bm,
                    center=(0.0, cy, cz + 0.10),
                    width=roof_w + 0.06,
                    slope_len=slope_len + 0.08,
                    thickness=0.19,
                    rot=(-side_s * slope_ang, 0.0, 0.0),
                    eave_dir=-1.0,
                    nx=4,
                    ny=2,
                    seed=seed + 71,
                    mat_idx=4,
                )
        bm_add_cylinder(bm, (0.0, upper_cy, wall_top + roof_h + 0.22), 0.20, 0.20, roof_w + 0.06, segments=5, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=4)

        eave_y = upper_fy - eave_over * 0.78
        eave_z = wall_top - 0.22
        bm_add_icicle_cluster(
            bm,
            (-width * 0.46, eave_y - 0.04, eave_z),
            (width * 0.46, eave_y - 0.04, eave_z),
            num_clusters=2,
            seed=seed + 79,
            mat_idx=9,
            min_len=0.20,
            max_len=0.48,
            max_rad=0.022,
        )

        # 1 or 2 sculpted Alpine pitched dormer windows with triangular gables, 3D mullions & rounded snow caps!
        n_dormers = 2 if width > 10.2 else 1
        for di in range(n_dormers):
            dx = (-width * 0.22 + width * 0.44 * di) if n_dormers == 2 else 0.0
            dy = upper_fy + 0.52
            dz = wall_top + roof_h * 0.44
            dw, dd, dh = 1.38, 1.48, 1.24
            bm_add_box(bm, (dx, dy, dz), (dw, dd, dh), mat_idx=plaster_idx)
            # Triangular gable front above dormer box
            df_y = dy - dd * 0.5
            dg_z0 = dz + dh * 0.5
            dg_h = 0.62
            dv0 = bm.verts.new(Vector((dx - dw * 0.5, df_y, dg_z0)))
            dv1 = bm.verts.new(Vector((dx + dw * 0.5, df_y, dg_z0)))
            dv2 = bm.verts.new(Vector((dx, df_y, dg_z0 + dg_h)))
            f_dg = bm.faces.new((dv0, dv1, dv2))
            f_dg.material_index = plaster_idx
            # Carved dark-timber corner dormer posts & gable bargeboards
            for ss in (-1.0, 1.0):
                bm_add_box(bm, (dx + ss * (dw * 0.5 - 0.04), df_y - 0.02, dz), (0.09, 0.10, dh), mat_idx=1)
                bm_add_bar(bm, (dx + ss * (dw * 0.5 + 0.10), df_y - 0.04, dg_z0 - 0.04), (dx, df_y - 0.04, dg_z0 + dg_h + 0.04), width=0.08, thickness=0.10, mat_idx=1)
            # Recessed mullioned dormer window with sill snow cushion!
            _add_recessed_window(dx, df_y, dz - 0.04, 0.82, 0.86, is_lit=True, add_shutters=False)
            # Dormer pitched shingle roof + rounded snow cap & ridge pillow
            for ss in (-1.0, 1.0):
                bm_add_box(bm, (dx + ss * 0.43, dy - 0.10, dg_z0 + 0.30), (0.98, 1.76, 0.11), rot=(0.0, ss * 0.72, 0.0), mat_idx=3)
                bm_add_box(bm, (dx + ss * 0.43, dy - 0.10, dg_z0 + 0.40), (1.00, 1.80, 0.12), rot=(0.0, ss * 0.72, 0.0), mat_idx=4)
            bm_add_cylinder(bm, (dx, dy - 0.10, dg_z0 + dg_h + 0.15), 0.12, 0.12, 1.82, segments=6, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=4)

    # Brick Chimney with snow cap
    ch_x = rng.uniform(-width * 0.28, width * 0.28)
    ch_y = upper_cy + rng.uniform(-0.3, 0.6)
    ch_z = wall_top + roof_h * 0.72
    bm_add_box(bm, (ch_x, ch_y, ch_z), (0.72, 0.72, 2.2), mat_idx=7)
    bm_add_box(bm, (ch_x, ch_y, ch_z + 1.12), (0.86, 0.86, 0.14), mat_idx=2)
    bm_add_box(bm, (ch_x, ch_y, ch_z + 1.22), (0.82, 0.82, 0.09), mat_idx=4)
    bm_add_cylinder(bm, (ch_x - 0.14, ch_y, ch_z + 1.38), 0.11, 0.09, 0.36, segments=8, mat_idx=7)
    bm_add_cylinder(bm, (ch_x + 0.14, ch_y, ch_z + 1.38), 0.11, 0.09, 0.36, segments=8, mat_idx=7)

    # Apply box UVs to non-window faces only
    for face in bm.faces:
        if face.material_index in (5, 10):
            continue
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in face.loops:
            co = lp.vert.co
            if az >= ax and az >= ay:
                lp[uv_layer].uv = (co.x * 0.35, co.y * 0.35)
            elif ax >= ay and ax >= az:
                lp[uv_layer].uv = (co.y * 0.35, co.z * 0.35)
            else:
                lp[uv_layer].uv = (co.x * 0.35, co.z * 0.35)
    return bm


def build_perimeter_facades(mats: dict[str, bpy.types.Material], col: bpy.types.Collection) -> None:
    """Enclose all 4 sides of the 60m x 60m town square with Alpine Fachwerk facades & corner towers."""
    plaster_mats = [
        mats["Mat_Fachwerk"],
        mats["Mat_Fachwerk_Ochre"],
        mats["Mat_Fachwerk_Terracotta"],
        mats["Mat_Fachwerk_Sage"],
        mats["Mat_Fachwerk_Rose"],
    ]
    shared_rest = [
        mats["Mat_DarkTimber"],
        mats["Mat_StonePlinth"],
        mats["Mat_ShingleRoof"],
        mats["Mat_Snow"],
        mats["Mat_FrostedWindow"],
        mats["Mat_ShutterGreen"],
        mats["Mat_ChimneyBrick"],
        mats["Mat_SpruceTimber"],
        mats["Mat_Ice"],
        mats["Mat_DarkWindow"],
    ]

    # 4 sides: (side_name, axis_positions, fixed_coord, is_x_wall, yaw_to_face_center)
    # Remember: local front is -Y Blender (+Z Three.js).
    # North wall (tz = -28.0) faces +Z (yaw = 0)
    # South wall (tz = +28.0) faces -Z (yaw = pi)
    # West wall  (tx = -28.0) faces +X (yaw = +pi/2)
    # East wall  (tx = +28.0) faces -X (yaw = -pi/2)
    sides = [
        ("North", -28.2, False, 0.0, [(-22.0, 9.2), (-12.8, 9.4), (-3.8, 8.8), (5.0, 9.0), (14.0, 9.2), (22.6, 8.6)]),
        ("South", 28.2, False, math.pi, [(-22.2, 9.0), (-13.0, 9.4), (-3.8, 9.2), (5.2, 9.0), (14.2, 9.2), (22.6, 8.6)]),
        ("West", -28.2, True, math.pi * 0.5, [(-21.8, 9.2), (-12.5, 9.4), (-3.2, 9.2), (6.0, 9.2), (15.0, 9.0), (22.8, 8.4)]),
        ("East", 28.2, True, -math.pi * 0.5, [(-21.8, 9.2), (-12.5, 9.4), (-3.2, 9.2), (6.0, 9.2), (15.0, 9.0), (22.8, 8.4)]),
    ]

    house_idx = 0
    for side_name, fixed_c, is_x, yaw, slots in sides:
        for slot_i, (along, width) in enumerate(slots):
            house_idx += 1
            depth = RNG.uniform(3.9, 4.5)
            stories = RNG.choice([3, 3, 4])
            gable = (slot_i + house_idx) % 2 == 0
            p_mat = plaster_mats[house_idx % len(plaster_mats)]
            stagger = RNG.uniform(-0.35, 0.35)
            if is_x:
                tx = fixed_c + (stagger if fixed_c < 0 else -stagger)
                tz = along
            else:
                tx = along
                tz = fixed_c + (stagger if fixed_c < 0 else -stagger)

            bm = _build_fachwerk_house_bm(
                width=width,
                depth=depth,
                stories=stories,
                gable_front=gable,
                plaster_idx=0,
                seed=1898 + house_idx * 17,
            )
            create_mesh_object(
                f"Perimeter_{side_name}_{slot_i + 1:02d}",
                bm,
                col,
                materials=[p_mat, *shared_rest],
                location=to_blender(tx, 0.0, tz),
                rotation=(0.0, 0.0, yaw),
                smooth_angle_deg=32.0,
                keep_existing_uv=True,
            )

    # 4 Steep Alpine Corner Turret Towers sealing all 4 corners cleanly
    corners = [(-27.8, -27.8), (27.8, -27.8), (-27.8, 27.8), (27.8, 27.8)]
    for ci, (cx, cz) in enumerate(corners):
        bm = bmesh.new()
        bm_add_box(bm, (0.0, 0.0, 1.8), (5.6, 5.6, 3.8), mat_idx=2)
        bm_add_box(bm, (0.0, 0.0, 7.6), (5.9, 5.9, 8.0), mat_idx=0)
        # Fachwerk bands around corner tower
        for z_ring in (3.8, 6.4, 9.0, 11.4):
            bm_add_box(bm, (0.0, 0.0, z_ring), (6.05, 6.05, 0.22), mat_idx=1)
        # Steep octagonal witch-hat spire roof + snow cone + finial
        bm_add_cylinder(bm, (0.0, 0.0, 14.5), 4.35, 0.08, 6.2, segments=8, mat_idx=3)
        bm_add_cylinder(bm, (0.0, 0.0, 14.72), 4.40, 0.10, 6.1, segments=8, mat_idx=4)
        bm_add_cylinder(bm, (0.0, 0.0, 18.2), 0.06, 0.02, 1.4, segments=8, mat_idx=1)
        # Banked snowdrift mounds tucked at inward-facing tower base
        in_x = -1.0 if cx > 0 else 1.0
        in_y = 1.0 if cz > 0 else -1.0  # remember Blender Y = -Three.js Z
        bm_add_snowdrift_mound(bm, (in_x * 2.85, in_y * 2.85, 0.0), 1.45, 1.45, 0.56, u_segs=10, v_segs=5, seed=210 + ci, mat_idx=4)
        create_mesh_object(
            f"Perimeter_CornerTower_{ci + 1:02d}",
            bm,
            col,
            materials=[mats["Mat_Fachwerk"], mats["Mat_DarkTimber"], mats["Mat_StonePlinth"], mats["Mat_ShingleRoof"], mats["Mat_Snow"]],
            location=to_blender(cx, 0.0, cz),
            uv_scale=0.35,
            smooth_angle_deg=32.0,
        )

    # Grand North-Center Rathaus / Town Gate Clock Tower framing the Christmas tree vista
    bm_t = bmesh.new()
    # Material indices for TownGateClockTower:
    # 0: Mat_Fachwerk, 1: Mat_DarkTimber, 2: Mat_StonePlinth, 3: Mat_ShingleRoof, 4: Mat_Snow,
    # 5: Mat_BrushedBrass, 6: Mat_ClockDial, 7: Mat_CastIron, 8: Mat_SpruceTimber,
    # 9: Mat_DarkWindow, 10: Mat_FrostedWindow, 11: Mat_Ice, 12: Mat_WarmBulb
    uv_t = bm_t.loops.layers.uv.verify()

    # Main masonry tower shaft + rusticated stone base + corner quoins + banked snowdrifts
    bm_add_box(bm_t, (0.0, 0.0, 7.50), (5.40, 4.80, 14.90), mat_idx=0)
    bm_add_box(bm_t, (0.0, 0.0, 1.95), (5.64, 5.04, 4.10), mat_idx=2)
    # Rusticated corner stone quoin blocks up the lower corners
    for sx in (-1.0, 1.0):
        for qz in (0.65, 1.45, 2.25, 3.05, 3.75):
            qw = 0.62 if (int(qz * 2) % 2 == 0) else 0.46
            bm_add_box(bm_t, (sx * (2.82 - qw * 0.42), -2.50, qz), (qw, 0.24, 0.48), mat_idx=2)
    # Arched timber Town Gate portal on front stone base + twin brass lanterns + clear flanked snowdrifts
    bm_add_box(bm_t, (0.0, -2.52, 1.42), (1.96, 0.20, 2.84), mat_idx=1)
    bm_add_box(bm_t, (0.0, -2.50, 1.36), (1.62, 0.14, 2.66), mat_idx=8)
    bm_add_box(bm_t, (0.0, -2.59, 1.36), (0.08, 0.06, 2.62), mat_idx=1)  # double-door center mullion
    for sx in (-1.0, 1.0):
        bm_add_bar(bm_t, (sx * 1.18, -2.56, 2.68), (sx * 1.18, -2.92, 2.68), width=0.04, thickness=0.04, mat_idx=7)
        bm_add_storm_lantern(bm_t, (sx * 1.18, -2.90, 2.40), scale=0.95, mat_brass=5, mat_bulb=12, mat_iron=7, hanging=True)
        bm_add_snowdrift_bank(bm_t, (sx * 1.10, -2.52, 0.02), (sx * 2.88, -2.52, 0.02), width=0.92, height=0.48, outward_dir=(0.0, -1.0), segments=6, seed=311 + int(sx), mat_idx=4)
        bm_add_snowdrift_mound(bm_t, (sx * 2.98, -2.58, 0.0), 0.85, 0.78, 0.44, u_segs=10, v_segs=5, seed=315 + int(sx), mat_idx=4)

    # Authentic Alpine Fachwerk framing bands, corner posts, Andreaskreuz braces & glowing mullioned windows
    for zb in (4.05, 7.45, 10.65, 14.85):
        bm_add_box(bm_t, (0.0, 0.0, zb), (5.72, 5.12, 0.26), mat_idx=1)
    # Corbel brackets under upper clock cornice (z = 14.85)
    for cx in (-2.30, -1.40, -0.50, 0.50, 1.40, 2.30):
        bm_add_box(bm_t, (cx, -2.54, 14.56), (0.16, 0.34, 0.36), rot=(0.45, 0.0, 0.0), mat_idx=1)
    for sx in (-1.0, 1.0):
        bm_add_box(bm_t, (sx * 2.64, -2.42, 9.45), (0.20, 0.14, 10.75), mat_idx=1)
        bm_add_box(bm_t, (sx * 1.18, -2.42, 7.35), (0.15, 0.12, 6.55), mat_idx=1)
        # Andreaskreuz X-braces flanking the mid-story Rathaus windows
        for z_mid in (5.75, 9.05):
            bm_add_bar(bm_t, (sx * 1.30, -2.44, z_mid - 1.35), (sx * 2.52, -2.44, z_mid + 1.35), width=0.11, thickness=0.10, mat_idx=1)
            bm_add_bar(bm_t, (sx * 2.52, -2.44, z_mid - 1.35), (sx * 1.30, -2.44, z_mid + 1.35), width=0.11, thickness=0.10, mat_idx=1)

    # 2 Tall Warm Illuminated Rathaus Lancet Windows on mid tower shaft (z = 5.75 & 9.05)
    for wz_r in (5.75, 9.05):
        rw, rh = 1.44, 1.82
        hrw, hrh = rw * 0.5, rh * 0.5
        # Deeply recessed timber surround casing, projecting cornice drip-cap & carved stone sill
        bm_add_box(bm_t, (0.0, -2.50, wz_r + hrh + 0.08), (rw + 0.30, 0.24, 0.14), mat_idx=1, bevel=0.015)
        bm_add_box(bm_t, (0.0, -2.54, wz_r + hrh + 0.18), (rw + 0.42, 0.30, 0.07), mat_idx=1)
        bm_add_cylinder(bm_t, (0.0, -2.59, wz_r + hrh + 0.235), 0.048, 0.048, rw + 0.34, segments=8, rot=(0.0, math.pi * 0.5, 0.0), scale=(1.0, 1.35, 0.72), mat_idx=4)
        bm_add_box(bm_t, (0.0, -2.54, wz_r - hrh - 0.09), (rw + 0.38, 0.30, 0.14), mat_idx=2, bevel=0.015)
        # Soft rounded snow cushion resting naturally on the projecting stone window sill
        bm_add_cylinder(bm_t, (0.0, -2.60, wz_r - hrh + 0.005), 0.062, 0.062, rw + 0.30, segments=8, rot=(0.0, math.pi * 0.5, 0.0), scale=(1.0, 1.45, 0.75), mat_idx=4)
        for sx in (-1.0, 1.0):
            bm_add_box(bm_t, (sx * (hrw + 0.07), -2.49, wz_r), (0.14, 0.22, rh + 0.04), mat_idx=1)
            # Carved wooden corbel consoles beneath the stone sill
            bm_add_box(bm_t, (sx * (hrw + 0.04), -2.53, wz_r - hrh - 0.21), (0.13, 0.20, 0.14), mat_idx=2)
        # 3D gothic casement mullion grid (center post + double transoms + sub-pane muntins)
        bm_add_box(bm_t, (0.0, -2.47, wz_r), (0.075, 0.12, rh), mat_idx=1)
        bm_add_box(bm_t, (0.0, -2.47, wz_r + 0.22), (rw, 0.11, 0.075), mat_idx=1)
        bm_add_box(bm_t, (0.0, -2.46, wz_r - 0.34), (rw, 0.08, 0.045), mat_idx=1)
        for sx in (-0.5, 0.5):
            bm_add_box(bm_t, (sx * hrw, -2.46, wz_r), (0.040, 0.07, rh), mat_idx=1)
        # Warm glowing frosted glass quad recessed behind timber casing (exact unit UV!)
        v0 = bm_t.verts.new(Vector((-hrw, -2.42, wz_r - hrh)))
        v1 = bm_t.verts.new(Vector((hrw, -2.42, wz_r - hrh)))
        v2 = bm_t.verts.new(Vector((hrw, -2.42, wz_r + hrh)))
        v3 = bm_t.verts.new(Vector((-hrw, -2.42, wz_r + hrh)))
        wf = bm_t.faces.new((v0, v1, v2, v3))
        wf.material_index = 10
        apply_face_unit_uv(wf, uv_t)
    # Soft snow cushions draped along major Fachwerk ledge ledges & forged wall-anchor ties
    bm_add_cylinder(bm_t, (0.0, -2.56, 4.21), 0.068, 0.068, 5.56, segments=8, rot=(0.0, math.pi * 0.5, 0.0), scale=(1.0, 1.35, 0.72), mat_idx=4)
    for sx in (-1.0, 1.0):
        for az in (4.10, 7.48, 10.68):
            bm_add_box(bm_t, (sx * 2.15, -2.58, az), (0.08, 0.05, 0.52), mat_idx=7)
            bm_add_box(bm_t, (sx * 2.15, -2.58, az), (0.26, 0.05, 0.07), mat_idx=7)

    # -------------------------------------------------------------------------
    # Sculpted Rathaus Clock Dial with Raised 3D Roman Numerals & Ornate Gilded Hands
    # -------------------------------------------------------------------------
    clk_z = 12.55
    # Stepped carved stone surround + stepped antique brass bezel + recessed illuminated dial
    bm_add_cylinder(bm_t, (0.0, -2.46, clk_z), 1.44, 1.44, 0.14, segments=28, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=1)
    bm_add_cylinder(bm_t, (0.0, -2.53, clk_z), 1.32, 1.32, 0.16, segments=28, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=5)
    bm_add_cylinder(bm_t, (0.0, -2.59, clk_z), 1.18, 1.18, 0.08, segments=28, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=6)
    # Ornate raised inner gilded chapter ring & outer minute bezel ring
    for ring_r, ring_t, ring_y, ring_m in [(0.74, 0.022, -2.635, 5), (1.13, 0.024, -2.635, 7)]:
        r_pts = [
            Vector((ring_r * math.cos(2.0 * math.pi * k / 28.0), ring_y, clk_z + ring_r * math.sin(2.0 * math.pi * k / 28.0)))
            for k in range(28)
        ]
        bm_add_tube_along_points(bm_t, r_pts, radius=ring_t, segments=5, closed=True, mat_idx=ring_m)

    # Raised 3D Roman Numeral Hour Markers (XII, I..XI) + 12 outer gilded boss studs!
    roman_labels = ["XII", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"]

    def _add_roman_glyph(glyph: str, cx: float, cy: float, cz: float, h: float, mat_num: int) -> None:
        st_w = h * 0.18
        char_adv = h * 0.44
        n_ch = len(glyph)
        # Compact horizontal span for wide glyphs like VIII
        adv = char_adv * (0.76 if n_ch >= 3 else 0.92)
        total_w = (n_ch - 1) * adv
        x0 = cx - total_w * 0.5
        for ci, ch in enumerate(glyph):
            gx = x0 + ci * adv
            if ch == "I":
                bm_add_box(bm_t, (gx, cy, cz), (st_w, 0.045, h), mat_idx=mat_num)
            elif ch == "V":
                # Two converging diagonal strokes meeting at bottom apex
                bm_add_bar(bm_t, (gx - adv * 0.36, cy, cz + h * 0.48), (gx, cy, cz - h * 0.48), width=st_w, thickness=0.045, mat_idx=mat_num)
                bm_add_bar(bm_t, (gx + adv * 0.36, cy, cz + h * 0.48), (gx, cy, cz - h * 0.48), width=st_w, thickness=0.045, mat_idx=mat_num)
            elif ch == "X":
                bm_add_bar(bm_t, (gx - adv * 0.36, cy, cz + h * 0.48), (gx + adv * 0.36, cy, cz - h * 0.48), width=st_w, thickness=0.045, mat_idx=mat_num)
                bm_add_bar(bm_t, (gx + adv * 0.36, cy, cz + h * 0.48), (gx - adv * 0.36, cy, cz - h * 0.48), width=st_w, thickness=0.045, mat_idx=mat_num)

    for hr, label in enumerate(roman_labels):
        ha = hr * (math.pi / 6.0)
        r_num = 0.92
        nx = r_num * math.sin(ha)
        nz = clk_z + r_num * math.cos(ha)
        gh = 0.23 if (hr % 3 == 0) else 0.18
        _add_roman_glyph(label, nx, -2.65, nz, gh, mat_num=7)
        # Raised antique-brass outer minute boss stud at every hour
        bm_add_rivet_stud(bm_t, (1.13 * math.sin(ha), -2.655, clk_z + 1.13 * math.cos(ha)), 0.036 if (hr % 3 == 0) else 0.024, mat_idx=5)

    # Ornate Gilded Clock Hands (picturesque 10:10 Christmas Eve pose, proud of dial with dark iron backing!)
    def _add_ornate_clock_hand(ang_cw: float, length: float, tail_len: float, width: float, y_pos: float, is_minute: bool) -> None:
        d_dir = Vector((math.sin(ang_cw), 0.0, math.cos(ang_cw)))
        p_tail = Vector((0.0, y_pos, clk_z)) - d_dir * tail_len
        p_tip = Vector((0.0, y_pos, clk_z)) + d_dir * length
        # Tapered gilded main shaft
        bm_add_bar(bm_t, (p_tail.x, y_pos, p_tail.z), (p_tip.x, y_pos, p_tip.z), width=width, thickness=0.036, mat_idx=5)
        # Decorative spade/fleur-de-lis diamond swell near tip
        p_spade = Vector((0.0, y_pos - 0.01, clk_z)) + d_dir * (length * (0.76 if is_minute else 0.68))
        bm_add_box(bm_t, (p_spade.x, p_spade.y, p_spade.z), (width * 2.5, 0.042, width * 2.5), rot=(0.0, ang_cw + math.pi * 0.25, 0.0), mat_idx=5, bevel=0.008)
        # Ornate counterbalance teardrop/ring behind axle hub
        p_cb = Vector((0.0, y_pos - 0.006, clk_z)) - d_dir * (tail_len * 0.85)
        bm_add_sphere(bm_t, (p_cb.x, p_cb.y, p_cb.z), width * 1.15, u_segs=8, v_segs=6, scale=(1.0, 0.5, 1.0), mat_idx=5)

    _add_ornate_clock_hand(ang_cw=-0.96, length=0.66, tail_len=0.22, width=0.068, y_pos=-2.68, is_minute=False)  # hour hand (~10)
    _add_ornate_clock_hand(ang_cw=1.05, length=0.98, tail_len=0.26, width=0.050, y_pos=-2.715, is_minute=True)   # minute hand (~2)
    # Turned central domed antique-brass clock boss & finial pin
    bm_add_cylinder(bm_t, (0.0, -2.72, clk_z), 0.13, 0.09, 0.07, segments=14, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=5)
    bm_add_sphere(bm_t, (0.0, -2.755, clk_z), 0.075, u_segs=10, v_segs=8, mat_idx=5)

    # Decorative Carved Wooden Gable Clock-Hood Pediment sheltering the clock face!
    hood_y = -2.78
    hood_hw = 1.98
    hood_z0 = 13.78
    hood_h = 1.24
    # Carved wooden gable pediment beams + diagonal knee braces + scalloped Alpine gable trim + snow hood + icicles
    for sx in (-1.0, 1.0):
        bm_add_bar(bm_t, (sx * (hood_hw + 0.12), hood_y, hood_z0 - 0.10), (0.0, hood_y, hood_z0 + hood_h + 0.06), width=0.14, thickness=0.16, mat_idx=1)
        bm_add_bar(bm_t, (sx * (hood_hw - 0.08), -2.44, hood_z0 - 0.88), (sx * (hood_hw - 0.08), hood_y + 0.04, hood_z0 - 0.04), width=0.12, thickness=0.12, mat_idx=1)
        slope_g = math.hypot(hood_hw + 0.24, hood_h + 0.10)
        ang_g = math.atan2(hood_h, hood_hw)
        bm_add_box(bm_t, (sx * (hood_hw * 0.5 + 0.06), -2.62, hood_z0 + hood_h * 0.5 + 0.04), (slope_g, 0.88, 0.12), rot=(0.0, sx * ang_g, 0.0), mat_idx=3)
        # Smooth contoured snow pillow resting gracefully along the pediment gable slope
        bm_add_snow_blanket_slope(
            bm_t,
            center=(sx * (hood_hw * 0.5 + 0.06), -2.62, hood_z0 + hood_h * 0.5 + 0.14),
            width=0.92,
            slope_len=slope_g + 0.06,
            thickness=0.14,
            rot=(ang_g, 0.0, math.pi * 0.5 if sx > 0 else -math.pi * 0.5),
            eave_dir=-1.0,
            nx=5,
            ny=3,
            seed=330 + (1 if sx > 0 else 2),
            mat_idx=4,
        )
        # Carved decorative spruce bargeboard scroll drops along gable slopes
        bm_add_icicle_cluster(
            bm_t,
            (sx * 0.20, hood_y - 0.14, hood_z0 + hood_h - 0.06),
            (sx * (hood_hw + 0.08), hood_y - 0.14, hood_z0 - 0.14),
            num_clusters=4,
            seed=340 + int(sx),
            mat_idx=11,
            min_len=0.18,
            max_len=0.44,
            max_rad=0.022,
        )
    # Soft rounded snow ridge joining the two pediment snow slopes cleanly
    bm_add_cylinder(bm_t, (0.0, -2.60, hood_z0 + hood_h + 0.18), 0.11, 0.11, 0.90, segments=8, rot=(math.pi * 0.5, 0.0, 0.0), scale=(1.15, 1.0, 0.70), mat_idx=4)
    # Turned carved gable apex finial crowning the clock hood
    bm_add_lathe(bm_t, [(0.06, 0.0), (0.04, 0.24), (0.075, 0.36), (0.02, 0.58)], center=(0.0, hood_y - 0.08, hood_z0 + hood_h + 0.10), segments=10, mat_idx=8)
    bm_add_sphere(bm_t, (0.0, hood_y - 0.08, hood_z0 + hood_h + 0.72), 0.07, u_segs=8, v_segs=6, mat_idx=5)

    # -------------------------------------------------------------------------
    # Recessed Dark Belfry Arch Stage (z = 14.95 .. 17.75) with Suspended Brass Bell!
    # -------------------------------------------------------------------------
    belf_z0 = 14.95
    belf_z1 = 17.75
    belf_w = 4.30
    belf_d = 3.90
    hbw, hbd = belf_w * 0.5, belf_d * 0.5
    # Recessed deep dark belfry chamber core (inset 0.55m behind timber arch pilasters!)
    bm_add_box(bm_t, (0.0, 0.0, (belf_z0 + belf_z1) * 0.5), (belf_w - 1.15, belf_d - 1.15, belf_z1 - belf_z0 - 0.10), mat_idx=9)
    # Lower timber belfry parapet sill + snow cap rim around all 4 sides
    bm_add_box(bm_t, (0.0, 0.0, belf_z0 + 0.34), (belf_w + 0.12, belf_d + 0.12, 0.68), mat_idx=1)
    bm_add_box(bm_t, (0.0, 0.0, belf_z0 + 0.72), (belf_w + 0.22, belf_d + 0.22, 0.10), mat_idx=4)
    # 4 heavy carved dark-timber corner belfry piers + top architrave plate
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            bm_add_box(bm_t, (sx * (hbw - 0.26), sy * (hbd - 0.26), (belf_z0 + belf_z1) * 0.5), (0.52, 0.52, belf_z1 - belf_z0), mat_idx=1)
    bm_add_box(bm_t, (0.0, 0.0, belf_z1 - 0.12), (belf_w + 0.24, belf_d + 0.24, 0.26), mat_idx=1)

    # Sculpted Curved Belfry Arch Moldings framing the front (-Y), left (-X), right (+X) & rear (+Y) openings!
    arch_z_spring = belf_z0 + 1.65
    arch_r = 1.02
    n_arch = 10
    for face_y in (-hbd + 0.16, hbd - 0.16):
        # Twin flanking colonnettes + carved semicircular timber archivolts
        for sx in (-1.0, 1.0):
            bm_add_box(bm_t, (sx * (arch_r + 0.14), face_y, (belf_z0 + 0.68 + arch_z_spring) * 0.5), (0.18, 0.24, arch_z_spring - (belf_z0 + 0.68)), mat_idx=8)
        for ai in range(n_arch):
            a0 = math.pi * (ai / n_arch)
            a1 = math.pi * ((ai + 1) / n_arch)
            p0 = (arch_r * math.cos(a0), face_y, arch_z_spring + arch_r * math.sin(a0) * 0.88)
            p1 = (arch_r * math.cos(a1), face_y, arch_z_spring + arch_r * math.sin(a1) * 0.88)
            bm_add_bar(bm_t, p0, p1, width=0.22, thickness=0.26, mat_idx=1)
        # Carved spruce spandrel corner fill above the arch curve
        for sx in (-1.0, 1.0):
            bm_add_box(bm_t, (sx * (hbw - 0.72), face_y, belf_z1 - 0.44), (0.62, 0.22, 0.56), mat_idx=8)
    for face_x in (-hbw + 0.16, hbw - 0.16):
        side_r = 0.86
        for ai in range(8):
            a0 = math.pi * (ai / 8.0)
            a1 = math.pi * ((ai + 1) / 8.0)
            p0 = (face_x, side_r * math.cos(a0), arch_z_spring + side_r * math.sin(a0) * 0.85)
            p1 = (face_x, side_r * math.cos(a1), arch_z_spring + side_r * math.sin(a1) * 0.85)
            bm_add_bar(bm_t, p0, p1, width=0.22, thickness=0.26, mat_idx=1)
        # Slanted timber belfry acoustic louver slats on side arches
        for lz in (belf_z0 + 1.05, belf_z0 + 1.38, belf_z0 + 1.71):
            bm_add_box(bm_t, (face_x, 0.0, lz), (0.18, side_r * 1.9, 0.08), rot=(0.0, 0.42 if face_x > 0 else -0.42, 0.0), mat_idx=8)

    # Gleaming Antique-Brass Rathaus Church Bell suspended cleanly inside the front recessed dark belfry arch!
    bm_add_box(bm_t, (0.0, -1.25, belf_z0 + 2.16), (2.40, 0.20, 0.22), mat_idx=1)  # timber bell yoke beam
    belf_bell_prof = [
        (0.46, -0.58), (0.43, -0.52), (0.32, -0.28), (0.26, -0.02),
        (0.22, 0.16), (0.11, 0.26), (0.08, 0.36),
    ]
    bm_add_lathe(bm_t, belf_bell_prof, center=(0.0, -1.25, belf_z0 + 1.76), segments=18, mat_idx=5, cap_bottom=False)
    bm_add_sphere(bm_t, (0.0, -1.25, belf_z0 + 1.24), 0.11, u_segs=8, v_segs=6, mat_idx=5)

    # Steep Shingled Alpine Belfry Spire + Overhanging Eave Skirt + Snow Cap + Ornate Brass Finial
    bm_add_cylinder(bm_t, (0.0, 0.0, 18.25), 3.65, 2.55, 1.25, segments=4, rot=(0.0, 0.0, math.pi * 0.25), mat_idx=3)
    bm_add_cylinder(bm_t, (0.0, 0.0, 18.42), 3.72, 2.60, 1.18, segments=4, rot=(0.0, 0.0, math.pi * 0.25), mat_idx=4)
    bm_add_cylinder(bm_t, (0.0, 0.0, 21.10), 2.58, 0.10, 4.90, segments=4, rot=(0.0, 0.0, math.pi * 0.25), mat_idx=3)
    bm_add_cylinder(bm_t, (0.0, 0.0, 21.26), 2.64, 0.12, 4.82, segments=4, rot=(0.0, 0.0, math.pi * 0.25), mat_idx=4)
    bm_add_icicle_cluster(bm_t, (-2.35, -2.55, 17.55), (2.35, -2.55, 17.55), num_clusters=6, seed=377, mat_idx=11, min_len=0.22, max_len=0.52, max_rad=0.025)
    # Gilded brass spire pinnacle, orb & wrought-iron compass star finial
    bm_add_cylinder(bm_t, (0.0, 0.0, 24.15), 0.075, 0.024, 1.55, segments=10, mat_idx=5)
    bm_add_sphere(bm_t, (0.0, 0.0, 24.42), 0.22, u_segs=12, v_segs=8, mat_idx=5)
    _bm_add_star_3d(bm_t, (0.0, 0.0, 25.05), outer_r=0.34, inner_r=0.13, depth=0.07, points=8, rot=(0.0, 0.0, 0.0), mat_idx=5)

    # Box UVs for all non-window faces (keep exact [0,1] UVs on frosted windows!)
    for face in bm_t.faces:
        if face.material_index == 10:
            continue
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in face.loops:
            co = lp.vert.co
            if az >= ax and az >= ay:
                lp[uv_t].uv = (co.x * 0.35, co.y * 0.35)
            elif ax >= ay and ax >= az:
                lp[uv_t].uv = (co.y * 0.35, co.z * 0.35)
            else:
                lp[uv_t].uv = (co.x * 0.35, co.z * 0.35)

    create_mesh_object(
        "TownGateClockTower",
        bm_t,
        col,
        materials=[
            mats["Mat_Fachwerk"],
            mats["Mat_DarkTimber"],
            mats["Mat_StonePlinth"],
            mats["Mat_ShingleRoof"],
            mats["Mat_Snow"],
            mats["Mat_BrushedBrass"],
            mats["Mat_ClockDial"],
            mats["Mat_CastIron"],
            mats["Mat_SpruceTimber"],
            mats["Mat_DarkWindow"],
            mats["Mat_FrostedWindow"],
            mats["Mat_Ice"],
            mats["Mat_WarmBulb"],
        ],
        location=to_blender(0.0, 0.0, -27.2),
        uv_scale=0.35,
        smooth_angle_deg=35.0,
        keep_existing_uv=True,
    )


# =============================================================================
# PART 4: CENTERPIECE 14m HERO CHRISTMAS TREE AT (0, 0, 0)
# =============================================================================

def _bm_add_star_3d(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    outer_r: float,
    inner_r: float,
    depth: float,
    points: int = 8,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mat_idx: int = 0,
) -> None:
    """Create a faceted 3D Moravian/Bethlehem star facing along local Y (Three.js Z)."""
    xf = Matrix.Translation(Vector(center)) @ Euler(rot, "XYZ").to_matrix().to_4x4()
    v_front = bm.verts.new(xf @ Vector((0.0, -depth, 0.0)))
    v_back = bm.verts.new(xf @ Vector((0.0, depth, 0.0)))
    ring = []
    total = points * 2
    for i in range(total):
        ang = 2.0 * math.pi * i / total + math.pi * 0.5
        r = outer_r if (i % 2 == 0) else inner_r
        ring.append(bm.verts.new(xf @ Vector((r * math.cos(ang), 0.0, r * math.sin(ang)))))
    for i in range(total):
        ni = (i + 1) % total
        f1 = bm.faces.new((v_front, ring[i], ring[ni]))
        f2 = bm.faces.new((v_back, ring[ni], ring[i]))
        f1.material_index = mat_idx
        f2.material_index = mat_idx


def _bm_add_spruce_frond_shoot(
    bm: bmesh.types.BMesh,
    p_start: Vector,
    dir_xy: Vector,
    length: float,
    droop: float,
    up_curl: float,
    width_max: float,
    height_max: float,
    n_sec: int = 3,
    seed: int = 1,
    mat_idx: int = 1,
    add_terminal_fronds: bool = False,
    pendulous_drop: float = 0.0,
) -> list[Vector]:
    """
    Sculpt a photorealistic feathery Alpine Norway Spruce (*Picea abies*) conifer needle spray:
    slender flat-arched 4-sided scalloped needle brush with organic multi-tuft fullness along
    the twig, soft blunted feathery tip (NEVER a fat smooth rubber spike or flat diamond plate!),
    graceful snow-laden arch, subtle upward growing tip, and flared 3-way terminal needle tufts.
    Returns spine sample positions along the shoot for conforming snow cushions & ornament anchors.
    """
    d = Vector((dir_xy.x, dir_xy.y, 0.0)).normalized()
    s = Vector((-d.y, d.x, 0.0))
    spine: list[Vector] = []
    rings: list[list[bmesh.types.BMVert]] = []

    # Sample stations stay full with organic conifer tuft swells and a gently feathered tip
    t_steps = [0.0] + [0.88 * (i / n_sec) for i in range(1, n_sec + 1)] + [1.0]

    for si, t in enumerate(t_steps):
        # Natural botanical S-arch + subtle vertical undulation along bough so close-up shoots never read as straight bars!
        vert_wave = 0.036 * min(length, 2.2) * math.sin(t * math.pi * 2.8 + seed * 1.1) * math.sin(math.pi * t)
        z_curve = -droop * (t ** 1.28) + up_curl * (t ** 2.5) - pendulous_drop * (t ** 1.55) + vert_wave
        lat_wiggle = 0.068 * length * math.sin(t * math.pi * 2.3 + seed * 0.7) * math.sin(math.pi * t)
        cp = p_start + d * (length * t) + s * lat_wiggle + Vector((0.0, 0.0, z_curve))
        spine.append(cp)

        if si == len(t_steps) - 1:
            continue

        # Scalloped conifer bottle-brush fullness: pronounced organic tuft-cluster swells + gentle taper toward feathered tip!
        if t < 0.05:
            env_w, env_h = 0.42, 0.54
        elif t < 0.82:
            serr = 1.0 + 0.24 * math.sin(si * 2.7 + seed * 1.3)
            taper_e = 1.0 - 0.16 * (t ** 1.7)
            env_w = (0.82 + 0.24 * math.sin(math.pi * t)) * serr * taper_e
            env_h = (0.80 + 0.22 * math.sin(math.pi * t)) * (0.94 + 0.12 * math.cos(si * 2.1 + seed)) * taper_e
        else:
            env_w, env_h = 0.56, 0.52

        w = max(0.026, width_max * env_w)
        h = max(0.024, height_max * env_h)
        tw = 0.016 * math.sin(seed * 1.9 + si * 2.7)
        ring = [
            bm.verts.new(cp + s * (tw * 0.5) + Vector((0.0, 0.0, h * 0.66))),
            bm.verts.new(cp + s * (w * (0.94 + 0.12 * math.sin(seed + si * 1.7))) + Vector((0.0, 0.0, -h * 0.04 + tw))),
            bm.verts.new(cp - s * (tw * 0.5) - Vector((0.0, 0.0, h * 0.48))),
            bm.verts.new(cp - s * (w * (0.94 - 0.12 * math.cos(seed + si * 1.7))) + Vector((0.0, 0.0, -h * 0.04 - tw))),
        ]
        rings.append(ring)

    # Stitch 4-sided flat-arched feathery conifer spray
    for si in range(len(rings) - 1):
        r0, r1 = rings[si], rings[si + 1]
        for k in range(4):
            nk = (k + 1) % 4
            f = bm.faces.new((r0[k], r1[k], r1[nk], r0[nk]))
            f.material_index = mat_idx

    # Close base cleanly
    bf = bm.faces.new(list(reversed(rings[0])))
    bf.material_index = mat_idx

    # Soft blunted terminal needle tuft (short 10% close, never a long sharp pyramid!)
    tip_pt = spine[-1] + Vector((0.0, 0.0, 0.010 + 0.018 * up_curl))
    v_tip = bm.verts.new(tip_pt)
    last_ring = rings[-1]
    for k in range(4):
        nk = (k + 1) % 4
        tf = bm.faces.new((last_ring[k], v_tip, last_ring[nk]))
        tf.material_index = mat_idx

    # Flared twin side-tuft needle fans framing the blunt tip into a classic 3-pronged spruce spray!
    if add_terminal_fronds and length > 0.36:
        root_tip = spine[-2]
        tip_len = min(0.28, max(0.14, length * 0.17))
        tip_w = max(0.036, width_max * 0.52)
        tip_h = max(0.026, height_max * 0.54)
        base_ang = math.atan2(d.y, d.x)
        for side_s in (-1.0, 1.0):
            ta = base_ang + side_s * (0.58 + 0.10 * math.sin(seed * 1.9))
            td = Vector((math.cos(ta), math.sin(ta), 0.0))
            ts = Vector((-td.y, td.x, 0.0))
            p0 = root_tip + s * (side_s * width_max * 0.18)
            p_mid = p0 + td * (tip_len * 0.62) + Vector((0.0, 0.0, -0.028))
            p_end = p0 + td * tip_len + Vector((0.0, 0.0, -0.012))
            r_mid = [
                bm.verts.new(p_mid + Vector((0.0, 0.0, tip_h * 0.55))),
                bm.verts.new(p_mid + ts * tip_w - Vector((0.0, 0.0, tip_h * 0.08))),
                bm.verts.new(p_mid - Vector((0.0, 0.0, tip_h * 0.42))),
                bm.verts.new(p_mid - ts * tip_w - Vector((0.0, 0.0, tip_h * 0.08))),
            ]
            v0 = bm.verts.new(p0)
            vt = bm.verts.new(p_end)
            for k in range(4):
                nk = (k + 1) % 4
                f0 = bm.faces.new((v0, r_mid[nk], r_mid[k]))
                f1 = bm.faces.new((r_mid[k], r_mid[nk], vt))
                f0.material_index = mat_idx
                f1.material_index = mat_idx

    return spine


def _bm_add_bough_snow_pillow(
    bm: bmesh.types.BMesh,
    p_start: Vector,
    dir_xy: Vector,
    length: float,
    droop: float,
    up_curl: float,
    width_max: float,
    height_max: float,
    seed: int = 1,
    mat_idx: int = 2,
    t_start: float = 0.24,
    t_end: float = 0.84,
    n_u: int = 2,
) -> None:
    """
    Drape a soft, smoothly rounded marshmallow-cushion snow pad resting strictly ON TOP
    of the upper dorsal crest of a curved spruce bough (NEVER poking through the underside
    or forming sharp triangular snow spikes!). Uses softly tapered domed pillow end-rings.
    """
    d = Vector((dir_xy.x, dir_xy.y, 0.0)).normalized()
    s = Vector((-d.y, d.x, 0.0))

    def eval_spine(t: float) -> tuple[Vector, float, float]:
        z_curve = -droop * (t ** 1.24) + up_curl * (t ** 2.6)
        lat_wiggle = 0.048 * length * math.sin(t * math.pi * 2.1 + seed * 0.7) * math.sin(math.pi * t)
        cp = p_start + d * (length * t) + s * lat_wiggle + Vector((0.0, 0.0, z_curve))
        env = math.sin(math.pi * (0.09 + 0.84 * t))
        w = max(0.032, width_max * (0.52 + 0.56 * env))
        h = max(0.026, height_max * (0.54 + 0.48 * env))
        return cp, w, h

    # 5-point rounded pillow cross-section with soft flat-bottomed dorsal saddle sitting strictly above bough core
    n_c = 5
    u_vals = [0.08] + [0.22 + 0.56 * (i / max(1, n_u - 1)) for i in range(max(2, n_u))] + [0.92]
    rings: list[list[bmesh.types.BMVert]] = []

    for ui, u in enumerate(u_vals):
        t = t_start + (t_end - t_start) * u
        cp, w_b, h_b = eval_spine(t)
        end_round = math.sin(math.pi * u) ** 0.42
        puff = end_round * (0.90 + 0.14 * math.sin(u * 5.8 + seed * 1.3))
        sw = min(w_b * 1.15, max(0.045, w_b * 1.02 * (0.40 + 0.60 * puff)))
        sh_top = max(0.026, h_b * 0.66 * puff)
        z_seat = h_b * 0.56

        ring: list[bmesh.types.BMVert] = []
        for ci in range(n_c):
            ang = 2.0 * math.pi * ci / n_c + 0.18
            cx = math.cos(ang) * sw
            sa = math.sin(ang)
            cz = z_seat + (sa * sh_top if sa >= 0.0 else sa * sh_top * 0.22)
            edge_drape = -0.018 * ((cx / max(sw, 1e-4)) ** 2) * puff
            ring.append(bm.verts.new(cp + s * cx + Vector((0.0, 0.0, cz + edge_drape))))
        rings.append(ring)

    cp_s, _, h_s = eval_spine(t_start)
    cp_e, _, h_e = eval_spine(t_end)
    v_start = bm.verts.new(cp_s + Vector((0.0, 0.0, h_s * 0.58)))
    v_end = bm.verts.new(cp_e + Vector((0.0, 0.0, h_e * 0.55)))

    r_first = rings[0]
    for ci in range(n_c):
        nc = (ci + 1) % n_c
        f = bm.faces.new((v_start, r_first[nc], r_first[ci]))
        f.material_index = mat_idx

    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for ci in range(n_c):
            nc = (ci + 1) % n_c
            f = bm.faces.new((r0[ci], r0[nc], r1[nc], r1[ci]))
            f.material_index = mat_idx

    r_last = rings[-1]
    for ci in range(n_c):
        nc = (ci + 1) % n_c
        f = bm.faces.new((v_end, r_last[ci], r_last[nc]))
        f.material_index = mat_idx


def _bm_add_pinecone_ornament(
    bm: bmesh.types.BMesh,
    center: Vector,
    scale: float = 1.0,
    mat_bark: int = 11,
    mat_brass: int = 5,
) -> None:
    """Sculpt a realistically scaled Alpine spruce pinecone ornament with gilded brass crown cap."""
    s = scale * 0.68
    prof = [
        (0.004 * s, -0.14 * s),
        (0.042 * s, -0.10 * s),
        (0.032 * s, -0.085 * s),
        (0.064 * s, -0.045 * s),
        (0.046 * s, -0.028 * s),
        (0.072 * s, 0.010 * s),
        (0.052 * s, 0.030 * s),
        (0.062 * s, 0.068 * s),
        (0.038 * s, 0.098 * s),
        (0.014 * s, 0.120 * s),
    ]
    bm_add_lathe(bm, prof, center=(center.x, center.y, center.z), segments=6, mat_idx=mat_bark)
    bm_add_cylinder(bm, (center.x, center.y, center.z + 0.132 * s), 0.020 * s, 0.015 * s, 0.028 * s, segments=6, mat_idx=mat_brass)


def build_hero_christmas_tree(
    field: PlazaField,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> None:
    root = create_empty("HeroChristmasTree", to_blender(0.0, 0.0, 0.0), col, display_size=0.6)

    # 1. Carved Octagonal Wooden Planter Skirt & Fretwork Fence (radius 3.40m) + Banked Snowdrifts
    bm_planter = bmesh.new()
    planter_r = 3.40
    n_sides = 8
    for i in range(n_sides):
        a0 = (i + 0.5) * (2.0 * math.pi / n_sides)
        a1 = (i + 1.5) * (2.0 * math.pi / n_sides)
        p0 = Vector((planter_r * math.cos(a0), planter_r * math.sin(a0), 0.0))
        p1 = Vector((planter_r * math.cos(a1), planter_r * math.sin(a1), 0.0))
        mid = (p0 + p1) * 0.5
        seg_v = p1 - p0
        seg_len = seg_v.length
        yaw = math.atan2(seg_v.y, seg_v.x)
        out_n = mid.normalized()

        # Molded lower kick-plinth skirt + recessed carved wainscot panel + dark-timber stiles & rails
        bm_add_box(bm_planter, (mid.x, mid.y, 0.04), (seg_len + 0.12, 0.30, 0.28), rot=(0.0, 0.0, yaw), mat_idx=1)
        bm_add_box(bm_planter, (mid.x, mid.y, 0.34), (seg_len + 0.04, 0.21, 0.56), rot=(0.0, 0.0, yaw), mat_idx=0)
        bm_add_box(bm_planter, (mid.x + out_n.x * 0.10, mid.y + out_n.y * 0.10, 0.58), (seg_len - 0.04, 0.05, 0.08), rot=(0.0, 0.0, yaw), mat_idx=1)
        bm_add_box(bm_planter, (mid.x + out_n.x * 0.10, mid.y + out_n.y * 0.10, 0.18), (seg_len - 0.04, 0.05, 0.08), rot=(0.0, 0.0, yaw), mat_idx=1)
        for u_st in (0.14, 0.50, 0.86):
            sp = p0.lerp(p1, u_st) + out_n * 0.10
            bm_add_box(bm_planter, (sp.x, sp.y, 0.38), (0.09, 0.05, 0.44), rot=(0.0, 0.0, yaw), mat_idx=1)
        # Carved diamond timber medallions & brass bosses centered in both recessed skirt bays
        for u_med in (0.32, 0.68):
            mp = p0.lerp(p1, u_med) + out_n * 0.115
            bm_add_box(bm_planter, (mp.x, mp.y, 0.38), (0.20, 0.045, 0.20), rot=(0.0, math.pi * 0.25, yaw), mat_idx=1)
            bm_add_rivet_stud(bm_planter, (mp.x + out_n.x * 0.025, mp.y + out_n.y * 0.025, 0.38), 0.036, mat_idx=3)

        # Wide molded wooden seating ledge cap + smooth rounded snow bolster resting strictly ON TOP (z >= 0.704 -> zero rail clip!)
        bm_add_box(bm_planter, (mid.x, mid.y, 0.66), (seg_len + 0.16, 0.36, 0.09), rot=(0.0, 0.0, yaw), mat_idx=1)
        bm_add_cylinder(
            bm_planter,
            (mid.x, mid.y, 0.738),
            0.068,
            0.068,
            seg_len - 0.26,
            segments=7,
            rot=(0.0, math.pi * 0.5, yaw),
            scale=(1.0, 1.0, 0.50),
            mat_idx=2,
        )

        # Banked organic snowdrift tucked strictly outside exterior planter baseboard (zero clipping through wooden skirt!)
        wall_out = out_n * 0.175
        if i == 5:
            for u0, u1, sd in [(0.05, 0.29, 501), (0.71, 0.95, 502)]:
                q0 = p0.lerp(p1, u0) + wall_out
                q1 = p0.lerp(p1, u1) + wall_out
                bm_add_snowdrift_bank(
                    bm_planter,
                    (q0.x, q0.y, 0.04),
                    (q1.x, q1.y, 0.04),
                    width=0.46,
                    height=0.22,
                    outward_dir=(out_n.x, out_n.y),
                    segments=3,
                    seed=sd,
                    mat_idx=2,
                )
        else:
            q0 = p0.lerp(p1, 0.05) + wall_out
            q1 = p0.lerp(p1, 0.95) + wall_out
            bm_add_snowdrift_bank(
                bm_planter,
                (q0.x, q0.y, 0.04),
                (q1.x, q1.y, 0.04),
                width=0.56,
                height=0.25,
                outward_dir=(out_n.x, out_n.y),
                segments=4,
                seed=510 + i * 13,
                mat_idx=2,
            )

        # Molded top & mid balustrade rails + carved fretwork pickets
        bm_add_box(bm_planter, (mid.x, mid.y, 1.10), (seg_len, 0.11, 0.085), rot=(0.0, 0.0, yaw), mat_idx=1)
        bm_add_box(bm_planter, (mid.x, mid.y, 0.80), (seg_len, 0.08, 0.06), rot=(0.0, 0.0, yaw), mat_idx=0)
        for pk in range(1, 6):
            u = pk / 6.0
            pp = p0.lerp(p1, u)
            bm_add_box(bm_planter, (pp.x, pp.y, 0.92), (0.080, 0.048, 0.44), rot=(0.0, 0.0, yaw), mat_idx=0)

        # Corner carved timber post + stepped cap collar + turned antique brass finial + soft snow puff
        bm_add_box(bm_planter, (p0.x, p0.y, 0.62), (0.22, 0.22, 1.30), rot=(0.0, 0.0, a0), mat_idx=1)
        bm_add_box(bm_planter, (p0.x, p0.y, 1.24), (0.27, 0.27, 0.08), rot=(0.0, 0.0, a0), mat_idx=1)
        bm_add_lathe(
            bm_planter,
            [(0.065, 1.28), (0.048, 1.32), (0.105, 1.39), (0.088, 1.46), (0.036, 1.50), (0.008, 1.55)],
            center=(p0.x, p0.y, 0.0),
            segments=8,
            mat_idx=3,
        )
        bm_add_sphere(bm_planter, (p0.x, p0.y, 1.46), 0.082, u_segs=7, v_segs=4, scale=(1.0, 1.0, 0.52), mat_idx=2)
        c_out = p0.normalized()

        # Lush draped evergreen garland swag + sculpted double-loop crimson velvet bow along outer planter rim
        swag_pts = []
        for s_i in range(7):
            u = s_i / 6.0
            sp = p0.lerp(p1, u)
            out_dir = sp.normalized()
            sag = -0.22 * math.sin(math.pi * u)
            swag_pts.append(Vector((sp.x + out_dir.x * 0.15, sp.y + out_dir.y * 0.15, 1.06 + sag)))
        bm_add_tube_along_points(bm_planter, swag_pts, radius=0.085, segments=5, closed=False, mat_idx=4)
        for s_i in (2, 3, 4):
            gp = swag_pts[s_i]
            bm_add_rivet_stud(bm_planter, (gp.x, gp.y, gp.z + 0.03), 0.038, mat_idx=3)
        bp_c = p0 + c_out * 0.17
        bow_yaw = a0 + math.pi * 0.5
        bm_add_rivet_stud(bm_planter, (bp_c.x, bp_c.y, 1.06), 0.044, mat_idx=5)
        for side_b in (-1.0, 1.0):
            tang = Vector((-c_out.y, c_out.x, 0.0)) * (side_b * 0.095)
            bm_add_box(bm_planter, (bp_c.x + tang.x, bp_c.y + tang.y, 1.08), (0.14, 0.08, 0.10), rot=(0.0, side_b * -0.18, bow_yaw), mat_idx=5)
            bm_add_box(bm_planter, (bp_c.x + tang.x * 0.65, bp_c.y + tang.y * 0.65, 0.90), (0.065, 0.04, 0.24), rot=(0.0, side_b * 0.20, bow_yaw), mat_idx=5)

    # Smooth octagonal mounded snow bed tucked strictly INSIDE wooden planter walls (exact 8-sided alignment -> zero fence clip!)
    bm_add_lathe(
        bm_planter,
        [(0.01, 0.90), (0.95, 0.85), (2.05, 0.74), (3.12, 0.62), (3.15, 0.10)],
        center=(0.0, 0.0, 0.0),
        segments=8,
        rot=(0.0, 0.0, math.pi / 8.0),
        mat_idx=2,
        cap_bottom=False,
        cap_top=True,
    )
    create_mesh_object(
        "TreePlanterFence",
        bm_planter,
        col,
        materials=[
            mats["Mat_SpruceTimber"],
            mats["Mat_DarkTimber"],
            mats["Mat_Snow"],
            mats["Mat_BrushedBrass"],
            mats["Mat_FirNeedles"],
            mats["Mat_VelvetRed"],
        ],
        parent=root,
        uv_scale=0.65,
        smooth_angle_deg=48.0,
    )

    # 2. Photorealistic 14m Alpine Norway Spruce (*Picea abies*):
    #    Furrowed fir-bark trunk + 24 visible woody lower limbs + lush dark inner-canopy shadow core
    #    + 156 tiered primary boughs carrying 620+ overlapping feathery curved lateral & pendulous needle sprays
    #    + soft rounded marshmallow snow cushions draped cleanly atop bough shoulders (Strictly <= 4.55m!)
    bm_tree = bmesh.new()
    trunk_profile = [
        (0.54, 0.30),
        (0.45, 1.15),
        (0.38, 2.40),
        (0.31, 4.60),
        (0.24, 7.10),
        (0.17, 9.60),
        (0.10, 11.90),
        (0.042, 13.52),
    ]
    bm_add_lathe(bm_tree, trunk_profile, segments=12, mat_idx=0, cap_bottom=False, cap_top=True)

    # Visible dark fir-bark woody primary limbs arching out underneath lower & mid skirts
    rng = random.Random(189801)
    for li in range(24):
        lu = li / 23.0
        lz = 1.48 + lu * 3.60
        la = li * 2.39996323 + rng.uniform(-0.18, 0.18)
        lr = (2.30 * (1.0 - 0.36 * lu)) * rng.uniform(0.84, 1.08)
        ld = Vector((math.cos(la), math.sin(la), 0.0))
        l_pts = [
            ld * 0.24 + Vector((0.0, 0.0, lz)),
            ld * (lr * 0.54) + Vector((0.0, 0.0, lz - 0.22)),
            ld * lr + Vector((0.0, 0.0, lz - 0.42)),
        ]
        bm_add_tube_along_points(bm_tree, l_pts, radius=[0.068, 0.040, 0.016], segments=5, closed=False, mat_idx=0)

    # Lush Deep Dark-Evergreen Inner Canopy Shadow Volume (recessed deep inside bough skirts so
    # zero smooth core surface peeks through outer feathery sprays while blocking see-through gaps!)
    core_segs = 10
    core_rings: list[list[bmesh.types.BMVert]] = []
    n_core_z = 12
    for iz in range(n_core_z + 1):
        cu = iz / n_core_z
        cz = 1.92 + cu * 11.45
        base_cr = max(0.05, 2.08 * ((1.0 - cu) ** 0.88) + 0.08)
        ring_c: list[bmesh.types.BMVert] = []
        for ic in range(core_segs):
            ca = 2.0 * math.pi * ic / core_segs + iz * 0.37
            ruffle = 0.84 + 0.18 * math.sin(ca * 4.0 + cu * 16.0)
            cr = base_cr * ruffle
            ring_c.append(bm_tree.verts.new(Vector((cr * math.cos(ca), cr * math.sin(ca), cz))))
        core_rings.append(ring_c)
    for iz in range(n_core_z):
        r0, r1 = core_rings[iz], core_rings[iz + 1]
        for ic in range(core_segs):
            nc = (ic + 1) % core_segs
            fc = bm_tree.faces.new((r0[ic], r0[nc], r1[nc], r1[ic]))
            fc.material_index = 1
    for cap_c in (list(reversed(core_rings[0])), core_rings[-1]):
        f_cc = bm_tree.faces.new(cap_c)
        f_cc.material_index = 1

    # 156 Layered Golden-Angle Norway Spruce Bough Clusters (each with 1 slender curved primary +
    # 2..4 feathered lateral & pendulous cascading sub-boughs + forked tips -> 650+ overlapping 3D shoots!)
    MAX_BOUGH_REACH = 4.35  # Strictly < 4.55m clearance budget (Carolers at (3.95, 5.55) 100% unobstructed!)
    GOLDEN_ANGLE = 2.399963229728653
    n_boughs = 156
    z_min, z_max = 2.02, 13.40
    z_span = z_max - z_min

    bauble_anchors: list[tuple[Vector, float]] = []
    inner_bauble_anchors: list[tuple[Vector, float]] = []
    icicle_anchors: list[tuple[Vector, float]] = []
    pinecone_anchors: list[tuple[Vector, float]] = []
    wood_orn_anchors: list[Vector] = []

    for bi in range(n_boughs):
        frac = bi / (n_boughs - 1)
        u = 1.0 - ((1.0 - frac) ** 0.74)

        # Natural staggered botanical whorl rhythm (no artificial flat horizontal plate discs!)
        whorl_wave = 0.08 * math.sin(u * 18.0 * 2.0 * math.pi)
        z_base = max(1.94, min(13.42, z_min + u * z_span + whorl_wave + rng.uniform(-0.08, 0.08)))

        # Graceful drooping Norway spruce arch, safely above planter balustrade (z_tip >= 1.44m)
        droop = (0.70 * ((1.0 - u) ** 0.58) + 0.14) * rng.uniform(0.88, 1.12)
        up_curl = (0.062 * (1.0 - 0.35 * u) + 0.018) * rng.uniform(0.85, 1.15)
        if z_base - droop + up_curl < 1.46:
            droop = max(0.28, z_base + up_curl - 1.46)

        z_tip_est = z_base - droop + up_curl
        t_tip = max(0.0, min(1.0, (z_tip_est - 1.55) / (13.30 - 1.55)))
        env_r = 3.92 * ((1.0 - t_tip) ** 0.87) + 0.22
        radial_var = rng.uniform(0.89, 1.06)
        r_start = max(0.04, 0.28 * (1.0 - 0.86 * u))
        r_len = min(MAX_BOUGH_REACH - r_start - 0.16, max(0.22, env_r * radial_var - r_start * 0.52))

        ang = bi * GOLDEN_ANGLE + rng.uniform(-0.22, 0.22)
        dir_xy = Vector((math.cos(ang), math.sin(ang), 0.0))

        # Organic wavy feathery spruce spray dimensions veiling the recessed inner canopy completely!
        w_main = max(0.064, (0.155 * (1.0 - 0.42 * u) + 0.044) * rng.uniform(0.88, 1.14))
        h_main = max(0.046, (0.104 * (1.0 - 0.38 * u) + 0.030) * rng.uniform(0.88, 1.14))

        p_origin = dir_xy * r_start + Vector((0.0, 0.0, z_base))
        main_sec = 4 if u < 0.48 else (3 if u < 0.76 else 2)

        main_spine = _bm_add_spruce_frond_shoot(
            bm_tree,
            p_start=p_origin,
            dir_xy=dir_xy,
            length=r_len,
            droop=droop,
            up_curl=up_curl,
            width_max=w_main,
            height_max=h_main,
            n_sec=main_sec,
            seed=1000 + bi * 13,
            mat_idx=1,
            add_terminal_fronds=(u < 0.86),
        )

        # Soft rounded snow cushions nestled organically on upper bough shoulders (leaving outer needle tips lush dark evergreen!)
        if u < 0.90 and ((bi * 7) % 13) < 5:
            _bm_add_bough_snow_pillow(
                bm_tree,
                p_start=p_origin,
                dir_xy=dir_xy,
                length=r_len,
                droop=droop,
                up_curl=up_curl,
                width_max=w_main * 0.84,
                height_max=h_main,
                seed=2000 + bi * 17,
                mat_idx=2,
                t_start=rng.uniform(0.24, 0.34),
                t_end=rng.uniform(0.66, 0.76),
                n_u=2,
            )

        # Dense multi-tiered herringbone lateral & pendulous cascading needle sprays fanning off each primary bough!
        # (start_frac, yaw_rad, len_scale, extra_pendulous_drop)
        lat_specs: list[tuple[float, float, float, float]] = [
            (0.24, 0.66, 0.66, 0.10),
            (0.24, -0.66, 0.66, 0.10),
        ]
        if u < 0.72:
            lat_specs.extend([
                (0.54, 0.52, 0.48, 0.14),
                (0.54, -0.52, 0.48, 0.14),
            ])
        if u < 0.46 and (bi % 2 == 0):
            # Signature pendulous Alpine Norway Spruce drooping needle curtains veiling lower boughs!
            lat_specs.append((0.40, rng.uniform(-0.24, 0.24), 0.40, 0.32))

        for li_s, (s_frac, yaw_off, len_sc, pend_drop) in enumerate(lat_specs):
            idx_f = s_frac * (len(main_spine) - 1)
            i0 = min(len(main_spine) - 2, int(idx_f))
            frac_s = idx_f - i0
            p_lat = main_spine[i0].lerp(main_spine[i0 + 1], frac_s)

            lat_ang = ang + yaw_off * rng.uniform(0.86, 1.16)
            lat_dir = Vector((math.cos(lat_ang), math.sin(lat_ang), 0.0))
            lat_len = r_len * len_sc * rng.uniform(0.86, 1.14)

            end_xy = Vector((p_lat.x, p_lat.y, 0.0)) + lat_dir * lat_len
            if end_xy.length > MAX_BOUGH_REACH - 0.06:
                scale_clamp = max(0.25, (MAX_BOUGH_REACH - 0.06 - math.hypot(p_lat.x, p_lat.y)) / max(lat_len, 1e-4))
                lat_len = max(0.14, lat_len * min(1.0, scale_clamp))

            lat_droop = droop * len_sc * rng.uniform(0.82, 1.08)
            lat_curl = up_curl * len_sc * 0.72
            eff_pend = pend_drop
            if p_lat.z - lat_droop - eff_pend + lat_curl < 1.46:
                excess = 1.46 - (p_lat.z - lat_droop - eff_pend + lat_curl)
                eff_pend = max(0.0, eff_pend - excess)
                if p_lat.z - lat_droop - eff_pend + lat_curl < 1.46:
                    lat_droop = max(0.12, p_lat.z + lat_curl - 1.46)

            lat_w = max(0.044, w_main * (0.86 if li_s < 2 else (0.72 if li_s < 4 else 0.58)))
            lat_h = max(0.032, h_main * (0.86 if li_s < 2 else (0.74 if li_s < 4 else 0.62)))

            lat_spine = _bm_add_spruce_frond_shoot(
                bm_tree,
                p_start=p_lat,
                dir_xy=lat_dir,
                length=lat_len,
                droop=lat_droop,
                up_curl=lat_curl,
                width_max=lat_w,
                height_max=lat_h,
                n_sec=2,
                seed=3000 + bi * 31 + li_s * 7,
                mat_idx=1,
                add_terminal_fronds=(li_s < 2 and u < 0.45),
                pendulous_drop=eff_pend,
            )

            # Soft dorsal snow pillows on ~20% of upper main lateral boughs
            if li_s < 2 and u < 0.56 and ((bi * 5 + li_s * 3) % 10) < 2:
                _bm_add_bough_snow_pillow(
                    bm_tree,
                    p_start=p_lat,
                    dir_xy=lat_dir,
                    length=lat_len,
                    droop=lat_droop,
                    up_curl=lat_curl,
                    width_max=lat_w,
                    height_max=lat_h,
                    seed=4000 + bi * 23 + li_s * 11,
                    mat_idx=2,
                    t_start=0.26,
                    t_end=0.80,
                    n_u=2,
                )

            # Collect ornament, pinecone & icicle anchors tucked naturally underneath lateral sprays
            if li_s < 2 and u < 0.88:
                l_tip = lat_spine[-1]
                l_mid = lat_spine[max(0, len(lat_spine) - 2)]
                if l_tip.z >= 1.56:
                    if (bi + li_s) % 4 == 0:
                        icicle_anchors.append((l_tip + lat_dir * 0.04 - Vector((0.0, 0.0, 0.03)), u))
                    elif (bi + li_s) % 6 == 1 and u < 0.78:
                        pinecone_anchors.append((l_tip - Vector((0.0, 0.0, 0.09)), u))
                    elif (bi + li_s) % 5 == 2 and u < 0.84:
                        # Tucked inner-hollow Victorian baubles catching warm interior tree glow!
                        inner_bauble_anchors.append((l_mid.lerp(l_tip, 0.45) - Vector((0.0, 0.0, 0.10)), u))
                    elif u < 0.66 and rng.random() < 0.10:
                        wood_orn_anchors.append(l_tip - Vector((0.0, 0.0, 0.10)))

        # Outer primary bough tip anchors for refined Victorian glass baubles & drop finials
        if u < 0.93 and (bi % 4 != 3 or u < 0.35):
            tip_anchor = main_spine[-2].lerp(main_spine[-1], 0.68) - Vector((0.0, 0.0, 0.11))
            if tip_anchor.z >= 1.48:
                bauble_anchors.append((tip_anchor, u))

    # Organic Ascending Crown Spire Shoots (z = 12.86 .. 13.68m, zero raw cones!)
    for ci in range(14):
        cu = ci / 13.0
        cz = 12.86 + cu * 0.68
        ca = ci * GOLDEN_ANGLE + 0.3
        cd = Vector((math.cos(ca), math.sin(ca), 0.0))
        c_len = max(0.16, 0.68 * (1.0 - 0.72 * cu))
        _bm_add_spruce_frond_shoot(
            bm_tree,
            p_start=cd * 0.04 + Vector((0.0, 0.0, cz)),
            dir_xy=cd,
            length=c_len,
            droop=0.10 * (1.0 - cu),
            up_curl=0.10 + 0.06 * cu,
            width_max=max(0.052, 0.15 * (1.0 - 0.50 * cu)),
            height_max=max(0.048, 0.13 * (1.0 - 0.46 * cu)),
            n_sec=2,
            seed=6000 + ci * 11,
            mat_idx=1,
            add_terminal_fronds=False,
        )
        if ci < 8 and ci % 3 == 0:
            _bm_add_bough_snow_pillow(
                bm_tree,
                p_start=cd * 0.04 + Vector((0.0, 0.0, cz)),
                dir_xy=cd,
                length=c_len,
                droop=0.10 * (1.0 - cu),
                up_curl=0.10 + 0.06 * cu,
                width_max=max(0.052, 0.15 * (1.0 - 0.50 * cu)),
                height_max=max(0.048, 0.13 * (1.0 - 0.46 * cu)),
                seed=6100 + ci * 7,
                mat_idx=2,
                t_start=0.22,
                t_end=0.78,
                n_u=2,
            )

    # 24 Short Bushy Outer Skirt Filler Sprigs (z = 1.9 .. 6.2m) breaking up close-up radial lines with organic Norway spruce tufts!
    for fi_o in range(24):
        fu = fi_o / 23.0
        fz = 1.95 + fu * 4.35
        fa = fi_o * GOLDEN_ANGLE + 1.15 + rng.uniform(-0.20, 0.20)
        fd = Vector((math.cos(fa), math.sin(fa), 0.0))
        r_surf_est = 3.55 * ((1.0 - (fz - 1.55) / 11.75) ** 0.87) + 0.16
        r_orig = max(0.8, r_surf_est - rng.uniform(0.75, 1.05))
        f_len = min(MAX_BOUGH_REACH - r_orig - 0.12, rng.uniform(0.72, 1.08))
        if f_len > 0.35:
            _bm_add_spruce_frond_shoot(
                bm_tree,
                p_start=fd * r_orig + Vector((0.0, 0.0, fz)),
                dir_xy=fd,
                length=f_len,
                droop=rng.uniform(0.22, 0.36),
                up_curl=0.06,
                width_max=rng.uniform(0.11, 0.15),
                height_max=rng.uniform(0.075, 0.105),
                n_sec=2,
                seed=6500 + fi_o * 19,
                mat_idx=1,
                add_terminal_fronds=True,
                pendulous_drop=0.14,
            )

    # Verify strict <= 4.55m radius guarantee on every vertex of HeroTreeFoliage
    max_foliage_r = max((math.hypot(v.co.x, v.co.y) for v in bm_tree.verts), default=0.0)
    if max_foliage_r > 4.50:
        clamp_scale = 4.46 / max_foliage_r
        for v in bm_tree.verts:
            v.co.x *= clamp_scale
            v.co.y *= clamp_scale
        max_foliage_r = 4.46
    print(f"[Wintermarkt] HeroTreeFoliage max radial reach = {max_foliage_r:.3f}m (limit <= 4.55m)")

    # Measure empirical 90th-percentile outer bough surface radius across height slices so
    # garlands & fairy-light wires hug REAL spruce boughs tightly with ZERO floating gaps!
    n_prof_bins = 28
    z_p0, z_p1 = 1.60, 13.30
    vert_zr = [(v.co.z, math.hypot(v.co.x, v.co.y)) for v in bm_tree.verts if v.co.z >= 1.35]
    raw_surf_r: list[float] = []
    for k in range(n_prof_bins):
        zk = z_p0 + (z_p1 - z_p0) * (k / (n_prof_bins - 1))
        rs = sorted(r for z, r in vert_zr if abs(z - zk) <= 0.42)
        if rs:
            raw_surf_r.append(rs[min(len(rs) - 1, int(len(rs) * 0.90))])
        else:
            raw_surf_r.append(max(0.22, 3.60 * ((1.0 - k / (n_prof_bins - 1)) ** 0.88)))
    surf_r: list[float] = []
    for k in range(n_prof_bins):
        lo = max(0, k - 1)
        hi = min(n_prof_bins - 1, k + 1)
        surf_r.append(sum(raw_surf_r[lo : hi + 1]) / (hi - lo + 1))

    def sample_bough_surface_r(z_val: float) -> float:
        t_z = max(0.0, min(1.0, (z_val - z_p0) / (z_p1 - z_p0)))
        idx_f = t_z * (n_prof_bins - 1)
        i0 = min(n_prof_bins - 2, int(idx_f))
        f_z = idx_f - i0
        return surf_r[i0] * (1.0 - f_z) + surf_r[i0 + 1] * f_z

    create_mesh_object(
        "HeroTreeFoliage",
        bm_tree,
        col,
        materials=[mats["Mat_FirBark"], mats["Mat_FirNeedles"], mats["Mat_Snow"]],
        parent=root,
        uv_scale=0.85,
        smooth_angle_deg=60.0,
    )

    # 3. Refined Victorian Hand-Blown Glass Baubles (~42% smaller & smoother!), Delicate Drop Finials,
    #    Antique-Brass Crown Caps & Hanging Loops, Pinecones, Slender Crystal Icicles & Graceful Garlands
    bm_orn = bmesh.new()
    # Material indices:
    # 0=Red, 1=Gold, 2=Silver, 3=Emerald, 4=Cobalt, 5=BrushedBrass, 6=SpruceTimber,
    # 7=ToyRed, 8=ToyBlue, 9=VelvetRed, 10=Ice, 11=FirBark (pinecones)
    combined_baubles = bauble_anchors[:104] + inner_bauble_anchors[:36]
    for idx, (bp, t_frac) in enumerate(combined_baubles):
        # Authentic realistic 1898 Lauscha glass ornament scale (~14-21cm dia lower, ~10-15cm upper)
        b_rad = rng.uniform(0.072, 0.112) * (1.0 - 0.28 * t_frac)
        mat_i = idx % 5
        shape_kind = idx % 6
        if shape_kind in (0, 1, 2):
            # Classic silky smooth blown-glass spherical bauble
            bm_add_sphere(bm_orn, (bp.x, bp.y, bp.z), b_rad, u_segs=8, v_segs=6, mat_idx=mat_i)
            cap_z = bp.z + b_rad * 0.96
        elif shape_kind in (3, 4):
            # Delicate slender Victorian teardrop / spire finial (6-station silky glass lathe)
            fin_prof = [
                (0.003, -b_rad * 2.05),
                (b_rad * 0.24, -b_rad * 1.24),
                (b_rad * 0.72, -b_rad * 0.30),
                (b_rad * 0.84, b_rad * 0.18),
                (b_rad * 0.58, b_rad * 0.72),
                (b_rad * 0.18, b_rad * 1.24),
            ]
            bm_add_lathe(bm_orn, fin_prof, center=(bp.x, bp.y, bp.z), segments=7, mat_idx=mat_i)
            cap_z = bp.z + b_rad * 1.26
        else:
            # Vintage Victorian double-swell reflector / oval glass bauble
            ov_prof = [
                (0.004, -b_rad * 1.32),
                (b_rad * 0.56, -b_rad * 0.80),
                (b_rad * 0.92, 0.0),
                (b_rad * 0.64, b_rad * 0.74),
                (b_rad * 0.18, b_rad * 1.12),
            ]
            bm_add_lathe(bm_orn, ov_prof, center=(bp.x, bp.y, bp.z), segments=7, mat_idx=mat_i)
            cap_z = bp.z + b_rad * 1.14

        # Refined brass scalloped crown cap + delicate hanging wire stem rising into bough above!
        bm_add_cylinder(bm_orn, (bp.x, bp.y, cap_z + b_rad * 0.12), b_rad * 0.24, b_rad * 0.16, b_rad * 0.28, segments=5, mat_idx=5)
        bm_add_cylinder(bm_orn, (bp.x, bp.y, cap_z + b_rad * 0.54), 0.004, 0.004, b_rad * 0.68, segments=3, mat_idx=5)

    # Sculpted 3D Alpine Spruce Pinecones hanging organically beneath lateral boughs
    for idx, (pp, t_frac) in enumerate(pinecone_anchors[:20]):
        pc_scale = rng.uniform(0.95, 1.25) * (1.0 - 0.25 * t_frac)
        _bm_add_pinecone_ornament(bm_orn, pp, scale=pc_scale, mat_bark=11, mat_brass=5)

    # Delicate slender crystalline glass icicle drops dangling cleanly downward off outer fir tips
    for idx, (ip, t_frac) in enumerate(icicle_anchors[:36]):
        ic_len = rng.uniform(0.14, 0.24) * (1.0 - 0.18 * t_frac)
        ic_r = rng.uniform(0.011, 0.017)
        ic_prof = [
            (0.002, -ic_len),
            (ic_r * 0.36, -ic_len * 0.45),
            (ic_r * 0.96, 0.005),
        ]
        bm_add_lathe(bm_orn, ic_prof, center=(ip.x, ip.y, ip.z), segments=4, mat_idx=10, cap_bottom=False, cap_top=True)

    # Graceful Slender Beaded Antique-Gold Garland & Soft Crimson Velvet Ribbon weaving tightly through boughs (zero straight air chords!)
    for g_idx, (turns_g, phase_off, r_off, mat_g, rad_g, is_beaded, add_bows) in enumerate([
        (5.0, 0.0, -0.18, 5, 0.015, True, False),       # delicate golden beaded festoon garland nestled in boughs
        (4.2, math.pi, -0.22, 9, 0.014, False, True),   # slender crimson velvet ribbon weaving naturally in/out of spruce sprays
    ]):
        n_g = 192
        base_pts: list[Vector] = []
        g_rads: list[float] = []
        for i in range(n_g):
            u = i / (n_g - 1)
            zg = 1.88 + u * 10.65
            th = phase_off + u * turns_g * 2.0 * math.pi
            swag_s = 0.5 - 0.5 * math.cos(th * 5.0 + g_idx * 1.4)
            sag = -0.16 * (1.0 - 0.48 * u) * swag_s
            z_pt = zg + sag
            # Weave gently in and out among spruce bough tips so ribbon never cuts straight polygon chords across empty air!
            bough_hug = -0.11 * swag_s + 0.07 * math.sin(th * 7.0 + g_idx)
            rg = max(0.16, sample_bough_surface_r(z_pt) + r_off + bough_hug)
            base_pts.append(Vector((rg * math.cos(th), rg * math.sin(th), z_pt)))
            if is_beaded:
                g_rads.append(rad_g * (1.0 - 0.30 * u) * (0.72 + 0.46 * (0.5 + 0.5 * math.sin(i * 3.1))))
            else:
                g_rads.append(rad_g * (1.0 - 0.34 * u) * (0.90 + 0.14 * math.sin(i * 1.3)))
        bm_add_tube_along_points(bm_orn, base_pts, radius=g_rads, segments=4, closed=False, mat_idx=mat_g)

        if add_bows:
            # Refined slender crimson velvet bows tucked cleanly at bough crests along the spiral
            for i in range(9, n_g - 10, 12):
                bp = base_pts[i]
                ang_out = math.atan2(bp.y, bp.x) + math.pi * 0.5
                out_v = Vector((bp.x, bp.y, 0.0)).normalized()
                tang_u = Vector((-out_v.y, out_v.x, 0.0))
                b_pos = bp + out_v * 0.025
                sc = (1.0 - 0.38 * (i / n_g)) * 0.72
                bm_add_rivet_stud(bm_orn, (b_pos.x, b_pos.y, b_pos.z + 0.015), 0.044 * sc, mat_idx=9)
                for s_t in (-1.0, 1.0):
                    lp = b_pos + tang_u * (s_t * 0.10 * sc) + Vector((0.0, 0.0, 0.03 * sc))
                    bm_add_box(bm_orn, (lp.x, lp.y, lp.z), (0.15 * sc, 0.062 * sc, 0.095 * sc), rot=(0.0, s_t * -0.22, ang_out), mat_idx=9)
                    tp = b_pos + tang_u * (s_t * 0.06 * sc) - Vector((0.0, 0.0, 0.13 * sc))
                    bm_add_box(bm_orn, (tp.x, tp.y, tp.z), (0.058 * sc, 0.034 * sc, 0.22 * sc), rot=(0.0, s_t * 0.24, ang_out), mat_idx=9)

    # Refined carved wooden Erzgebirge stars & miniature painted wooden nutcracker ornaments
    for idx, wp in enumerate(wood_orn_anchors[:20]):
        ang_out = math.atan2(wp.y, wp.x) + math.pi * 0.5
        if idx % 2 == 0:
            _bm_add_star_3d(bm_orn, (wp.x, wp.y, wp.z), 0.12, 0.052, 0.032, points=5, rot=(0.0, 0.0, ang_out), mat_idx=6)
        else:
            bm_add_cylinder(bm_orn, (wp.x, wp.y, wp.z - 0.06), 0.036, 0.040, 0.12, segments=6, mat_idx=7)
            bm_add_sphere(bm_orn, (wp.x, wp.y, wp.z + 0.032), 0.035, u_segs=6, v_segs=4, mat_idx=6)
            bm_add_cylinder(bm_orn, (wp.x, wp.y, wp.z + 0.088), 0.040, 0.044, 0.085, segments=6, mat_idx=8)

    create_mesh_object(
        "HeroTreeOrnaments",
        bm_orn,
        col,
        materials=[
            mats["Mat_GlassBauble_Red"],
            mats["Mat_GlassBauble_Gold"],
            mats["Mat_GlassBauble_Silver"],
            mats["Mat_GlassBauble_Emerald"],
            mats["Mat_GlassBauble_Cobalt"],
            mats["Mat_BrushedBrass"],
            mats["Mat_SpruceTimber"],
            mats["Mat_ToyRed"],
            mats["Mat_ToyBlue"],
            mats["Mat_VelvetRed"],
            mats["Mat_Ice"],
            mats["Mat_FirBark"],
        ],
        parent=root,
        uv_scale=1.5,
        smooth_angle_deg=54.0,
    )

    # 4. Graceful Multi-Strand Drooping Fairy-Light Garland Cords + Delicate Micro-Bulbs + 48 FairySocket_* Empties
    #    (Synchronized with runtime 4-strand buildFairyLightOverlay; MarketLoader hides static Mat_WarmBulb placeholders!)
    bm_lights = bmesh.new()
    primary_wire_pts: list[Vector] = []
    for strand_i in range(2):
        turns = 5.6 + strand_i * 0.4
        n_wire = 180
        phase0 = strand_i * math.pi
        strand_pts: list[Vector] = []
        for i in range(n_wire):
            u = i / (n_wire - 1)
            z = 1.78 + u * 10.95
            theta = phase0 + u * turns * 2.0 * math.pi
            swag_w = 0.5 - 0.5 * math.cos(theta * 5.0)
            sag = -0.13 * (1.0 - 0.45 * u) * swag_w
            z_pt = z + sag
            r = max(0.18, sample_bough_surface_r(z_pt) - 0.08 - 0.05 * swag_w)
            strand_pts.append(Vector((r * math.cos(theta), r * math.sin(theta), z_pt)))
        bm_add_tube_along_points(bm_lights, strand_pts, radius=0.0085, segments=4, closed=False, mat_idx=0)
        # Delicate warm fairy-light micro-bulbs (r=1.7cm; hidden at runtime by MarketLoader in favor of TSL instanced bulbs)
        for i in range(0, n_wire, 3):
            p = strand_pts[i]
            bm_add_rivet_stud(bm_lights, (p.x, p.y, p.z - 0.018), 0.017, mat_idx=1)
        if strand_i == 0:
            primary_wire_pts = strand_pts

    create_mesh_object(
        "HeroTreeFairyLights",
        bm_lights,
        col,
        materials=[mats["Mat_DarkTimber"], mats["Mat_WarmBulb"]],
        parent=root,
        smooth_angle_deg=50.0,
    )

    # 48 evenly distributed FairySocket_01..48 empties along the primary spiral
    n_sockets = 48
    for si in range(n_sockets):
        idx = int(round(si * (len(primary_wire_pts) - 1) / (n_sockets - 1)))
        create_empty(f"FairySocket_{si + 1:02d}", primary_wire_pts[idx], col, parent=root, display_size=0.14)

    # 5. Crisp Multi-Ray 3D Sculpted Bethlehem Star Summit (`TreeStar`) at exact 13.72m
    bm_star = bmesh.new()
    spire_prof = [
        (0.088, -0.72), (0.068, -0.60), (0.052, -0.50), (0.098, -0.43),
        (0.056, -0.35), (0.044, -0.22), (0.078, -0.14), (0.058, -0.09),
    ]
    bm_add_lathe(bm_star, spire_prof, segments=12, mat_idx=0)

    for plane_rot, r_top, r_card, r_diag, r_in, d_star in [
        ((0.0, 0.0, 0.0), 0.96, 0.80, 0.56, 0.21, 0.22),
        ((0.0, 0.0, math.pi * 0.5), 0.90, 0.74, 0.52, 0.19, 0.19),
    ]:
        xf = Euler(plane_rot, "XYZ").to_matrix().to_4x4()
        vf = bm_star.verts.new(xf @ Vector((0.0, -d_star, 0.0)))
        vb = bm_star.verts.new(xf @ Vector((0.0, d_star, 0.0)))
        ring_v = []
        for si in range(16):
            ang = 2.0 * math.pi * si / 16.0 + math.pi * 0.5
            if si == 0:
                rr = r_top
            elif si % 4 == 0:
                rr = r_card
            elif si % 2 == 0:
                rr = r_diag
            else:
                rr = r_in
            ring_v.append(bm_star.verts.new(xf @ Vector((rr * math.cos(ang), 0.0, rr * math.sin(ang)))))
        for si in range(16):
            ns = (si + 1) % 16
            f1 = bm_star.faces.new((vf, ring_v[si], ring_v[ns]))
            f2 = bm_star.faces.new((vb, ring_v[ns], ring_v[si]))
            f1.material_index = 1
            f2.material_index = 1
        for ri in range(8):
            ang = 2.0 * math.pi * ri / 8.0 + math.pi * 0.5
            rr = r_top if ri == 0 else (r_card if (ri % 2 == 0) else r_diag)
            p_tip = xf @ Vector((rr * math.cos(ang), 0.0, rr * math.sin(ang)))
            bm_add_bar(bm_star, (0.0, 0.0, 0.0), (p_tip.x, p_tip.y, p_tip.z), width=0.030, thickness=0.030, mat_idx=0)
            bm_add_rivet_stud(bm_star, (p_tip.x, p_tip.y, p_tip.z), 0.036, mat_idx=1)

        for gi in range(8):
            ang = 2.0 * math.pi * (gi + 0.5) / 8.0 + math.pi * 0.5
            p_ray = xf @ Vector((0.46 * math.cos(ang), 0.0, 0.46 * math.sin(ang)))
            bm_add_bar(bm_star, (0.0, 0.0, 0.0), (p_ray.x, p_ray.y, p_ray.z), width=0.018, thickness=0.018, mat_idx=0)
            bm_add_rivet_stud(bm_star, (p_ray.x, p_ray.y, p_ray.z), 0.022, mat_idx=1)

    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                d_vec = Vector((sx, sy, sz)).normalized()
                tip = d_vec * 0.52
                up_r = Vector((0.0, 0.0, 1.0)) if abs(d_vec.z) < 0.9 else Vector((1.0, 0.0, 0.0))
                u_ax = d_vec.cross(up_r).normalized() * 0.068
                v_ax = d_vec.cross(u_ax).normalized() * 0.068
                base_c = d_vec * 0.14
                b_verts = [
                    bm_star.verts.new(base_c + u_ax),
                    bm_star.verts.new(base_c + v_ax),
                    bm_star.verts.new(base_c - u_ax),
                    bm_star.verts.new(base_c - v_ax),
                ]
                vt = bm_star.verts.new(tip)
                for k in range(4):
                    nk = (k + 1) % 4
                    pf = bm_star.faces.new((b_verts[k], b_verts[nk], vt))
                    pf.material_index = 1
                bm_add_rivet_stud(bm_star, (tip.x, tip.y, tip.z), 0.028, mat_idx=0)

    for halo_rot in ((0.0, 0.0, 0.0), (0.0, 0.0, math.pi * 0.5)):
        hxf = Euler(halo_rot, "XYZ").to_matrix().to_4x4()
        for h_rad, h_tube in ((0.36, 0.020), (0.27, 0.013)):
            halo_pts = [
                hxf @ Vector((h_rad * math.cos(2.0 * math.pi * k / 18.0), 0.0, h_rad * math.sin(2.0 * math.pi * k / 18.0)))
                for k in range(18)
            ]
            bm_add_tube_along_points(bm_star, halo_pts, radius=h_tube, segments=5, closed=True, mat_idx=0)
    bm_add_sphere(bm_star, (0.0, 0.0, 0.0), 0.20, u_segs=12, v_segs=8, mat_idx=1)

    create_mesh_object(
        "TreeStar",
        bm_star,
        col,
        materials=[mats["Mat_BrushedBrass"], mats["Mat_StarGlow"]],
        location=to_blender(0.0, 13.72, 0.0),
        parent=root,
        smooth_angle_deg=24.0,
    )

    # 6. Vintage Tree Light Switchbox (`Interact_Tree_Switchbox`) at exact Three.js (0, 0, 3.6)
    bm_sw = bmesh.new()
    # Cast-iron pedestal + armored electrical housing + brass knife-switch lever + glowing pilot bulb
    bm_add_box(bm_sw, (0.0, 0.0, 0.42), (0.28, 0.24, 0.96), mat_idx=0, bevel=0.015)
    bm_add_box(bm_sw, (0.0, 0.0, 0.98), (0.36, 0.26, 0.42), mat_idx=0, bevel=0.02)
    bm_add_box(bm_sw, (0.0, 0.0, 1.22), (0.42, 0.32, 0.07), mat_idx=1)  # brass cap roof
    bm_add_box(bm_sw, (0.0, 0.0, 1.27), (0.38, 0.28, 0.04), mat_idx=3)  # dust of snow
    # Front brass faceplate & knife switch handle facing +Z Three.js (-Y Blender)
    bm_add_box(bm_sw, (0.0, -0.14, 0.98), (0.26, 0.03, 0.30), mat_idx=1)
    bm_add_box(bm_sw, (0.0, -0.19, 1.02), (0.05, 0.12, 0.18), rot=(-0.45, 0.0, 0.0), mat_idx=1)
    bm_add_cylinder(bm_sw, (0.0, -0.24, 1.08), 0.028, 0.028, 0.14, segments=8, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=4)
    # Glowing amber pilot light
    bm_add_sphere(bm_sw, (0.08, -0.16, 1.11), 0.032, u_segs=8, v_segs=6, mat_idx=2)
    # Conduit pipe running back into tree planter
    bm_add_cylinder(bm_sw, (0.0, 0.20, 0.35), 0.025, 0.025, 0.42, segments=8, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=0)
    create_mesh_object(
        "Interact_Tree_Switchbox",
        bm_sw,
        col,
        materials=[mats["Mat_CastIron"], mats["Mat_BrushedBrass"], mats["Mat_WarmBulb"], mats["Mat_Snow"], mats["Mat_ToyRed"]],
        location=to_blender(0.0, 0.0, 3.6),
        uv_scale=1.2,
        smooth_angle_deg=35.0,
    )


# =============================================================================
# PART 5: 6 DISTINCT WOODEN CHRISTMAS MARKET STALLS (CHALETS)
# =============================================================================

def _build_chalet_shell_bm(
    width: float = 4.2,
    depth: float = 2.9,
    wall_h: float = 2.55,
    roof_h: float = 1.45,
    counter_h: float = 0.96,
    has_shutter_canopy: bool = True,
    seed: int = 101,
) -> bmesh.types.BMesh:
    """
    Build a detailed Alpine wooden Christmas market chalet in local Blender coords:
      - Front counter faces -Y Blender (+Z Three.js)
      - Base plinth extends to z = -0.18 so stalls never float on ground crown.
    Material indices:
      0: Mat_SpruceTimber (walls/counter/posts/scalloped fascia)
      1: Mat_DarkTimber (trim/framing/beams/knee-braces)
      2: Mat_ShingleRoof (pitched shingle roof)
      3: Mat_Snow (thick sculpted snow blanket + overhang + base snowdrifts)
      4: Mat_CastIron (stay rods, wrought-iron hinges/brackets, lamp chain)
      5: Mat_WarmBulb (interior warm tungsten pendant + garland bulbs)
      6: Mat_FirNeedles (evergreen garland trim + gable pine wreaths)
      7: Mat_VelvetRed (festive bows & fascia accents)
      8: Mat_StonePlinth (foundation base)
      9: Mat_Ice (eave icicles)
      10: Mat_BrushedBrass (wreath gold accents, finial caps, iron hinge pins)
    """
    bm = bmesh.new()
    hw, hd = width * 0.5, depth * 0.5
    t = 0.14  # wall thickness

    # Foundation plinth & plank floor
    bm_add_box(bm, (0.0, 0.0, -0.04), (width + 0.16, depth + 0.16, 0.28), mat_idx=8)
    bm_add_box(bm, (0.0, 0.0, 0.12), (width - 0.08, depth - 0.08, 0.08), mat_idx=0)

    # Organic banked snowdrifts tucked naturally around back, left, right & front-corner plinths
    # (front counter zone left cleared for market visitors!)
    bm_add_snowdrift_bank(
        bm,
        (-hw - 0.04, hd + 0.04, 0.02),
        (hw + 0.04, hd + 0.04, 0.02),
        width=0.72,
        height=0.38,
        outward_dir=(0.0, 1.0),
        segments=5,
        seed=seed + 1,
        mat_idx=3,
    )
    for sx in (-1.0, 1.0):
        bm_add_snowdrift_bank(
            bm,
            (sx * (hw + 0.04), -hd + 0.12, 0.02),
            (sx * (hw + 0.04), hd + 0.04, 0.02),
            width=0.64,
            height=0.34,
            outward_dir=(sx, 0.0),
            segments=5,
            seed=seed + (7 if sx > 0 else 13),
            mat_idx=3,
        )
        # Soft corner snow pillow bridging side drift to front corner post
        bm_add_snowdrift_mound(
            bm,
            (sx * (hw + 0.12), -hd + 0.02, 0.02),
            0.44,
            0.38,
            0.24,
            u_segs=8,
            v_segs=4,
            seed=seed + (21 if sx > 0 else 29),
            mat_idx=3,
        )
        bm_add_snowdrift_mound(
            bm,
            (sx * (hw + 0.16), hd + 0.14, 0.02),
            0.54,
            0.50,
            0.32,
            u_segs=8,
            v_segs=4,
            seed=seed + (31 if sx > 0 else 37),
            mat_idx=3,
        )

    # Back wall, left wall, right wall
    bm_add_box(bm, (0.0, hd - t * 0.5, wall_h * 0.5 + 0.12), (width, t, wall_h), mat_idx=0)
    bm_add_box(bm, (-hw + t * 0.5, 0.0, wall_h * 0.5 + 0.12), (t, depth, wall_h), mat_idx=0)
    bm_add_box(bm, (hw - t * 0.5, 0.0, wall_h * 0.5 + 0.12), (t, depth, wall_h), mat_idx=0)

    # Decorative framed side wall timber shutters with forged iron strap hinges
    for sx in (-1.0, 1.0):
        sh_x = sx * (hw + 0.03)
        bm_add_box(bm, (sh_x, 0.0, 1.56), (0.055, 0.94, 0.98), mat_idx=1)
        bm_add_box(bm, (sh_x + sx * 0.015, 0.0, 1.56), (0.04, 0.78, 0.82), mat_idx=0)
        for hz in (1.28, 1.84):
            bm_add_box(bm, (sh_x + sx * 0.036, 0.0, hz), (0.018, 0.74, 0.055), mat_idx=4)

    # Front lower wainscot wall + vertical timber stiles + projecting serving counter ledge + carved corbel brackets
    bm_add_box(bm, (0.0, -hd + t * 0.5, counter_h * 0.5 + 0.06), (width, t, counter_h - 0.06), mat_idx=0)
    for st_x in (-hw * 0.52, 0.0, hw * 0.52):
        bm_add_box(bm, (st_x, -hd - 0.01, counter_h * 0.5 + 0.04), (0.09, 0.04, counter_h - 0.12), mat_idx=1)
    bm_add_box(bm, (0.0, -hd - 0.16, counter_h + 0.04), (width + 0.14, 0.56, 0.08), mat_idx=1, bevel=0.012)
    for cx in (-hw + 0.32, 0.0, hw - 0.32):
        bm_add_box(bm, (cx, -hd - 0.18, counter_h - 0.15), (0.10, 0.34, 0.24), rot=(0.55, 0.0, 0.0), mat_idx=1)

    # Corner structural timber posts + front header fascia beam + Bavarian diagonal corner knee-braces + interior rafters
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            bm_add_box(bm, (sx * (hw - 0.09), sy * (hd - 0.09), wall_h * 0.5 + 0.12), (0.19, 0.19, wall_h + 0.08), mat_idx=1)
        bm_add_bar(
            bm,
            (sx * (hw - 0.10), -hd + 0.08, wall_h - 0.56),
            (sx * (hw - 0.58), -hd + 0.08, wall_h - 0.04),
            width=0.11,
            thickness=0.11,
            mat_idx=1,
        )
        bm_add_bar(
            bm,
            (sx * (hw - 0.09), -hd + 0.09, wall_h - 0.52),
            (sx * (hw - 0.09), -hd + 0.56, wall_h - 0.02),
            width=0.10,
            thickness=0.10,
            mat_idx=1,
        )
        bm_add_box(bm, (sx * (hw - 0.09), -hd - 0.015, wall_h - 0.02), (0.21, 0.03, 0.18), mat_idx=4)
    bm_add_box(bm, (0.0, -hd + 0.08, wall_h + 0.02), (width + 0.20, 0.20, 0.22), mat_idx=1)
    # Exposed dark-timber ceiling tie beams & rear shelf corbel brackets inside chalet
    for r_x in (-width * 0.28, 0.0, width * 0.28):
        bm_add_box(bm, (r_x, 0.0, wall_h + 0.02), (0.09, depth - 0.18, 0.11), mat_idx=1)

    # Rear shelving inside chalet with molded trim edge & timber brackets
    for sz in (1.02, 1.56, 2.04):
        bm_add_box(bm, (0.0, hd - 0.36, sz), (width - 0.45, 0.42, 0.05), mat_idx=0)
        for bx_s in (-width * 0.34, 0.0, width * 0.34):
            bm_add_box(bm, (bx_s, hd - 0.32, sz - 0.10), (0.055, 0.32, 0.14), mat_idx=1)

    # Hinged wooden counter shutter propped open upward as awning + forged iron strap hinges & scroll brackets
    if has_shutter_canopy:
        shutter_h = 0.78
        sh_cy = -hd - 0.44
        sh_cz = wall_h - 0.22
        sh_rot = (0.30, 0.0, 0.0)
        bm_add_box(bm, (0.0, sh_cy, sh_cz), (width - 0.36, shutter_h, 0.055), rot=sh_rot, mat_idx=0)
        for sx in (-1.0, 1.0):
            bm_add_box(bm, (sx * (hw - 0.24), sh_cy, sh_cz - 0.03), (0.09, shutter_h - 0.04, 0.035), rot=sh_rot, mat_idx=1)
        bm_add_box(bm, (0.0, sh_cy, sh_cz - 0.03), (width - 0.42, 0.08, 0.035), rot=sh_rot, mat_idx=1)
        for hx in (-hw + 0.42, 0.0, hw - 0.42):
            bm_add_box(bm, (hx, -hd - 0.20, wall_h - 0.14), (0.065, 0.38, 0.022), rot=sh_rot, mat_idx=4)
            bm_add_rivet_stud(bm, (hx, -hd - 0.04, wall_h - 0.10), 0.022, mat_idx=10)
        for sx in (-1.0, 1.0):
            px_s = sx * (hw - 0.24)
            bm_add_bar(bm, (px_s, -hd - 0.02, wall_h - 0.74), (px_s, -hd - 0.74, wall_h - 0.28), width=0.028, thickness=0.028, mat_idx=4)
            bm_add_wrought_iron_scroll(
                bm,
                (px_s, -hd - 0.04, wall_h - 0.62),
                (px_s, -hd - 0.56, wall_h - 0.24),
                bulge=(0.0, -0.08, -0.08),
                radius=0.014,
                steps=8,
                s_curve=True,
                mat_idx=4,
            )

    # Side triangular gable fills under pitched roof + decorative Alpine timber bargeboards + side pine wreaths
    roof_base_z = wall_h + 0.10
    for sx in (-1.0, 1.0):
        x_g = sx * (hw - 0.07)
        v0 = bm.verts.new(Vector((x_g, -hd, roof_base_z)))
        v1 = bm.verts.new(Vector((x_g, hd, roof_base_z)))
        v2 = bm.verts.new(Vector((x_g, 0.0, roof_base_z + roof_h)))
        f = bm.faces.new((v0, v1, v2) if sx > 0 else (v1, v0, v2))
        f.material_index = 0
        bm_add_bar(bm, (sx * (hw + 0.01), -hd, roof_base_z), (sx * (hw + 0.01), 0.0, roof_base_z + roof_h), width=0.09, thickness=0.12, mat_idx=1)
        bm_add_bar(bm, (sx * (hw + 0.01), hd, roof_base_z), (sx * (hw + 0.01), 0.0, roof_base_z + roof_h), width=0.09, thickness=0.12, mat_idx=1)
        bm_add_box(bm, (sx * (hw + 0.01), 0.0, roof_base_z), (0.09, depth + 0.08, 0.12), mat_idx=1)
        bm_add_pine_wreath(
            bm,
            center=(sx * (hw + 0.08), 0.0, roof_base_z + roof_h * 0.44),
            radius=0.32,
            tube_r=0.068,
            facing="+X" if sx > 0 else "-X",
            seed=seed + (55 if sx > 0 else 61),
            mat_needles=6,
            mat_bow=7,
            mat_gold=10,
            mat_bulb=5,
        )

    # Steeply pitched wooden shingle roof (front & back slopes) + thick smooth rounded overhanging snow blankets
    eave_f = 0.76
    eave_b = 0.50
    roof_w = width + 0.80
    slope_f = math.hypot(hd + eave_f, roof_h + 0.18)
    slope_b = math.hypot(hd + eave_b, roof_h + 0.18)
    ang_f = math.atan2(roof_h, hd)
    ang_b = math.atan2(roof_h, hd)

    bm_add_box(bm, (0.0, -(hd * 0.5 + 0.17), roof_base_z + roof_h * 0.5 - 0.04), (roof_w, slope_f, 0.12), rot=(ang_f, 0.0, 0.0), mat_idx=2)
    bm_add_snow_blanket_slope(
        bm,
        center=(0.0, -(hd * 0.5 + 0.14), roof_base_z + roof_h * 0.5 + 0.115),
        width=roof_w + 0.06,
        slope_len=slope_f + 0.04,
        thickness=0.22,
        rot=(ang_f, 0.0, 0.0),
        eave_dir=-1.0,
        nx=8,
        ny=3,
        seed=seed + 71,
        mat_idx=3,
    )
    bm_add_box(bm, (0.0, hd * 0.5 + 0.10, roof_base_z + roof_h * 0.5 - 0.02), (roof_w, slope_b, 0.12), rot=(-ang_b, 0.0, 0.0), mat_idx=2)
    bm_add_snow_blanket_slope(
        bm,
        center=(0.0, hd * 0.5 + 0.10, roof_base_z + roof_h * 0.5 + 0.105),
        width=roof_w + 0.06,
        slope_len=slope_b + 0.04,
        thickness=0.20,
        rot=(-ang_b, 0.0, 0.0),
        eave_dir=1.0,
        nx=6,
        ny=2,
        seed=seed + 79,
        mat_idx=3,
    )
    bm_add_cylinder(bm, (0.0, 0.0, roof_base_z + roof_h + 0.22), 0.20, 0.20, roof_w + 0.10, segments=8, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=3)
    finial_prof = [(0.055, 0.0), (0.042, 0.16), (0.064, 0.26), (0.032, 0.42), (0.012, 0.56)]
    for sx in (-1.0, 1.0):
        fx_fin = sx * (roof_w * 0.5 - 0.08)
        bm_add_lathe(bm, finial_prof, center=(fx_fin, 0.0, roof_base_z + roof_h + 0.08), segments=6, mat_idx=1)
        bm_add_sphere(bm, (fx_fin, 0.0, roof_base_z + roof_h + 0.66), 0.046, u_segs=6, v_segs=4, mat_idx=10)

    # Carved Bavarian Scalloped Fascia Trim Board along the front chalet roof eave!
    fe_y = -(hd + eave_f * 0.85)
    fe_z = roof_base_z - 0.25
    bm_add_scalloped_fascia(
        bm,
        center=(0.0, fe_y + 0.04, fe_z - 0.02),
        width=roof_w - 0.06,
        board_h=0.22,
        thickness=0.045,
        num_scallops=max(8, int(round(roof_w * 1.8))),
        mat_idx=0,
    )

    # Crisp tapering translucent crystalline icicle curtains hanging cleanly beneath the front & side eave edges!
    bm_add_icicle_cluster(
        bm,
        (-roof_w * 0.46, fe_y - 0.02, fe_z - 0.135),
        (roof_w * 0.46, fe_y - 0.02, fe_z - 0.135),
        num_clusters=6,
        seed=seed + 83,
        mat_idx=9,
        min_len=0.14,
        max_len=0.36,
        max_rad=0.016,
    )
    be_y = hd + eave_b * 0.85
    be_z = roof_base_z - 0.16
    bm_add_icicle_cluster(
        bm,
        (-roof_w * 0.44, be_y + 0.05, be_z - 0.08),
        (roof_w * 0.44, be_y + 0.05, be_z - 0.08),
        num_clusters=2,
        seed=seed + 89,
        mat_idx=9,
        min_len=0.12,
        max_len=0.28,
        max_rad=0.015,
    )
    for sx in (-1.0, 1.0):
        ex = sx * (roof_w * 0.5 - 0.02)
        bm_add_icicle_cluster(
            bm,
            (ex, fe_y + 0.06, fe_z - 0.08),
            (ex, -0.15, roof_base_z + roof_h - 0.08),
            num_clusters=2,
            seed=seed + (97 if sx > 0 else 103),
            mat_idx=9,
            min_len=0.12,
            max_len=0.28,
            max_rad=0.014,
        )

    # Interior warm tungsten pendant lamps (2 hanging fixtures)
    for lx in (-width * 0.24, width * 0.24):
        bm_add_cylinder(bm, (lx, -0.15, wall_h + 0.42), 0.012, 0.012, 0.65, segments=6, mat_idx=4)
        bm_add_cylinder(bm, (lx, -0.15, wall_h + 0.06), 0.22, 0.07, 0.14, segments=10, mat_idx=4)
        bm_add_sphere(bm, (lx, -0.15, wall_h - 0.02), 0.082, u_segs=8, v_segs=6, mat_idx=5)

    # Evergreen pine garland swag + sculpted crimson velvet bows + warm micro bulbs across front eaves
    gar_pts = []
    for gi in range(15):
        u = gi / 14.0
        gx = -hw + width * u
        sag = -0.18 * abs(math.sin(math.pi * 2.0 * u))
        gar_pts.append(Vector((gx, -hd - 0.12, wall_h - 0.04 + sag)))
    bm_add_tube_along_points(bm, gar_pts, radius=0.080, segments=5, closed=False, mat_idx=6)
    for gi in range(1, 14, 2):
        gp = gar_pts[gi]
        bm_add_rivet_stud(bm, (gp.x, gp.y - 0.06, gp.z - 0.03), 0.028, mat_idx=5)
    for bx in (-hw + 0.14, hw - 0.14):
        bm_add_box(bm, (bx, -hd - 0.18, wall_h - 0.04), (0.24, 0.08, 0.14), mat_idx=7)
        bm_add_box(bm, (bx - 0.05, -hd - 0.18, wall_h - 0.18), (0.06, 0.05, 0.22), rot=(0.0, 0.15, 0.0), mat_idx=7)
        bm_add_box(bm, (bx + 0.05, -hd - 0.18, wall_h - 0.18), (0.06, 0.05, 0.22), rot=(0.0, -0.15, 0.0), mat_idx=7)

    # Carved Bavarian Front Gable Dormer Pediment rising cleanly ABOVE the front roof slope!
    ped_hw = 1.18
    ped_h = 1.24
    ped_fy = -(hd + 0.48)
    ped_by = 0.08
    ped_z0 = wall_h + 0.10
    bm_add_box(bm, (0.0, (ped_fy + ped_by) * 0.5, ped_z0 - 0.18), (ped_hw * 1.98, ped_by - ped_fy, 0.42), mat_idx=0)
    pf_l = bm.verts.new(Vector((-ped_hw, ped_fy, ped_z0)))
    pf_r = bm.verts.new(Vector((ped_hw, ped_fy, ped_z0)))
    pf_t = bm.verts.new(Vector((0.0, ped_fy, ped_z0 + ped_h)))
    pb_l = bm.verts.new(Vector((-ped_hw, ped_by, ped_z0)))
    pb_r = bm.verts.new(Vector((ped_hw, ped_by, ped_z0)))
    pb_t = bm.verts.new(Vector((0.0, ped_by, ped_z0 + ped_h)))
    for verts_f in [(pf_l, pf_r, pf_t), (pf_r, pb_r, pb_t, pf_t), (pb_l, pf_l, pf_t, pb_t)]:
        f_ped = bm.faces.new(verts_f)
        f_ped.material_index = 0
    bm_add_bar(bm, (-ped_hw - 0.14, ped_fy - 0.04, ped_z0 - 0.08), (0.0, ped_fy - 0.04, ped_z0 + ped_h + 0.04), width=0.09, thickness=0.10, mat_idx=1)
    bm_add_bar(bm, (ped_hw + 0.14, ped_fy - 0.04, ped_z0 - 0.08), (0.0, ped_fy - 0.04, ped_z0 + ped_h + 0.04), width=0.09, thickness=0.10, mat_idx=1)
    bm_add_box(bm, (0.0, ped_fy - 0.02, ped_z0 - 0.02), (ped_hw * 2.18, 0.11, 0.11), mat_idx=1)
    sign_w = 1.98
    sign_h = 0.48
    sign_cz = ped_z0 + 0.24
    bm_add_box(bm, (0.0, ped_fy - 0.055, sign_cz), (sign_w + 0.14, 0.08, sign_h + 0.12), mat_idx=1)
    bm_add_box(bm, (0.0, ped_fy - 0.09, sign_cz + sign_h * 0.5 + 0.075), (sign_w + 0.16, 0.10, 0.045), mat_idx=3)
    for sx in (-1.0, 1.0):
        for sz_off in (-sign_h * 0.44, sign_h * 0.44):
            bm_add_rivet_stud(bm, (sx * (sign_w * 0.5 + 0.03), ped_fy - 0.105, sign_cz + sz_off), 0.024, mat_idx=10)

    # Mini pitched shingle roof + smooth rounded dormer snow caps (zero corner flaps!) + delicate dormer icicles!
    ped_depth = (ped_by - ped_fy) + 0.34
    ped_cy = (ped_fy + ped_by) * 0.5 - 0.10
    ped_slope = math.hypot(ped_hw + 0.24, ped_h + 0.06)
    ped_ang = math.atan2(ped_h, ped_hw)
    for sx in (-1.0, 1.0):
        bm_add_box(bm, (sx * (ped_hw * 0.5 + 0.06), ped_cy, ped_z0 + ped_h * 0.5 + 0.03), (ped_slope, ped_depth, 0.09), rot=(0.0, sx * ped_ang, 0.0), mat_idx=2)
        bm_add_snow_blanket_slope(
            bm,
            center=(sx * (ped_hw * 0.5 + 0.035), ped_cy + 0.02, ped_z0 + ped_h * 0.5 + 0.11),
            width=ped_depth - 0.08,
            slope_len=ped_slope - 0.08,
            thickness=0.12,
            rot=(ped_ang, 0.0, math.pi * 0.5 if sx > 0 else -math.pi * 0.5),
            eave_dir=-1.0,
            nx=4,
            ny=2,
            seed=seed + (131 if sx > 0 else 137),
            mat_idx=3,
        )
        bm_add_icicle_cluster(
            bm,
            (sx * 0.18, ped_fy - 0.20, ped_z0 + ped_h - 0.04),
            (sx * (ped_hw + 0.18), ped_fy - 0.20, ped_z0 - 0.08),
            num_clusters=2,
            seed=seed + (149 if sx > 0 else 151),
            mat_idx=9,
            min_len=0.11,
            max_len=0.26,
            max_rad=0.014,
        )
    bm_add_cylinder(bm, (0.0, ped_cy + 0.04, ped_z0 + ped_h + 0.15), 0.125, 0.125, ped_depth - 0.04, segments=8, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=3)
    bm_add_sphere(bm, (0.0, ped_fy - 0.13, ped_z0 + ped_h + 0.15), 0.122, u_segs=8, v_segs=6, mat_idx=3)
    bm_add_lathe(bm, [(0.044, 0.0), (0.030, 0.18), (0.048, 0.28), (0.014, 0.44)], center=(0.0, ped_fy - 0.13, ped_z0 + ped_h + 0.16), segments=7, mat_idx=1)
    bm_add_sphere(bm, (0.0, ped_fy - 0.13, ped_z0 + ped_h + 0.62), 0.038, u_segs=7, v_segs=5, mat_idx=10)

    # Festive Hero Evergreen Pine Wreath with Crimson Velvet Bow mounted cleanly above signboard in gable peak!
    bm_add_pine_wreath(
        bm,
        center=(0.0, ped_fy - 0.07, ped_z0 + ped_h * 0.72),
        radius=0.22,
        tube_r=0.050,
        facing="-Y",
        seed=seed + 109,
        mat_needles=6,
        mat_bow=7,
        mat_gold=10,
        mat_bulb=5,
    )

    return bm


def _add_stall_signboard_and_guild_sign(
    stall_idx: int,
    guild_kind: str,
    width: float,
    depth: float,
    wall_h: float,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
    parent: bpy.types.Object,
    guild_anchor: tuple[float, float, float] | None = None,
) -> None:
    """
    Create TWO signature 1898 stall signage landmarks per chalet:
      1) `Stall{i}_Signboard`: Front pediment calligraphy signboard quad with exact glTF UVs
         so MarketLoader upgrades it to genuine gold-on-walnut painted German lettering!
      2) `Stall_{i}_GuildSign`: Carved hanging wooden Bavarian guild sign suspended from an
         ornate forged wrought-iron scroll bracket with a double-sided sculpted 3D guild emblem!
    """
    hw, hd = width * 0.5, depth * 0.5
    ped_fy = -(hd + 0.48)
    sign_w = 1.94
    sign_h = 0.46
    sign_cz = wall_h + 0.34
    q_y = ped_fy - 0.102  # proudly clears the dark-timber frame at ped_fy - 0.055 (half thickness 0.04 -> -0.095)

    # 1. Painted Calligraphy Fascia Signboard (`Stall{i}_Signboard`)
    bm_sb = bmesh.new()
    uv_sb = bm_sb.loops.layers.uv.verify()
    shw, shh = sign_w * 0.5, sign_h * 0.5
    v_bl = bm_sb.verts.new(Vector((-shw, q_y, sign_cz - shh)))
    v_br = bm_sb.verts.new(Vector((shw, q_y, sign_cz - shh)))
    v_tr = bm_sb.verts.new(Vector((shw, q_y, sign_cz + shh)))
    v_tl = bm_sb.verts.new(Vector((-shw, q_y, sign_cz + shh)))
    sf = bm_sb.faces.new((v_bl, v_br, v_tr, v_tl))
    sf.material_index = 0
    # Blender UV v -> glTF (1 - v); CanvasTexture (flipY=True) puts canvas top at glTF v=1 -> Blender v=0!
    sb_uvs = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]
    for li, lp in enumerate(sf.loops):
        lp[uv_sb].uv = sb_uvs[li]
    create_mesh_object(
        f"Stall{stall_idx}_Signboard",
        bm_sb,
        col,
        materials=[mats[f"Mat_Sign_Stall{stall_idx}"]],
        parent=parent,
        smooth_angle_deg=None,
        keep_existing_uv=True,
    )

    # 2. Carved Hanging Wooden Guild Sign suspended from Forged Wrought-Iron Scrollwork Bracket
    ax, ay, az = guild_anchor if guild_anchor is not None else (hw + 0.02, -hd - 0.06, wall_h - 0.08)
    bm_g = bmesh.new()
    # Material indices:
    # 0=Mat_CastIron, 1=Mat_DarkTimber, 2=Mat_SpruceTimber, 3=Mat_BrushedBrass, 4=Mat_Snow,
    # 5=Mat_Copper, 6=Mat_GlassBauble_Red, 7=Mat_Gingerbread, 8=Mat_WarmBulb, 9=Mat_LocoCrimson, 10=Mat_Ice
    arm_len = 0.72
    # Wall mounting iron backplate + horizontal forged arm + brass spear finial
    bm_add_box(bm_g, (ax - 0.02, ay, az - 0.14), (0.04, 0.09, 0.56), mat_idx=0)
    bm_add_bar(bm_g, (ax, ay, az), (ax + arm_len, ay, az), width=0.032, thickness=0.032, mat_idx=0)
    bm_add_lathe(
        bm_g,
        [(0.018, 0.0), (0.036, 0.04), (0.020, 0.08), (0.004, 0.13)],
        center=(ax + arm_len, ay, az),
        segments=8,
        rot=(0.0, math.pi * 0.5, 0.0),
        mat_idx=3,
    )
    # Ornate wrought-iron C-scroll & S-scroll bracket braces above & below arm
    bm_add_wrought_iron_scroll(bm_g, (ax, ay, az - 0.36), (ax + arm_len * 0.80, ay, az), bulge=(0.08, 0.0, -0.10), radius=0.015, steps=8, s_curve=True, mat_idx=0)
    bm_add_wrought_iron_scroll(bm_g, (ax, ay, az + 0.18), (ax + arm_len * 0.65, ay, az), bulge=(0.05, 0.0, 0.07), radius=0.012, steps=7, s_curve=False, mat_idx=0)
    # Little pillowy snow ridge resting atop the projecting iron arm + 2 mini icicles!
    bm_add_box(bm_g, (ax + arm_len * 0.48, ay, az + 0.032), (arm_len * 0.86, 0.055, 0.036), mat_idx=4)
    bm_add_icicle_cluster(bm_g, (ax + 0.16, ay, az - 0.02), (ax + arm_len - 0.08, ay, az - 0.02), num_clusters=2, seed=900 + stall_idx * 17, mat_idx=10, min_len=0.08, max_len=0.16, max_rad=0.010)

    # Dual forged iron hanging rings + chains suspending the carved wooden guild shield
    sx_c = ax + arm_len * 0.54
    sz_c = az - 0.36
    for dx_h in (-0.18, 0.18):
        bm_add_cylinder(bm_g, (sx_c + dx_h, ay, az - 0.09), 0.010, 0.010, 0.16, segments=6, mat_idx=0)
        bm_add_rivet_stud(bm_g, (sx_c + dx_h, ay, az - 0.16), 0.018, mat_idx=3)

    # Carved scalloped Bavarian wooden guild plaque (dark walnut perimeter frame + recessed spruce panel + corner curls)
    pw, ph = 0.54, 0.42
    bm_add_box(bm_g, (sx_c, ay, sz_c), (pw + 0.06, 0.052, ph + 0.06), mat_idx=1)
    bm_add_box(bm_g, (sx_c, ay, sz_c), (pw - 0.02, 0.062, ph - 0.02), mat_idx=2)
    bm_add_cylinder(bm_g, (sx_c, ay, sz_c + ph * 0.5 + 0.02), 0.10, 0.10, 0.052, segments=8, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=1)
    bm_add_cylinder(bm_g, (sx_c, ay, sz_c - ph * 0.5 - 0.02), 0.08, 0.08, 0.052, segments=8, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=1)
    for cx_b in (-pw * 0.45, pw * 0.45):
        for cz_b in (-ph * 0.42, ph * 0.42):
            for fy_b in (-0.036, 0.036):
                bm_add_rivet_stud(bm_g, (sx_c + cx_b, ay + fy_b, sz_c + cz_b), 0.016, mat_idx=3)

    # Sculpted Double-Sided 3D Guild Emblem Relief on BOTH sides of the hanging wooden plaque!
    for face_s in (-1.0, 1.0):
        ey = ay + face_s * 0.044
        if guild_kind == "gluhwein":
            # Copper mug & rising gilded steam curls
            bm_add_cylinder(bm_g, (sx_c - 0.02, ey, sz_c - 0.03), 0.078, 0.086, 0.17, segments=10, mat_idx=5)
            bm_add_box(bm_g, (sx_c + 0.075, ey, sz_c - 0.03), (0.06, 0.026, 0.10), mat_idx=3)
            for st_x in (-0.04, 0.02):
                bm_add_wrought_iron_scroll(bm_g, (sx_c + st_x, ey, sz_c + 0.07), (sx_c + st_x + 0.02, ey, sz_c + 0.17), bulge=(0.025, 0.0, 0.0), radius=0.011, steps=6, s_curve=True, mat_idx=3)
        elif guild_kind == "ornament":
            # Ruby-red hand-blown glass finial bauble + gilded brass crown
            bm_add_sphere(bm_g, (sx_c, ey, sz_c - 0.01), 0.095, u_segs=10, v_segs=8, scale=(1.0, 0.45, 1.15), mat_idx=6)
            bm_add_cylinder(bm_g, (sx_c, ey, sz_c + 0.115), 0.032, 0.024, 0.045, segments=8, mat_idx=3)
            bm_add_cylinder(bm_g, (sx_c, ey, sz_c - 0.13), 0.022, 0.004, 0.075, segments=8, mat_idx=3)
        elif guild_kind == "toy":
            # Carved gilded wooden star + spinning top silhouette
            _bm_add_star_3d(bm_g, (sx_c, ey, sz_c + 0.02), outer_r=0.14, inner_r=0.06, depth=0.025, points=5, mat_idx=3)
            bm_add_sphere(bm_g, (sx_c, ey, sz_c + 0.02), 0.048, u_segs=8, v_segs=6, scale=(1.0, 0.5, 1.0), mat_idx=9)
        elif guild_kind == "bakery":
            # Golden twisted Bavarian pretzel relief!
            p_pts = [
                Vector((sx_c + 0.12 * math.sin(a), ey, sz_c + 0.01 + 0.095 * math.cos(a) - 0.03 * math.cos(2 * a)))
                for a in [k * (2.0 * math.pi / 16.0) for k in range(16)]
            ]
            bm_add_tube_along_points(bm_g, p_pts, radius=0.024, segments=6, closed=True, mat_idx=7)
            bm_add_bar(bm_g, (sx_c - 0.08, ey, sz_c - 0.05), (sx_c + 0.08, ey, sz_c + 0.05), width=0.028, thickness=0.028, mat_idx=7)
            bm_add_bar(bm_g, (sx_c + 0.08, ey, sz_c - 0.05), (sx_c - 0.08, ey, sz_c + 0.05), width=0.028, thickness=0.028, mat_idx=7)
        elif guild_kind == "lantern":
            # Radiant 6-pointed brass Moravian star lantern relief with glowing core
            _bm_add_star_3d(bm_g, (sx_c, ey, sz_c), outer_r=0.15, inner_r=0.065, depth=0.026, points=6, mat_idx=3)
            bm_add_sphere(bm_g, (sx_c, ey, sz_c), 0.052, u_segs=8, v_segs=6, scale=(1.0, 0.5, 1.0), mat_idx=8)
        else:  # station / winterbahn
            # Spoked crimson & brass railway wheel emblem with gilded wing bars!
            w_pts = [
                Vector((sx_c + 0.115 * math.cos(2.0 * math.pi * k / 14.0), ey, sz_c + 0.115 * math.sin(2.0 * math.pi * k / 14.0)))
                for k in range(14)
            ]
            bm_add_tube_along_points(bm_g, w_pts, radius=0.020, segments=5, closed=True, mat_idx=3)
            bm_add_sphere(bm_g, (sx_c, ey, sz_c), 0.042, u_segs=8, v_segs=6, scale=(1.0, 0.5, 1.0), mat_idx=9)
            for sp in range(6):
                sa = sp * (math.pi / 3.0)
                bm_add_bar(bm_g, (sx_c, ey, sz_c), (sx_c + 0.105 * math.cos(sa), ey, sz_c + 0.105 * math.sin(sa)), width=0.014, thickness=0.018, mat_idx=9)
            for sw in (-1.0, 1.0):
                bm_add_box(bm_g, (sx_c + sw * 0.17, ey, sz_c + 0.03), (0.11, 0.022, 0.036), rot=(0.0, sw * 0.22, 0.0), mat_idx=3)

    create_mesh_object(
        f"Stall_{stall_idx}_GuildSign",
        bm_g,
        col,
        materials=[
            mats["Mat_CastIron"], mats["Mat_DarkTimber"], mats["Mat_SpruceTimber"],
            mats["Mat_BrushedBrass"], mats["Mat_Snow"], mats["Mat_Copper"],
            mats["Mat_GlassBauble_Red"], mats["Mat_Gingerbread"], mats["Mat_WarmBulb"],
            mats["Mat_ToyRed"], mats["Mat_Ice"],
        ],
        parent=parent,
        uv_scale=1.2,
        smooth_angle_deg=38.0,
    )


def _chalet_shell_materials(mats: dict[str, bpy.types.Material]) -> list[bpy.types.Material]:
    return [
        mats["Mat_SpruceTimber"],
        mats["Mat_DarkTimber"],
        mats["Mat_ShingleRoof"],
        mats["Mat_Snow"],
        mats["Mat_CastIron"],
        mats["Mat_WarmBulb"],
        mats["Mat_FirNeedles"],
        mats["Mat_VelvetRed"],
        mats["Mat_StonePlinth"],
        mats["Mat_Ice"],
        mats["Mat_BrushedBrass"],
    ]


def build_market_stalls(
    field: PlazaField,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> list[dict]:
    """Build all 6 distinct Christmas market stalls and return metadata for colliders."""
    shell_mats = _chalet_shell_materials(mats)
    collider_info: list[dict] = []

    # Helper to compute stall placement & parent empty
    def make_stall_root(name: str, tx: float, tz: float, target_x: float, target_z: float) -> tuple[bpy.types.Object, float]:
        yaw = yaw_towards(tx, tz, target_x, target_z)
        root = create_empty(name, to_blender(tx, 0.0, tz), col, rotation=(0.0, 0.0, yaw), display_size=0.45)
        return root, yaw

    # -------------------------------------------------------------------------
    # STALL 1: Gluhwein (Mulled Wine & Spiced Cocoa) at (-11.5, 0, -5.5)
    # -------------------------------------------------------------------------
    s1_name, (s1x, _, s1z), (t1x, _, t1z) = STALL_SPECS[0]
    s1_root, s1_yaw = make_stall_root(s1_name, s1x, s1z, t1x, t1z)
    bm_s1 = _build_chalet_shell_bm(width=4.3, depth=3.0, wall_h=2.55, roof_h=1.48, seed=101)
    create_mesh_object("Stall_1_Shell", bm_s1, col, materials=shell_mats, parent=s1_root, uv_scale=0.55)
    _add_stall_signboard_and_guild_sign(1, "gluhwein", 4.3, 3.0, 2.55, mats, col, s1_root)

    # Hero Copper Cauldron (Interact_Stall1_Gluhwein) + Forged Iron Bail + Curved Brass Ladle
    bm_caul = bmesh.new()
    # Riveted forged-iron warming stove ring + hammered copper belly & rolled rim lip
    bm_add_cylinder(bm_caul, (0.0, 0.0, 0.045), 0.28, 0.25, 0.09, segments=16, mat_idx=1)
    caul_prof = [
        (0.16, 0.06), (0.31, 0.16), (0.35, 0.29), (0.29, 0.43),
        (0.325, 0.485), (0.315, 0.505), (0.255, 0.495), (0.24, 0.40),
    ]
    bm_add_lathe(bm_caul, caul_prof, center=(0.0, 0.0, 0.0), segments=20, mat_idx=0, cap_top=False)
    # Forged-iron riveted side handle ears & arched carrying bail resting cleanly behind cauldron lip
    for sx_h in (-1.0, 1.0):
        bm_add_box(bm_caul, (sx_h * 0.33, 0.0, 0.46), (0.045, 0.055, 0.06), mat_idx=1)
    bail_pts = [
        Vector((0.33 * math.cos(a), 0.18 * math.sin(a), 0.47 + 0.22 * math.sin(a)))
        for a in [k * (math.pi / 10.0) for k in range(11)]
    ]
    bm_add_tube_along_points(bm_caul, bail_pts, radius=0.011, segments=5, closed=False, mat_idx=1)
    # Glowing spiced mulled wine liquid surface inside + floating orange slice
    bm_add_cylinder(bm_caul, (0.0, 0.0, 0.415), 0.25, 0.25, 0.02, segments=16, mat_idx=3)
    # Curved antique-brass ladle with hooked handle resting on cauldron rim
    bm_add_cylinder(bm_caul, (0.12, -0.06, 0.56), 0.012, 0.012, 0.44, segments=8, rot=(0.25, 0.45, 0.0), mat_idx=2)
    bm_add_sphere(bm_caul, (0.02, -0.02, 0.405), 0.065, u_segs=10, v_segs=6, mat_idx=2)
    create_mesh_object(
        "Interact_Stall1_Gluhwein",
        bm_caul,
        col,
        materials=[mats["Mat_Copper"], mats["Mat_CastIron"], mats["Mat_BrushedBrass"], mats["Mat_VelvetRed"]],
        location=Vector((-0.45, -1.60, 1.00)),
        parent=s1_root,
        smooth_angle_deg=45.0,
    )
    # Socket_Steam_Cocoa right above main copper cauldron mouth
    create_empty("Socket_Steam_Cocoa", Vector((-0.45, -1.60, 1.54)), col, parent=s1_root, display_size=0.22)

    # Additional Stall 1 props (brass-tapped urn, curved-handle ceramic & brass mugs, hanging tankards,
    # rear shelf wine bottles & jugs, cinnamon/orange garnishes, FIXED UV A-frame chalkboard, oak barrels)
    bm_p1 = bmesh.new()
    uv_p1 = bm_p1.loops.layers.uv.verify()
    # Material indices for Stall_1_Props:
    # 0=Copper, 1=CastIron, 2=CeramicMug, 3=Orange, 4=SpruceTimber, 5=Chalkboard,
    # 6=VelvetRed, 7=OakBarrel, 8=BrushedBrass, 9=WarmBulb, 10=Snow, 11=DarkTimber
    # Secondary copper spiced-cocoa urn on iron stand with conical copper lid & brass dispensing tap!
    bm_add_cylinder(bm_p1, (0.58, -1.58, 1.03), 0.22, 0.20, 0.06, segments=14, mat_idx=1)
    bm_add_lathe(bm_p1, [(r * 0.82, z * 0.88) for r, z in caul_prof], center=(0.58, -1.58, 1.02), segments=16, mat_idx=0, cap_top=False)
    bm_add_lathe(bm_p1, [(0.24, 0.44), (0.14, 0.52), (0.04, 0.56), (0.032, 0.60), (0.008, 0.63)], center=(0.58, -1.58, 1.02), segments=14, mat_idx=0)
    bm_add_sphere(bm_p1, (0.58, -1.58, 1.65), 0.026, u_segs=6, v_segs=5, mat_idx=8)
    # Brass pouring tap spigot projecting forward on urn
    bm_add_cylinder(bm_p1, (0.58, -1.85, 1.18), 0.015, 0.014, 0.14, segments=8, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=8)
    bm_add_cylinder(bm_p1, (0.58, -1.91, 1.15), 0.011, 0.010, 0.06, segments=6, mat_idx=8)
    bm_add_box(bm_p1, (0.58, -1.89, 1.22), (0.055, 0.014, 0.016), mat_idx=8)

    # Serving brass tray + stoneware & gleaming brass Glühwein mugs with curved C-handles!
    bm_add_cylinder(bm_p1, (-1.24, -1.62, 1.015), 0.30, 0.28, 0.025, segments=14, mat_idx=8)
    for m_idx, (mx, my, mz, m_mat) in enumerate([
        (-1.40, -1.62, 1.08, 2), (-1.22, -1.69, 1.08, 8), (-1.06, -1.58, 1.08, 2),
        (-1.31, -1.63, 1.20, 8), (1.10, -1.65, 1.06, 2), (1.28, -1.58, 1.06, 8),
        (1.46, -1.66, 1.06, 2), (1.19, -1.62, 1.18, 2), (1.38, -1.61, 1.18, 8),
    ]):
        bm_add_cylinder(bm_p1, (mx, my, mz), 0.044, 0.050, 0.115, segments=10, mat_idx=m_mat)
        # Sculpted curved C-handle loop on mug side
        h_pts = [
            Vector((mx + 0.044, my, mz + 0.036)),
            Vector((mx + 0.076, my, mz + 0.024)),
            Vector((mx + 0.078, my, mz - 0.022)),
            Vector((mx + 0.044, my, mz - 0.036)),
        ]
        bm_add_tube_along_points(bm_p1, h_pts, radius=0.009, segments=4, closed=False, mat_idx=m_mat)

    # Overhead forged-iron rack bar with 6 hanging copper & brass Glühwein tankards inside stall opening!
    bm_add_cylinder(bm_p1, (0.0, -1.36, 2.28), 0.014, 0.014, 3.60, segments=6, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=1)
    for ti in range(6):
        tx_m = -1.45 + ti * 0.58
        bm_add_cylinder(bm_p1, (tx_m, -1.36, 2.20), 0.006, 0.006, 0.14, segments=4, mat_idx=1)
        bm_add_cylinder(bm_p1, (tx_m, -1.36, 2.09), 0.046, 0.054, 0.125, segments=10, rot=(0.22, 0.0, 0.15 * ti), mat_idx=0 if (ti % 2 == 0) else 8)

    # Wooden bowl of winter oranges & crimson-ribbon-tied cinnamon bundles
    bm_add_lathe(bm_p1, [(0.08, 0.0), (0.17, 0.04), (0.19, 0.10), (0.16, 0.10)], center=(0.12, -1.68, 1.00), segments=12, mat_idx=4)
    for ox, oy, oz in [(0.08, -1.68, 1.09), (0.16, -1.66, 1.09), (0.11, -1.72, 1.11), (0.14, -1.64, 1.13)]:
        bm_add_sphere(bm_p1, (ox, oy, oz), 0.042, u_segs=7, v_segs=5, mat_idx=3)
    for ci in range(5):
        bm_add_cylinder(bm_p1, (0.28 + ci * 0.022, -1.72, 1.02), 0.009, 0.009, 0.14, segments=5, rot=(1.45, 0.0, 0.2 * ci), mat_idx=11)
    bm_add_cylinder(bm_p1, (0.32, -1.72, 1.025), 0.032, 0.032, 0.025, segments=8, rot=(1.45, 0.0, 0.2), mat_idx=6)

    # Brass mulling spice canisters (cloves & star anise) on counter
    for sp_x, sp_h in [(-0.92, 0.16), (-0.78, 0.13), (0.94, 0.15)]:
        bm_add_cylinder(bm_p1, (sp_x, -1.56, 1.00 + sp_h * 0.5), 0.045, 0.045, sp_h, segments=10, mat_idx=8)
        bm_add_rivet_stud(bm_p1, (sp_x, -1.56, 1.00 + sp_h + 0.016), 0.020, mat_idx=0)

    # Rustic wooden crate brimming with bright winter oranges beside front-left counter
    bm_add_box(bm_p1, (-1.92, -1.72, 0.20), (0.56, 0.42, 0.36), rot=(0.0, 0.0, 0.18), mat_idx=4)
    for o_i in range(9):
        ox_c = -1.92 + ((o_i % 3) - 1) * 0.12
        oy_c = -1.72 + ((o_i // 3) - 1) * 0.10
        bm_add_sphere(bm_p1, (ox_c, oy_c, 0.40 + (o_i % 2) * 0.025), 0.052, u_segs=7, v_segs=5, mat_idx=3)

    # Wine bottles, stoneware Glühwein carafes & stacked reserve mugs across BOTH rear shelves (z=1.05 & z=1.59)!
    for bi in range(10):
        bx = -1.55 + bi * 0.34
        bm_add_cylinder(bm_p1, (bx, 1.12, 1.19), 0.044, 0.044, 0.24, segments=8, mat_idx=6 if (bi % 3 != 0) else 7)
        bm_add_cylinder(bm_p1, (bx, 1.12, 1.36), 0.020, 0.015, 0.11, segments=6, mat_idx=6 if (bi % 3 != 0) else 7)
    for bi in range(8):
        bx = -1.40 + bi * 0.40
        if bi % 2 == 0:
            # Hammered copper pitcher / carafe on upper shelf
            bm_add_lathe(bm_p1, [(0.055, 0.0), (0.072, 0.09), (0.048, 0.19), (0.058, 0.25)], center=(bx, 1.14, 1.585), segments=10, mat_idx=0)
        else:
            # Stacked ceramic mugs on upper shelf
            bm_add_cylinder(bm_p1, (bx, 1.14, 1.65), 0.048, 0.052, 0.12, segments=8, mat_idx=2)
            bm_add_cylinder(bm_p1, (bx, 1.14, 1.77), 0.048, 0.052, 0.12, segments=8, mat_idx=8)

    # FIXED Hinged Double-Sided 1898 A-Frame Chalkboard Menu outside front-left (exact [0,1]x[0,1] CanvasTexture UVs!)
    chalk_faces_s1 = bm_add_aframe_chalkboard(
        bm_p1,
        uv_p1,
        center=(-2.45, -2.06, 0.0),
        yaw=0.28,
        mat_wood=4,
        mat_dark=11,
        mat_chalk=5,
        mat_brass=8,
        mat_iron=1,
        mat_snow=10,
    )

    # Two banded oak wine barrels outside front-right & side + warm glowing brass tabletop storm lanterns + base snow cushions
    barrel_prof = [(0.26, 0.0), (0.33, 0.22), (0.36, 0.48), (0.33, 0.74), (0.26, 0.96)]
    for b_idx, (bx, by) in enumerate([(2.32, -1.75), (2.55, -0.95)]):
        bm_add_lathe(bm_p1, barrel_prof, center=(bx, by, 0.0), segments=14, mat_idx=7)
        for hz, hr in [(0.14, 0.315), (0.48, 0.368), (0.82, 0.315)]:
            bm_add_cylinder(bm_p1, (bx, by, hz), hr, hr, 0.045, segments=14, mat_idx=1, cap_ends=False)
        bm_add_cylinder(bm_p1, (bx - 0.11, by - 0.08, 1.02), 0.048, 0.052, 0.11, segments=8, mat_idx=2)
        bm_add_storm_lantern(
            bm_p1,
            center=(bx + 0.06, by + 0.04, 0.96),
            scale=0.92 if b_idx == 0 else 0.84,
            mat_brass=8,
            mat_bulb=9,
            mat_iron=1,
            hanging=False,
        )
        bm_add_snowdrift_mound(bm_p1, (bx + 0.14, by + 0.10, 0.01), 0.42, 0.40, 0.17, u_segs=8, v_segs=4, seed=181 + b_idx, mat_idx=10)

    # Apply world-metric box UVs to all Stall 1 prop faces EXCEPT the exact-UV chalkboard menu quads!
    chalk_set_s1 = set(chalk_faces_s1)
    for face in bm_p1.faces:
        if face in chalk_set_s1:
            continue
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in face.loops:
            co = lp.vert.co
            if az >= ax and az >= ay:
                lp[uv_p1].uv = (co.x, co.y)
            elif ax >= ay and ax >= az:
                lp[uv_p1].uv = (co.y, co.z)
            else:
                lp[uv_p1].uv = (co.x, co.z)

    create_mesh_object(
        "Stall_1_Props",
        bm_p1,
        col,
        materials=[
            mats["Mat_Copper"], mats["Mat_CastIron"], mats["Mat_CeramicMug"],
            mats["Mat_Orange"], mats["Mat_SpruceTimber"], mats["Mat_Chalkboard"],
            mats["Mat_VelvetRed"], mats["Mat_OakBarrel"],
            mats["Mat_BrushedBrass"], mats["Mat_WarmBulb"], mats["Mat_Snow"],
            mats["Mat_DarkTimber"],
        ],
        parent=s1_root,
        uv_scale=1.0,
        smooth_angle_deg=40.0,
        keep_existing_uv=True,
    )
    collider_info.append({"name": "UCX_Stall_1_Gluhwein", "tx": s1x, "tz": s1z, "yaw": s1_yaw, "w": 4.6, "d": 3.4, "h": 3.6})

    # -------------------------------------------------------------------------
    # STALL 2: Glasblaeserei (Hand-Blown Glass Ornaments) at (-7.5, 0, -12.5)
    # -------------------------------------------------------------------------
    s2_name, (s2x, _, s2z), (t2x, _, t2z) = STALL_SPECS[1]
    s2_root, s2_yaw = make_stall_root(s2_name, s2x, s2z, t2x, t2z)
    bm_s2 = _build_chalet_shell_bm(width=4.2, depth=2.9, wall_h=2.55, roof_h=1.45, seed=202)
    create_mesh_object("Stall_2_Shell", bm_s2, col, materials=shell_mats, parent=s2_root, uv_scale=0.55)
    _add_stall_signboard_and_guild_sign(2, "ornament", 4.2, 2.9, 2.55, mats, col, s2_root)

    # Backlit frosted display case (`Interact_Stall2_Ornaments`) + velvet tiered shelves
    bm_case = bmesh.new()
    bm_add_box(bm_case, (0.0, 0.0, 0.34), (1.35, 0.52, 0.68), mat_idx=0)
    bm_add_box(bm_case, (0.0, 0.04, 0.38), (1.22, 0.42, 0.56), mat_idx=2)
    for sx in (-0.64, 0.64):
        bm_add_box(bm_case, (sx, -0.22, 0.34), (0.05, 0.05, 0.68), mat_idx=1)
    bm_add_box(bm_case, (0.0, -0.22, 0.68), (1.36, 0.06, 0.05), mat_idx=1)
    bm_add_box(bm_case, (0.0, 0.0, 0.06), (1.38, 0.56, 0.12), mat_idx=3)
    create_mesh_object(
        "Interact_Stall2_Ornaments",
        bm_case,
        col,
        materials=[mats["Mat_DarkTimber"], mats["Mat_BrushedBrass"], mats["Mat_FrostedWindow"], mats["Mat_VelvetRed"]],
        location=Vector((0.0, -1.52, 1.00)),
        parent=s2_root,
        smooth_angle_deg=35.0,
    )

    # Velvet tiered risers, twin brass ornament display trees, velvet presentation boxes,
    # glassblowing blowpipes, rear-shelf rows of artisanal baubles & warm counter lantern!
    bm_p2 = bmesh.new()
    # 0=VelvetRed, 1=BrushedBrass, 2=WarmBulb, 3=CastIron, 4=GlassBauble_Gold, 5=GlassBauble_Red, 6=GlassBauble_Silver
    for step_i, (sy, sz, sw) in enumerate([(-1.58, 1.04, 3.8), (-1.22, 1.14, 3.6), (1.02, 1.08, 3.6), (1.02, 1.62, 3.6)]):
        bm_add_box(bm_p2, (0.0, sy, sz), (sw, 0.38, 0.08), mat_idx=0)
    # Brass glassblowing pipes & marver tools on side rack
    for pi in range(4):
        bm_add_cylinder(bm_p2, (1.65, -0.40 + pi * 0.22, 1.55), 0.014, 0.014, 1.35, segments=8, rot=(0.12, 0.08, 0.0), mat_idx=1)
        bm_add_sphere(bm_p2, (1.65, -0.40 + pi * 0.22, 0.88), 0.032, u_segs=8, v_segs=6, mat_idx=4 + (pi % 3))
    # Open velvet-lined gift presentation boxes with nestled glass baubles on counter ends
    for gi_b, (gx_b, gy_b, gyaw) in enumerate([(-1.70, -1.60, 0.16), (1.70, -1.60, -0.18)]):
        bm_add_box(bm_p2, (gx_b, gy_b, 1.07), (0.32, 0.22, 0.09), rot=(0.0, 0.0, gyaw), mat_idx=0)
        bm_add_box(bm_p2, (gx_b, gy_b + 0.10, 1.20), (0.32, 0.025, 0.18), rot=(-0.22, 0.0, gyaw), mat_idx=0)  # propped lid
        bm_add_box(bm_p2, (gx_b, gy_b - 0.11, 1.09), (0.055, 0.02, 0.035), rot=(0.0, 0.0, gyaw), mat_idx=1)
        for bx_o in (-0.08, 0.0, 0.08):
            bm_add_sphere(bm_p2, (gx_b + bx_o, gy_b, 1.14), 0.036, u_segs=8, v_segs=6, mat_idx=4 + ((gi_b + int(bx_o * 20)) % 3))
    # Twin tabletop brass ornament display trees flanking the display case!
    for tx_tree in (-1.66, 1.66):
        bm_add_cylinder(bm_p2, (tx_tree, -1.36, 1.04), 0.08, 0.06, 0.03, segments=10, mat_idx=1)
        bm_add_cylinder(bm_p2, (tx_tree, -1.36, 1.28), 0.010, 0.008, 0.44, segments=6, mat_idx=1)
        for tz_b, tw_b in [(1.20, 0.28), (1.33, 0.22), (1.45, 0.14)]:
            bm_add_cylinder(bm_p2, (tx_tree, -1.36, tz_b), 0.006, 0.006, tw_b, segments=5, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=1)
            bm_add_sphere(bm_p2, (tx_tree - tw_b * 0.45, -1.36, tz_b - 0.042), 0.028, u_segs=7, v_segs=5, mat_idx=5)
            bm_add_sphere(bm_p2, (tx_tree + tw_b * 0.45, -1.36, tz_b - 0.042), 0.028, u_segs=7, v_segs=5, mat_idx=6)
    # Rear-shelf rows of displayed artisan baubles & crystal finials catching warm stall light!
    for row_z in (1.18, 1.72):
        for ri in range(9):
            rx = -1.44 + ri * 0.36
            bm_add_cylinder(bm_p2, (rx, 1.02, row_z - 0.04), 0.040, 0.032, 0.025, segments=8, mat_idx=1)
            bm_add_sphere(bm_p2, (rx, 1.02, row_z + 0.02), 0.056, u_segs=8, v_segs=6, mat_idx=4 + (ri % 3))
    bm_add_storm_lantern(bm_p2, (-1.78, -1.32, 1.00), scale=0.82, mat_brass=1, mat_bulb=2, mat_iron=3, hanging=False)
    create_mesh_object(
        "Stall_2_VelvetShelves",
        bm_p2,
        col,
        materials=[
            mats["Mat_VelvetRed"], mats["Mat_BrushedBrass"], mats["Mat_WarmBulb"], mats["Mat_CastIron"],
            mats["Mat_GlassBauble_Gold"], mats["Mat_GlassBauble_Red"], mats["Mat_GlassBauble_Silver"],
        ],
        parent=s2_root,
        smooth_angle_deg=42.0,
    )

    # 12 individual named reflective hand-blown baubles (`OrnamentDisplay_01..12`)
    bauble_mats = [
        mats["Mat_GlassBauble_Red"],
        mats["Mat_GlassBauble_Gold"],
        mats["Mat_GlassBauble_Silver"],
        mats["Mat_GlassBauble_Emerald"],
        mats["Mat_GlassBauble_Cobalt"],
    ]
    orn_coords = [
        (-1.45, -1.58, 1.24), (-1.10, -1.56, 1.26), (-0.75, -1.58, 1.22),
        (-0.36, -1.52, 1.30), (0.00, -1.52, 1.38), (0.36, -1.52, 1.30),
        (0.75, -1.58, 1.22), (1.10, -1.56, 1.26), (1.45, -1.58, 1.24),
        (-1.20, -1.55, 2.08), (0.00, -1.55, 2.12), (1.20, -1.55, 2.08),
    ]
    for oi, (ox, oy, oz) in enumerate(orn_coords):
        bm_b = bmesh.new()
        if oi % 3 == 0:
            bm_add_sphere(bm_b, (0.0, 0.0, 0.0), 0.10, u_segs=14, v_segs=10, mat_idx=0)
            bm_add_cylinder(bm_b, (0.0, 0.0, 0.105), 0.025, 0.018, 0.036, segments=8, mat_idx=1)
        elif oi % 3 == 1:
            fin_prof = [(0.004, -0.15), (0.032, -0.09), (0.088, -0.02), (0.086, 0.05), (0.038, 0.11), (0.016, 0.145)]
            bm_add_lathe(bm_b, fin_prof, segments=14, mat_idx=0)
            bm_add_cylinder(bm_b, (0.0, 0.0, 0.152), 0.020, 0.015, 0.032, segments=8, mat_idx=1)
        else:
            ov_prof = [(0.006, -0.12), (0.072, -0.05), (0.098, 0.015), (0.070, 0.078), (0.022, 0.12)]
            bm_add_lathe(bm_b, ov_prof, segments=14, mat_idx=0)
            bm_add_cylinder(bm_b, (0.0, 0.0, 0.13), 0.022, 0.016, 0.032, segments=8, mat_idx=1)
        create_mesh_object(
            f"OrnamentDisplay_{oi + 1:02d}",
            bm_b,
            col,
            materials=[bauble_mats[oi % len(bauble_mats)], mats["Mat_BrushedBrass"]],
            location=Vector((ox, oy, oz)),
            parent=s2_root,
            smooth_angle_deg=55.0,
        )
    collider_info.append({"name": "UCX_Stall_2_Glasblaeserei", "tx": s2x, "tz": s2z, "yaw": s2_yaw, "w": 4.5, "d": 3.3, "h": 3.6})

    # -------------------------------------------------------------------------
    # STALL 3: WoodToys (Wooden Christmas Carousel & Sculpted Nutcrackers) at (7.5, 0, -12.5)
    # -------------------------------------------------------------------------
    s3_name, (s3x, _, s3z), (t3x, _, t3z) = STALL_SPECS[2]
    s3_root, s3_yaw = make_stall_root(s3_name, s3x, s3z, t3x, t3z)
    bm_s3 = _build_chalet_shell_bm(width=4.2, depth=2.9, wall_h=2.55, roof_h=1.45, seed=303)
    create_mesh_object("Stall_3_Shell", bm_s3, col, materials=shell_mats, parent=s3_root, uv_scale=0.55)
    _add_stall_signboard_and_guild_sign(3, "toy", 4.2, 2.9, 2.55, mats, col, s3_root)

    # Stationary carved octagonal base of the Christmas Pyramid / Carousel (`Interact_Stall3_Toys`)
    bm_cbase = bmesh.new()
    bm_add_cylinder(bm_cbase, (0.0, 0.0, 0.06), 0.44, 0.40, 0.12, segments=8, mat_idx=0)
    for ci in range(4):
        ca = ci * math.pi * 0.5 + math.pi * 0.25
        cx, cy = 0.46 * math.cos(ca), 0.46 * math.sin(ca)
        bm_add_cylinder(bm_cbase, (cx, cy, 0.08), 0.06, 0.05, 0.03, segments=10, mat_idx=1)
        bm_add_cylinder(bm_cbase, (cx, cy, 0.16), 0.022, 0.022, 0.14, segments=8, mat_idx=2)
        bm_add_sphere(bm_cbase, (cx, cy, 0.245), 0.022, u_segs=6, v_segs=5, mat_idx=3)
    for ci in range(4):
        ca = ci * math.pi * 0.5
        bm_add_cylinder(bm_cbase, (0.34 * math.cos(ca), 0.34 * math.sin(ca), 0.52), 0.02, 0.018, 0.84, segments=6, mat_idx=0)
    bm_add_cylinder(bm_cbase, (0.0, 0.0, 0.94), 0.36, 0.26, 0.06, segments=8, mat_idx=0)
    create_mesh_object(
        "Interact_Stall3_Toys",
        bm_cbase,
        col,
        materials=[mats["Mat_SpruceTimber"], mats["Mat_BrushedBrass"], mats["Mat_Beeswax"], mats["Mat_WarmBulb"]],
        location=Vector((0.0, -1.56, 1.00)),
        parent=s3_root,
        smooth_angle_deg=35.0,
    )

    # Rotating Miniature Wooden Carousel (`ToyCarouselPivot`) — clean vertical spin axis!
    bm_rot = bmesh.new()
    bm_add_cylinder(bm_rot, (0.0, 0.0, 0.50), 0.025, 0.018, 0.98, segments=10, mat_idx=0)
    bm_add_cylinder(bm_rot, (0.0, 0.0, 0.15), 0.28, 0.28, 0.04, segments=14, mat_idx=1)
    for hi in range(4):
        ha = hi * math.pi * 0.5
        hx, hy = 0.20 * math.cos(ha), 0.20 * math.sin(ha)
        bm_add_cylinder(bm_rot, (hx, hy, 0.34), 0.008, 0.008, 0.36, segments=6, mat_idx=3)
        body_mat = 1 if (hi % 2 == 0) else 2
        bm_add_box(bm_rot, (hx, hy, 0.30), (0.06, 0.13, 0.07), rot=(0.0, 0.0, ha), mat_idx=body_mat)
        bm_add_box(bm_rot, (hx, hy, 0.37), (0.045, 0.05, 0.07), rot=(0.35, 0.0, ha), mat_idx=0)
    bm_add_sphere(bm_rot, (0.0, 0.0, 1.00), 0.062, u_segs=8, v_segs=6, mat_idx=3)
    for fi in range(8):
        fa = fi * math.pi * 0.25
        bx, by = 0.20 * math.cos(fa), 0.20 * math.sin(fa)
        bm_add_box(bm_rot, (bx, by, 1.00), (0.34, 0.085, 0.016), rot=(0.42, 0.0, fa), mat_idx=0)
    create_mesh_object(
        "ToyCarouselPivot",
        bm_rot,
        col,
        materials=[mats["Mat_SpruceTimber"], mats["Mat_ToyRed"], mats["Mat_ToyBlue"], mats["Mat_BrushedBrass"]],
        location=Vector((0.0, -1.56, 1.00)),
        parent=s3_root,
        smooth_angle_deg=35.0,
    )

    # Sculpted Erzgebirge Nutcracker Soldiers, Wooden Rocking Horse, Miniature Steam Train,
    # Glowing Schwibbogen Candle Arch, Spinning Tops & Woodcarver's Workbench!
    bm_p3 = bmesh.new()
    # 0=SpruceTimber, 1=ToyRed, 2=ToyBlue, 3=BrushedBrass, 4=CastIron, 5=Icing, 6=WarmBulb, 7=DarkTimber
    # 6 Properly Sculpted Traditional Erzgebirge Nutcracker Soldiers (boots, tailored waisted tunic,
    # brass epaulettes & cross-sash, sculpted arms + saber, carved beard/moustache/nose, tall flared shako hat!)
    for nx, ny, nz, sc, coat_m in [
        (-1.38, -1.58, 1.00, 1.02, 1), (-0.98, -1.58, 1.00, 0.88, 2),
        (1.00, -1.58, 1.00, 0.92, 1), (1.38, -1.58, 1.00, 1.12, 2),
        (-1.18, 1.10, 1.045, 0.96, 1), (1.16, 1.10, 1.045, 0.96, 2),
    ]:
        # Turned stepped wooden plinth base
        bm_add_lathe(bm_p3, [(0.095 * sc, 0.0), (0.092 * sc, 0.03 * sc), (0.076 * sc, 0.055 * sc)], center=(nx, ny, nz), segments=10, mat_idx=7)
        # Sculpted black boots with distinct foot vamps + white breeches
        for s_leg in (-1.0, 1.0):
            lx_n = nx + s_leg * 0.032 * sc
            bm_add_cylinder(bm_p3, (lx_n, ny, nz + 0.115 * sc), 0.025 * sc, 0.027 * sc, 0.12 * sc, segments=8, mat_idx=4)
            bm_add_box(bm_p3, (lx_n, ny - 0.022 * sc, nz + 0.072 * sc), (0.044 * sc, 0.068 * sc, 0.036 * sc), mat_idx=4)
            bm_add_cylinder(bm_p3, (lx_n, ny, nz + 0.195 * sc), 0.027 * sc, 0.029 * sc, 0.06 * sc, segments=8, mat_idx=5)
        # Tailored military hussar tunic (flared coat skirt + cinched waist + broad chest!)
        tunic_prof = [
            (0.088 * sc, 0.21 * sc), (0.074 * sc, 0.27 * sc), (0.066 * sc, 0.32 * sc),
            (0.086 * sc, 0.42 * sc), (0.080 * sc, 0.46 * sc), (0.048 * sc, 0.475 * sc),
        ]
        bm_add_lathe(bm_p3, tunic_prof, center=(nx, ny, nz), segments=10, mat_idx=coat_m)
        # Brass belt, buckle, 3 jacket frog clasps, shoulder epaulettes & sculpted arms + miniature brass saber!
        bm_add_cylinder(bm_p3, (nx, ny, nz + 0.315 * sc), 0.070 * sc, 0.070 * sc, 0.026 * sc, segments=10, mat_idx=4)
        bm_add_box(bm_p3, (nx, ny - 0.072 * sc, nz + 0.315 * sc), (0.045 * sc, 0.016 * sc, 0.032 * sc), mat_idx=3)
        for bz_f in (0.355, 0.390, 0.425):
            bm_add_box(bm_p3, (nx, ny - 0.080 * sc, nz + bz_f * sc), (0.076 * sc, 0.014 * sc, 0.014 * sc), mat_idx=3)
        for s_arm in (-1.0, 1.0):
            bm_add_sphere(bm_p3, (nx + s_arm * 0.088 * sc, ny, nz + 0.435 * sc), 0.028 * sc, u_segs=6, v_segs=5, mat_idx=3)  # gold epaulette
            bm_add_cylinder(bm_p3, (nx + s_arm * 0.095 * sc, ny - 0.01 * sc, nz + 0.345 * sc), 0.022 * sc, 0.026 * sc, 0.16 * sc, segments=7, rot=(0.12, s_arm * 0.08, 0.0), mat_idx=coat_m)
            bm_add_sphere(bm_p3, (nx + s_arm * 0.098 * sc, ny - 0.024 * sc, nz + 0.255 * sc), 0.022 * sc, u_segs=6, v_segs=5, mat_idx=0)  # hand
        # Miniature brass saber/staff held upright in right hand
        bm_add_cylinder(bm_p3, (nx + 0.102 * sc, ny - 0.045 * sc, nz + 0.38 * sc), 0.008 * sc, 0.006 * sc, 0.34 * sc, segments=5, mat_idx=3)
        # Carved wooden head + pointed wooden nose + curled white moustache & sculpted rectangular jaw beard!
        bm_add_sphere(bm_p3, (nx, ny, nz + 0.535 * sc), 0.062 * sc, u_segs=10, v_segs=8, mat_idx=0)
        bm_add_cylinder(bm_p3, (nx, ny - 0.066 * sc, nz + 0.538 * sc), 0.012 * sc, 0.004 * sc, 0.032 * sc, segments=6, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=0)
        bm_add_box(bm_p3, (nx, ny - 0.064 * sc, nz + 0.515 * sc), (0.082 * sc, 0.022 * sc, 0.018 * sc), mat_idx=5)  # crisp moustache
        bm_add_box(bm_p3, (nx, ny - 0.060 * sc, nz + 0.478 * sc), (0.056 * sc, 0.026 * sc, 0.072 * sc), mat_idx=5)  # beard
        # Tall flared Hussar Shako hat + front leather visor bill + gilded brass crown medallion!
        bm_add_lathe(bm_p3, [(0.064 * sc, 0.575 * sc), (0.072 * sc, 0.67 * sc), (0.082 * sc, 0.745 * sc), (0.072 * sc, 0.76 * sc)], center=(nx, ny, nz), segments=10, mat_idx=4)
        bm_add_box(bm_p3, (nx, ny - 0.068 * sc, nz + 0.585 * sc), (0.092 * sc, 0.045 * sc, 0.014 * sc), rot=(0.24, 0.0, 0.0), mat_idx=4)  # visor
        bm_add_cylinder(bm_p3, (nx, ny - 0.074 * sc, nz + 0.665 * sc), 0.024 * sc, 0.024 * sc, 0.014 * sc, segments=8, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=3)

    # Carved Wooden Rocking Horse on right front counter!
    rh_x, rh_y, rh_z = 1.66, -1.56, 1.00
    for sx_r in (-0.065, 0.065):
        rock_pts = [Vector((rh_x + 0.18 * math.sin(a), rh_y + sx_r, rh_z + 0.12 - 0.115 * math.cos(a))) for a in (-0.85, -0.4, 0.0, 0.4, 0.85)]
        bm_add_tube_along_points(bm_p3, rock_pts, radius=0.012, segments=4, closed=False, mat_idx=1)
    for lx_h, ly_h in [(-0.08, -0.045), (-0.08, 0.045), (0.08, -0.045), (0.08, 0.045)]:
        bm_add_cylinder(bm_p3, (rh_x + lx_h, rh_y + ly_h, rh_z + 0.09), 0.014, 0.012, 0.13, segments=6, mat_idx=0)
    bm_add_cylinder(bm_p3, (rh_x, rh_y, rh_z + 0.165), 0.052, 0.048, 0.20, segments=8, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=0)
    bm_add_box(bm_p3, (rh_x, rh_y, rh_z + 0.215), (0.08, 0.075, 0.028), mat_idx=1)  # red saddle
    bm_add_cylinder(bm_p3, (rh_x - 0.11, rh_y, rh_z + 0.245), 0.036, 0.026, 0.12, segments=8, rot=(0.0, -0.45, 0.0), mat_idx=0)  # neck
    bm_add_box(bm_p3, (rh_x - 0.155, rh_y, rh_z + 0.285), (0.095, 0.046, 0.052), rot=(0.0, 0.30, 0.0), mat_idx=0)  # head

    # Wooden spinning tops along front counter + miniature painted wooden train with wheels + stacked blocks
    top_prof = [(0.004, 0.0), (0.055, 0.055), (0.052, 0.075), (0.014, 0.085), (0.012, 0.13)]
    for ti, (tx_l, ty_l) in enumerate([(-0.62, -1.72), (-0.48, -1.68), (0.52, -1.70), (0.68, -1.66)]):
        bm_add_lathe(bm_p3, top_prof, center=(tx_l, ty_l, 1.00), segments=10, mat_idx=1 if (ti % 2 == 0) else 2)
    # Miniature painted wooden steam train pull-toy on front-left counter
    bm_add_box(bm_p3, (-1.68, -1.58, 1.045), (0.28, 0.11, 0.04), rot=(0.0, 0.0, 0.22), mat_idx=7)
    bm_add_cylinder(bm_p3, (-1.63, -1.59, 1.105), 0.048, 0.048, 0.16, segments=10, rot=(0.0, math.pi * 0.5, 0.22), mat_idx=1)
    bm_add_box(bm_p3, (-1.76, -1.56, 1.125), (0.10, 0.10, 0.12), rot=(0.0, 0.0, 0.22), mat_idx=2)
    bm_add_cylinder(bm_p3, (-1.57, -1.61, 1.175), 0.018, 0.025, 0.08, segments=8, mat_idx=3)
    for wx_t in (-1.74, -1.60):
        for wy_t in (-0.06, 0.06):
            bm_add_cylinder(bm_p3, (wx_t, -1.58 + wy_t, 1.028), 0.028, 0.028, 0.018, segments=8, rot=(math.pi * 0.5, 0.0, 0.22), mat_idx=3)

    # Classic Glowing Erzgebirge Schwibbogen (Carved Wooden Christmas Candle Arch!) centered on upper rear shelf!
    sb_y, sb_z = 1.08, 1.59
    bm_add_box(bm_p3, (0.0, sb_y, sb_z + 0.03), (0.86, 0.12, 0.06), mat_idx=0)
    arch_sb = [Vector((0.39 * math.cos(a), sb_y, sb_z + 0.05 + 0.34 * math.sin(a))) for a in [k * (math.pi / 12.0) for k in range(13)]]
    bm_add_tube_along_points(bm_p3, arch_sb, radius=0.024, segments=5, closed=False, mat_idx=0)
    for k in range(1, 12, 2):
        cp = arch_sb[k]
        bm_add_cylinder(bm_p3, (cp.x, cp.y, cp.z + 0.045), 0.011, 0.010, 0.075, segments=6, mat_idx=5)
        bm_add_rivet_stud(bm_p3, (cp.x, cp.y, cp.z + 0.092), 0.016, mat_idx=6)

    # Woodcarver's workbench inside back-left
    bm_add_box(bm_p3, (-0.85, 0.45, 0.84), (1.35, 0.68, 0.09), mat_idx=0)
    for lx in (-1.42, -0.28):
        for ly in (0.18, 0.72):
            bm_add_box(bm_p3, (lx, ly, 0.48), (0.09, 0.09, 0.72), mat_idx=0)
    bm_add_box(bm_p3, (-0.95, 0.42, 0.96), (0.18, 0.14, 0.16), rot=(0.0, 0.0, 0.25), mat_idx=0)
    bm_add_cylinder(bm_p3, (-0.62, 0.35, 0.90), 0.015, 0.012, 0.26, segments=6, rot=(1.55, 0.0, 0.6), mat_idx=3)

    create_mesh_object(
        "Stall_3_Props",
        bm_p3,
        col,
        materials=[
            mats["Mat_SpruceTimber"], mats["Mat_ToyRed"], mats["Mat_ToyBlue"],
            mats["Mat_BrushedBrass"], mats["Mat_CastIron"], mats["Mat_Icing"],
            mats["Mat_WarmBulb"], mats["Mat_DarkTimber"],
        ],
        parent=s3_root,
        smooth_angle_deg=38.0,
    )
    collider_info.append({"name": "UCX_Stall_3_WoodToys", "tx": s3x, "tz": s3z, "yaw": s3_yaw, "w": 4.5, "d": 3.3, "h": 3.6})

    # -------------------------------------------------------------------------
    # STALL 4: Bakery (Charcoal Brazier, Lebkuchen Hearts, Pretzels) at (11.5, 0, -5.5)
    # -------------------------------------------------------------------------
    s4_name, (s4x, _, s4z), (t4x, _, t4z) = STALL_SPECS[3]
    s4_root, s4_yaw = make_stall_root(s4_name, s4x, s4z, t4x, t4z)
    bm_s4 = _build_chalet_shell_bm(width=4.3, depth=3.0, wall_h=2.55, roof_h=1.48, seed=404)
    create_mesh_object("Stall_4_Shell", bm_s4, col, materials=shell_mats, parent=s4_root, uv_scale=0.55)
    _add_stall_signboard_and_guild_sign(4, "bakery", 4.3, 3.0, 2.55, mats, col, s4_root)

    # Hanging Glazed Lebkuchen Gingerbread Hearts, Stacked Bakery Trays, Pretzel Racks & A-Frame Menu (`Interact_Stall4_Bakery`)
    bm_bak = bmesh.new()
    uv_bak = bm_bak.loops.layers.uv.verify()
    # Material indices for Interact_Stall4_Bakery:
    # 0=SpruceTimber, 1=Gingerbread, 2=Icing, 3=VelvetRed, 4=DarkTimber, 5=Chalkboard, 6=BrushedBrass, 7=CastIron, 8=Snow, 9=WarmBulb
    def _add_lebkuchen_heart(cx: float, cy: float, cz: float, sc: float = 1.0, rot_x: float = 0.0) -> None:
        """Sculpted glazed Nuremberg Lebkuchen gingerbread heart with piped white icing scallop border!"""
        xf_h = Matrix.Translation(Vector((cx, cy, cz))) @ Euler((rot_x, 0.0, 0.0), "XYZ").to_matrix().to_4x4()
        for sx_l in (-0.052, 0.052):
            p_l = xf_h @ Vector((sx_l * sc, 0.0, 0.028 * sc))
            bm_add_cylinder(bm_bak, (p_l.x, p_l.y, p_l.z), 0.068 * sc, 0.068 * sc, 0.030 * sc, segments=10, rot=(math.pi * 0.5 + rot_x, 0.0, 0.0), mat_idx=1)
        p_tip = xf_h @ Vector((0.0, 0.0, -0.024 * sc))
        bm_add_box(bm_bak, (p_tip.x, p_tip.y, p_tip.z), (0.132 * sc, 0.030 * sc, 0.132 * sc), rot=(rot_x, math.pi * 0.25, 0.0), mat_idx=1)
        # Piped white sugar-icing perimeter dots & sweet center icing flourish
        for ix, iz in [(-0.065, 0.06), (0.0, 0.03), (0.065, 0.06), (-0.085, -0.01), (0.085, -0.01), (-0.045, -0.065), (0.045, -0.065), (0.0, -0.10)]:
            ip = xf_h @ Vector((ix * sc, -0.018 * sc, iz * sc))
            bm_add_rivet_stud(bm_bak, (ip.x, ip.y, ip.z), 0.014 * sc, mat_idx=2)
        p_ic = xf_h @ Vector((0.0, -0.019 * sc, 0.008 * sc))
        bm_add_sphere(bm_bak, (p_ic.x, p_ic.y, p_ic.z), 0.034 * sc, u_segs=7, v_segs=5, scale=(1.55, 0.35, 0.85), mat_idx=2)

    # Countertop wooden pretzel display racks with brass end-caps & golden twisted pretzels
    for rx in (-0.98, 0.98):
        bm_add_box(bm_bak, (rx, -1.56, 1.04), (0.48, 0.36, 0.05), mat_idx=0)
        bm_add_cylinder(bm_bak, (rx, -1.56, 1.36), 0.024, 0.020, 0.64, segments=8, mat_idx=0)
        bm_add_rivet_stud(bm_bak, (rx, -1.56, 1.69), 0.032, mat_idx=6)
        for pz in (1.22, 1.42, 1.60):
            bm_add_cylinder(bm_bak, (rx, -1.56, pz), 0.011, 0.011, 0.38, segments=6, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=0)
            for side_s in (-0.14, 0.14):
                p_pts = []
                for k in range(11):
                    a = (k / 10.0) * 2.0 * math.pi
                    p_pts.append(Vector((rx + side_s + 0.055 * math.sin(a), -1.56 + 0.015 * math.sin(2 * a), pz - 0.06 + 0.048 * math.cos(a))))
                bm_add_tube_along_points(bm_bak, p_pts, radius=0.015, segments=5, closed=True, mat_idx=1)

    # Sugar-dusted Stollen loaves, glowing iced gingerbread house centerpiece & stacked trays of glazed Lebkuchen!
    bm_add_box(bm_bak, (0.0, -1.58, 1.03), (0.96, 0.44, 0.04), mat_idx=0)
    for sx in (-0.30, 0.30):
        bm_add_sphere(bm_bak, (sx, -1.58, 1.11), 0.14, u_segs=10, v_segs=7, scale=(1.25, 0.78, 0.55), mat_idx=2)
    # Charming iced mini gingerbread chalet display with warm glowing miniature window at center counter!
    bm_add_box(bm_bak, (0.0, -1.58, 1.14), (0.22, 0.19, 0.17), mat_idx=1)
    bm_add_box(bm_bak, (0.0, -1.68, 1.14), (0.065, 0.015, 0.065), mat_idx=9)
    for gs in (-1.0, 1.0):
        bm_add_box(bm_bak, (gs * 0.08, -1.58, 1.265), (0.17, 0.23, 0.028), rot=(0.0, gs * 0.65, 0.0), mat_idx=2)

    # Tilted wooden pastry trays stacked with glazed Lebkuchen hearts on counter & rear shelves!
    for tx_tr, ty_tr, tz_tr in [(-1.52, -1.46, 1.06), (1.52, -1.46, 1.06)]:
        bm_add_box(bm_bak, (tx_tr, ty_tr, tz_tr), (0.44, 0.30, 0.03), rot=(-0.38, 0.0, 0.0), mat_idx=0)
        for hx_o in (-0.11, 0.11):
            _add_lebkuchen_heart(tx_tr + hx_o, ty_tr - 0.02, tz_tr + 0.06, sc=0.72, rot_x=-0.38)
    # Rear bakery shelf displays: stacked sugar Stollen loaves, iced gingerbread stars & glazed Lebkuchen hearts!
    for ri in range(6):
        rx_s = -1.35 + ri * 0.54
        if ri % 2 == 0:
            bm_add_sphere(bm_bak, (rx_s, 1.10, 1.11), 0.15, u_segs=9, v_segs=6, scale=(1.25, 0.75, 0.55), mat_idx=2)
            _add_lebkuchen_heart(rx_s, 1.05, 1.72, sc=0.95, rot_x=0.14)
        else:
            bm_add_box(bm_bak, (rx_s, 1.10, 1.08), (0.36, 0.28, 0.04), mat_idx=0)
            bm_add_cylinder(bm_bak, (rx_s, 1.10, 1.15), 0.12, 0.11, 0.08, segments=8, mat_idx=1)
            bm_add_cylinder(bm_bak, (rx_s, 1.10, 1.195), 0.11, 0.10, 0.02, segments=8, mat_idx=2)
            _bm_add_star_3d(bm_bak, (rx_s, 1.05, 1.72), 0.14, 0.065, 0.028, points=6, mat_idx=1)

    # Woven wooden basket brimming with roasted chestnuts & rolled paper Maroni cones on counter ends
    bm_add_lathe(bm_bak, [(0.11, 0.0), (0.16, 0.05), (0.19, 0.14), (0.17, 0.14)], center=(-1.62, -1.66, 1.00), segments=10, mat_idx=0)
    for ci in range(8):
        ca = ci * 2.3999
        cr = 0.10 * math.sqrt((ci + 0.5) / 8.0)
        bm_add_sphere(bm_bak, (-1.62 + cr * math.cos(ca), -1.66 + cr * math.sin(ca), 1.14), 0.032, u_segs=6, v_segs=4, mat_idx=1)
    for pc_i in range(4):
        bm_add_cylinder(bm_bak, (1.42 + pc_i * 0.10, -1.65, 1.10), 0.006, 0.046, 0.18, segments=7, rot=(0.15, 0.0, pc_i * 0.4), mat_idx=2)

    # 7 Hanging Sculpted Glazed Gingerbread Lebkuchen Hearts on red satin ribbons across the front opening!
    for hi in range(7):
        hx = -1.50 + hi * 0.50
        hz = 2.05 - 0.08 * (hi % 2)
        hy = -1.54
        bm_add_box(bm_bak, (hx, hy, hz + 0.24), (0.022, 0.012, 0.42), mat_idx=3)
        bm_add_box(bm_bak, (hx, hy - 0.018, hz + 0.095), (0.085, 0.024, 0.036), mat_idx=3)  # satin ribbon bow
        _add_lebkuchen_heart(hx, hy, hz, sc=1.02, rot_x=0.0)

    # Second readable Hinged Double-Sided 1898 A-Frame Chalkboard Menu outside Stall 4 front-right (clear of brazier on left!)
    chalk_faces_s4 = bm_add_aframe_chalkboard(
        bm_bak,
        uv_bak,
        center=(2.42, -1.96, 0.0),
        yaw=-0.30,
        mat_wood=0,
        mat_dark=4,
        mat_chalk=5,
        mat_brass=6,
        mat_iron=7,
        mat_snow=8,
    )

    # Apply box UVs to all non-chalkboard faces before shifting local origin!
    chalk_set_s4 = set(chalk_faces_s4)
    for face in bm_bak.faces:
        if face in chalk_set_s4:
            continue
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in face.loops:
            co = lp.vert.co
            if az >= ax and az >= ay:
                lp[uv_bak].uv = (co.x, co.y)
            elif ax >= ay and ax >= az:
                lp[uv_bak].uv = (co.y, co.z)
            else:
                lp[uv_bak].uv = (co.x, co.z)

    # Shift mesh vertices so Interact_Stall4_Bakery origin sits right at front serving counter!
    bmesh.ops.translate(bm_bak, verts=bm_bak.verts, vec=Vector((0.0, 1.56, -1.00)))
    create_mesh_object(
        "Interact_Stall4_Bakery",
        bm_bak,
        col,
        materials=[
            mats["Mat_SpruceTimber"], mats["Mat_Gingerbread"], mats["Mat_Icing"], mats["Mat_VelvetRed"],
            mats["Mat_DarkTimber"], mats["Mat_Chalkboard"], mats["Mat_BrushedBrass"], mats["Mat_CastIron"],
            mats["Mat_Snow"], mats["Mat_WarmBulb"],
        ],
        location=Vector((0.0, -1.56, 1.00)),
        parent=s4_root,
        smooth_angle_deg=36.0,
        keep_existing_uv=True,
    )

    # Outdoor glowing charcoal & chestnut roasting brazier for Stall 4 + `Socket_FirePit_Stall4`
    bm_brz = bmesh.new()
    # Material indices: 0=CastIron, 1=Embers, 2=BrushedBrass, 3=Coal, 4=FirBark, 5=Copper, 6=Gingerbread
    for li in range(3):
        la = li * (2.0 * math.pi / 3.0)
        d_xy = Vector((math.cos(la), math.sin(la), 0.0))
        bm_add_bar(
            bm_brz,
            (d_xy.x * 0.44, d_xy.y * 0.44, -0.02),
            (d_xy.x * 0.24, d_xy.y * 0.24, 0.72),
            width=0.044,
            thickness=0.044,
            mat_idx=0,
        )
        bm_add_wrought_iron_scroll(
            bm_brz,
            (d_xy.x * 0.46, d_xy.y * 0.46, 0.04),
            (d_xy.x * 0.32, d_xy.y * 0.32, 0.42),
            bulge=(d_xy.x * 0.09, d_xy.y * 0.09, -0.04),
            radius=0.017,
            steps=8,
            s_curve=True,
            mat_idx=0,
        )
    bm_add_cylinder(bm_brz, (0.0, 0.0, 0.26), 0.35, 0.35, 0.036, segments=16, mat_idx=0, cap_ends=False)
    brazier_prof = [
        (0.22, 0.60), (0.36, 0.64), (0.50, 0.74), (0.58, 0.92),
        (0.54, 0.96), (0.48, 0.88), (0.40, 0.78), (0.20, 0.73),
    ]
    bm_add_lathe(bm_brz, brazier_prof, segments=18, mat_idx=0)
    for ri in range(12):
        ra = ri * (2.0 * math.pi / 12.0)
        bm_add_rivet_stud(bm_brz, (0.57 * math.cos(ra), 0.57 * math.sin(ra), 0.89), 0.017, mat_idx=2)
    for gx in (-0.28, -0.14, 0.0, 0.14, 0.28):
        span = 2.0 * math.sqrt(max(0.02, 0.40 * 0.40 - gx * gx))
        bm_add_box(bm_brz, (gx, 0.0, 0.77), (0.024, span, 0.022), mat_idx=0)
    bm_add_glowing_coal_bed(
        bm_brz,
        center=(0.0, 0.0, 0.79),
        radius=0.44,
        heap_height=0.20,
        n_coals=26,
        seed=4401,
        mat_ember=1,
        mat_coal=3,
    )
    for bi in range(4):
        ba = bi * (math.pi * 0.5) + 0.38
        bd = Vector((math.cos(ba), math.sin(ba), 0.0))
        bt = Vector((-bd.y, bd.x, 0.0))
        p_in = bd * 0.14 + bt * 0.08 + Vector((0.0, 0.0, 0.84))
        p_out = bd * 0.36 - bt * 0.14 + Vector((0.0, 0.0, 0.99))
        bm_add_split_firewood_log(
            bm_brz,
            (p_in.x, p_in.y, p_in.z),
            (p_out.x, p_out.y, p_out.z),
            radius=0.044,
            inward_dir=(-bd.x, -bd.y, 0.3),
            seed=4420 + bi * 11,
            mat_bark=4,
            mat_coal=3,
            mat_ember=1,
            ember_reach=0.78,
        )
    bm_add_cylinder(bm_brz, (0.0, 0.0, 1.01), 0.44, 0.44, 0.032, segments=16, mat_idx=2, cap_ends=False)
    for gx in (-0.24, -0.08, 0.08, 0.24):
        bm_add_box(bm_brz, (gx, 0.0, 1.005), (0.014, 0.76, 0.014), mat_idx=0)
    pan_cx, pan_cy, pan_cz = -0.14, -0.08, 1.03
    pan_prof = [(0.16, 0.0), (0.20, 0.015), (0.23, 0.068), (0.21, 0.072), (0.18, 0.025), (0.01, 0.020)]
    bm_add_lathe(bm_brz, pan_prof, center=(pan_cx, pan_cy, pan_cz), segments=14, mat_idx=5)
    bm_add_bar(bm_brz, (pan_cx - 0.21, pan_cy - 0.04, pan_cz + 0.06), (pan_cx - 0.62, pan_cy - 0.14, pan_cz + 0.15), width=0.026, thickness=0.016, mat_idx=0)
    bm_add_cylinder(bm_brz, (pan_cx - 0.60, pan_cy - 0.135, pan_cz + 0.145), 0.022, 0.022, 0.14, segments=8, rot=(0.0, math.pi * 0.5 - 0.22, 0.24), mat_idx=2)
    rng_mar = random.Random(4499)
    for mi in range(16):
        ma = mi * 2.39996
        mr = 0.14 * math.sqrt((mi + 0.5) / 16.0)
        bm_add_sphere(
            bm_brz,
            (pan_cx + mr * math.cos(ma), pan_cy + mr * math.sin(ma), pan_cz + 0.042 + rng_mar.uniform(0.0, 0.018)),
            rng_mar.uniform(0.022, 0.029),
            u_segs=6,
            v_segs=4,
            scale=(1.15, 0.92, 0.80),
            mat_idx=4 if (mi % 3 != 0) else 6,
        )
    create_mesh_object(
        "Stall_4_Brazier",
        bm_brz,
        col,
        materials=[
            mats["Mat_CastIron"], mats["Mat_Embers"], mats["Mat_BrushedBrass"],
            mats["Mat_Coal"], mats["Mat_FirBark"], mats["Mat_Copper"], mats["Mat_Gingerbread"],
        ],
        location=to_blender(BRAZIER_STALL4_POS[0], 0.0, BRAZIER_STALL4_POS[2]),
        smooth_angle_deg=38.0,
    )
    create_empty(
        "Socket_FirePit_Stall4",
        to_blender(BRAZIER_STALL4_POS[0], 1.06, BRAZIER_STALL4_POS[2]),
        col,
        display_size=0.25,
    )
    collider_info.append({"name": "UCX_Stall_4_Bakery", "tx": s4x, "tz": s4z, "yaw": s4_yaw, "w": 4.6, "d": 3.4, "h": 3.6})

    # -------------------------------------------------------------------------
    # STALL 5: Lanterns (Glowing Paper Herrnhut Stars & Beeswax Candles) at (-11.0, 0, 7.0)
    # -------------------------------------------------------------------------
    s5_name, (s5x, _, s5z), (t5x, _, t5z) = STALL_SPECS[4]
    s5_root, s5_yaw = make_stall_root(s5_name, s5x, s5z, t5x, t5z)
    bm_s5 = _build_chalet_shell_bm(width=4.2, depth=2.9, wall_h=2.55, roof_h=1.45, seed=505)
    create_mesh_object("Stall_5_Shell", bm_s5, col, materials=shell_mats, parent=s5_root, uv_scale=0.55)
    _add_stall_signboard_and_guild_sign(5, "lantern", 4.2, 2.9, 2.55, mats, col, s5_root)

    # Hanging Multi-Pointed Glowing Paper & Pierced-Brass Herrnhut Stars + Beeswax Candles (`Interact_Stall5_Lanterns`)
    bm_lan = bmesh.new()
    # 0=BrushedBrass, 1=WarmBulb, 2=CastIron, 3=Beeswax, 4=SpruceTimber, 5=VelvetRed
    def _add_herrnhut_star(lx: float, ly: float, lz: float, lrad: float, is_paper_red: bool = False) -> None:
        """Authentic 3D multi-pointed Saxon Herrnhut (Moravian) paper & brass star lantern!"""
        c_v = Vector((lx, ly, lz))
        # Hanging cord + brass crown cap
        bm_add_cylinder(bm_lan, (lx, ly, (lz + 2.52) * 0.5), 0.007, 0.007, max(0.14, 2.52 - lz), segments=5, mat_idx=2)
        bm_add_cylinder(bm_lan, (lx, ly, lz + lrad * 0.92), lrad * 0.14, lrad * 0.10, lrad * 0.16, segments=6, mat_idx=0)
        # 2 intersecting 8-pointed star planes (pierced brass outer rays + glowing inner star)
        _bm_add_star_3d(bm_lan, (lx, ly, lz), outer_r=lrad, inner_r=lrad * 0.42, depth=lrad * 0.30, points=8, rot=(0.0, 0.0, 0.0), mat_idx=1)
        _bm_add_star_3d(bm_lan, (lx, ly, lz), outer_r=lrad * 0.96, inner_r=lrad * 0.40, depth=lrad * 0.28, points=8, rot=(0.0, 0.0, math.pi * 0.5), mat_idx=5 if is_paper_red else 0)
        # 8 volumetric diagonal octant Herrnhut pyramid spikes!
        spike_mat = 1 if is_paper_red else 0
        for sx_o in (-1.0, 1.0):
            for sy_o in (-1.0, 1.0):
                for sz_o in (-1.0, 1.0):
                    dv = Vector((sx_o, sy_o, sz_o)).normalized()
                    tip = c_v + dv * (lrad * 0.86)
                    up_r = Vector((0.0, 0.0, 1.0)) if abs(dv.z) < 0.9 else Vector((1.0, 0.0, 0.0))
                    u_a = dv.cross(up_r).normalized() * (lrad * 0.17)
                    v_a = dv.cross(u_a).normalized() * (lrad * 0.17)
                    bc = c_v + dv * (lrad * 0.28)
                    bvs = [bm_lan.verts.new(bc + u_a), bm_lan.verts.new(bc + v_a), bm_lan.verts.new(bc - u_a), bm_lan.verts.new(bc - v_a)]
                    vt = bm_lan.verts.new(tip)
                    for k in range(4):
                        f = bm_lan.faces.new((bvs[k], bvs[(k + 1) % 4], vt))
                        f.material_index = spike_mat

    lantern_spots = [
        (-1.45, -1.58, 2.02, 0.19, False), (-0.85, -1.62, 1.88, 0.22, True), (-0.25, -1.56, 2.10, 0.18, False),
        (0.32, -1.62, 1.92, 0.23, True), (0.95, -1.58, 2.06, 0.19, False), (1.48, -1.60, 1.94, 0.21, True),
        (0.0, -0.45, 2.15, 0.26, False),
        # 3 additional warm glowing Herrnhut stars recessed above the back counter for rich interior depth!
        (-1.15, 0.45, 2.14, 0.18, True), (0.0, 0.48, 2.20, 0.20, False), (1.15, 0.45, 2.14, 0.18, True),
    ]
    for lx, ly, lz, lrad, is_red in lantern_spots:
        _add_herrnhut_star(lx, ly, lz, lrad, is_paper_red=is_red)

    # Stacked clusters of golden beeswax pillar candles with melted crown rims on wooden counter risers
    for cx, cy, cw in [(-1.25, -1.58, 0.95), (0.0, -1.58, 1.10), (1.25, -1.58, 0.95)]:
        bm_add_box(bm_lan, (cx, cy, 1.04), (cw, 0.40, 0.07), mat_idx=4)
    candle_defs = [
        (-1.50, -1.60, 0.055, 0.28), (-1.35, -1.54, 0.048, 0.22), (-1.18, -1.62, 0.062, 0.34), (-1.00, -1.56, 0.045, 0.19),
        (-0.34, -1.58, 0.065, 0.36), (-0.15, -1.62, 0.050, 0.24), (0.05, -1.54, 0.072, 0.40), (0.26, -1.60, 0.055, 0.27),
        (0.96, -1.56, 0.058, 0.30), (1.16, -1.62, 0.065, 0.35), (1.36, -1.55, 0.048, 0.21), (1.52, -1.60, 0.052, 0.26),
    ]
    for cx, cy, cr, ch in candle_defs:
        bm_add_cylinder(bm_lan, (cx, cy, 1.075 + ch * 0.5), cr, cr * 0.96, ch, segments=10, mat_idx=3)
        # Subtle sculpted melted beeswax collar lip at top of pillar candle
        bm_add_cylinder(bm_lan, (cx, cy, 1.075 + ch - 0.01), cr * 1.04, cr * 0.92, 0.025, segments=10, mat_idx=3)
        bm_add_cylinder(bm_lan, (cx, cy, 1.075 + ch + 0.015), 0.005, 0.004, 0.03, segments=5, mat_idx=2)
        bm_add_sphere(bm_lan, (cx, cy, 1.075 + ch + 0.038), 0.017, u_segs=6, v_segs=4, scale=(0.7, 0.7, 1.5), mat_idx=1)

    # Brass hurricane storm lanterns + brass chambersticks with finger loops + rear-shelf display lanterns & tapers!
    for hx in (-1.75, 1.75):
        bm_add_storm_lantern(bm_lan, (hx, -1.60, 1.00), scale=0.95, mat_brass=0, mat_bulb=1, mat_iron=2, hanging=False)
    for sx_c in (-0.66, 0.66):
        bm_add_cylinder(bm_lan, (sx_c, -1.66, 1.02), 0.078, 0.068, 0.025, segments=10, mat_idx=0)
        bm_add_cylinder(bm_lan, (sx_c, -1.66, 1.14), 0.018, 0.014, 0.22, segments=8, mat_idx=3)
        bm_add_sphere(bm_lan, (sx_c, -1.66, 1.27), 0.015, u_segs=6, v_segs=4, scale=(0.7, 0.7, 1.5), mat_idx=1)
    # Rear shelf stock of brass storm lanterns & stacked bundles of dipped golden beeswax tapers!
    for rx_l in (-1.20, 0.0, 1.20):
        bm_add_storm_lantern(bm_lan, (rx_l, 1.08, 1.045), scale=0.82, mat_brass=0, mat_bulb=1, mat_iron=2, hanging=False)
    for rx_c in (-0.62, 0.62):
        for ci in range(4):
            bm_add_cylinder(bm_lan, (rx_c + (ci - 1.5) * 0.06, 1.08, 1.18), 0.024, 0.020, 0.28, segments=8, mat_idx=3)
        bm_add_box(bm_lan, (rx_c, 1.08, 1.15), (0.24, 0.06, 0.025), mat_idx=5)

    # Shift mesh vertices so Interact_Stall5_Lanterns origin sits right at front serving counter!
    bmesh.ops.translate(bm_lan, verts=bm_lan.verts, vec=Vector((0.0, 1.58, -1.00)))
    create_mesh_object(
        "Interact_Stall5_Lanterns",
        bm_lan,
        col,
        materials=[mats["Mat_BrushedBrass"], mats["Mat_WarmBulb"], mats["Mat_CastIron"], mats["Mat_Beeswax"], mats["Mat_SpruceTimber"], mats["Mat_VelvetRed"]],
        location=Vector((0.0, -1.58, 1.00)),
        parent=s5_root,
        smooth_angle_deg=35.0,
    )
    collider_info.append({"name": "UCX_Stall_5_Lanterns", "tx": s5x, "tz": s5z, "yaw": s5_yaw, "w": 4.5, "d": 3.3, "h": 3.6})

    # -------------------------------------------------------------------------
    # STALL 6: Winterbahn Station at (12.5, 0, 13.5) facing track at z = 18.5
    # -------------------------------------------------------------------------
    s6_name, (s6x, _, s6z), (t6x, _, t6z) = STALL_SPECS[5]
    s6_root, s6_yaw = make_stall_root(s6_name, s6x, s6z, t6x, t6z)  # yaw = 0.0 (faces +Z Three.js / -Y Blender)

    # Ticket House Chalet (5.2m wide x 2.8m deep, centered at local (0, 0))
    bm_s6 = _build_chalet_shell_bm(width=5.2, depth=2.8, wall_h=2.75, roof_h=1.55, has_shutter_canopy=False, seed=606)
    # Add brass ticket window grille bars across front opening
    for gi in range(9):
        gx = -1.6 + gi * 0.40
        bm_add_cylinder(bm_s6, (gx, -1.36, 1.85), 0.015, 0.015, 1.55, segments=6, mat_idx=10)
    create_mesh_object("Stall_6_TicketHouse", bm_s6, col, materials=shell_mats, parent=s6_root, uv_scale=0.55)
    _add_stall_signboard_and_guild_sign(
        6,
        "station",
        5.2,
        2.8,
        2.75,
        mats,
        col,
        s6_root,
        guild_anchor=(4.26, -3.45, 2.72),  # hangs proudly off East Winterbahn canopy pillar!
    )

    # Raised Timber Boarding Platform: world x in [7.5, 17.5] (local x in [-5.0, +5.0]),
    # world z in [15.1, 17.55] (center z=16.325 ≈ 16.5; local y in [-4.05, -1.60])
    # Leaves crisp 13cm clearance gap to train body swept along track at z = 18.5!
    bm_plat = bmesh.new()
    plat_w = 10.0
    plat_d = 2.45
    plat_cy = -2.825  # world tz = 13.5 + 2.825 = 16.325 (z in [15.10, 17.55])
    plat_h = 0.28
    # Heavy stone foundation + timber deck planks
    bm_add_box(bm_plat, (0.0, plat_cy, 0.06), (plat_w - 0.10, plat_d - 0.10, 0.24), mat_idx=4)
    n_planks = 28
    plank_w = plat_w / n_planks
    for pi in range(n_planks):
        px = -plat_w * 0.5 + (pi + 0.5) * plank_w
        bm_add_box(bm_plat, (px, plat_cy, plat_h - 0.04), (plank_w - 0.015, plat_d, 0.08), mat_idx=0)
    # Track-side safety curb timber
    bm_add_box(bm_plat, (0.0, plat_cy - plat_d * 0.5 + 0.09, plat_h + 0.01), (plat_w + 0.04, 0.18, 0.04), mat_idx=1)
    # Banked organic snowdrifts along platform rear edges & flanking step wings (strictly clear of track edge z=17.55!)
    for sx in (-1.0, 1.0):
        bm_add_snowdrift_bank(
            bm_plat,
            (sx * 2.72, plat_cy + plat_d * 0.5 + 0.02, 0.02),
            (sx * 5.05, plat_cy + plat_d * 0.5 + 0.02, 0.02),
            width=0.66,
            height=0.32,
            outward_dir=(0.0, 1.0),
            segments=6,
            seed=620 + (1 if sx > 0 else 2),
            mat_idx=3,
        )
        bm_add_snowdrift_mound(
            bm_plat,
            (sx * 5.18, plat_cy + plat_d * 0.5 + 0.18, 0.02),
            0.58,
            0.46,
            0.26,
            u_segs=10,
            v_segs=5,
            seed=630 + (1 if sx > 0 else 2),
            mat_idx=3,
        )
    # Wide wooden access steps on West (x=-5.0) and East (x=+5.0) ends
    for sx in (-1.0, 1.0):
        bm_add_box(bm_plat, (sx * (plat_w * 0.5 + 0.28), plat_cy, 0.14), (0.56, 2.20, 0.14), mat_idx=0)
        bm_add_box(bm_plat, (sx * (plat_w * 0.5 + 0.68), plat_cy, 0.05), (0.36, 2.20, 0.10), mat_idx=0)
    # Rustic rear platform railings outside ticket booth width (|x| in [2.7, 4.9]) + snow rail caps
    for sx in (-1.0, 1.0):
        for rx in (sx * 2.85, sx * 3.85, sx * 4.85):
            bm_add_box(bm_plat, (rx, plat_cy + plat_d * 0.5 - 0.08, plat_h + 0.48), (0.11, 0.11, 0.96), mat_idx=1)
        bm_add_box(bm_plat, (sx * 3.85, plat_cy + plat_d * 0.5 - 0.08, plat_h + 0.92), (2.15, 0.09, 0.08), mat_idx=1)
        bm_add_box(bm_plat, (sx * 3.85, plat_cy + plat_d * 0.5 - 0.08, plat_h + 0.98), (2.10, 0.11, 0.05), mat_idx=3, bevel=0.015)
        bm_add_box(bm_plat, (sx * 3.85, plat_cy + plat_d * 0.5 - 0.08, plat_h + 0.56), (2.15, 0.07, 0.06), mat_idx=0)

    # Timber Station Canopy sheltering the platform (4 carved posts with knee braces + scalloped valance + pillowy snow roof + icicles)
    canopy_w = 9.0
    canopy_d = 2.65
    canopy_cy = -2.65  # world z in [14.82, 17.47]
    post_y = -3.45     # world z = 16.95 (well back from train envelope z=17.68!)
    canopy_z = 3.30
    post_xs = [-4.2, -1.5, 1.5, 4.2]
    for px in post_xs:
        bm_add_box(bm_plat, (px, post_y, plat_h + (canopy_z - plat_h) * 0.5), (0.19, 0.19, canopy_z - plat_h), mat_idx=1)
        # Molded post plinth collar & capital
        bm_add_box(bm_plat, (px, post_y, plat_h + 0.16), (0.28, 0.28, 0.30), mat_idx=4)
        bm_add_box(bm_plat, (px, post_y, canopy_z - 0.12), (0.26, 0.26, 0.12), mat_idx=1)
        # Decorative diagonal knee braces
        for sx in (-1.0, 1.0):
            bm_add_box(bm_plat, (px + sx * 0.30, post_y, canopy_z - 0.34), (0.62, 0.12, 0.12), rot=(0.0, sx * 0.78, 0.0), mat_idx=1)
        bm_add_box(bm_plat, (px, post_y + 0.30, canopy_z - 0.34), (0.12, 0.62, 0.12), rot=(-0.78, 0.0, 0.0), mat_idx=1)
    # Festive pine wreaths with crimson velvet bows on the two inner canopy posts flanking the station clock
    for wx in (-1.5, 1.5):
        bm_add_pine_wreath(
            bm_plat,
            center=(wx, post_y - 0.14, canopy_z - 0.78),
            radius=0.25,
            tube_r=0.055,
            facing="-Y",
            seed=640 + int(wx * 10),
            mat_needles=10,
            mat_bow=11,
            mat_gold=7,
            mat_bulb=6,
        )
    # Canopy front & rear tie beams + carved Bavarian scalloped fascia valance + pitched shingle roof + thick pillowy snow blanket
    bm_add_box(bm_plat, (0.0, post_y, canopy_z), (canopy_w, 0.22, 0.24), mat_idx=1)
    bm_add_box(bm_plat, (0.0, -1.42, canopy_z + 0.42), (canopy_w, 0.22, 0.24), mat_idx=1)
    bm_add_box(bm_plat, (0.0, canopy_cy, canopy_z + 0.36), (canopy_w + 0.65, canopy_d + 0.45, 0.14), rot=(0.24, 0.0, 0.0), mat_idx=2)
    bm_add_snow_blanket_slope(
        bm_plat,
        center=(0.0, canopy_cy + 0.04, canopy_z + 0.50),
        width=canopy_w + 0.68,
        slope_len=canopy_d + 0.44,
        thickness=0.19,
        rot=(0.24, 0.0, 0.0),
        eave_dir=-1.0,
        nx=8,
        ny=2,
        seed=651,
        mat_idx=3,
    )
    # Bavarian carved scalloped fascia trim board along entire 9.6m front canopy eave
    canopy_fe_y = canopy_cy - math.cos(0.24) * ((canopy_d + 0.45) * 0.5)
    canopy_fe_z = canopy_z + 0.36 - math.sin(0.24) * ((canopy_d + 0.45) * 0.5)
    bm_add_scalloped_fascia(
        bm_plat,
        center=(0.0, canopy_fe_y + 0.06, canopy_fe_z - 0.10),
        width=canopy_w + 0.60,
        board_h=0.24,
        thickness=0.045,
        num_scallops=16,
        mat_idx=0,
    )
    # Carved wooden canopy roof finials with brass acorn caps at corners & center crest
    st_fin_prof = [(0.062, 0.0), (0.046, 0.18), (0.072, 0.28), (0.036, 0.46), (0.014, 0.62)]
    for fx in (-canopy_w * 0.5 - 0.22, 0.0, canopy_w * 0.5 + 0.22):
        bm_add_lathe(bm_plat, st_fin_prof, center=(fx, -1.30, canopy_z + 0.72), segments=6, mat_idx=1)
        bm_add_sphere(bm_plat, (fx, -1.30, canopy_z + 1.37), 0.056, u_segs=6, v_segs=4, mat_idx=7)
    # Crisp tapering crystalline hanging icicles hanging cleanly beneath front & side Winterbahn canopy fascia!
    bm_add_icicle_cluster(
        bm_plat,
        (-canopy_w * 0.48, canopy_fe_y + 0.01, canopy_fe_z - 0.21),
        (canopy_w * 0.48, canopy_fe_y + 0.01, canopy_fe_z - 0.21),
        num_clusters=7,
        seed=661,
        mat_idx=9,
        min_len=0.16,
        max_len=0.40,
        max_rad=0.018,
    )
    for sx in (-1.0, 1.0):
        ex = sx * (canopy_w * 0.5 + 0.32)
        bm_add_icicle_cluster(
            bm_plat,
            (ex, canopy_fe_y + 0.10, canopy_fe_z - 0.12),
            (ex, -1.35, canopy_z + 0.62),
            num_clusters=3,
            seed=670 + (1 if sx > 0 else 2),
            mat_idx=9,
            min_len=0.14,
            max_len=0.30,
            max_rad=0.016,
        )
    # Warm hanging station canopy lanterns (ornate brass storm lanterns on iron rods)
    for lx in (-2.85, 0.0, 2.85):
        bm_add_cylinder(bm_plat, (lx, -2.75, canopy_z + 0.14), 0.012, 0.012, 0.40, segments=6, mat_idx=5)
        bm_add_storm_lantern(bm_plat, (lx, -2.75, canopy_z - 0.22), scale=0.88, mat_brass=7, mat_bulb=6, mat_iron=5, hanging=True)

    # Two Slatted Wooden Station Benches with cast-iron scrollwork legs + vintage travel trunks on platform
    for bx in (-3.25, 3.25):
        by = -2.18
        for lx_off in (-0.75, 0.75):
            bm_add_box(bm_plat, (bx + lx_off, by, plat_h + 0.24), (0.07, 0.54, 0.48), mat_idx=5)
            bm_add_box(bm_plat, (bx + lx_off, by + 0.22, plat_h + 0.56), (0.07, 0.08, 0.52), rot=(-0.16, 0.0, 0.0), mat_idx=5)
        for s_off in (-0.16, 0.0, 0.16):
            bm_add_box(bm_plat, (bx, by + s_off, plat_h + 0.48), (1.76, 0.12, 0.045), mat_idx=0)
        for b_off in (0.64, 0.78):
            bm_add_box(bm_plat, (bx, by + 0.24, plat_h + b_off), (1.76, 0.045, 0.11), rot=(-0.16, 0.0, 0.0), mat_idx=0)
    # Vintage brass-clasped 1898 travel steamer trunk & stacked valise beside West station bench (clear of steps!)
    bm_add_box(bm_plat, (-4.38, -2.12, plat_h + 0.22), (0.64, 0.40, 0.42), rot=(0.0, 0.0, 0.14), mat_idx=1, bevel=0.015)
    bm_add_box(bm_plat, (-4.38, -2.12, plat_h + 0.48), (0.44, 0.30, 0.18), rot=(0.0, 0.0, -0.22), mat_idx=11, bevel=0.012)
    for cl_x in (-4.52, -4.24):
        bm_add_box(bm_plat, (cl_x, -2.32, plat_h + 0.30), (0.055, 0.025, 0.075), mat_idx=7)

    # Vintage Double-Faced Station Clock suspended from ornate wrought-iron scrollwork brackets!
    clk_y = post_y - 0.14
    clk_z = canopy_z - 0.56
    # Central iron hanger shaft + brass crown collar + bottom decorative pendant drop
    bm_add_cylinder(bm_plat, (0.0, clk_y, canopy_z - 0.08), 0.028, 0.028, 0.36, segments=8, mat_idx=5)
    bm_add_sphere(bm_plat, (0.0, clk_y, clk_z + 0.44), 0.068, u_segs=8, v_segs=6, mat_idx=7)
    bm_add_lathe(bm_plat, [(0.004, -0.20), (0.036, -0.10), (0.052, -0.02), (0.032, 0.02)], center=(0.0, clk_y, clk_z - 0.42), segments=10, mat_idx=7)
    # Twin symmetrical wrought-iron S-scroll & volute brackets sweeping from canopy beam to clock housing
    for sx in (-1.0, 1.0):
        bm_add_wrought_iron_scroll(
            bm_plat,
            (sx * 0.72, clk_y + 0.08, canopy_z - 0.06),
            (sx * 0.38, clk_y, clk_z + 0.14),
            bulge=(sx * -0.10, -0.04, -0.14),
            radius=0.020,
            steps=12,
            s_curve=True,
            mat_idx=5,
        )
        bm_add_wrought_iron_scroll(
            bm_plat,
            (sx * 0.54, clk_y + 0.06, canopy_z - 0.08),
            (sx * 0.18, clk_y, clk_z + 0.40),
            bulge=(sx * 0.06, -0.03, -0.10),
            radius=0.015,
            steps=10,
            s_curve=False,
            mat_idx=5,
        )
        # Decorative iron scroll ring nestled in spandrel
        ring_pts = [
            Vector((sx * 0.44 + 0.075 * math.cos(2.0 * math.pi * k / 12.0), clk_y + 0.04, canopy_z - 0.24 + 0.075 * math.sin(2.0 * math.pi * k / 12.0)))
            for k in range(12)
        ]
        bm_add_tube_along_points(bm_plat, ring_pts, radius=0.013, segments=5, closed=True, mat_idx=5)

    # Molded stepped brass clock bezel + illuminated double-sided dials + ornate clock hands
    bm_add_cylinder(bm_plat, (0.0, clk_y, clk_z), 0.45, 0.45, 0.16, segments=24, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=5)
    bm_add_cylinder(bm_plat, (0.0, clk_y, clk_z), 0.42, 0.42, 0.20, segments=24, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=7)
    bm_add_cylinder(bm_plat, (0.0, clk_y, clk_z), 0.36, 0.36, 0.22, segments=24, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=8)
    for face_s in (-0.12, 0.12):
        bm_add_box(bm_plat, (0.0, clk_y + face_s, clk_z + 0.10), (0.03, 0.02, 0.24), mat_idx=5)
        bm_add_box(bm_plat, (0.09, clk_y + face_s, clk_z + 0.02), (0.18, 0.02, 0.032), rot=(0.0, -0.30, 0.0), mat_idx=5)
        bm_add_sphere(bm_plat, (0.0, clk_y + face_s, clk_z), 0.032, u_segs=6, v_segs=5, mat_idx=7)
        # 12 crisp hour markers around dial
        for hr in range(12):
            ha = hr * (math.pi / 6.0)
            tick_h = 0.075 if (hr % 3 == 0) else 0.045
            bm_add_box(
                bm_plat,
                (0.30 * math.sin(ha), clk_y + face_s, clk_z + 0.30 * math.cos(ha)),
                (0.024, 0.018, tick_h),
                rot=(0.0, ha, 0.0),
                mat_idx=5,
            )

    create_mesh_object(
        "Winterbahn_Platform",
        bm_plat,
        col,
        materials=[
            mats["Mat_SpruceTimber"], mats["Mat_DarkTimber"], mats["Mat_ShingleRoof"],
            mats["Mat_Snow"], mats["Mat_StonePlinth"], mats["Mat_CastIron"],
            mats["Mat_WarmBulb"], mats["Mat_BrushedBrass"], mats["Mat_ClockDial"],
            mats["Mat_Ice"], mats["Mat_FirNeedles"], mats["Mat_VelvetRed"],
        ],
        parent=s6_root,
        uv_scale=0.6,
        smooth_angle_deg=38.0,
    )

    # Polished Brass Station Bell (`Interact_Stall6_Bell`) mounted on ornate iron scroll bracket on front-right canopy pillar
    bm_bell = bmesh.new()
    bm_add_box(bm_bell, (0.0, 0.27, 0.04), (0.10, 0.04, 0.42), mat_idx=1)  # wall mounting backplate
    bm_add_box(bm_bell, (0.0, 0.14, 0.18), (0.06, 0.30, 0.06), mat_idx=1)  # top cantilever arm
    bm_add_wrought_iron_scroll(bm_bell, (0.0, 0.25, -0.14), (0.0, 0.02, 0.16), bulge=(0.0, -0.09, -0.06), radius=0.018, steps=10, s_curve=True, mat_idx=1)
    bell_prof = [
        (0.190, -0.24), (0.180, -0.21), (0.128, -0.11), (0.105, 0.02),
        (0.085, 0.10), (0.038, 0.14), (0.028, 0.19),
    ]
    bm_add_lathe(bm_bell, bell_prof, segments=20, mat_idx=0, cap_bottom=False)
    bm_add_sphere(bm_bell, (0.0, 0.0, -0.22), 0.040, u_segs=8, v_segs=6, mat_idx=0)
    bm_add_cylinder(bm_bell, (0.0, 0.0, -0.44), 0.012, 0.012, 0.42, segments=6, mat_idx=2)
    create_mesh_object(
        "Interact_Stall6_Bell",
        bm_bell,
        col,
        materials=[mats["Mat_BrushedBrass"], mats["Mat_CastIron"], mats["Mat_VelvetRed"]],
        location=Vector((1.50, -3.72, 1.82)),  # world Three.js (14.0, 1.82, 17.22) right on boarding edge!
        parent=s6_root,
        smooth_angle_deg=45.0,
    )

    collider_info.append({"name": "UCX_Stall_6_Winterbahn", "tx": s6x, "tz": s6z, "yaw": s6_yaw, "w": 5.4, "d": 3.0, "h": 3.8})
    collider_info.append({
        "name": "UCX_Station_Canopy",
        "tx": s6x,
        "tz": s6z + 2.65,
        "yaw": s6_yaw,
        "w": 9.4,
        "d": 2.9,
        "h": 1.1,
        "y_center": 3.45,
        "posts": [(s6x + px, s6z + 3.45) for px in post_xs],
    })
    return collider_info


# =============================================================================
# PART 6: STREET FURNITURE (LAMPS, FIRE BASKETS, SNOWMEN, WOODPILES, SIGNS)
# =============================================================================

def build_street_furniture(
    field: PlazaField,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> dict:
    furniture_meta: dict = {"lamps": [], "fire_baskets": []}

    # 1. 12 Victorian 1898 Cast-Iron Streetlamps placed around plaza walkways
    # Note: StreetLamp_12 positioned at (-4.8, 13.8) framing the south approach cleanly off spawn (0, 14.5) & archway (0, 11.2)
    lamp_positions = [
        (-5.6, -5.6), (0.0, -7.8), (5.6, -5.6),
        (-15.8, -9.8), (15.8, -9.8), (-16.2, 1.2), (16.2, 1.2),
        (-5.6, 8.8), (4.8, 12.6), (17.8, 13.8),
        (-15.5, 12.2), (-4.8, 13.8),
    ]
    for li, (lx, lz) in enumerate(lamp_positions):
        bm_l = bmesh.new()
        # Fluted octagonal plinth + tapered iron post + crossbar + hexagonal lantern head + finial + snow cap
        lamp_prof = [
            (0.22, -0.10), (0.22, 0.14), (0.16, 0.24), (0.13, 0.85),
            (0.085, 0.96), (0.068, 2.95), (0.11, 3.05), (0.065, 3.12),
        ]
        bm_add_lathe(bm_l, lamp_prof, segments=8, mat_idx=0)
        bm_add_cylinder(bm_l, (0.0, 0.0, 2.75), 0.022, 0.022, 0.68, segments=8, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=0)
        # Glowing hexagonal glass lantern core
        bm_add_cylinder(bm_l, (0.0, 0.0, 3.36), 0.14, 0.20, 0.44, segments=6, mat_idx=1)
        # 6 dark iron corner ribs around lantern glass
        for ri in range(6):
            ra = ri * (math.pi / 3.0)
            bm_add_cylinder(bm_l, (0.18 * math.cos(ra), 0.18 * math.sin(ra), 3.36), 0.012, 0.012, 0.48, segments=5, mat_idx=0)
        # Flared iron roof cap + brass finial + puff of snow
        bm_add_cylinder(bm_l, (0.0, 0.0, 3.68), 0.27, 0.05, 0.22, segments=6, mat_idx=0)
        bm_add_cylinder(bm_l, (0.0, 0.0, 3.74), 0.25, 0.05, 0.14, segments=6, mat_idx=3)
        bm_add_sphere(bm_l, (0.0, 0.0, 3.84), 0.055, u_segs=8, v_segs=6, mat_idx=2)

        create_mesh_object(
            f"StreetLamp_{li + 1:02d}",
            bm_l,
            col,
            materials=[mats["Mat_CastIron"], mats["Mat_WarmBulb"], mats["Mat_BrushedBrass"], mats["Mat_Snow"]],
            location=to_blender(lx, 0.0, lz),
            smooth_angle_deg=35.0,
        )
        furniture_meta["lamps"].append((lx, lz))

    # 2. 4 Wrought-Iron Fire-Baskets (`Interact_FireBasket_1..4` + `Socket_FireBasket_1..4`)
    #    Authentic forged iron cage + crisscross wrought-iron ash grate + lumpy glowing coal bed
    #    + organically stacked split burning firewood logs (zero smooth geometric lava sphere!)
    for fi, (fx, _, fz) in enumerate(FIRE_BASKET_POSITIONS):
        idx = fi + 1
        bm_fb = bmesh.new()
        # Material indices: 0=Mat_CastIron, 1=Mat_Embers, 2=Mat_FirBark, 3=Mat_Coal
        # Wide flanged cast-iron ash tray + spent dark ash mound sitting cleanly beneath grate
        ash_pan_prof = [
            (0.42, 0.06), (0.46, 0.10), (0.48, 0.14), (0.44, 0.14), (0.39, 0.095), (0.01, 0.09),
        ]
        bm_add_lathe(bm_fb, ash_pan_prof, segments=12, mat_idx=0)
        bm_add_glowing_coal_bed(
            bm_fb,
            center=(0.0, 0.0, 0.105),
            radius=0.30,
            heap_height=0.065,
            n_coals=5,
            seed=7000 + fi * 37,
            mat_ember=3,
            mat_coal=3,
        )
        # 4 forged wrought-iron legs with curved blacksmith scroll feet
        for leg in range(4):
            la = leg * math.pi * 0.5 + math.pi * 0.25
            ld = Vector((math.cos(la), math.sin(la), 0.0))
            bm_add_bar(
                bm_fb,
                (ld.x * 0.42, ld.y * 0.42, -0.02),
                (ld.x * 0.28, ld.y * 0.28, 0.34),
                width=0.040,
                thickness=0.036,
                mat_idx=0,
            )
            bm_add_wrought_iron_scroll(
                bm_fb,
                (ld.x * 0.44, ld.y * 0.44, 0.02),
                (ld.x * 0.34, ld.y * 0.34, 0.26),
                bulge=(ld.x * 0.075, ld.y * 0.075, -0.03),
                radius=0.014,
                steps=6,
                s_curve=True,
                mat_idx=0,
            )
        # Forged wrought-iron crisscross ash grate inside basket base (z = 0.33m)
        bm_add_cylinder(bm_fb, (0.0, 0.0, 0.32), 0.295, 0.295, 0.040, segments=12, mat_idx=0, cap_ends=False)
        for goff in (-0.18, -0.09, 0.0, 0.09, 0.18):
            g_span = 2.0 * math.sqrt(max(0.02, 0.285 * 0.285 - goff * goff))
            bm_add_box(bm_fb, (goff, 0.0, 0.335), (0.022, g_span, 0.024), mat_idx=0)
        for goff in (-0.12, 0.12):
            g_span = 2.0 * math.sqrt(max(0.02, 0.285 * 0.285 - goff * goff))
            bm_add_box(bm_fb, (0.0, goff, 0.315), (g_span, 0.018, 0.018), mat_idx=0)

        # 8 Flared forged wrought-iron basket ribs with graceful outward top scroll curls
        n_ribs = 8
        for rib in range(n_ribs):
            ra = rib * (2.0 * math.pi / n_ribs)
            rd = Vector((math.cos(ra), math.sin(ra), 0.0))
            p_rib_bot = rd * 0.27 + Vector((0.0, 0.0, 0.28))
            p_rib_top = rd * 0.42 + Vector((0.0, 0.0, 0.90))
            bm_add_bar(bm_fb, (p_rib_bot.x, p_rib_bot.y, p_rib_bot.z), (p_rib_top.x, p_rib_top.y, p_rib_top.z), width=0.032, thickness=0.024, mat_idx=0)
            curl_pts = [
                p_rib_top,
                rd * 0.46 + Vector((0.0, 0.0, 0.955)),
                rd * 0.48 + Vector((0.0, 0.0, 0.915)),
            ]
            bm_add_tube_along_points(bm_fb, curl_pts, radius=0.013, segments=4, closed=False, mat_idx=0)

        # 3 Riveted forged iron containment hoops (base, mid, upper crown) + crisp rivet studs
        for hz, hr in [(0.31, 0.295), (0.60, 0.365), (0.88, 0.432)]:
            bm_add_cylinder(bm_fb, (0.0, 0.0, hz), hr, hr, 0.044, segments=12, mat_idx=0, cap_ends=False)
            for rv in range(n_ribs):
                ra = rv * (2.0 * math.pi / n_ribs)
                bm_add_rivet_stud(bm_fb, ((hr + 0.008) * math.cos(ra), (hr + 0.008) * math.sin(ra), hz), 0.013, mat_idx=0)

        # Irregular Heaped Bed of 10 Lumpy Glowing Coals & Dark Charcoal Chunks resting on ash grate
        bm_add_glowing_coal_bed(
            bm_fb,
            center=(0.0, 0.0, 0.355),
            radius=0.29,
            heap_height=0.21,
            n_coals=10,
            seed=7100 + fi * 53,
            mat_ember=1,
            mat_coal=3,
        )

        # 6 Organically Stacked Quarter-Split Burning Firewood Logs (charred bark outer + glowing split inner!)
        rng_log = random.Random(7200 + fi * 71)
        n_logs = 6
        for l_i in range(n_logs):
            la = (2.0 * math.pi * l_i) / n_logs + fi * 0.45 + rng_log.uniform(-0.18, 0.18)
            ld = Vector((math.cos(la), math.sin(la), 0.0))
            lt = Vector((-ld.y, ld.x, 0.0))
            if l_i < 4:
                # Leaning upright teepee split logs resting on glowing coals and leaning outward against upper iron hoop
                r_bot = rng_log.uniform(0.11, 0.19)
                r_top = rng_log.uniform(0.24, 0.34)
                z_bot = rng_log.uniform(0.40, 0.47)
                z_top = rng_log.uniform(0.86, 1.04)
                twist = rng_log.uniform(-0.10, 0.10)
                p_bot = ld * r_bot + lt * twist + Vector((0.0, 0.0, z_bot))
                p_top = ld * r_top - lt * (twist * 1.4) + Vector((0.0, 0.0, z_top))
                log_r = rng_log.uniform(0.056, 0.072)
                inward = (-ld.x, -ld.y, -0.25)
                e_reach = rng_log.uniform(0.46, 0.66)
            else:
                # 2 lower cross-stacked ember billets bridging diagonally across the glowing coal bed
                p_bot = ld * 0.24 + lt * 0.10 + Vector((0.0, 0.0, 0.50 + (l_i - 5) * 0.09))
                p_top = -ld * 0.22 + lt * 0.12 + Vector((0.0, 0.0, 0.64 + (l_i - 5) * 0.08))
                log_r = rng_log.uniform(0.048, 0.060)
                inward = (0.0, 0.0, -1.0)  # glowing split face turned down toward hot coal bed & peeking sideways
                e_reach = 0.85

            bm_add_split_firewood_log(
                bm_fb,
                (p_bot.x, p_bot.y, p_bot.z),
                (p_top.x, p_top.y, p_top.z),
                radius=log_r,
                inward_dir=inward,
                seed=7300 + fi * 100 + l_i * 13,
                mat_bark=2,
                mat_coal=3,
                mat_ember=1,
                ember_reach=e_reach,
            )

        fb_obj = create_mesh_object(
            f"Interact_FireBasket_{idx}",
            bm_fb,
            col,
            materials=[mats["Mat_CastIron"], mats["Mat_Embers"], mats["Mat_FirBark"], mats["Mat_Coal"]],
            location=to_blender(fx, 0.0, fz),
            smooth_angle_deg=34.0,
        )
        create_empty(
            f"Socket_FireBasket_{idx}",
            Vector((0.0, 0.0, 0.88)),
            col,
            parent=fb_obj,
            display_size=0.22,
        )
        furniture_meta["fire_baskets"].append((fx, fz))

    # 3. 3 Festive Storybook Snowmen (`Snowman_1..3`, incl. hero `Snowman_3` at (-5.80, 11.60))
    #    Parent Empty keeps exact `Snowman_1..3` name & placement; child meshes (`FrostyBody_*` &
    #    `FrostyAccessories_*`) avoid `combined.includes('snow')` on non-snow materials so every
    #    scarf, top-hat, ribbon, buckle, twig arm, coal button & carrot renders in full TSL richness!
    snowman_specs = [
        (3.8, -11.2, 0.4),
        (-13.8, 3.2, 1.3),
        (-5.8, 11.6, -0.5),
    ]
    for si, (sx, sz, syaw) in enumerate(snowman_specs):
        idx_sm = si + 1
        sm_root = create_empty(
            f"Snowman_{idx_sm}",
            to_blender(sx, 0.0, sz),
            col,
            rotation=(0.0, 0.0, syaw),
            display_size=0.32,
        )
        bm_sm_snow = bmesh.new()
        bm_sm_acc = bmesh.new()
        # Material indices for FrostyAccessories:
        # 0=Mat_Coal (eyes/smile/buttons), 1=Mat_VelvetRed, 2=Mat_Beeswax, 3=Mat_BrushedBrass,
        # 4=Mat_Orange, 5=Mat_FirBark, 6=Mat_FirNeedles, 7=Mat_ToyRed, 8=Mat_TopHatFelt (smooth matte dark felt hat!)

        # Blended organic ground snow base skirt + 3 smooth hand-rolled slightly oblate snow spheres
        bm_add_snowdrift_mound(bm_sm_snow, (0.0, 0.0, 0.0), 0.64, 0.64, 0.16, u_segs=8, v_segs=4, seed=7600 + si * 19, mat_idx=0)
        bm_add_sphere(bm_sm_snow, (0.0, 0.0, 0.44), 0.51, u_segs=12, v_segs=8, scale=(1.00, 1.00, 0.89), mat_idx=0)
        bm_add_sphere(bm_sm_snow, (0.0, 0.0, 1.07), 0.375, u_segs=12, v_segs=8, scale=(1.00, 1.00, 0.92), mat_idx=0)
        bm_add_sphere(bm_sm_snow, (0.0, 0.0, 1.61), 0.255, u_segs=12, v_segs=8, scale=(1.00, 1.00, 0.95), mat_idx=0)

        # Subtle organic hand-packed snow puffiness so body spheres look genuinely hand-sculpted
        rng_sm = random.Random(7700 + si * 29)
        for v in bm_sm_snow.verts:
            if v.co.z > 0.14:
                n_w = 0.009 * math.sin(v.co.x * 11.0 + v.co.z * 7.0 + si) + 0.007 * math.cos(v.co.y * 13.0 - v.co.z * 9.0)
                v.co.x += n_w
                v.co.y -= n_w * 0.7

        # Plush Knitted Scarf Collar (ribbed toroidal wrap) + Knot + Dual Curved Striped Draping Tails with Fringe!
        collar_pts: list[Vector] = []
        collar_rads: list[float] = []
        for ci in range(14):
            ca = 2.0 * math.pi * ci / 14.0
            collar_pts.append(Vector((0.255 * math.cos(ca), 0.255 * math.sin(ca), 1.395 + 0.012 * math.sin(ca * 2.0))))
            collar_rads.append(0.056 * (0.94 + 0.09 * math.sin(ci * 2.2)))
        bm_add_tube_along_points(bm_sm_acc, collar_pts, radius=collar_rads, segments=6, closed=True, mat_idx=1)
        # Scarf front knot resting over right collarbone
        bm_add_sphere(bm_sm_acc, (0.14, -0.265, 1.375), 0.064, u_segs=8, v_segs=6, scale=(1.15, 0.85, 0.95), mat_idx=1)
        # Two gracefully curving scarf tails hugging cleanly OVER the plump chest contour + coaxial gold knit bands + fringe tassels
        for tail_i, (tx0, ty0, t_len, t_dx) in enumerate([(0.16, -0.32, 0.42, 0.06), (0.09, -0.31, 0.30, -0.04)]):
            t_pts = [
                Vector((tx0, ty0, 1.36)),
                Vector((tx0 + t_dx * 0.45, ty0 - 0.095, 1.36 - t_len * 0.42)),
                Vector((tx0 + t_dx * 0.85, ty0 - 0.125, 1.36 - t_len * 0.78)),
                Vector((tx0 + t_dx * 1.05, ty0 - 0.115, 1.36 - t_len)),
            ]
            bm_add_tube_along_points(bm_sm_acc, t_pts, radius=[0.040, 0.046, 0.048, 0.044], segments=5, closed=False, mat_idx=1)
            b_p0 = t_pts[2].lerp(t_pts[3], 0.18)
            b_p1 = t_pts[2].lerp(t_pts[3], 0.68)
            bm_add_tube_along_points(bm_sm_acc, [b_p0, b_p1], radius=[0.052, 0.050], segments=5, closed=False, mat_idx=2)
            for fr_k in (-1, 0, 1):
                fp = t_pts[-1] + Vector((fr_k * 0.026, -0.008, -0.045))
                bm_add_cylinder(bm_sm_acc, (fp.x, fp.y, fp.z), 0.008, 0.006, 0.085, segments=4, mat_idx=2)

        # Lathed Tapered Ribbed Orange Carrot Nose projecting proudly forward (-Y Blender / +Z Three.js)
        carrot_prof = [
            (0.040, 0.00), (0.036, 0.05), (0.028, 0.12), (0.017, 0.185), (0.005, 0.235),
        ]
        bm_add_lathe(bm_sm_acc, carrot_prof, center=(0.0, -0.225, 1.61), segments=8, rot=(math.pi * 0.5 + 0.05, 0.0, 0.0), mat_idx=4)

        # Glossy Faceted Anthracite Coal Eyes + Cheerful 5-Pebble Coal Smile + 3 Chunky Coal Vest Buttons!
        for ex in (-0.088, 0.088):
            bm_add_rivet_stud(bm_sm_acc, (ex, -0.225, 1.68), 0.028, mat_idx=0)
        for sm_i in range(-2, 3):
            sa = sm_i * 0.24
            smx = math.sin(sa) * 0.118
            smy = -math.cos(sa) * 0.240
            smz = 1.525 + sm_i * sm_i * 0.011
            bm_add_rivet_stud(bm_sm_acc, (smx, smy, smz), 0.019, mat_idx=0)
        for bz, by_b in [(0.91, -0.350), (1.07, -0.376), (1.22, -0.342)]:
            bm_add_rivet_stud(bm_sm_acc, (0.0, by_b, bz), 0.038, mat_idx=0)

        # Crisp Carved Tilted Vintage Top Hat (curled brim, flared crown, crimson satin ribbon, brass buckle, holly sprig & snow dusting!)
        hat_c = Vector((0.02, 0.0, 1.825))
        hat_rot = (0.06, 0.11 if si != 1 else -0.10, 0.0)
        hat_xf = Matrix.Translation(hat_c) @ Euler(hat_rot, "XYZ").to_matrix().to_4x4()
        hat_prof = [
            (0.185, 0.00), (0.295, 0.008), (0.325, 0.034), (0.315, 0.048),
            (0.275, 0.026), (0.195, 0.024), (0.192, 0.115), (0.205, 0.245),
            (0.222, 0.360), (0.214, 0.374), (0.010, 0.378),
        ]
        bm_add_lathe(bm_sm_acc, hat_prof, center=(hat_c.x, hat_c.y, hat_c.z), segments=14, rot=hat_rot, mat_idx=8)
        rib_prof = [(0.198, 0.026), (0.204, 0.032), (0.206, 0.095), (0.198, 0.100)]
        bm_add_lathe(bm_sm_acc, rib_prof, center=(hat_c.x, hat_c.y, hat_c.z), segments=14, rot=hat_rot, mat_idx=1, cap_bottom=False, cap_top=False)
        for bx_o, bz_o, bw_o, bh_o in [
            (0.0, 0.030, 0.096, 0.016), (0.0, -0.030, 0.096, 0.016),
            (-0.042, 0.0, 0.016, 0.072), (0.042, 0.0, 0.016, 0.072),
        ]:
            bp = hat_xf @ Vector((bx_o, -0.212, 0.064 + bz_o))
            bm_add_box(bm_sm_acc, (bp.x, bp.y, bp.z), (bw_o, 0.016, bh_o), rot=hat_rot, mat_idx=3)
        for h_ang, h_len in [(0.35, 0.095), (0.78, 0.082)]:
            hp0 = hat_xf @ Vector((-0.075, -0.198, 0.075))
            hp1 = hat_xf @ Vector((-0.075 - math.sin(h_ang) * h_len, -0.222, 0.075 + math.cos(h_ang) * h_len))
            bm_add_bar(bm_sm_acc, (hp0.x, hp0.y, hp0.z), (hp1.x, hp1.y, hp1.z), width=0.034, thickness=0.014, mat_idx=6)
        for b_off in [(-0.072, -0.218, 0.088), (-0.096, -0.214, 0.076), (-0.080, -0.220, 0.064)]:
            bp_h = hat_xf @ Vector(b_off)
            bm_add_rivet_stud(bm_sm_acc, (bp_h.x, bp_h.y, bp_h.z), 0.016, mat_idx=7)
        hat_top = hat_xf @ Vector((0.0, 0.0, 0.374))
        bm_add_sphere(bm_sm_snow, (hat_top.x, hat_top.y, hat_top.z + 0.012), 0.195, u_segs=10, v_segs=6, scale=(1.0, 1.0, 0.28), mat_idx=0)

        # Natural Branched Birch-Twig Arms with 3 Expressive Forked Twig Fingers (Snowman_3 waves warmly!)
        for side_s in (-1.0, 1.0):
            wave_up = (si == 2 and side_s > 0.0) or (si == 0 and side_s < 0.0)
            p_sh = Vector((side_s * 0.31, -0.02, 1.15))
            p_el = Vector((side_s * 0.56, -0.08, 1.24 if wave_up else 1.13))
            p_wr = Vector((side_s * (0.72 if wave_up else 0.78), -0.14 if wave_up else -0.06, 1.50 if wave_up else 1.18))
            bm_add_tube_along_points(bm_sm_acc, [p_sh, p_el, p_wr], radius=[0.024, 0.018, 0.013], segments=5, closed=False, mat_idx=5)
            base_dir = (p_wr - p_el).normalized()
            for f_dy, f_dz, f_len in [(-0.06, 0.10, 0.16), (-0.02, 0.02, 0.18), (0.04, -0.07, 0.14)]:
                f_tip = p_wr + (base_dir * 0.85 + Vector((side_s * 0.18, f_dy * 2.2, f_dz * 3.0))).normalized() * f_len
                bm_add_tube_along_points(bm_sm_acc, [p_wr, f_tip], radius=[0.011, 0.005], segments=4, closed=False, mat_idx=5)

        create_mesh_object(
            f"FrostyBody_{idx_sm}",
            bm_sm_snow,
            col,
            materials=[mats["Mat_Snow"]],
            parent=sm_root,
            uv_scale=0.8,
            smooth_angle_deg=72.0,
        )
        create_mesh_object(
            f"FrostyAccessories_{idx_sm}",
            bm_sm_acc,
            col,
            materials=[
                mats["Mat_Coal"], mats["Mat_VelvetRed"], mats["Mat_Beeswax"],
                mats["Mat_BrushedBrass"], mats["Mat_Orange"], mats["Mat_FirBark"],
                mats["Mat_FirNeedles"], mats["Mat_ToyRed"], mats["Mat_TopHatFelt"],
            ],
            parent=sm_root,
            uv_scale=1.2,
            smooth_angle_deg=44.0,
        )

    # 4. 4 Stacked Split-Firewood Piles (`FirewoodPile_1..4`)
    wood_spots = [(-14.6, -6.2, 0.4), (14.6, -6.2, -0.4), (-14.0, 7.6, 0.2), (8.2, 11.4, 0.0)]
    for wi, (wx, wz, wyaw) in enumerate(wood_spots):
        bm_w = bmesh.new()
        for row in range(4):
            count = 6 - row
            for ci in range(count):
                lx = (ci - (count - 1) * 0.5) * 0.15
                lz = 0.075 + row * 0.13
                bm_add_cylinder(bm_w, (lx, 0.0, lz), 0.068, 0.064, 0.52, segments=7, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=0)
        # Snow blanket dusted over top of firewood stack
        bm_add_box(bm_w, (0.0, 0.0, 0.54), (0.68, 0.54, 0.07), mat_idx=1)
        create_mesh_object(
            f"FirewoodPile_{wi + 1}",
            bm_w,
            col,
            materials=[mats["Mat_FirBark"], mats["Mat_Snow"]],
            location=to_blender(wx, 0.0, wz),
            rotation=(0.0, 0.0, wyaw),
            smooth_angle_deg=35.0,
        )

    # 5. 2 Carved Wooden Directional Signposts (`Signpost_1..2`)
    sign_spots = [(-3.6, 5.2, 0.25), (4.2, -6.4, -0.35)]
    for sgi, (sgx, sgz, sgyaw) in enumerate(sign_spots):
        bm_sg = bmesh.new()
        bm_add_cylinder(bm_sg, (0.0, 0.0, 1.25), 0.08, 0.065, 2.60, segments=8, mat_idx=0)
        bm_add_sphere(bm_sg, (0.0, 0.0, 2.58), 0.09, u_segs=8, v_segs=6, mat_idx=1)
        for pi, (pz, pyaw) in enumerate([(2.25, 0.15), (1.96, -0.85), (1.68, 1.15)]):
            bm_add_box(bm_sg, (0.34 * math.cos(pyaw), 0.34 * math.sin(pyaw), pz), (0.86, 0.05, 0.18), rot=(0.0, 0.0, pyaw), mat_idx=2)
            bm_add_box(bm_sg, (0.34 * math.cos(pyaw), 0.34 * math.sin(pyaw), pz + 0.105), (0.82, 0.06, 0.04), rot=(0.0, 0.0, pyaw), mat_idx=3)
        create_mesh_object(
            f"Signpost_{sgi + 1}",
            bm_sg,
            col,
            materials=[mats["Mat_DarkTimber"], mats["Mat_BrushedBrass"], mats["Mat_SpruceTimber"], mats["Mat_Snow"]],
            location=to_blender(sgx, 0.0, sgz),
            rotation=(0.0, 0.0, sgyaw),
            smooth_angle_deg=30.0,
        )

    # 6. Overhead Festive Catenary Festoon String-Lights connecting streetlamps
    # Keep the central South Entrance Archway sightline (0, 11.2) unobstructed!
    festoon_pairs = [
        (0, 1), (1, 2), (0, 3), (2, 4), (0, 7), (7, 11), (10, 11), (8, 9), (3, 5), (4, 6), (5, 10), (2, 6),
    ]
    bm_fest = bmesh.new()
    for a_i, b_i in festoon_pairs:
        pa = to_blender(lamp_positions[a_i][0], 3.55, lamp_positions[a_i][1])
        pb = to_blender(lamp_positions[b_i][0], 3.55, lamp_positions[b_i][1])
        pts = []
        for k in range(13):
            u = k / 12.0
            p = pa.lerp(pb, u)
            p.z -= 0.42 * math.sin(math.pi * u)
            pts.append(p)
        bm_add_tube_along_points(bm_fest, pts, radius=0.011, segments=4, closed=False, mat_idx=0)
        for k in range(1, 12, 2):
            bp = pts[k]
            bm_add_rivet_stud(bm_fest, (bp.x, bp.y, bp.z - 0.04), 0.022, mat_idx=1)
    create_mesh_object(
        "OverheadFestoonLights",
        bm_fest,
        col,
        materials=[mats["Mat_CastIron"], mats["Mat_WarmBulb"]],
        smooth_angle_deg=45.0,
    )

    return furniture_meta


# =============================================================================
# PART 6B: ORNATE SOUTH PLAZA ENTRANCE ARCHWAY ("WINTERMARKT 1898")
# =============================================================================

def build_south_entrance_archway(
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> list[dict]:
    """
    Build the grand historic 1898 Alpine timber-and-wrought-iron South Plaza Entrance Archway
    spanning the southern promenade at Three.js (0.0, 0.0, 11.2):
      - Clear opening width: 5.78m (>= 5.6m) between twin stone-and-timber piers at x = +-3.25m
      - Clear arch headroom: >= 4.24m (>= 4.2m) across the entire walkway opening
      - Completely clear of player spawn (0, 0, 14.5) so the player spawns looking straight
        through the illuminated festive archway toward the 14m Hero Christmas Tree!
    """
    arch_tx, arch_tz = 0.0, 11.2
    pier_x = 3.25
    root = create_empty("SouthEntranceArchway", to_blender(arch_tx, 0.0, arch_tz), col, display_size=0.55)

    bm = bmesh.new()
    # Material indices for SouthArchway_Shell:
    # 0: Mat_SpruceTimber
    # 1: Mat_DarkTimber
    # 2: Mat_StonePlinth
    # 3: Mat_ShingleRoof
    # 4: Mat_Snow
    # 5: Mat_CastIron
    # 6: Mat_BrushedBrass
    # 7: Mat_WarmBulb
    # 8: Mat_FirNeedles
    # 9: Mat_VelvetRed
    # 10: Mat_Ice
    # 11: Mat_StarGlow

    # 1. Twin Rusticated Stone Pedestals + Paired Carved Dark-Timber Columns + Outer Buttress Wings
    for sx in (-1.0, 1.0):
        px = sx * pier_x
        # Stepped rusticated stone foundation plinth sunk below plaza ground (z = -0.18 .. 0.96)
        bm_add_box(bm, (px, 0.0, 0.36), (0.72, 0.84, 1.08), mat_idx=2, bevel=0.025)
        bm_add_box(bm, (px, 0.0, 0.96), (0.82, 0.94, 0.14), mat_idx=2, bevel=0.02)
        # Pillowy snow cap rim on pedestal shoulder
        bm_add_box(bm, (px, 0.0, 1.05), (0.78, 0.90, 0.06), mat_idx=4, bevel=0.02)
        # Organic banked snowdrifts tucked around outer & side bases of stone pedestal (keeping inner walkway clear!)
        bm_add_snowdrift_mound(bm, (px + sx * 0.42, 0.0, 0.0), 0.72, 0.68, 0.38, u_segs=12, v_segs=5, seed=810 + int(sx), mat_idx=4)
        bm_add_snowdrift_mound(bm, (px + sx * 0.22, -0.44, 0.0), 0.48, 0.44, 0.26, u_segs=10, v_segs=5, seed=820 + int(sx), mat_idx=4)
        bm_add_snowdrift_mound(bm, (px + sx * 0.22, 0.44, 0.0), 0.48, 0.44, 0.26, u_segs=10, v_segs=5, seed=830 + int(sx), mat_idx=4)

        # Paired heavy dark-timber columns (south y=-0.25, north y=+0.25) rising to z = 4.68
        for sy in (-0.25, 0.25):
            bm_add_box(bm, (px, sy, 2.86), (0.24, 0.24, 3.68), mat_idx=1)
            # Forged iron post base shoe & capital strap collars
            bm_add_box(bm, (px, sy, 1.12), (0.27, 0.27, 0.16), mat_idx=5)
            bm_add_box(bm, (px, sy, 4.46), (0.28, 0.28, 0.18), mat_idx=5)
        # Alpine Andreaskreuz X-lattice cross-bracing & horizontal rails linking front & rear columns
        for zb in (1.92, 2.98, 4.04):
            bm_add_box(bm, (px, 0.0, zb), (0.18, 0.62, 0.12), mat_idx=0)
        for z_mid in (1.46, 2.45, 3.51):
            bm_add_bar(bm, (px, -0.22, z_mid - 0.42), (px, 0.22, z_mid + 0.42), width=0.09, thickness=0.09, mat_idx=1)
            bm_add_bar(bm, (px, 0.22, z_mid - 0.42), (px, -0.22, z_mid + 0.42), width=0.09, thickness=0.09, mat_idx=1)

        # Outer decorative Alpine timber buttress wing (strictly outside |x| > 3.55m -> keeps walkway 100% clear!)
        bm_add_box(bm, (px + sx * 0.56, 0.0, 0.28), (0.48, 0.60, 0.72), mat_idx=2)
        bm_add_bar(bm, (px + sx * 0.62, 0.0, 0.64), (px + sx * 0.14, 0.0, 3.95), width=0.18, thickness=0.22, mat_idx=1)
        bm_add_box(bm, (px + sx * 0.56, 0.0, 0.68), (0.50, 0.62, 0.06), mat_idx=4)

        # Lush braided evergreen spruce garland wrapping gracefully up each pier (feathered tufts + soft snow cushions!)
        sp_pts: list[Vector] = []
        sp_rads: list[float] = []
        for si in range(19):
            u = si / 18.0
            th = u * 3.0 * 2.0 * math.pi + (0.0 if sx < 0 else math.pi)
            gx = px + 0.34 * math.cos(th)
            gy = 0.42 * math.sin(th)
            gz = 1.12 + u * 3.25
            sp_pts.append(Vector((gx, gy, gz)))
            sp_rads.append(0.072 * (0.86 + 0.24 * math.sin(si * 2.7)))
        bm_add_tube_along_points(bm, sp_pts, radius=sp_rads, segments=5, closed=False, mat_idx=8)
        for si in range(2, 17, 2):
            p = sp_pts[si]
            tan_g = (sp_pts[si + 1] - sp_pts[si - 1]).normalized()
            out_g = Vector((p.x - px, p.y, 0.0)).normalized()
            p_m = p + out_g * 0.055 + tan_g * 0.045
            p_t = p + out_g * 0.095 + tan_g * 0.11
            bm_add_bar(bm, (p.x, p.y, p.z), (p_t.x, p_t.y, p_t.z), width=0.055, thickness=0.042, mat_idx=8)
            if si % 4 == 2:
                bm_add_sphere(bm, (p.x, p.y, p.z + 0.058), 0.054, u_segs=6, v_segs=4, scale=(1.15, 1.05, 0.48), mat_idx=4)
                bm_add_rivet_stud(bm, (p_m.x, p_m.y, p.z - 0.015), 0.024, mat_idx=7)

        # Ornate Wrought-Iron Scrollwork Arm + Glowing Front Lantern Globe greeting visitors at South face!
        arm_y0, arm_y1 = -0.34, -0.82
        bm_add_bar(bm, (px, arm_y0, 3.96), (px, arm_y1, 3.96), width=0.038, thickness=0.038, mat_idx=5)
        bm_add_wrought_iron_scroll(bm, (px, arm_y0, 3.38), (px, arm_y1 + 0.08, 3.96), bulge=(0.0, -0.14, -0.10), radius=0.020, steps=9, s_curve=True, mat_idx=5)
        bm_add_wrought_iron_scroll(bm, (px, arm_y0, 4.18), (px, arm_y1 + 0.14, 3.96), bulge=(0.0, -0.06, 0.08), radius=0.015, steps=7, s_curve=False, mat_idx=5)
        bm_add_storm_lantern(bm, (px, arm_y1, 3.66), scale=1.08, mat_brass=6, mat_bulb=7, mat_iron=5, hanging=True)

        # Inner Pier Shoulder Pendant Lantern hanging on curved wrought-iron scrollwork (x = +-2.52m, z = 3.88m -> well clear of head!)
        in_x0, in_x1 = px - sx * 0.14, px - sx * 0.72
        bm_add_wrought_iron_scroll(
            bm,
            (in_x0, 0.0, 3.74),
            (in_x1, 0.0, 4.28),
            bulge=(sx * -0.14, 0.0, -0.12),
            radius=0.020,
            steps=9,
            s_curve=True,
            mat_idx=5,
        )
        bm_add_cylinder(bm, (in_x1, 0.0, 4.16), 0.012, 0.012, 0.24, segments=6, mat_idx=5)
        bm_add_storm_lantern(bm, (in_x1, 0.0, 3.88), scale=1.04, mat_brass=6, mat_bulb=7, mat_iron=5, hanging=True)

        # Sculpted crimson velvet bow at pier capital
        bm_add_box(bm, (px, -0.44, 4.38), (0.34, 0.10, 0.18), mat_idx=9)
        for st in (-1.0, 1.0):
            bm_add_box(bm, (px + st * 0.08, -0.44, 4.16), (0.09, 0.06, 0.34), rot=(0.0, st * 0.20, 0.0), mat_idx=9)

    # 2. Sweeping Segmented Timber Arch Rib + Ornate Wrought-Iron Spandrel Scrollwork + Heavy Header Tie Beams
    # Clearance height stays >= 4.24m everywhere across the entire 5.78m walkway opening!
    arch_span_half = pier_x - 0.18  # 3.07m
    n_arch_segs = 14
    arch_pts: list[Vector] = []
    for ai in range(n_arch_segs + 1):
        u = ai / n_arch_segs
        ax = -arch_span_half + 2.0 * arch_span_half * u
        az = 4.24 + 0.44 * math.sin(math.pi * u)
        arch_pts.append(Vector((ax, 0.0, az)))
    for ai in range(n_arch_segs):
        p0, p1 = arch_pts[ai], arch_pts[ai + 1]
        for sy in (-0.22, 0.22):
            bm_add_bar(bm, (p0.x, sy, p0.z), (p1.x, sy, p1.z), width=0.14, thickness=0.18, mat_idx=1)
        bm_add_bar(bm, (p0.x, 0.0, p0.z + 0.02), (p1.x, 0.0, p1.z + 0.02), width=0.12, thickness=0.42, mat_idx=0)

    # Heavy horizontal tie-beam entablature above the arch (z = 4.68) + upper roof plate (z = 5.50)
    total_beam_w = (pier_x + 0.72) * 2.0  # 7.94m
    bm_add_box(bm, (0.0, 0.0, 4.70), (total_beam_w, 0.78, 0.20), mat_idx=1)
    bm_add_box(bm, (0.0, 0.0, 5.50), (total_beam_w + 0.16, 0.84, 0.18), mat_idx=1)

    # Wrought-iron filigree scrollwork spandrels filling the corners between arch curve and tie beam!
    for sx in (-1.0, 1.0):
        bm_add_wrought_iron_scroll(
            bm,
            (sx * 2.95, 0.0, 4.26),
            (sx * 1.45, 0.0, 4.62),
            bulge=(0.0, 0.0, 0.12),
            radius=0.018,
            steps=8,
            s_curve=True,
            mat_idx=5,
        )
        for rx_sp, rz_sp, rr_sp in [(2.62, 4.46, 0.12), (2.22, 4.53, 0.10), (1.82, 4.58, 0.08)]:
            r_pts = [
                Vector((sx * rx_sp + rr_sp * math.cos(2.0 * math.pi * k / 8.0), 0.0, rz_sp + rr_sp * math.sin(2.0 * math.pi * k / 8.0)))
                for k in range(8)
            ]
            bm_add_tube_along_points(bm, r_pts, radius=0.014, segments=4, closed=True, mat_idx=5)

    # 3. Carved Dark-Timber Banner Header Framing (housing the double-sided 'WINTERMARKT · 1898' sign at z = 4.78 .. 5.44)
    banner_w = 5.00
    banner_h = 0.76
    banner_cz = 5.10
    bm_add_box(bm, (0.0, 0.0, banner_cz), (banner_w + 0.30, 0.24, banner_h + 0.22), mat_idx=1)
    for sx in (-1.0, 1.0):
        bm_add_box(bm, (sx * 2.95, 0.0, banner_cz), (0.52, 0.16, banner_h), mat_idx=0)
        bm_add_bar(bm, (sx * 2.70, 0.0, banner_cz - 0.34), (sx * 3.20, 0.0, banner_cz + 0.34), width=0.08, thickness=0.20, mat_idx=1)
        bm_add_bar(bm, (sx * 3.20, 0.0, banner_cz - 0.34), (sx * 2.70, 0.0, banner_cz + 0.34), width=0.08, thickness=0.20, mat_idx=1)
        for sz_off in (-banner_h * 0.46, banner_h * 0.46):
            for fy in (-0.14, 0.14):
                bm_add_rivet_stud(bm, (sx * (banner_w * 0.5 + 0.08), fy, banner_cz + sz_off), 0.048, mat_idx=6)

    # Lush Snow-Dusted Evergreen Garland Swags + Crimson Velvet Bows + Warm Micro Bulbs across BOTH sides of the arch!
    for sy_side in (-0.42, 0.42):
        swag_pts: list[Vector] = []
        swag_rads: list[float] = []
        for gi in range(19):
            u = gi / 18.0
            gx = -3.10 + 6.20 * u
            base_z = 4.38 + 0.24 * math.sin(math.pi * u)
            sag = -0.18 * abs(math.sin(math.pi * 3.0 * u))
            swag_pts.append(Vector((gx, sy_side, base_z + sag)))
            swag_rads.append(0.088 * (0.86 + 0.24 * math.sin(gi * 2.5)))
        bm_add_tube_along_points(bm, swag_pts, radius=swag_rads, segments=5, closed=False, mat_idx=8)
        for gi in range(2, 17, 2):
            gp = swag_pts[gi]
            if gi % 4 == 2:
                bm_add_sphere(bm, (gp.x, gp.y, gp.z + 0.068), 0.062, u_segs=6, v_segs=4, scale=(1.25, 0.90, 0.48), mat_idx=4)
            bm_add_rivet_stud(bm, (gp.x, gp.y + (0.065 if sy_side > 0 else -0.065), gp.z - 0.052), 0.028, mat_idx=7)
        bm_add_box(bm, (0.0, sy_side + (-0.06 if sy_side < 0 else 0.06), 4.54), (0.36, 0.12, 0.18), mat_idx=9)
        for st in (-1.0, 1.0):
            bm_add_box(bm, (st * 0.085, sy_side + (-0.06 if sy_side < 0 else 0.06), 4.30), (0.085, 0.06, 0.34), rot=(0.0, st * 0.22, 0.0), mat_idx=9)

    # 4. Pitched Alpine Shingle Gable Roof Cap + Pillowy Overhanging Snow Blankets + Bavarian Scalloped Valance + Icicles
    roof_w = total_beam_w + 0.95  # ~8.9m wide monumental chalet-gate canopy!
    roof_d = 1.72
    roof_h = 0.88
    roof_base_z = 5.56
    hd_r = roof_d * 0.5
    slope_r = math.hypot(hd_r + 0.35, roof_h + 0.10)
    ang_r = math.atan2(roof_h, hd_r)

    for sx in (-1.0, 1.0):
        xg = sx * (total_beam_w * 0.5)
        v0 = bm.verts.new(Vector((xg, -hd_r, roof_base_z)))
        v1 = bm.verts.new(Vector((xg, hd_r, roof_base_z)))
        v2 = bm.verts.new(Vector((xg, 0.0, roof_base_z + roof_h)))
        f = bm.faces.new((v0, v1, v2) if sx > 0 else (v1, v0, v2))
        f.material_index = 0

    for side_s in (-1.0, 1.0):
        cy = side_s * (hd_r * 0.5 + 0.08)
        cz = roof_base_z + roof_h * 0.5
        bm_add_box(bm, (0.0, cy, cz), (roof_w, slope_r, 0.11), rot=(-side_s * ang_r, 0.0, 0.0), mat_idx=3)
        bm_add_snow_blanket_slope(
            bm,
            center=(0.0, cy, cz + 0.105),
            width=roof_w + 0.06,
            slope_len=slope_r + 0.04,
            thickness=0.17,
            rot=(-side_s * ang_r, 0.0, 0.0),
            eave_dir=side_s,
            nx=8,
            ny=3,
            seed=860 + (1 if side_s < 0 else 2),
            mat_idx=4,
        )
        ey = side_s * (hd_r + 0.28)
        ez = roof_base_z - 0.14
        bm_add_scalloped_fascia(
            bm,
            center=(0.0, ey, ez),
            width=roof_w - 0.08,
            board_h=0.22,
            thickness=0.045,
            num_scallops=16,
            mat_idx=0,
        )
        bm_add_icicle_cluster(
            bm,
            (-roof_w * 0.46, ey + side_s * 0.02, ez - 0.135),
            (roof_w * 0.46, ey + side_s * 0.02, ez - 0.135),
            num_clusters=6,
            seed=870 + (1 if side_s < 0 else 2),
            mat_idx=10,
            min_len=0.16,
            max_len=0.38,
            max_rad=0.018,
        )

    # Rounded snow ridge roll sealing the archway peak cleanly (zero dark shingle poke-through!) + carved end finials
    bm_add_cylinder(bm, (0.0, 0.0, roof_base_z + roof_h + 0.185), 0.19, 0.19, roof_w + 0.12, segments=10, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=4)
    arch_fin = [(0.060, 0.0), (0.044, 0.18), (0.068, 0.30), (0.032, 0.48), (0.012, 0.64)]
    for sx in (-1.0, 1.0):
        fx = sx * (roof_w * 0.5 - 0.10)
        bm_add_lathe(bm, arch_fin, center=(fx, 0.0, roof_base_z + roof_h + 0.04), segments=10, mat_idx=1)
        bm_add_sphere(bm, (fx, 0.0, roof_base_z + roof_h + 0.70), 0.056, u_segs=8, v_segs=6, mat_idx=6)

    # Central Illuminated Bethlehem Crest Star + Pine Wreath crowning the Archway Peak!
    bm_add_cylinder(bm, (0.0, 0.0, roof_base_z + roof_h + 0.42), 0.042, 0.028, 0.62, segments=10, mat_idx=6)
    _bm_add_star_3d(bm, (0.0, 0.0, roof_base_z + roof_h + 0.88), outer_r=0.46, inner_r=0.17, depth=0.11, points=8, rot=(0.0, 0.0, 0.0), mat_idx=11)
    _bm_add_star_3d(bm, (0.0, 0.0, roof_base_z + roof_h + 0.88), outer_r=0.40, inner_r=0.15, depth=0.09, points=8, rot=(0.0, 0.0, math.pi * 0.5), mat_idx=6)
    bm_add_sphere(bm, (0.0, 0.0, roof_base_z + roof_h + 0.88), 0.12, u_segs=10, v_segs=8, mat_idx=11)
    # Center pine wreath with crimson bow flanking both faces right below the crest star
    for facing_s, wy in (("-Y", -0.64), ("+Y", 0.64)):
        bm_add_pine_wreath(
            bm,
            center=(0.0, wy, roof_base_z + 0.34),
            radius=0.34,
            tube_r=0.072,
            facing=facing_s,
            seed=890 if facing_s == "-Y" else 891,
            mat_needles=8,
            mat_bow=9,
            mat_gold=6,
            mat_bulb=7,
        )

    create_mesh_object(
        "SouthArchway_Shell",
        bm,
        col,
        materials=[
            mats["Mat_SpruceTimber"],
            mats["Mat_DarkTimber"],
            mats["Mat_StonePlinth"],
            mats["Mat_ShingleRoof"],
            mats["Mat_Snow"],
            mats["Mat_CastIron"],
            mats["Mat_BrushedBrass"],
            mats["Mat_WarmBulb"],
            mats["Mat_FirNeedles"],
            mats["Mat_VelvetRed"],
            mats["Mat_Ice"],
            mats["Mat_StarGlow"],
        ],
        parent=root,
        uv_scale=0.55,
        smooth_angle_deg=38.0,
    )

    # 5. Double-Sided Illuminated Carved Banner Panel ("WINTERMARKT · 1898") with exact [0,1]x[0,1] UVs
    # Reads left-to-right from BOTH South (entering from spawn) and North (exiting market)!
    bm_sign = bmesh.new()
    uv_layer = bm_sign.loops.layers.uv.verify()
    shw = banner_w * 0.5
    shh = banner_h * 0.5
    sht = 0.135  # slightly proud of the 0.24m frame so zero z-fighting!
    z0, z1 = banner_cz - shh, banner_cz + shh

    # Front (South-facing, -Y Blender = +Z Three.js, visible from player spawn (0, 0, 14.5))
    f_bl = bm_sign.verts.new(Vector((-shw, -sht, z0)))
    f_br = bm_sign.verts.new(Vector((shw, -sht, z0)))
    f_tr = bm_sign.verts.new(Vector((shw, -sht, z1)))
    f_tl = bm_sign.verts.new(Vector((-shw, -sht, z1)))
    ff = bm_sign.faces.new((f_bl, f_br, f_tr, f_tl))
    ff.material_index = 0
    apply_face_unit_uv(ff, uv_layer)

    # Rear (North-facing, +Y Blender = -Z Three.js, visible when walking back out of market)
    b_bl = bm_sign.verts.new(Vector((shw, sht, z0)))
    b_br = bm_sign.verts.new(Vector((-shw, sht, z0)))
    b_tr = bm_sign.verts.new(Vector((-shw, sht, z1)))
    b_tl = bm_sign.verts.new(Vector((shw, sht, z1)))
    bf = bm_sign.faces.new((b_bl, b_br, b_tr, b_tl))
    bf.material_index = 0
    apply_face_unit_uv(bf, uv_layer)

    # Closed perimeter edge bevel quads so normals stay strictly outward
    for quad in [
        (f_tl, f_tr, b_tl, b_tr),
        (b_br, b_bl, f_br, f_bl),
        (b_br, f_bl, f_tl, b_tr),
        (f_br, b_bl, b_tl, f_tr),
    ]:
        ef = bm_sign.faces.new(quad)
        ef.material_index = 1
        apply_face_unit_uv(ef, uv_layer)

    create_mesh_object(
        "SouthArchway_Signboard",
        bm_sign,
        col,
        materials=[mats["Mat_Sign_WintermarktArch"], mats["Mat_DarkTimber"]],
        parent=root,
        smooth_angle_deg=None,
        keep_existing_uv=True,
    )

    return [
        {"name": "UCX_ArchPost_L", "tx": arch_tx - pier_x, "tz": arch_tz, "radius": 0.38, "h": 4.4},
        {"name": "UCX_ArchPost_R", "tx": arch_tx + pier_x, "tz": arch_tz, "radius": 0.38, "h": 4.4},
    ]


# =============================================================================
# PART 7: SIMPLIFIED UCX_* COLLIDERS (`Colliders` COLLECTION)
# =============================================================================

def build_colliders(
    stall_colliders: list[dict],
    furniture_meta: dict,
    arch_colliders: list[dict],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> None:
    mat_col = mats["Mat_Collider"]

    # 1. All 6 Stalls + Station Canopy overhead & support posts
    for info in stall_colliders:
        bm = bmesh.new()
        y_center = info.get("y_center", info["h"] * 0.5)
        bm_add_box(bm, (0.0, 0.0, y_center), (info["w"], info["d"], info["h"]), mat_idx=0)
        create_mesh_object(
            info["name"],
            bm,
            col,
            materials=mat_col,
            location=to_blender(info["tx"], 0.0, info["tz"]),
            rotation=(0.0, 0.0, info["yaw"]),
            smooth_angle_deg=None,
        )
        for pi, (px, pz) in enumerate(info.get("posts", [])):
            bm_p = bmesh.new()
            bm_add_cylinder(bm_p, (0.0, 0.0, 1.75), 0.16, 0.16, 3.5, segments=8, mat_idx=0)
            create_mesh_object(
                f"UCX_Station_Canopy_Post_{pi + 1}",
                bm_p,
                col,
                materials=mat_col,
                location=to_blender(px, 0.0, pz),
                smooth_angle_deg=None,
            )

    # 2. Tree Octagonal Planter Fence Collider (`UCX_TreeFence`)
    bm_tf = bmesh.new()
    bm_add_cylinder(bm_tf, (0.0, 0.0, 1.15), 3.65, 3.65, 2.30, segments=8, rot=(0.0, 0.0, math.pi / 8.0), mat_idx=0)
    create_mesh_object("UCX_TreeFence", bm_tf, col, materials=mat_col, location=to_blender(0.0, 0.0, 0.0), smooth_angle_deg=None)

    # 3. 4 Perimeter Town-Square Boundary Wall Colliders
    walls = [
        ("UCX_Perimeter_North", (0.0, 4.0, -26.0), (54.0, 1.5, 8.0)),
        ("UCX_Perimeter_South", (0.0, 4.0, 26.0), (54.0, 1.5, 8.0)),
        ("UCX_Perimeter_West", (-26.0, 4.0, 0.0), (1.5, 54.0, 8.0)),
        ("UCX_Perimeter_East", (26.0, 4.0, 0.0), (1.5, 54.0, 8.0)),
    ]
    for wname, (wx, wy, wz), (sx, sy, sz) in walls:
        bm_w = bmesh.new()
        bm_add_box(bm_w, (0.0, 0.0, 0.0), (sx, sy, sz), mat_idx=0)
        create_mesh_object(wname, bm_w, col, materials=mat_col, location=to_blender(wx, wy, wz), smooth_angle_deg=None)

    # 4. 12 Streetlamp Post Colliders
    for li, (lx, lz) in enumerate(furniture_meta["lamps"]):
        bm_l = bmesh.new()
        bm_add_cylinder(bm_l, (0.0, 0.0, 1.8), 0.24, 0.16, 3.6, segments=8, mat_idx=0)
        create_mesh_object(f"UCX_StreetLamp_{li + 1:02d}", bm_l, col, materials=mat_col, location=to_blender(lx, 0.0, lz), smooth_angle_deg=None)

    # 5. 4 Fire-Basket Colliders + Stall 4 Outdoor Brazier Collider
    for fi, (fx, fz) in enumerate(furniture_meta["fire_baskets"]):
        bm_f = bmesh.new()
        bm_add_cylinder(bm_f, (0.0, 0.0, 0.65), 0.56, 0.56, 1.30, segments=10, mat_idx=0)
        create_mesh_object(f"UCX_FireBasket_{fi + 1}", bm_f, col, materials=mat_col, location=to_blender(fx, 0.0, fz), smooth_angle_deg=None)

    bm_brz = bmesh.new()
    bm_add_cylinder(bm_brz, (0.0, 0.0, 0.65), 0.65, 0.65, 1.30, segments=10, mat_idx=0)
    create_mesh_object(
        "UCX_Brazier_Stall4",
        bm_brz,
        col,
        materials=mat_col,
        location=to_blender(BRAZIER_STALL4_POS[0], 0.0, BRAZIER_STALL4_POS[2]),
        smooth_angle_deg=None,
    )

    # 6. South Plaza Entrance Archway Side-Post Colliders (`UCX_ArchPost_L`, `UCX_ArchPost_R`)
    for ac in arch_colliders:
        bm_ac = bmesh.new()
        bm_add_cylinder(bm_ac, (0.0, 0.0, ac["h"] * 0.5), ac["radius"], ac["radius"], ac["h"], segments=10, mat_idx=0)
        create_mesh_object(
            ac["name"],
            bm_ac,
            col,
            materials=mat_col,
            location=to_blender(ac["tx"], 0.0, ac["tz"]),
            smooth_angle_deg=None,
        )


# =============================================================================
# CYCLES AMBIENT OCCLUSION BAKE FOR PLAZA GROUND CONTACT SHADOWS
# =============================================================================

def bake_plaza_ground_ao(
    ground_obj: bpy.types.Object,
    colliders_col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> None:
    """
    Bake genuine raytraced Cycles CPU Ambient Occlusion onto PlazaGround's UV_AO
    (TEXCOORD_1) so every stall, tree, fence, streetlamp, barrel, and facade casts
    authentic soft grounded contact shadows onto the cobblestone & snow plaza.
    """
    t0 = time.time()
    print(f"[Wintermarkt] Baking Cycles CPU Ambient Occlusion on PlazaGround ({BAKE_RES}px, {AO_SAMPLES} samples)...")

    # Hide Colliders from render so invisible UCX boxes don't occlude the ground
    for obj in colliders_col.objects:
        obj.hide_render = True

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = AO_SAMPLES
    scene.cycles.use_denoising = False
    scene.render.bake.margin = 4
    scene.world.light_settings.distance = 3.5

    mat = mats["Mat_PlazaGround"]
    nt = mat.node_tree

    img_ao = bpy.data.images.new("Tex_PlazaGround_BakedAO", width=BAKE_RES, height=BAKE_RES, alpha=False)
    img_ao.colorspace_settings.name = "Non-Color"

    n_uv_ao = nt.nodes.new("ShaderNodeUVMap")
    n_uv_ao.uv_map = "UV_AO"
    n_ao = nt.nodes.new("ShaderNodeTexImage")
    n_ao.image = img_ao
    nt.links.new(n_uv_ao.outputs["UV"], n_ao.inputs["Vector"])
    nt.nodes.active = n_ao

    ground_obj.data.uv_layers.active = ground_obj.data.uv_layers["UV_AO"]
    bpy.ops.object.select_all(action="DESELECT")
    ground_obj.select_set(True)
    bpy.context.view_layer.objects.active = ground_obj

    bpy.ops.object.bake(type="AO")
    img_ao.pack()

    # Re-link glTF Material Output -> Occlusion to the freshly baked Cycles AO on UV_AO (TEXCOORD_1)
    gltf_out = next((n for n in nt.nodes if n.type == "GROUP" and n.node_tree and n.node_tree.name == "glTF Material Output"), None)
    if gltf_out is not None:
        for link in list(gltf_out.inputs["Occlusion"].links):
            nt.links.remove(link)
        nt.links.new(n_ao.outputs["Color"], gltf_out.inputs["Occlusion"])

    ground_obj.data.uv_layers.active = ground_obj.data.uv_layers["UVMap"]
    print(f"[Wintermarkt] Cycles AO bake complete in {time.time() - t0:.2f}s.")


# =============================================================================
# PART 8: STEAM LOCOMOTIVE & 2 WAGONS (`public/models/steam_train.glb`)
# =============================================================================

def _build_spoked_wheel_bm(
    radius: float,
    flange_side: float,
    num_spokes: int = 12,
    add_crankpin: bool = False,
    crank_side: float = 1.0,
    tire_segs: int = 24,
) -> bmesh.types.BMesh:
    """
    Build a refined museum-grade 3D spoked steam train wheel centered at exact axle origin (0, 0, 0).
    Axle runs along Blender X (= Three.js X). Rolling forward toward +Z Three.js (-Y Blender)
    is pure +rotation.x around this exact pivot!
    Material indices:
      0: Mat_SteelRail (polished tire & inner flange)
      1: Mat_LocoCrimson (inner cast rim, tapered oval spokes, hub & curved crescent counterweight)
      2: Mat_BrushedBrass (6-bolt hubcap & flanged crankpin journal)
    flange_side: -1 if inner flange is at -X (Left wheel at +0.375), +1 if inner flange is at +X (Right wheel at -0.375).
    """
    bm = bmesh.new()
    tire_w = 0.084
    flange_r = radius + 0.026
    r_scale = radius / 0.42

    # Lathe around local Z, then rotate 90° around Y so axis becomes X!
    rot_x = (0.0, math.pi * 0.5, 0.0)
    # 24-segment silky turned outer steel tire & inner flange profile (in (r, axis_pos))
    if flange_side < 0:
        tire_prof = [
            (radius - 0.040, -tire_w * 0.5),
            (flange_r, -tire_w * 0.5),
            (flange_r, -tire_w * 0.5 + 0.017),
            (radius + 0.004, -tire_w * 0.5 + 0.024),
            (radius, tire_w * 0.5),
            (radius - 0.040, tire_w * 0.5),
            (radius - 0.040, -tire_w * 0.5),
        ]
    else:
        tire_prof = [
            (radius - 0.040, -tire_w * 0.5),
            (radius, -tire_w * 0.5),
            (radius + 0.004, tire_w * 0.5 - 0.024),
            (flange_r, tire_w * 0.5 - 0.017),
            (flange_r, tire_w * 0.5),
            (radius - 0.040, tire_w * 0.5),
            (radius - 0.040, -tire_w * 0.5),
        ]
    bm_add_lathe(bm, tire_prof, segments=tire_segs, rot=rot_x, mat_idx=0, cap_bottom=False, cap_top=False)

    # Stepped cast crimson inner wheel rim ring (seats every spoke cleanly with zero gap!)
    rim_out = radius - 0.039
    rim_in = radius - 0.068 * r_scale
    rim_w = tire_w * 0.78
    inner_rim_prof = [
        (rim_in, -rim_w * 0.5),
        (rim_out, -rim_w * 0.5),
        (rim_out, rim_w * 0.5),
        (rim_in, rim_w * 0.5),
        (rim_in, -rim_w * 0.5),
    ]
    bm_add_lathe(bm, inner_rim_prof, segments=tire_segs, rot=rot_x, mat_idx=1, cap_bottom=False, cap_top=False)

    # Stepped cast-crimson central axle hub + polished brass hubcap with 6 bolt bosses
    hub_r = 0.118 * r_scale
    bm_add_cylinder(bm, (0.0, 0.0, 0.0), hub_r, hub_r, tire_w + 0.022, segments=14, rot=rot_x, mat_idx=1)
    bm_add_cylinder(bm, (crank_side * (tire_w * 0.5 + 0.014), 0.0, 0.0), 0.068 * r_scale, 0.056 * r_scale, 0.026, segments=12, rot=rot_x, mat_idx=2)
    bm_add_sphere(bm, (crank_side * (tire_w * 0.5 + 0.028), 0.0, 0.0), 0.028 * r_scale, u_segs=8, v_segs=5, scale=(0.55, 1.0, 1.0), mat_idx=2)
    for bi in range(6):
        ba = bi * (math.pi / 3.0)
        br = 0.044 * r_scale
        bm_add_rivet_stud(bm, (crank_side * (tire_w * 0.5 + 0.025), br * math.cos(ba), br * math.sin(ba)), 0.009 * r_scale, mat_idx=2)

    # Tapered sculpted oval spokes radiating smoothly from filleted hub roots to inner rim
    r_inner_sp = hub_r * 0.85
    r_outer_sp = rim_in + 0.010
    for si in range(num_spokes):
        ang = 2.0 * math.pi * si / num_spokes
        dy, dz = math.cos(ang), math.sin(ang)
        ty, tz = -dz, dy
        sp_rings: list[list[bmesh.types.BMVert]] = []
        for r_pt, wx_s, wt_s in [
            (r_inner_sp, 0.022, 0.019 * r_scale),
            ((r_inner_sp + r_outer_sp) * 0.5, 0.017, 0.013 * r_scale),
            (r_outer_sp, 0.015, 0.011 * r_scale),
        ]:
            ring_s = []
            for k in range(4):
                ka = 2.0 * math.pi * k / 4.0
                px = math.cos(ka) * wx_s
                pt_off = math.sin(ka) * wt_s
                ring_s.append(bm.verts.new(Vector((px, r_pt * dy + pt_off * ty, r_pt * dz + pt_off * tz))))
            sp_rings.append(ring_s)
        for j in range(2):
            r0, r1 = sp_rings[j], sp_rings[j + 1]
            for k in range(4):
                nk = (k + 1) % 4
                f = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
                f.material_index = 1
        for cap_r in (list(reversed(sp_rings[0])), sp_rings[-1]):
            fc = bm.faces.new(cap_r)
            fc.material_index = 1

    # Smooth continuous curved crescent counterweight opposite crankpin + crankpin boss at exact CRANK_RADIUS (0.20m)
    if add_crankpin:
        cw_segs = 10
        cw_a0, cw_a1 = math.pi * 0.5 - 0.84, math.pi * 0.5 + 0.84
        cw_hw = 0.030
        cw_rings: list[list[bmesh.types.BMVert]] = []
        for ci in range(cw_segs + 1):
            u = ci / cw_segs
            ca = cw_a0 + (cw_a1 - cw_a0) * u
            # Crescent smoothly thickens toward middle (pi/2) and tapers neatly into rim at ends!
            r_in_cw = rim_in - 0.135 * (math.sin(math.pi * u) ** 0.72)
            r_out_cw = rim_in + 0.012
            cy_i, cz_i = r_in_cw * math.cos(ca), r_in_cw * math.sin(ca)
            cy_o, cz_o = r_out_cw * math.cos(ca), r_out_cw * math.sin(ca)
            cw_rings.append([
                bm.verts.new(Vector((-cw_hw, cy_i, cz_i))),
                bm.verts.new(Vector((cw_hw, cy_i, cz_i))),
                bm.verts.new(Vector((cw_hw, cy_o, cz_o))),
                bm.verts.new(Vector((-cw_hw, cy_o, cz_o))),
            ])
        for ci in range(cw_segs):
            r0, r1 = cw_rings[ci], cw_rings[ci + 1]
            for k in range(4):
                nk = (k + 1) % 4
                fc = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
                fc.material_index = 1
        for cap_c in (list(reversed(cw_rings[0])), cw_rings[-1]):
            f = bm.faces.new(cap_c)
            f.material_index = 1

        # Forged crankpin boss, stepped bridge to hub, flanged brass crankpin journal & nut at exact CRANK_RADIUS (0.20m)
        bm_add_box(bm, (0.0, 0.0, -CRANK_RADIUS * 0.52), (tire_w * 0.86, 0.088, CRANK_RADIUS * 0.92), mat_idx=1, bevel=0.008)
        bm_add_cylinder(bm, (crank_side * 0.030, 0.0, -CRANK_RADIUS), 0.056, 0.050, 0.068, segments=14, rot=rot_x, mat_idx=1)
        bm_add_cylinder(bm, (crank_side * 0.072, 0.0, -CRANK_RADIUS), 0.028, 0.028, 0.058, segments=14, rot=rot_x, mat_idx=2)
        bm_add_cylinder(bm, (crank_side * 0.102, 0.0, -CRANK_RADIUS), 0.036, 0.034, 0.016, segments=6, rot=rot_x, mat_idx=2)

    return bm


def build_steam_train_scene(tex_cache: dict[str, tuple]) -> None:
    """
    Build public/models/steam_train.glb rooted at SteamTrainRoot facing Three.js +Z (Blender -Y).
    Local y = 0.0 is the exact railhead contact plane so placing SteamTrainRoot at any point on
    track_spline.json (where y = 0.16) seats all wheel treads dead-on the steel rails!
    """
    reset_scene()
    mats = create_train_materials(tex_cache)
    col = get_collection("SteamTrain")

    def _add_spring_buffer(
        bm: bmesh.types.BMesh,
        bx: float,
        by_beam: float,
        bz: float,
        s_dir: float,
        scale: float,
        mat_iron: int,
        mat_steel: int,
        mat_brass: int,
    ) -> None:
        """Lathed European narrow-gauge turned steel spring buffer with coil sleeve & dished face."""
        # Rotate +Z lathe axis to -Y (forward, s_dir < 0) via +pi/2 around X, or +Y (rear, s_dir > 0) via -pi/2 around X!
        rot_y = (-math.pi * 0.5, 0.0, 0.0) if s_dir > 0 else (math.pi * 0.5, 0.0, 0.0)
        # Mounting flange + stepped cast-iron buffer housing
        housing_prof = [
            (0.088 * scale, 0.04 * scale),
            (0.082 * scale, 0.075 * scale),
            (0.068 * scale, 0.085 * scale),
            (0.056 * scale, 0.175 * scale),
            (0.044 * scale, 0.185 * scale),
        ]
        bm_add_lathe(bm, housing_prof, center=(bx, by_beam, bz), segments=14, rot=rot_y, mat_idx=mat_iron)
        # Brass collar ring + visible ribbed steel spring plunger
        bm_add_cylinder(bm, (bx, by_beam + s_dir * 0.185 * scale, bz), 0.050 * scale, 0.050 * scale, 0.022 * scale, segments=14, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=mat_brass)
        for ci in range(3):
            bm_add_cylinder(bm, (bx, by_beam + s_dir * (0.205 + ci * 0.020) * scale, bz), 0.042 * scale, 0.042 * scale, 0.011 * scale, segments=12, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=mat_steel)
        # Gleaming turned dished steel buffer contact plate
        head_prof = [
            (0.036 * scale, 0.245 * scale),
            (0.106 * scale, 0.258 * scale),
            (0.108 * scale, 0.278 * scale),
            (0.084 * scale, 0.292 * scale),
            (0.008 * scale, 0.298 * scale),
        ]
        bm_add_lathe(bm, head_prof, center=(bx, by_beam, bz), segments=16, rot=rot_y, mat_idx=mat_steel)

    def _add_coupling_hook(bm: bmesh.types.BMesh, by_beam: float, bz: float, s_dir: float, mat_iron: int) -> None:
        """Forged drawbar coupling hook + hanging 3-link wrought-iron chain."""
        bm_add_box(bm, (0.0, by_beam + s_dir * 0.14, bz - 0.02), (0.065, 0.20, 0.085), mat_idx=mat_iron)
        # Hanging curved chain loop below drawbar hook
        ch_pts = [
            Vector((0.0, by_beam + s_dir * 0.21, bz - 0.04)),
            Vector((0.0, by_beam + s_dir * 0.24, bz - 0.12)),
            Vector((0.0, by_beam + s_dir * 0.21, bz - 0.20)),
            Vector((0.0, by_beam + s_dir * 0.15, bz - 0.18)),
        ]
        bm_add_tube_along_points(bm, ch_pts, radius=0.014, segments=5, closed=False, mat_idx=mat_iron)

    # Root empty at origin facing Three.js +Z (Blender -Y)
    train_root = create_empty("SteamTrainRoot", Vector((0.0, 0.0, 0.0)), col, display_size=0.6)

    # =========================================================================
    # 1. LOCOMOTIVE (0-4-0T Vintage 1898 Holiday Tank Engine) at (0, 0, 0)
    # =========================================================================
    loco_root = create_empty("Locomotive", Vector((0.0, 0.0, 0.0)), col, parent=train_root, display_size=0.45)

    bm_loco = bmesh.new()
    uv_loco = bm_loco.loops.layers.uv.verify()
    # Material indices for Locomotive body:
    # 0: Mat_LocoBoiler (deep Brunswick green riveted steel)
    # 1: Mat_CastIron (frame, smokebox, smokestack, cylinders, cowcatcher)
    # 2: Mat_BrushedBrass (bands, steam dome, headlamp, safety valves, whistle, handrails, bell)
    # 3: Mat_LocoCrimson (buffer beams, cab trim, pinstripes)
    # 4: Mat_Embers (heaped glowing firebox ember bed)
    # 5: Mat_WarmBulb (headlamp glowing lens, cab lamp, gauge light, wreath pips)
    # 6: Mat_SpruceTimber (cab footplate decking)
    # 7: Mat_FirNeedles (holiday pine wreath on smokebox front)
    # 8: Mat_SteelRail (piston slide bars & turned spring buffers)
    # 9: Mat_GlassBauble_Gold (wreath gold ornaments)
    # 10: Mat_VelvetRed (sculpted crimson velvet wreath bow)
    # 11: Mat_Coal (dark faceted anthracite coal chunks heaped in firebox)

    # Main riveted cast-iron chassis frame plates & running boards + brass edge trim
    bm_add_box(bm_loco, (0.0, 0.0, 0.56), (0.64, 3.25, 0.34), mat_idx=1)
    bm_add_box(bm_loco, (0.0, 0.0, 0.80), (1.42, 3.38, 0.08), mat_idx=1)
    for sx in (-0.72, 0.72):
        bm_add_box(bm_loco, (sx, 0.0, 0.80), (0.02, 3.36, 0.045), mat_idx=3)
    bm_add_box(bm_loco, (0.0, 0.86, 0.85), (1.36, 1.38, 0.05), mat_idx=6)  # wooden cab floor

    # Front & Rear Crimson Buffer Beams + Corner Rivet Gussets + Twin Turned Steel Spring Buffers + Coupling Chains
    for by_beam, s_dir in [(-1.68, -1.0), (1.68, 1.0)]:
        bm_add_box(bm_loco, (0.0, by_beam, 0.62), (1.48, 0.14, 0.31), mat_idx=3, bevel=0.012)
        bm_add_box(bm_loco, (0.0, by_beam + s_dir * 0.065, 0.755), (1.48, 0.025, 0.035), mat_idx=2)  # brass top trim bar
        for sx in (-0.64, 0.64):
            for sz_r in (0.52, 0.70):
                bm_add_rivet_stud(bm_loco, (sx, by_beam + s_dir * 0.075, sz_r), 0.018, mat_idx=1)
        for bx in (-0.42, 0.42):
            _add_spring_buffer(bm_loco, bx, by_beam, 0.62, s_dir, 1.0, mat_iron=1, mat_steel=8, mat_brass=2)
        _add_coupling_hook(bm_loco, by_beam, 0.62, s_dir, mat_iron=1)

    # Twin Lower Framed Brass Marker Headlamps perched on Front Buffer Beam Corners!
    for sx in (-1.0, 1.0):
        mx = sx * 0.58
        my = -1.68
        bm_add_cylinder(bm_loco, (mx, my, 0.80), 0.032, 0.024, 0.08, segments=8, mat_idx=1)
        bm_add_box(bm_loco, (mx, my, 0.92), (0.13, 0.13, 0.16), mat_idx=2, bevel=0.012)
        bm_add_lathe(bm_loco, [(0.052, 1.00), (0.036, 1.04), (0.048, 1.07), (0.012, 1.10)], center=(mx, my, 0.0), segments=10, mat_idx=2)
        bm_add_cylinder(bm_loco, (mx, my - 0.072, 0.92), 0.058, 0.054, 0.032, segments=14, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        bm_add_sphere(bm_loco, (mx, my - 0.085, 0.92), 0.046, u_segs=10, v_segs=6, scale=(1.0, 0.35, 1.0), mat_idx=5)

    # Refined Slatted Forged-Iron Cowcatcher (Pilot) with Steel Nose Shoe, 11 Angled Slats & Mid-Rib Brace!
    p_top_l = (-0.62, -1.72, 0.45)
    p_top_r = (0.62, -1.72, 0.45)
    p_top_c = (0.0, -1.78, 0.45)
    p_bot_l = (-0.65, -1.72, 0.09)
    p_bot_r = (0.65, -1.72, 0.09)
    p_bot_nose = (0.0, -2.18, 0.09)
    bm_add_bar(bm_loco, p_top_l, p_top_r, width=0.078, thickness=0.078, mat_idx=1)
    bm_add_bar(bm_loco, p_bot_l, p_bot_nose, width=0.068, thickness=0.068, mat_idx=1)
    bm_add_bar(bm_loco, p_bot_r, p_bot_nose, width=0.068, thickness=0.068, mat_idx=1)
    bm_add_bar(bm_loco, p_bot_l, p_bot_r, width=0.055, thickness=0.055, mat_idx=1)
    bm_add_bar(bm_loco, p_top_c, p_bot_nose, width=0.058, thickness=0.058, mat_idx=1)
    # Polished steel pilot nose guard shoe & mid-height V stiffening rib bar
    bm_add_box(bm_loco, (0.0, -2.18, 0.115), (0.09, 0.10, 0.07), rot=(0.0, 0.0, math.pi * 0.25), mat_idx=8)
    bm_add_bar(bm_loco, (-0.62, -1.74, 0.26), (0.0, -1.98, 0.26), width=0.034, thickness=0.034, mat_idx=1)
    bm_add_bar(bm_loco, (0.62, -1.74, 0.26), (0.0, -1.98, 0.26), width=0.034, thickness=0.034, mat_idx=1)
    for si in range(1, 7):
        u = si / 6.0
        for s_x in (-1.0, 1.0):
            top_p = (s_x * u * 0.60, -1.72 - (1.0 - u) * 0.06, 0.45)
            bot_p = (s_x * u * 0.64, -2.18 + u * 0.46, 0.09)
            bm_add_bar(bm_loco, top_p, bot_p, width=0.032, thickness=0.032, mat_idx=1)

    # Cylindrical Boiler Barrel (r=0.45m, 24 segs, center z=1.32m, Blender y from -1.02 to +0.28)
    bm_add_cylinder(bm_loco, (0.0, -0.36, 1.32), 0.45, 0.45, 1.32, segments=24, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=0)
    # Longitudinal riveted brass crown lagging seam strip along top of boiler
    bm_add_box(bm_loco, (0.0, -0.36, 1.77), (0.042, 1.28, 0.018), mat_idx=2)
    # 5 Double-Beveled Raised Antique-Brass Boiler Lagging Bands + Circumferential Rivet Rings!
    for band_y in (-0.98, -0.68, -0.38, -0.08, 0.22):
        bm_add_cylinder(bm_loco, (0.0, band_y, 1.32), 0.465, 0.465, 0.050, segments=24, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        bm_add_cylinder(bm_loco, (0.0, band_y, 1.32), 0.474, 0.474, 0.020, segments=24, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        for rvi in range(12):
            ra = -0.25 + (math.pi + 0.50) * (rvi / 11.0)
            bm_add_rivet_stud(bm_loco, (0.475 * math.cos(ra), band_y, 1.32 + 0.475 * math.sin(ra)), 0.011, mat_idx=2)

    # Brass Boiler Handrails + Turned Brass Stanchion Knobs + Curved Copper/Brass Feedwater Pipes along both sides
    for sx in (-1.0, 1.0):
        bm_add_cylinder(bm_loco, (sx * 0.505, -0.45, 1.50), 0.016, 0.016, 1.66, segments=8, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        for st_y in (-1.24, -0.82, -0.38, 0.06, 0.24):
            bm_add_bar(bm_loco, (sx * 0.41, st_y, 1.46), (sx * 0.505, st_y, 1.50), width=0.022, thickness=0.022, mat_idx=2)
            bm_add_rivet_stud(bm_loco, (sx * 0.505, st_y, 1.50), 0.026, mat_idx=2)
        # External curved brass injector steam delivery pipe hugging the boiler flank
        pipe_pts = [
            Vector((sx * 0.43, 0.26, 1.56)),
            Vector((sx * 0.495, 0.05, 1.58)),
            Vector((sx * 0.495, -0.78, 1.58)),
            Vector((sx * 0.44, -0.96, 1.44)),
        ]
        bm_add_tube_along_points(bm_loco, pipe_pts, radius=0.015, segments=6, closed=False, mat_idx=2)

    # Side Saddle Water Tanks (classic 0-4-0T Tank Engine silhouette with riveted trim, brass filler hatches & builder plates!)
    for sx in (-0.56, 0.56):
        s_out = 1.0 if sx > 0 else -1.0
        bm_add_box(bm_loco, (sx, -0.26, 1.18), (0.28, 1.24, 0.66), mat_idx=0, bevel=0.025)
        # Recessed crimson livery side panel framed by upper/lower brass pinstripe rails & corner rivets
        bm_add_box(bm_loco, (sx + s_out * 0.142, -0.26, 1.18), (0.015, 1.12, 0.48), mat_idx=3)
        for pz_trim in (0.93, 1.43):
            bm_add_box(bm_loco, (sx + s_out * 0.148, -0.26, pz_trim), (0.016, 1.15, 0.024), mat_idx=2)
        for ry_t in (-0.82, -0.44, -0.06, 0.30):
            bm_add_rivet_stud(bm_loco, (sx + s_out * 0.146, ry_t, 1.47), 0.011, mat_idx=2)
            bm_add_rivet_stud(bm_loco, (sx + s_out * 0.146, ry_t, 0.89), 0.011, mat_idx=2)
        # Stepped beveled antique-brass works builder plate centered on tank flank
        bm_add_box(bm_loco, (sx + s_out * 0.153, -0.26, 1.18), (0.018, 0.64, 0.18), mat_idx=2, bevel=0.008)
        bm_add_box(bm_loco, (sx + s_out * 0.160, -0.26, 1.18), (0.012, 0.54, 0.11), mat_idx=3)
        bm_add_box(bm_loco, (sx + s_out * 0.165, -0.26, 1.18), (0.010, 0.42, 0.045), mat_idx=2)
        # Molded top coping rail & brass water-filler hatch with locking T-handle + water balance pipe
        bm_add_box(bm_loco, (sx, -0.26, 1.52), (0.30, 1.26, 0.028), mat_idx=2)
        bm_add_cylinder(bm_loco, (sx, -0.62, 1.56), 0.090, 0.078, 0.06, segments=14, mat_idx=2)
        bm_add_box(bm_loco, (sx, -0.62, 1.60), (0.12, 0.022, 0.022), mat_idx=1)

    # Dark Forged-Iron Smokebox at Front (Blender y in [-1.46, -1.00]) + Saddle Cradle + Rivet Rings + Domed Door
    bm_add_cylinder(bm_loco, (0.0, -1.23, 1.32), 0.468, 0.468, 0.48, segments=24, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=1)
    bm_add_box(bm_loco, (0.0, -1.22, 0.90), (0.76, 0.44, 0.34), mat_idx=1)
    for sm_y in (-1.01, -1.44):
        bm_add_cylinder(bm_loco, (0.0, sm_y, 1.32), 0.476, 0.476, 0.028, segments=24, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2 if sm_y == -1.01 else 1)
        for rvi in range(16):
            ra = 2.0 * math.pi * rvi / 16.0
            bm_add_rivet_stud(bm_loco, (0.480 * math.cos(ra), sm_y, 1.32 + 0.480 * math.sin(ra)), 0.013, mat_idx=2)
    bm_add_sphere(bm_loco, (0.0, -1.46, 1.32), 0.43, u_segs=22, v_segs=10, scale=(1.0, 0.28, 1.0), mat_idx=1)
    bm_add_cylinder(bm_loco, (0.0, -1.59, 1.32), 0.064, 0.064, 0.045, segments=14, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
    bm_add_box(bm_loco, (0.0, -1.615, 1.32), (0.24, 0.03, 0.03), rot=(0.0, 0.45, 0.0), mat_idx=2)
    bm_add_box(bm_loco, (0.0, -1.615, 1.32), (0.20, 0.03, 0.028), rot=(0.0, -0.55, 0.0), mat_idx=2)
    for hz in (1.16, 1.48):
        bm_add_box(bm_loco, (0.24, -1.52, hz), (0.36, 0.035, 0.042), mat_idx=1)

    # Lush Festive Evergreen Pine Wreath with Sculpted Crimson Velvet Bow on Front Smokebox Door!
    bm_add_pine_wreath(
        bm_loco,
        center=(0.0, -1.56, 1.28),
        radius=0.28,
        tube_r=0.062,
        facing="-Y",
        seed=1898,
        mat_needles=7,
        mat_bow=10,
        mat_gold=9,
        mat_bulb=5,
    )

    # Classic 1898 Crowned Flared Smokestack rising at Blender y = -1.24 (Three.js z = +1.24)
    stack_prof = [
        (0.245, 1.71), (0.215, 1.77), (0.162, 1.84), (0.136, 2.22),
        (0.195, 2.45), (0.242, 2.53), (0.232, 2.58), (0.185, 2.59), (0.132, 2.46),
    ]
    bm_add_lathe(bm_loco, stack_prof, center=(0.0, -1.24, 0.0), segments=20, mat_idx=1, cap_top=False)
    bm_add_cylinder(bm_loco, (0.0, -1.24, 2.555), 0.238, 0.244, 0.060, segments=20, mat_idx=2, cap_ends=False)
    bm_add_cylinder(bm_loco, (0.0, -1.24, 2.02), 0.152, 0.152, 0.036, segments=18, mat_idx=2, cap_ends=False)

    # Sculpted Baroque Brass Locomotive Bell in Ornate Cast-Iron Harp Yoke Cradle + Clapper & Pull-Arm!
    bm_add_cylinder(bm_loco, (0.0, -0.88, 1.74), 0.145, 0.125, 0.045, segments=14, mat_idx=1)  # cast mounting base
    for sx in (-1.0, 1.0):
        # Swept cast-iron harp yoke stanchions rising beside the brass bell
        yoke_pts = [
            Vector((sx * 0.115, -0.88, 1.75)),
            Vector((sx * 0.135, -0.88, 1.86)),
            Vector((sx * 0.118, -0.88, 2.00)),
        ]
        bm_add_tube_along_points(bm_loco, yoke_pts, radius=[0.020, 0.017, 0.015], segments=7, closed=False, mat_idx=1)
        bm_add_sphere(bm_loco, (sx * 0.118, -0.88, 2.015), 0.024, u_segs=6, v_segs=5, mat_idx=2)
    bm_add_cylinder(bm_loco, (0.0, -0.88, 2.00), 0.018, 0.018, 0.26, segments=10, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=1)
    # Swinging half-wheel bell-pull lever on right side of yoke + brass bell cord back toward cab
    bm_add_cylinder(bm_loco, (0.142, -0.88, 2.00), 0.075, 0.075, 0.016, segments=12, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=2)
    bm_add_bar(bm_loco, (0.142, -0.88, 2.06), (0.142, 0.28, 2.26), width=0.010, thickness=0.010, mat_idx=2)
    loco_bell_prof = [
        (0.112, 1.78), (0.106, 1.80), (0.088, 1.83), (0.068, 1.89),
        (0.056, 1.95), (0.032, 1.98), (0.018, 2.00),
    ]
    bm_add_lathe(bm_loco, loco_bell_prof, center=(0.0, -0.88, 0.0), segments=18, mat_idx=2, cap_bottom=False)
    bm_add_sphere(bm_loco, (0.0, -0.88, 1.79), 0.026, u_segs=8, v_segs=6, mat_idx=2)  # internal brass clapper ball

    # Twin Matched Sculpted Antique-Brass Domes (Forward Grand Steam Dome + Aft Brass Sand Dome with Delivery Pipes!)
    # 1) Forward Grand Fluted Brass Steam Dome (y = -0.50) + Rivet Base Flange
    dome_prof = [
        (0.280, 1.70), (0.268, 1.74), (0.232, 1.79), (0.215, 1.86), (0.210, 2.13),
        (0.228, 2.17), (0.192, 2.26), (0.122, 2.33), (0.038, 2.36), (0.052, 2.39), (0.008, 2.44),
    ]
    bm_add_lathe(bm_loco, dome_prof, center=(0.0, -0.50, 0.0), segments=18, mat_idx=2)
    for rvi in range(12):
        ra = 2.0 * math.pi * rvi / 12.0
        bm_add_rivet_stud(bm_loco, (0.265 * math.cos(ra), -0.50 + 0.265 * math.sin(ra), 1.745), 0.012, mat_idx=2)

    # Twin Brass Ramsbottom Safety Valves between the twin domes (y = -0.22)
    bm_add_cylinder(bm_loco, (0.0, -0.22, 1.76), 0.135, 0.115, 0.10, segments=14, mat_idx=2)
    for svx in (-0.066, 0.066):
        sv_prof = [(0.042, 1.80), (0.034, 1.86), (0.032, 2.08), (0.046, 2.12), (0.036, 2.16), (0.018, 2.19)]
        bm_add_lathe(bm_loco, sv_prof, center=(svx, -0.22, 0.0), segments=12, mat_idx=2)
    bm_add_box(bm_loco, (0.0, -0.22, 2.20), (0.22, 0.026, 0.026), mat_idx=2)
    for spz in range(5):
        bm_add_cylinder(bm_loco, (0.0, -0.22, 1.86 + spz * 0.058), 0.026, 0.026, 0.020, segments=10, mat_idx=8)

    # 2) Matching Sculpted Antique-Brass Sand Dome (y = +0.06) + Hinged Filler Cap + Twin Curved Sand Delivery Pipes!
    sand_dome_prof = [
        (0.245, 1.70), (0.232, 1.74), (0.198, 1.79), (0.192, 2.02),
        (0.208, 2.06), (0.172, 2.14), (0.118, 2.19), (0.085, 2.22), (0.012, 2.24),
    ]
    bm_add_lathe(bm_loco, sand_dome_prof, center=(0.0, 0.06, 0.0), segments=18, mat_idx=2)
    for sx in (-1.0, 1.0):
        # Twin slender brass sandbox delivery pipes sweeping down boiler flank toward front driving wheels!
        sp_pts = [
            Vector((sx * 0.19, 0.06, 1.80)),
            Vector((sx * 0.44, 0.02, 1.62)),
            Vector((sx * 0.47, -0.26, 1.10)),
            Vector((sx * 0.40, -0.44, 0.56)),
        ]
        bm_add_tube_along_points(bm_loco, sp_pts, radius=0.013, segments=6, closed=False, mat_idx=2)

    # Sculpted 3-Chime Organ Brass Steam Whistle rising proudly beside cab front!
    wh_pipe = [
        Vector((0.20, -0.02, 1.75)),
        Vector((0.20, 0.14, 1.96)),
        Vector((0.20, 0.28, 2.24)),
        Vector((0.20, 0.30, 2.54)),
    ]
    bm_add_tube_along_points(bm_loco, wh_pipe, radius=0.016, segments=8, closed=False, mat_idx=2)
    bm_add_cylinder(bm_loco, (0.20, 0.30, 2.56), 0.046, 0.042, 0.05, segments=12, mat_idx=2)  # manifold base
    for wx_o, wy_o, wh_h in [(0.0, -0.022, 0.36), (-0.020, 0.016, 0.30), (0.020, 0.016, 0.25)]:
        bm_add_cylinder(bm_loco, (0.20 + wx_o, 0.30 + wy_o, 2.58 + wh_h * 0.5), 0.018, 0.018, wh_h, segments=10, mat_idx=2)
        bm_add_rivet_stud(bm_loco, (0.20 + wx_o, 0.30 + wy_o, 2.58 + wh_h), 0.020, mat_idx=2)
    # Brass whistle pull-lever arm & lanyard rod entering cab roof
    bm_add_bar(bm_loco, (0.20, 0.30, 2.55), (0.20, 0.55, 2.48), width=0.010, thickness=0.010, mat_idx=2)

    # Richly Framed Parabolic Brass Front Headlamp Housing centered dead-on Socket_Headlamp (Blender (0, -1.76, 1.78))
    bm_add_box(bm_loco, (0.0, -1.52, 1.59), (0.30, 0.30, 0.055), mat_idx=1, bevel=0.008)  # mounting shelf
    for sx in (-0.11, 0.11):
        bm_add_wrought_iron_scroll(bm_loco, (sx, -1.46, 1.38), (sx, -1.64, 1.59), bulge=(0.0, -0.07, -0.05), radius=0.015, steps=10, s_curve=False, mat_idx=1)
    # Square framed brass oil-lamp casing + 4 corner brass framing pillars + side bullseye marker lenses + pagoda cowl
    bm_add_box(bm_loco, (0.0, -1.56, 1.78), (0.26, 0.24, 0.30), mat_idx=2, bevel=0.016)
    for sx in (-0.135, 0.135):
        for sy in (-1.44, -1.68):
            bm_add_cylinder(bm_loco, (sx, sy, 1.78), 0.016, 0.016, 0.33, segments=8, mat_idx=2)
        # Side brass marker bullseye bezel & warm amber pip
        bm_add_cylinder(bm_loco, (sx * 1.04, -1.56, 1.78), 0.062, 0.058, 0.024, segments=12, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=2)
        bm_add_sphere(bm_loco, (sx * 1.08, -1.56, 1.78), 0.044, u_segs=8, v_segs=6, scale=(0.4, 1.0, 1.0), mat_idx=5)
    bm_add_lathe(
        bm_loco,
        [(0.100, 1.93), (0.076, 1.98), (0.116, 2.04), (0.074, 2.09), (0.042, 2.13), (0.012, 2.17)],
        center=(0.0, -1.56, 0.0),
        segments=16,
        mat_idx=2,
    )
    # Framed parabolic polished brass reflector bezel + arched top brass sun-visor hood + glowing curved glass lens!
    para_prof = [
        (0.082, 0.0),
        (0.122, 0.055),
        (0.156, 0.115),
        (0.172, 0.155),
        (0.154, 0.155),
        (0.128, 0.095),
    ]
    bm_add_lathe(bm_loco, para_prof, center=(0.0, -1.64, 1.78), segments=24, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2, cap_top=False)
    # Projecting upper brass sun-visor hood shielding the headlamp glass lens
    bm_add_box(bm_loco, (0.0, -1.80, 1.935), (0.24, 0.14, 0.022), rot=(0.22, 0.0, 0.0), mat_idx=2)
    # Recessed glowing curved warm glass reflector lens inside parabolic brass bezel!
    bm_add_sphere(bm_loco, (0.0, -1.75, 1.78), 0.138, u_segs=18, v_segs=10, scale=(1.0, 0.34, 1.0), mat_idx=5)

    # Open Locomotive Cab (Blender y in [+0.24, +1.54]) + Brass Cab Handrails + Engineer Controls + Glowing Open Firebox
    bm_add_box(bm_loco, (0.0, 0.28, 1.66), (1.38, 0.08, 1.56), mat_idx=0)
    for sx in (-0.36, 0.36):
        # Outer stepped brass spectacle-plate porthole ring + dark iron inner recess collar
        bm_add_cylinder(bm_loco, (sx, 0.24, 1.98), 0.192, 0.192, 0.11, segments=18, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        bm_add_cylinder(bm_loco, (sx, 0.255, 1.98), 0.156, 0.156, 0.10, segments=16, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=1)
        # Recessed closed-manifold circular warm frosted cab spectacle glass (Mat_FrostedWindow mat_idx=13 -> guaranteed outward normal!)
        glass_faces = bm_add_cylinder(
            bm_loco,
            (sx, 0.245, 1.98),
            0.146,
            0.146,
            0.095,
            segments=12,
            rot=(math.pi * 0.5, 0.0, 0.0),
            mat_idx=13,
        )
        for gf in glass_faces:
            for lp in gf.loops:
                co = lp.vert.co
                u_gl = 0.5 + ((co.x - sx) / 0.32)
                v_gl = 0.5 + ((co.z - 1.98) / 0.32)
                lp[uv_loco].uv = (max(0.05, min(0.95, u_gl)), max(0.05, min(0.95, v_gl)))
        # Delicate antique-brass vertical & horizontal porthole cross-bar framing the recessed glass
        bm_add_box(bm_loco, (sx, 0.194, 1.98), (0.018, 0.018, 0.29), mat_idx=2)
        bm_add_box(bm_loco, (sx, 0.194, 1.98), (0.29, 0.018, 0.018), mat_idx=2)
        # Projecting brass weather-visor brow hoods over each circular cab spectacle window
        bm_add_box(bm_loco, (sx, 0.16, 2.15), (0.28, 0.11, 0.020), rot=(0.24, 0.0, 0.0), mat_idx=2)
    # Cab waist side panels + arched brass side-window trim + curved brass cab handrails & iron stirrup steps!
    for sx in (-1.0, 1.0):
        px_c = sx * 0.67
        bm_add_box(bm_loco, (px_c, 0.90, 1.24), (0.07, 1.28, 0.72), mat_idx=0)
        bm_add_box(bm_loco, (px_c + sx * 0.04, 0.90, 1.24), (0.015, 1.06, 0.46), mat_idx=3)  # crimson side cab panel
        bm_add_box(bm_loco, (px_c + sx * 0.044, 0.90, 1.49), (0.014, 1.12, 0.022), mat_idx=2)  # upper brass cab pinstripe
        bm_add_box(bm_loco, (px_c, 0.90, 1.62), (0.10, 1.32, 0.052), mat_idx=2)              # brass sill
        bm_add_box(bm_loco, (px_c, 1.50, 1.98), (0.08, 0.08, 0.92), mat_idx=3)
        # Arched upper brass side-cutout trim + corner spandrel gussets framing the open cab side window
        for ay_sp in (0.42, 1.38):
            bm_add_box(bm_loco, (px_c, ay_sp, 2.34), (0.075, 0.22, 0.20), mat_idx=0)
            bm_add_bar(bm_loco, (px_c, ay_sp + (0.10 if ay_sp < 0.9 else -0.10), 2.40), (px_c, ay_sp - (0.08 if ay_sp < 0.9 else -0.08), 2.18), width=0.032, thickness=0.078, mat_idx=2)
        # Overhead horizontal brass side cab grab rail + twin vertical curved brass boarding handrails with stanchions!
        bm_add_cylinder(bm_loco, (sx * 0.73, 0.90, 2.38), 0.014, 0.014, 1.24, segments=8, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        for hy in (0.36, 1.48):
            hr_pts = [
                Vector((sx * 0.69, hy, 0.92)),
                Vector((sx * 0.78, hy, 1.00)),
                Vector((sx * 0.78, hy, 2.24)),
                Vector((sx * 0.69, hy, 2.34)),
            ]
            bm_add_tube_along_points(bm_loco, hr_pts, radius=0.017, segments=8, closed=False, mat_idx=2)
            for st_z in (1.28, 1.88):
                bm_add_bar(bm_loco, (sx * 0.68, hy, st_z), (sx * 0.78, hy, st_z), width=0.018, thickness=0.018, mat_idx=2)
                bm_add_rivet_stud(bm_loco, (sx * 0.78, hy, st_z), 0.022, mat_idx=2)
        # Forged cast-iron cab entry stirrup step hanging beneath running board
        bm_add_box(bm_loco, (sx * 0.70, 1.22, 0.56), (0.03, 0.36, 0.42), mat_idx=1)
        bm_add_box(bm_loco, (sx * 0.72, 1.22, 0.36), (0.14, 0.38, 0.035), mat_idx=1)

    # Curved vaulted cab roof with extended rear shelter overhang + brass rain gutters + roof ventilator hatch + winter snow dusting
    roof_segs = 10
    roof_w = 1.66
    for ri in range(roof_segs):
        u0 = ri / roof_segs - 0.5
        u1 = (ri + 1) / roof_segs - 0.5
        um = (u0 + u1) * 0.5
        seg_w = roof_w / roof_segs
        z_arch = 2.48 + 0.19 * math.cos(um * math.pi)
        tilt = math.atan2(-0.19 * math.pi * math.sin(um * math.pi), roof_w)
        bm_add_box(bm_loco, (um * roof_w, 0.98, z_arch), (seg_w + 0.02, 1.74, 0.06), rot=(0.0, -tilt, 0.0), mat_idx=1)
        if abs(um) < 0.42:
            bm_add_box(bm_loco, (um * roof_w, 0.98, z_arch + 0.048), (seg_w + 0.02, 1.62, 0.045), rot=(0.0, -tilt, 0.0), mat_idx=12, bevel=0.01)
    # Raised riveted brass sliding roof ventilator hatch crowning the cab roof
    bm_add_box(bm_loco, (0.0, 0.94, 2.71), (0.56, 0.58, 0.075), mat_idx=1, bevel=0.012)
    bm_add_box(bm_loco, (0.0, 0.94, 2.755), (0.60, 0.62, 0.025), mat_idx=2)
    for sx in (-0.84, 0.84):
        bm_add_cylinder(bm_loco, (sx, 0.98, 2.47), 0.022, 0.022, 1.76, segments=8, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
    bm_add_cylinder(bm_loco, (0.0, 0.88, 2.54), 0.075, 0.055, 0.07, segments=10, mat_idx=2)
    bm_add_sphere(bm_loco, (0.0, 0.88, 2.47), 0.052, u_segs=8, v_segs=6, mat_idx=5)

    # Open Glowing Firebox Backhead inside Cab (Socket_Firebox at Blender (0, 0.58, 1.08) -> Three.js (0, 1.08, -0.58))
    bm_add_box(bm_loco, (0.0, 0.42, 1.24), (0.78, 0.26, 0.84), mat_idx=1, bevel=0.02)
    bm_add_box(bm_loco, (0.0, 0.55, 1.24), (0.50, 0.06, 0.06), mat_idx=2)
    bm_add_box(bm_loco, (0.0, 0.55, 0.92), (0.50, 0.06, 0.06), mat_idx=2)
    for sx in (-1.0, 1.0):
        bm_add_box(bm_loco, (sx * 0.22, 0.55, 1.08), (0.06, 0.06, 0.34), mat_idx=2)
        bm_add_box(bm_loco, (sx * 0.30, 0.62, 1.08), (0.18, 0.032, 0.28), rot=(0.0, 0.0, sx * 0.62), mat_idx=1)
    # Glowing radiant ember core + 3D heaped bed of glowing coals & half-lit anthracite lumps piled inside firebox!
    bm_add_box(bm_loco, (0.0, 0.52, 1.08), (0.40, 0.08, 0.26), mat_idx=4)
    rng_fb = random.Random(189844)
    for ci in range(20):
        cx = rng_fb.uniform(-0.16, 0.16)
        cz = rng_fb.uniform(0.96, 1.17)
        cy = 0.53 + rng_fb.uniform(0.0, 0.048)
        cs = rng_fb.uniform(0.045, 0.080)
        bm_add_box(
            bm_loco,
            (cx, cy, cz),
            (cs, cs * 0.85, cs * 0.75),
            rot=(rng_fb.uniform(0, 3), rng_fb.uniform(0, 3), rng_fb.uniform(0, 3)),
            mat_idx=4 if (ci % 3 != 0) else 11,
        )
    for gx in (-0.14, -0.07, 0.0, 0.07, 0.14):
        bm_add_box(bm_loco, (gx, 0.585, 1.08), (0.015, 0.018, 0.28), mat_idx=1)
    bm_add_cylinder(bm_loco, (-0.16, 0.56, 1.54), 0.085, 0.085, 0.045, segments=14, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
    bm_add_cylinder(bm_loco, (-0.16, 0.58, 1.54), 0.068, 0.068, 0.02, segments=14, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=5)
    bm_add_cylinder(bm_loco, (0.14, 0.60, 1.52), 0.018, 0.016, 0.34, segments=8, rot=(0.35, -0.25, 0.0), mat_idx=2)
    bm_add_sphere(bm_loco, (0.18, 0.66, 1.67), 0.032, u_segs=8, v_segs=6, mat_idx=2)
    # Brass engineer steam-brake column & copper steam-manifold pipes inside cab
    bm_add_cylinder(bm_loco, (0.44, 0.68, 1.16), 0.032, 0.028, 0.58, segments=10, mat_idx=2)
    bm_add_box(bm_loco, (0.44, 0.72, 1.47), (0.14, 0.035, 0.025), rot=(0.0, 0.0, 0.35), mat_idx=2)

    # Lateral Steam Cylinders, Upper Valve Chests, Live-Steam Pipes, Drain Cocks & Motion Brackets (Blender y = -1.16, z = 0.42, x = +-0.54)
    for sx in (-1.0, 1.0):
        cx = sx * 0.54
        bm_add_cylinder(bm_loco, (cx, -1.16, WHEEL_RADIUS), 0.182, 0.182, 0.52, segments=18, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=1)
        bm_add_cylinder(bm_loco, (cx, -1.42, WHEEL_RADIUS), 0.194, 0.184, 0.055, segments=18, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        bm_add_cylinder(bm_loco, (cx, -0.90, WHEEL_RADIUS), 0.194, 0.184, 0.055, segments=18, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        # Turned brass piston-rod gland stuffing-box collar on rear cylinder cover + flange bolts
        bm_add_cylinder(bm_loco, (cx, -0.84, WHEEL_RADIUS), 0.068, 0.058, 0.075, segments=12, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        for bi in range(6):
            ba = bi * (math.pi / 3.0)
            bm_add_rivet_stud(bm_loco, (cx + 0.16 * math.cos(ba), -1.45, WHEEL_RADIUS + 0.16 * math.sin(ba)), 0.012, mat_idx=2)
        # Upper steam valve chest + bolted brass cover plate + curved live-steam feed pipe from smokebox!
        bm_add_box(bm_loco, (cx * 0.94, -1.16, WHEEL_RADIUS + 0.22), (0.21, 0.42, 0.18), mat_idx=1, bevel=0.01)
        bm_add_box(bm_loco, (cx * 0.94, -1.16, WHEEL_RADIUS + 0.32), (0.23, 0.44, 0.025), mat_idx=2)
        steam_pipe_pts = [
            Vector((sx * 0.34, -1.20, 1.02)),
            Vector((sx * 0.48, -1.18, 0.88)),
            Vector((sx * 0.51, -1.16, WHEEL_RADIUS + 0.30)),
        ]
        bm_add_tube_along_points(bm_loco, steam_pipe_pts, radius=0.036, segments=8, closed=False, mat_idx=1)
        # Twin brass cylinder drain cocks under cylinder belly (aligned over Socket_Cylinder_L/R steam hiss!)
        for dy_cock in (-1.30, -1.02):
            bm_add_cylinder(bm_loco, (cx + sx * 0.08, dy_cock, WHEEL_RADIUS - 0.19), 0.022, 0.014, 0.08, segments=8, mat_idx=2)
        # Parallel polished steel crosshead slide-bars + forged cast-iron motion bracket plate anchoring rear end to frame!
        for sz_off in (-0.065, 0.065):
            bm_add_box(bm_loco, (cx, -0.66, WHEEL_RADIUS + sz_off), (0.032, 0.46, 0.024), mat_idx=8)
        bm_add_box(bm_loco, (sx * 0.44, -0.44, WHEEL_RADIUS + 0.12), (0.28, 0.045, 0.36), mat_idx=1, bevel=0.008)

    # Forged Cast-Iron Driving Wheel Brake Shoes, Hangers & Underframe Brake Rigging Cross-Beams!
    # Hugs the inner-facing tread arc of all 4 driving wheels (r = 0.436m) with crisp clearance to rotating tires!
    half_g = TRACK_GAUGE * 0.5
    for axle_y, shoe_dir in [(-0.72, +1.0), (+0.72, -1.0)]:
        shoe_y_base = axle_y + shoe_dir * (WHEEL_RADIUS + 0.022)
        # Transverse iron brake cross-beam linking left & right brake shoes beneath chassis
        bm_add_cylinder(bm_loco, (0.0, shoe_y_base + shoe_dir * 0.035, WHEEL_RADIUS - 0.02), 0.020, 0.020, TRACK_GAUGE + 0.06, segments=8, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=1)
        for sx in (-1.0, 1.0):
            wx_b = sx * half_g
            # 3-segment curved forged iron brake shoe arc conforming around driving wheel tread
            for seg_a in (-0.30, 0.0, 0.30):
                by_s = axle_y + shoe_dir * (WHEEL_RADIUS + 0.022) * math.cos(seg_a)
                bz_s = WHEEL_RADIUS + (WHEEL_RADIUS + 0.022) * math.sin(seg_a)
                bm_add_box(bm_loco, (wx_b, by_s, bz_s), (0.072, 0.044, 0.115), rot=(-shoe_dir * seg_a, 0.0, 0.0), mat_idx=1, bevel=0.005)
            # Forged vertical brake hanger link up to chassis frame bracket
            bm_add_bar(bm_loco, (wx_b, shoe_y_base + shoe_dir * 0.02, WHEEL_RADIUS), (wx_b, shoe_y_base + shoe_dir * 0.03, 0.68), width=0.028, thickness=0.024, mat_idx=1)
            bm_add_sphere(bm_loco, (wx_b, shoe_y_base + shoe_dir * 0.025, 0.68), 0.022, u_segs=6, v_segs=5, mat_idx=2)
    # Longitudinal underframe brake pull-rod connecting front & rear brake cross-beams
    bm_add_cylinder(bm_loco, (0.0, 0.0, WHEEL_RADIUS - 0.02), 0.016, 0.016, 0.62, segments=8, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=1)

    # Steel Axles connecting L/R wheels
    for ay in (-0.72, 0.72):
        bm_add_cylinder(bm_loco, (0.0, ay, WHEEL_RADIUS), 0.055, 0.055, TRACK_GAUGE + 0.04, segments=12, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=8)

    # Box UVs for all non-window faces of LocomotiveBody (preserve exact [0,1] UVs on frosted cab spectacle windows!)
    for face in bm_loco.faces:
        if face.material_index == 13:
            continue
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in face.loops:
            co = lp.vert.co
            if az >= ax and az >= ay:
                lp[uv_loco].uv = (co.x * 0.8, co.y * 0.8)
            elif ax >= ay and ax >= az:
                lp[uv_loco].uv = (co.y * 0.8, co.z * 0.8)
            else:
                lp[uv_loco].uv = (co.x * 0.8, co.z * 0.8)

    create_mesh_object(
        "LocomotiveBody",
        bm_loco,
        col,
        materials=[
            mats["Mat_LocoBoiler"], mats["Mat_CastIron"], mats["Mat_BrushedBrass"],
            mats["Mat_LocoCrimson"], mats["Mat_Embers"], mats["Mat_WarmBulb"],
            mats["Mat_SpruceTimber"], mats["Mat_FirNeedles"], mats["Mat_SteelRail"],
            mats["Mat_GlassBauble_Gold"], mats["Mat_VelvetRed"], mats["Mat_Coal"],
            mats["Mat_Snow"], mats["Mat_FrostedWindow"],
        ],
        parent=loco_root,
        uv_scale=0.8,
        smooth_angle_deg=36.0,
        keep_existing_uv=True,
    )

    # Locomotive Required Sockets (Exact Three.js Y-up placement!)
    create_empty("Socket_Chimney", to_blender(0.0, 2.60, 1.24), col, parent=loco_root, display_size=0.22)
    create_empty("Socket_Firebox", to_blender(0.0, 1.08, -0.58), col, parent=loco_root, display_size=0.20)
    create_empty("Socket_Headlamp", to_blender(0.0, 1.78, 1.76), col, parent=loco_root, display_size=0.20)
    create_empty("Socket_Cylinder_L", to_blender(0.66, 0.34, 1.16), col, parent=loco_root, display_size=0.18)
    create_empty("Socket_Cylinder_R", to_blender(-0.66, 0.34, 1.16), col, parent=loco_root, display_size=0.18)

    # 4 Spoked Driving Wheels (`Wheel_FL`, `Wheel_FR`, `Wheel_RL`, `Wheel_RR`, radius 0.42m, exact axle pivots!)
    wheel_mats = [mats["Mat_SteelRail"], mats["Mat_LocoCrimson"], mats["Mat_BrushedBrass"]]
    wheel_defs = [
        ("Wheel_FL", (+half_g, WHEEL_RADIUS, +0.72), -1.0, +1.0),
        ("Wheel_FR", (-half_g, WHEEL_RADIUS, +0.72), +1.0, -1.0),
        ("Wheel_RL", (+half_g, WHEEL_RADIUS, -0.72), -1.0, +1.0),
        ("Wheel_RR", (-half_g, WHEEL_RADIUS, -0.72), +1.0, -1.0),
    ]
    for wname, (wx, wy, wz), f_side, c_side in wheel_defs:
        bm_w = _build_spoked_wheel_bm(WHEEL_RADIUS, flange_side=f_side, num_spokes=12, add_crankpin=True, crank_side=c_side)
        create_mesh_object(
            wname,
            bm_w,
            col,
            materials=wheel_mats,
            location=to_blender(wx, wy, wz),
            rotation=(0.0, 0.0, 0.0),
            parent=loco_root,
            smooth_angle_deg=38.0,
        )

    # Articulated Fluted I-Beam Coupling & Piston Rods (`Rod_L`, `Rod_R`, crank radius 0.20m)
    for rname, side_s in [("Rod_L", +1.0), ("Rod_R", -1.0)]:
        bm_rod = bmesh.new()
        bm_add_box(bm_rod, (0.0, 0.0, 0.0), (0.032, 1.54, 0.072), mat_idx=0, bevel=0.006)
        bm_add_box(bm_rod, (side_s * 0.013, 0.0, 0.0), (0.014, 1.24, 0.034), mat_idx=1)  # crimson flute recess
        for by_pin in (-0.72, 0.72):
            bm_add_cylinder(bm_rod, (0.0, by_pin, 0.0), 0.058, 0.058, 0.048, segments=14, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=2)
            # Gleaming brass oil-cup lubricator atop each crankpin big-end bearing!
            bm_add_cylinder(bm_rod, (0.0, by_pin, 0.070), 0.017, 0.020, 0.034, segments=8, mat_idx=2)
        bm_add_box(bm_rod, (side_s * 0.036, -0.94, 0.0), (0.026, 0.48, 0.046), mat_idx=0, bevel=0.004)
        bm_add_box(bm_rod, (side_s * 0.036, -1.16, 0.0), (0.058, 0.13, 0.098), mat_idx=2, bevel=0.006)  # crosshead block
        create_mesh_object(
            rname,
            bm_rod,
            col,
            materials=[mats["Mat_SteelRail"], mats["Mat_LocoCrimson"], mats["Mat_BrushedBrass"]],
            location=to_blender(side_s * (half_g + 0.088), WHEEL_RADIUS, 0.0),
            rotation=(0.0, 0.0, 0.0),
            parent=loco_root,
            smooth_angle_deg=35.0,
        )

    # =========================================================================
    # 2. COAL TENDER coupled behind Locomotive at Three.js (0, 0, -3.10)
    # =========================================================================
    tender_root = create_empty("CoalTender", to_blender(0.0, 0.0, -3.10), col, parent=train_root, display_size=0.4)
    bm_ten = bmesh.new()
    # Tender underframe + crimson buffer beams + turned spring buffers + drawbar coupler
    bm_add_box(bm_ten, (0.0, 0.0, 0.46), (1.32, 2.04, 0.24), mat_idx=1)
    for by_b, sd in [(-1.04, -1.0), (1.04, 1.0)]:
        bm_add_box(bm_ten, (0.0, by_b, 0.50), (1.40, 0.12, 0.26), mat_idx=3, bevel=0.01)
        for bx in (-0.42, 0.42):
            _add_spring_buffer(bm_ten, bx, by_b, 0.50, sd, 0.85, mat_iron=1, mat_steel=5, mat_brass=2)
        _add_coupling_hook(bm_ten, by_b, 0.50, sd, mat_iron=1)
    # Heavy steel drawbar connecting Locomotive rear (+1.68 -> world z=-1.68) to Tender front (world z=-2.06)
    bm_add_box(bm_ten, (0.0, -1.24, 0.54), (0.09, 0.48, 0.06), mat_idx=1)

    # Riveted Brunswick-green Tender Tank Walls with recessed crimson panels, brass pinstripes, coping & rear tail-lamp
    bm_add_box(bm_ten, (0.0, 0.0, 0.96), (1.34, 1.94, 0.78), mat_idx=0, bevel=0.02)
    for sx in (-1.0, 1.0):
        px_t = sx * 0.68
        bm_add_box(bm_ten, (px_t, 0.0, 0.96), (0.02, 1.78, 0.54), mat_idx=3)
        # Upper & lower brass pinstripe trim bars + vertical riveted framing battens + centered brass tender plaque
        for pz_t in (0.68, 1.24):
            bm_add_box(bm_ten, (px_t + sx * 0.008, 0.0, pz_t), (0.016, 1.82, 0.022), mat_idx=2)
        for by_str in (-0.86, 0.0, 0.86):
            bm_add_box(bm_ten, (px_t + sx * 0.006, by_str, 0.96), (0.016, 0.045, 0.68), mat_idx=1)
            for rz_t in (0.74, 0.96, 1.18):
                bm_add_rivet_stud(bm_ten, (px_t + sx * 0.015, by_str, rz_t), 0.010, mat_idx=2)
        bm_add_box(bm_ten, (px_t + sx * 0.012, 0.0, 0.96), (0.016, 0.46, 0.14), mat_idx=2, bevel=0.006)
        bm_add_box(bm_ten, (px_t * 1.03, 0.0, 1.38), (0.10, 2.02, 0.07), rot=(0.0, -0.35 if sx > 0 else 0.35, 0.0), mat_idx=0)
        # Front vertical brass tender boarding rail
        tr_pts = [
            Vector((sx * 0.68, -0.92, 0.66)),
            Vector((sx * 0.74, -0.92, 0.74)),
            Vector((sx * 0.74, -0.92, 1.30)),
            Vector((sx * 0.68, -0.92, 1.36)),
        ]
        bm_add_tube_along_points(bm_ten, tr_pts, radius=0.015, segments=6, closed=False, mat_idx=2)
    bm_add_box(bm_ten, (0.0, 0.98, 1.38), (1.42, 0.10, 0.07), rot=(0.35, 0.0, 0.0), mat_idx=0)
    # Rear tender crimson trim panel, brass water-tank filler hatch behind bunker & framed brass rear tail-lamp!
    bm_add_box(bm_ten, (0.0, 0.975, 0.96), (1.14, 0.02, 0.52), mat_idx=3)
    bm_add_cylinder(bm_ten, (0.0, 0.80, 1.40), 0.13, 0.12, 0.09, segments=12, mat_idx=1)
    bm_add_cylinder(bm_ten, (0.0, 0.80, 1.45), 0.14, 0.14, 0.025, segments=12, mat_idx=2)
    bm_add_box(bm_ten, (0.0, 1.04, 1.18), (0.14, 0.14, 0.18), mat_idx=2, bevel=0.01)
    bm_add_cylinder(bm_ten, (0.0, 1.12, 1.18), 0.055, 0.052, 0.03, segments=12, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
    bm_add_sphere(bm_ten, (0.0, 1.135, 1.18), 0.044, u_segs=8, v_segs=6, scale=(1.0, 0.35, 1.0), mat_idx=6)

    # Glistening Heaped Anthracite Coal Load (mound + 36 faceted individual coal chunks!)
    bm_add_sphere(bm_ten, (0.0, -0.02, 1.34), 0.60, u_segs=14, v_segs=8, scale=(0.94, 1.28, 0.52), mat_idx=4)
    rng_c = random.Random(189809)
    for ci in range(36):
        cx = rng_c.uniform(-0.48, 0.48)
        cy = rng_c.uniform(-0.72, 0.64)
        dome_z = 1.40 + 0.24 * max(0.0, 1.0 - (cx / 0.58) ** 2 - (cy / 0.82) ** 2)
        sz = rng_c.uniform(0.095, 0.185)
        bm_add_box(
            bm_ten,
            (cx, cy, dome_z),
            (sz * rng_c.uniform(0.8, 1.3), sz * rng_c.uniform(0.8, 1.3), sz * rng_c.uniform(0.6, 1.0)),
            rot=(rng_c.uniform(0, 3), rng_c.uniform(0, 3), rng_c.uniform(0, 3)),
            mat_idx=4,
        )
    # Brass-handled coal shovel stuck into the front of the coal heap
    bm_add_cylinder(bm_ten, (0.18, -0.62, 1.72), 0.018, 0.018, 0.72, segments=8, rot=(-0.45, 0.20, 0.0), mat_idx=2)
    bm_add_box(bm_ten, (0.12, -0.78, 1.38), (0.20, 0.025, 0.24), rot=(-0.45, 0.20, 0.0), mat_idx=1)

    # Tender Axles
    for ay in (-0.58, 0.58):
        bm_add_cylinder(bm_ten, (0.0, ay, 0.28), 0.045, 0.045, TRACK_GAUGE + 0.04, segments=10, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=5)

    create_mesh_object(
        "CoalTenderBody",
        bm_ten,
        col,
        materials=[mats["Mat_LocoBoiler"], mats["Mat_CastIron"], mats["Mat_BrushedBrass"], mats["Mat_LocoCrimson"], mats["Mat_Coal"], mats["Mat_SteelRail"], mats["Mat_WarmBulb"]],
        parent=tender_root,
        uv_scale=0.9,
        smooth_angle_deg=35.0,
    )

    # 4 Spoked Tender Wheels (r = 0.28m, axle y = 0.28m)
    for tw_name, (twx, twy, twz), f_side, c_side in [
        ("TenderWheel_FL", (+half_g, 0.28, +0.58), -1.0, +1.0),
        ("TenderWheel_FR", (-half_g, 0.28, +0.58), +1.0, -1.0),
        ("TenderWheel_RL", (+half_g, 0.28, -0.58), -1.0, +1.0),
        ("TenderWheel_RR", (-half_g, 0.28, -0.58), +1.0, -1.0),
    ]:
        bm_tw = _build_spoked_wheel_bm(0.28, flange_side=f_side, num_spokes=8, add_crankpin=False, crank_side=c_side, tire_segs=18)
        create_mesh_object(tw_name, bm_tw, col, materials=wheel_mats, location=to_blender(twx, twy, twz), parent=tender_root, smooth_angle_deg=38.0)

    # =========================================================================
    # 3. PASSENGER CARRIAGE coupled behind CoalTender at Three.js (0, 0, -6.40)
    # =========================================================================
    car_root = create_empty("PassengerCarriage", to_blender(0.0, 0.0, -6.40), col, parent=train_root, display_size=0.45)
    bm_car = bmesh.new()
    uv_car = bm_car.loops.layers.uv.verify()
    # Material indices for PassengerCarriage:
    # 0: Mat_SpruceTimber (warm timber paneling, window frames, deck, benches)
    # 1: Mat_LocoCrimson (wainscoted holiday panels)
    # 2: Mat_BrushedBrass (stanchions, lanterns, handrails, ceiling lamps, trim)
    # 3: Mat_CastIron (chassis, bogies, roof frame, lantern scrollwork)
    # 4: Mat_VelvetRed (cushioned bench seats & festive bows)
    # 5: Mat_WarmBulb (carriage lantern globes, ceiling lamps & garland fairy bulbs)
    # 6: Mat_FirNeedles (evergreen garland swags)
    # 7: Mat_Snow (snow-dusted arched carriage roof & clerestory monitor)
    # 8: Mat_SteelRail (turned spring buffers, axles)
    # 9: Mat_GiftWrap_Red
    # 10: Mat_GiftWrap_Green
    # 11: Mat_GiftWrap_Blue
    # 12: Mat_GiftWrap_Gold (ribbons, sculpted multi-loop bows & gold baubles)
    # 13: Mat_FrostedWindow (warm glowing recessed coach & clerestory window panes with exact unit UV!)

    def _add_car_window_x(x_plane: float, sign_out: float, cy: float, cz: float, wy: float, wz: float, mat_win: int = 13) -> None:
        """Warm timber-framed glowing coach window on a side wall (facing +X or -X) with recessed glazing & brass sill."""
        hwy, hwz = wy * 0.5, wz * 0.5
        # Outer warm timber casing frame + projecting brass sill ledge + center wooden mullion cross
        bm_add_box(bm_car, (x_plane, cy, cz + hwz + 0.032), (0.095, wy + 0.10, 0.064), mat_idx=0)
        bm_add_box(bm_car, (x_plane + sign_out * 0.015, cy, cz - hwz - 0.028), (0.115, wy + 0.12, 0.052), mat_idx=2)
        for sy_j in (-1.0, 1.0):
            bm_add_box(bm_car, (x_plane, cy + sy_j * (hwy + 0.032), cz), (0.095, 0.064, wz + 0.02), mat_idx=0)
        bm_add_box(bm_car, (x_plane + sign_out * 0.020, cy, cz), (0.028, 0.028, wz), mat_idx=0)
        bm_add_box(bm_car, (x_plane + sign_out * 0.020, cy, cz + hwz * 0.22), (0.028, wy, 0.026), mat_idx=0)
        # Double-sided recessed warm glowing glass quads (outward & inward so interior glows warmly too!)
        for sd, x_g in ((sign_out, x_plane + sign_out * 0.012), (-sign_out, x_plane - sign_out * 0.012)):
            if sd > 0:
                verts_w = [
                    bm_car.verts.new(Vector((x_g, cy - hwy, cz - hwz))),
                    bm_car.verts.new(Vector((x_g, cy + hwy, cz - hwz))),
                    bm_car.verts.new(Vector((x_g, cy + hwy, cz + hwz))),
                    bm_car.verts.new(Vector((x_g, cy - hwy, cz + hwz))),
                ]
            else:
                verts_w = [
                    bm_car.verts.new(Vector((x_g, cy + hwy, cz - hwz))),
                    bm_car.verts.new(Vector((x_g, cy - hwy, cz - hwz))),
                    bm_car.verts.new(Vector((x_g, cy - hwy, cz + hwz))),
                    bm_car.verts.new(Vector((x_g, cy + hwy, cz + hwz))),
                ]
            fw = bm_car.faces.new(verts_w)
            fw.material_index = mat_win
            apply_face_unit_uv(fw, uv_car)

    def _add_car_window_y(y_plane: float, sign_out: float, cx: float, cz: float, wx: float, wz: float, mat_win: int = 13) -> None:
        """Warm timber-framed glowing coach window on front/rear end bulkhead (facing -Y or +Y)."""
        hwx, hwz = wx * 0.5, wz * 0.5
        bm_add_box(bm_car, (cx, y_plane, cz + hwz + 0.032), (wx + 0.10, 0.095, 0.064), mat_idx=0)
        bm_add_box(bm_car, (cx, y_plane + sign_out * 0.015, cz - hwz - 0.028), (wx + 0.12, 0.115, 0.052), mat_idx=2)
        for sx_j in (-1.0, 1.0):
            bm_add_box(bm_car, (cx + sx_j * (hwx + 0.032), y_plane, cz), (0.064, 0.095, wz + 0.02), mat_idx=0)
        bm_add_box(bm_car, (cx, y_plane + sign_out * 0.020, cz + hwz * 0.22), (wx, 0.028, 0.026), mat_idx=0)
        for sd, y_g in ((sign_out, y_plane + sign_out * 0.012), (-sign_out, y_plane - sign_out * 0.012)):
            if sd < 0:
                verts_w = [
                    bm_car.verts.new(Vector((cx - hwx, y_g, cz - hwz))),
                    bm_car.verts.new(Vector((cx + hwx, y_g, cz - hwz))),
                    bm_car.verts.new(Vector((cx + hwx, y_g, cz + hwz))),
                    bm_car.verts.new(Vector((cx - hwx, y_g, cz + hwz))),
                ]
            else:
                verts_w = [
                    bm_car.verts.new(Vector((cx + hwx, y_g, cz - hwz))),
                    bm_car.verts.new(Vector((cx - hwx, y_g, cz - hwz))),
                    bm_car.verts.new(Vector((cx - hwx, y_g, cz + hwz))),
                    bm_car.verts.new(Vector((cx + hwx, y_g, cz + hwz))),
                ]
            fw = bm_car.faces.new(verts_w)
            fw.material_index = mat_win
            apply_face_unit_uv(fw, uv_car)

    # Riveted chassis underframe, crimson buffer beams, turned spring buffers, coupling chains, oak floor deck
    bm_add_box(bm_car, (0.0, 0.0, 0.44), (1.36, 3.85, 0.22), mat_idx=3)
    bm_add_box(bm_car, (0.0, 0.0, 0.58), (1.50, 3.92, 0.08), mat_idx=0)
    for by_b, sd in [(-1.98, -1.0), (1.98, 1.0)]:
        bm_add_box(bm_car, (0.0, by_b, 0.48), (1.48, 0.12, 0.24), mat_idx=1, bevel=0.01)
        for bx in (-0.42, 0.42):
            _add_spring_buffer(bm_car, bx, by_b, 0.48, sd, 0.85, mat_iron=3, mat_steel=8, mat_brass=2)
        _add_coupling_hook(bm_car, by_b, 0.48, sd, mat_iron=3)
    # Steel drawbar coupler to CoalTender rear
    bm_add_box(bm_car, (0.0, -2.14, 0.50), (0.09, 0.44, 0.06), mat_idx=3)
    # Side boarding footboard steps along both sides + wrought-iron step hangers
    for sx in (-1.0, 1.0):
        bm_add_box(bm_car, (sx * 0.80, 0.0, 0.32), (0.14, 3.45, 0.045), mat_idx=0)
        for sy_h in (-1.35, 0.0, 1.35):
            bm_add_box(bm_car, (sx * 0.74, sy_h, 0.40), (0.03, 0.04, 0.18), mat_idx=3)

    # Warm Timber & Crimson Wainscoted Bulkheads + Framed Glowing Victorian Coach Windows!
    # Keep central boarding bay (y in [-0.52, +0.52]) & front center sightline open-air for Socket_PassengerSeat!
    for by_end, sd_end in [(-1.86, -1.0), (1.86, 1.0)]:
        bm_add_box(bm_car, (0.0, by_end, 0.94), (1.48, 0.09, 0.68), mat_idx=0, bevel=0.01)
        bm_add_box(bm_car, (0.0, by_end + sd_end * 0.036, 0.94), (1.30, 0.025, 0.48), mat_idx=1)
        bm_add_box(bm_car, (0.0, by_end, 1.30), (1.52, 0.12, 0.06), mat_idx=2)
        # Upper warm timber header fascia across bulkhead top under arched roof
        bm_add_box(bm_car, (0.0, by_end, 2.22), (1.48, 0.10, 0.14), mat_idx=0)
        if sd_end > 0:
            # Rear parcel bulkhead: twin large warm timber-framed glowing coach windows flanking central brass lantern post!
            bm_add_box(bm_car, (0.0, by_end, 1.76), (0.16, 0.09, 0.86), mat_idx=0)
            for cx_w in (-0.39, 0.39):
                _add_car_window_y(by_end, sd_end, cx_w, 1.74, 0.48, 0.68)
        else:
            # Front bulkhead: warm glazed corner sidelight windows leaving center panoramic sightline to locomotive wide open!
            for cx_w in (-0.54, 0.54):
                _add_car_window_y(by_end, sd_end, cx_w, 1.74, 0.24, 0.68)

    for sx in (-1.0, 1.0):
        px_w = sx * 0.72
        for bay_cy in (-1.18, 1.18):
            # Warm tongue-and-groove timber outer casing + recessed crimson wainscot panel + brass belt-rail molding
            bm_add_box(bm_car, (px_w, bay_cy, 0.93), (0.085, 1.34, 0.64), mat_idx=0)
            bm_add_box(bm_car, (px_w + sx * 0.038, bay_cy, 0.93), (0.022, 1.18, 0.44), mat_idx=1)
            for py_bat in (bay_cy - 0.62, bay_cy, bay_cy + 0.62):
                bm_add_box(bm_car, (px_w + sx * 0.044, py_bat, 0.93), (0.020, 0.055, 0.62), mat_idx=0)
            bm_add_box(bm_car, (px_w, bay_cy, 1.26), (0.11, 1.38, 0.05), mat_idx=2)
            # Upper timber eave frieze board + twin framed glowing coach windows per bay (8 glowing side windows total!)
            bm_add_box(bm_car, (px_w, bay_cy, 2.19), (0.095, 1.36, 0.14), mat_idx=0)
            bm_add_box(bm_car, (px_w + sx * 0.046, bay_cy, 2.19), (0.016, 1.34, 0.032), mat_idx=2)
            bm_add_box(bm_car, (px_w, bay_cy, 1.72), (0.09, 0.08, 0.84), mat_idx=0)  # central bay mullion post
            for wy_off in (-0.32, 0.32):
                _add_car_window_x(px_w, sx, bay_cy + wy_off, 1.72, 0.50, 0.68)
        # Central open-air boarding bay: low timber gate + curved vertical brass boarding grab rails!
        bm_add_box(bm_car, (px_w, 0.0, 0.84), (0.06, 0.98, 0.44), mat_idx=0)
        bm_add_box(bm_car, (px_w + sx * 0.026, 0.0, 0.84), (0.018, 0.82, 0.28), mat_idx=1)
        bm_add_box(bm_car, (px_w, 0.0, 1.07), (0.08, 1.00, 0.035), mat_idx=2)
        for hy_g in (-0.49, 0.49):
            gr_pts = [
                Vector((sx * 0.73, hy_g, 0.68)),
                Vector((sx * 0.80, hy_g, 0.76)),
                Vector((sx * 0.80, hy_g, 1.92)),
                Vector((sx * 0.73, hy_g, 2.00)),
            ]
            bm_add_tube_along_points(bm_car, gr_pts, radius=0.015, segments=6, closed=False, mat_idx=2)

    # 8 Turned Brass Roof Stanchions + Brass Finial Collars
    for sx in (-0.71, 0.71):
        for py in (-1.84, -0.52, 0.52, 1.84):
            bm_add_cylinder(bm_car, (sx, py, 1.72), 0.032, 0.028, 1.14, segments=10, mat_idx=2)
            bm_add_sphere(bm_car, (sx, py, 1.30), 0.048, u_segs=8, v_segs=6, mat_idx=2)
            bm_add_sphere(bm_car, (sx, py, 2.22), 0.044, u_segs=8, v_segs=6, mat_idx=2)

    # Arched Timber & Snow-Dusted Excursion Roof (z ~ 2.26 .. 2.48m) + Victorian Raised Clerestory Monitor Roof!
    c_segs = 8
    c_w = 1.68
    for ci in range(c_segs):
        u0 = ci / c_segs - 0.5
        u1 = (ci + 1) / c_segs - 0.5
        um = (u0 + u1) * 0.5
        seg_w = c_w / c_segs
        z_a = 2.26 + 0.22 * math.cos(um * math.pi)
        tilt = math.atan2(-0.22 * math.pi * math.sin(um * math.pi), c_w)
        bm_add_box(bm_car, (um * c_w, 0.0, z_a), (seg_w + 0.02, 4.12, 0.06), rot=(0.0, -tilt, 0.0), mat_idx=0)
        bm_add_box(bm_car, (um * c_w, 0.0, z_a + 0.062), (seg_w + 0.035, 4.04, 0.075), rot=(0.0, -tilt, 0.0), mat_idx=7)

    # Classic 1898 Victorian Raised Clerestory Monitor Roof with Glowing Vent Panes & Snow Cap!
    cl_hw = 0.36
    bm_add_box(bm_car, (0.0, 0.0, 2.58), (cl_hw * 2.0, 3.36, 0.16), mat_idx=0)
    bm_add_box(bm_car, (0.0, 0.0, 2.68), (cl_hw * 2.0 + 0.14, 3.52, 0.055), mat_idx=0)
    bm_add_box(bm_car, (0.0, 0.0, 2.745), (cl_hw * 2.0 + 0.10, 3.44, 0.085), mat_idx=7, bevel=0.025)
    for sx in (-1.0, 1.0):
        bm_add_cylinder(bm_car, (sx * (cl_hw + 0.07), 0.0, 2.68), 0.014, 0.014, 3.52, segments=6, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        for c_yi in range(6):
            cy_cl = -1.32 + c_yi * 0.528
            # Warm glowing clerestory monitor vent glass pane (exact unit UV!)
            x_g = sx * (cl_hw + 0.008)
            hwy_c, hwz_c = 0.21, 0.052
            if sx > 0:
                verts_cl = [
                    bm_car.verts.new(Vector((x_g, cy_cl - hwy_c, 2.585 - hwz_c))),
                    bm_car.verts.new(Vector((x_g, cy_cl + hwy_c, 2.585 - hwz_c))),
                    bm_car.verts.new(Vector((x_g, cy_cl + hwy_c, 2.585 + hwz_c))),
                    bm_car.verts.new(Vector((x_g, cy_cl - hwy_c, 2.585 + hwz_c))),
                ]
            else:
                verts_cl = [
                    bm_car.verts.new(Vector((x_g, cy_cl + hwy_c, 2.585 - hwz_c))),
                    bm_car.verts.new(Vector((x_g, cy_cl - hwy_c, 2.585 - hwz_c))),
                    bm_car.verts.new(Vector((x_g, cy_cl - hwy_c, 2.585 + hwz_c))),
                    bm_car.verts.new(Vector((x_g, cy_cl + hwy_c, 2.585 + hwz_c))),
                ]
            f_cl = bm_car.faces.new(verts_cl)
            f_cl.material_index = 13
            apply_face_unit_uv(f_cl, uv_car)

    # 2 Warm Interior Brass Ceiling Coach Lamps along roof centerline (well above seated passenger camera!)
    for ly_ceil in (-0.90, 0.85):
        bm_add_cylinder(bm_car, (0.0, ly_ceil, 2.42), 0.055, 0.075, 0.06, segments=10, mat_idx=2)
        bm_add_sphere(bm_car, (0.0, ly_ceil, 2.34), 0.068, u_segs=10, v_segs=8, mat_idx=5)

    # Cushioned Velvet Passenger Bench Seats (front bench where Socket_PassengerSeat sits + facing bench!)
    bm_add_box(bm_car, (0.0, -0.22, 0.86), (1.28, 0.52, 0.10), mat_idx=0)
    bm_add_box(bm_car, (0.0, -0.24, 0.94), (1.24, 0.46, 0.09), mat_idx=4, bevel=0.02)
    bm_add_box(bm_car, (0.0, 0.04, 1.18), (1.26, 0.08, 0.48), rot=(0.14, 0.0, 0.0), mat_idx=4, bevel=0.015)
    bm_add_box(bm_car, (0.0, -1.52, 0.86), (1.28, 0.48, 0.10), mat_idx=0)
    bm_add_box(bm_car, (0.0, -1.50, 0.94), (1.24, 0.42, 0.09), mat_idx=4, bevel=0.02)
    bm_add_box(bm_car, (0.0, -1.76, 1.16), (1.26, 0.08, 0.44), rot=(-0.12, 0.0, 0.0), mat_idx=4, bevel=0.015)

    # Richly Stacked Wrapped Holiday Gift Parcels with Crossed Satin Ribbons & Sculpted 3D Multi-Loop Bows!
    gift_specs = [
        (-0.34, 1.18, 0.84, (0.48, 0.48, 0.44), 0.08, 9, 12),
        (0.28, 1.24, 0.86, (0.54, 0.52, 0.48), -0.12, 10, 12),
        (-0.08, 1.56, 0.80, (0.42, 0.36, 0.36), 0.22, 11, 12),
        (-0.28, 1.16, 1.22, (0.36, 0.34, 0.32), -0.25, 11, 4),
        (0.24, 1.26, 1.26, (0.38, 0.38, 0.32), 0.18, 9, 12),
        (0.02, 0.78, 0.78, (0.44, 0.34, 0.32), 0.05, 10, 4),
        (-0.38, 0.74, 0.74, (0.30, 0.28, 0.24), -0.30, 12, 4),
        (0.36, 0.76, 0.76, (0.32, 0.30, 0.28), 0.24, 11, 12),
        (0.02, 1.28, 1.54, (0.28, 0.26, 0.24), 0.35, 10, 12),
        # Two small wrapped holiday parcels tucked neatly beneath the front bench
        (-0.36, -1.42, 0.72, (0.28, 0.26, 0.22), 0.14, 9, 12),
        (0.32, -1.46, 0.71, (0.26, 0.24, 0.20), -0.18, 11, 12),
    ]
    for gx, gy, gz, (gw, gd, gh), gyaw, gmat, rib_mat in gift_specs:
        bm_add_box(bm_car, (gx, gy, gz), (gw, gd, gh), rot=(0.0, 0.0, gyaw), mat_idx=gmat)
        bm_add_box(bm_car, (gx, gy, gz), (gw + 0.022, 0.052, gh + 0.022), rot=(0.0, 0.0, gyaw), mat_idx=rib_mat)
        bm_add_box(bm_car, (gx, gy, gz), (0.052, gd + 0.022, gh + 0.022), rot=(0.0, 0.0, gyaw), mat_idx=rib_mat)
        top_z = gz + gh * 0.5 + 0.025
        bm_add_rivet_stud(bm_car, (gx, gy, top_z), 0.032, mat_idx=rib_mat)
        for li in range(4):
            la = gyaw + li * (math.pi * 0.5) + math.pi * 0.25
            lx = gx + 0.055 * math.cos(la)
            ly = gy + 0.055 * math.sin(la)
            bm_add_box(bm_car, (lx, ly, top_z + 0.018), (0.085, 0.042, 0.045), rot=(0.28, 0.0, la), mat_idx=rib_mat)

    # Evergreen Garland Swags with Gold Baubles, Crimson Velvet Bows & Warm Fairy Bulbs along Both Roof Eaves!
    for sx in (-0.82, 0.82):
        g_pts = []
        for gi in range(19):
            u = gi / 18.0
            gy = -1.92 + 3.84 * u
            sag = -0.14 * abs(math.sin(u * 3.0 * math.pi))
            g_pts.append(Vector((sx, gy, 2.22 + sag)))
        bm_add_tube_along_points(bm_car, g_pts, radius=0.058, segments=5, closed=False, mat_idx=6)
        for gi in range(2, 17, 3):
            gp = g_pts[gi]
            bm_add_rivet_stud(bm_car, (gp.x + (0.04 if sx > 0 else -0.04), gp.y, gp.z - 0.04), 0.036, mat_idx=5 if (gi % 2 == 0) else 12)
        for py_bow in (-1.84, -0.52, 0.52, 1.84):
            bm_add_box(bm_car, (sx + (0.04 if sx > 0 else -0.04), py_bow, 2.20), (0.05, 0.16, 0.10), mat_idx=4)

    # Ornate Front & Rear Tapered Brass Coach Lanterns mounted on Wrought-Iron Scrollwork Bulkhead Posts
    # Aligned dead-on Socket_CarriageLantern_F (Blender y=-1.98, z=1.88) & Socket_CarriageLantern_R (y=+1.98, z=1.88)!
    for ly_post, ly_dir in [(-1.90, -1.0), (1.90, 1.0)]:
        lan_y = ly_post + ly_dir * 0.08  # +-1.98 exact!
        bm_add_cylinder(bm_car, (0.0, ly_post, 1.54), 0.025, 0.022, 0.54, segments=8, mat_idx=2)
        bm_add_wrought_iron_scroll(
            bm_car,
            (0.0, ly_post, 1.38),
            (0.0, lan_y, 1.72),
            bulge=(0.0, ly_dir * 0.09, -0.05),
            radius=0.014,
            steps=10,
            s_curve=True,
            mat_idx=3,
        )
        # Tapered 4-sided brass lantern body + glowing warm core + corner brass ribs + stepped pagoda hood
        bm_add_cylinder(bm_car, (0.0, lan_y, 1.72), 0.11, 0.085, 0.055, segments=4, rot=(0.0, 0.0, math.pi * 0.25), mat_idx=2)
        bm_add_cylinder(bm_car, (0.0, lan_y, 1.88), 0.092, 0.122, 0.26, segments=4, rot=(0.0, 0.0, math.pi * 0.25), mat_idx=5)
        for ri in range(4):
            ra = ri * math.pi * 0.5 + math.pi * 0.25
            bm_add_bar(
                bm_car,
                (0.095 * math.cos(ra), lan_y + 0.095 * math.sin(ra), 1.74),
                (0.124 * math.cos(ra), lan_y + 0.124 * math.sin(ra), 2.02),
                width=0.018,
                thickness=0.018,
                mat_idx=2,
            )
        bm_add_lathe(
            bm_car,
            [(0.155, 2.01), (0.140, 2.04), (0.068, 2.11), (0.076, 2.14), (0.024, 2.18), (0.005, 2.22)],
            center=(0.0, lan_y, 0.0),
            segments=8,
            mat_idx=2,
        )

    # Carriage Axles
    for ay in (-1.30, 1.30):
        bm_add_cylinder(bm_car, (0.0, ay, 0.28), 0.045, 0.045, TRACK_GAUGE + 0.04, segments=10, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=8)

    # Box UVs for all non-window faces of PassengerCarriageBody (preserve exact [0,1] UVs on glowing frosted windows!)
    for face in bm_car.faces:
        if face.material_index == 13:
            continue
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in face.loops:
            co = lp.vert.co
            if az >= ax and az >= ay:
                lp[uv_car].uv = (co.x * 0.85, co.y * 0.85)
            elif ax >= ay and ax >= az:
                lp[uv_car].uv = (co.y * 0.85, co.z * 0.85)
            else:
                lp[uv_car].uv = (co.x * 0.85, co.z * 0.85)

    create_mesh_object(
        "PassengerCarriageBody",
        bm_car,
        col,
        materials=[
            mats["Mat_SpruceTimber"], mats["Mat_LocoCrimson"], mats["Mat_BrushedBrass"],
            mats["Mat_CastIron"], mats["Mat_VelvetRed"], mats["Mat_WarmBulb"],
            mats["Mat_FirNeedles"], mats["Mat_Snow"], mats["Mat_SteelRail"],
            mats["Mat_GiftWrap_Red"], mats["Mat_GiftWrap_Green"], mats["Mat_GiftWrap_Blue"],
            mats["Mat_GiftWrap_Gold"], mats["Mat_FrostedWindow"],
        ],
        parent=car_root,
        uv_scale=0.85,
        smooth_angle_deg=36.0,
        keep_existing_uv=True,
    )

    # 4 Spoked Carriage Wheels (r = 0.28m)
    for cw_name, (cwx, cwy, cwz), f_side, c_side in [
        ("CarriageWheel_FL", (+half_g, 0.28, +1.30), -1.0, +1.0),
        ("CarriageWheel_FR", (-half_g, 0.28, +1.30), +1.0, -1.0),
        ("CarriageWheel_RL", (+half_g, 0.28, -1.30), -1.0, +1.0),
        ("CarriageWheel_RR", (-half_g, 0.28, -1.30), +1.0, -1.0),
    ]:
        bm_cw = _build_spoked_wheel_bm(0.28, flange_side=f_side, num_spokes=8, add_crankpin=False, crank_side=c_side, tire_segs=18)
        create_mesh_object(cw_name, bm_cw, col, materials=wheel_mats, location=to_blender(cwx, cwy, cwz), parent=car_root, smooth_angle_deg=38.0)

    # Carriage Required Sockets (exact Three.js Y-up local coordinates inside PassengerCarriage!)
    create_empty("Socket_CarriageLantern_F", to_blender(0.0, 1.88, +1.98), col, parent=car_root, display_size=0.18)
    create_empty("Socket_CarriageLantern_R", to_blender(0.0, 1.88, -1.98), col, parent=car_root, display_size=0.18)
    create_empty("Socket_PassengerSeat", to_blender(0.0, 1.05, +0.24), col, parent=car_root, display_size=0.25)

    # Export steam_train.glb with Draco compression & Three.js Y-up
    print(f"[Wintermarkt] Exporting {TRAIN_GLB} ...")
    bpy.ops.export_scene.gltf(
        filepath=str(TRAIN_GLB),
        export_format="GLB",
        export_yup=True,
        export_apply=False,
        export_draco_mesh_compression_enable=True,
        export_draco_mesh_compression_level=6,
        export_image_format="JPEG",
        export_image_quality=88,
        export_materials="EXPORT",
        export_texcoords=True,
        export_normals=True,
    )


# =============================================================================
# MAIN PIPELINE ORCHESTRATOR
# =============================================================================

def main() -> None:
    t_start = time.time()
    print("=" * 72)
    print(f"Wintermarkt 1898 — Blender {bpy.app.version_string} Pipeline")
    print(f"Output directory: {OUT_DIR}")
    print(f"Resolution mode : {'HIGH-RES (2048px)' if ARGS.high_res else 'STANDARD (1024px)'}")
    print("=" * 72)

    # 1. Generate & write canonical track spline JSON (exact Three.js Y-up coordinates)
    track_data = generate_track_spline(num_control_points=128)
    json_payload = {
        "closed": track_data["closed"],
        "gauge": track_data["gauge"],
        "railHeight": track_data["railHeight"],
        "stationT": track_data["stationT"],
        "stationPosition": track_data["stationPosition"],
        "points": track_data["points"],
    }
    TRACK_JSON.write_text(json.dumps(json_payload, indent=2) + "\n", encoding="utf-8")

    # Sanity-check exact Catmull-Rom hit at stationT
    eval_st = catmull_rom_closed_eval(track_data["points"], track_data["stationT"])
    err_st = math.sqrt(sum((eval_st[i] - STATION_POS[i]) ** 2 for i in range(3)))
    print(
        f"[Wintermarkt] Wrote {TRACK_JSON.name}: {len(track_data['points'])} points, "
        f"length={track_data['_total_len']:.2f}m, stationT={track_data['stationT']:.6f}, "
        f"station eval err={err_st:.6f}m"
    )

    # 2. Synthesize seamless procedural PBR texture library once
    tex_cache = build_shared_textures()

    # 3. Build Christmas Market Scene (`christmas_market.glb`)
    reset_scene()
    mats = create_market_materials(tex_cache)
    field = PlazaField(track_data["_dense"])

    col_ground = get_collection("Plaza")
    col_track = get_collection("Track")
    col_perimeter = get_collection("PerimeterFacades")
    col_tree = get_collection("HeroTree")
    col_stalls = get_collection("MarketStalls")
    col_furniture = get_collection("StreetFurniture")
    col_colliders = get_collection("Colliders")

    print("[Wintermarkt] Building PlazaGround (80x80 crown + footpaths + COLOR_0 splatmap)...")
    ground_obj = build_plaza_ground(field, mats, col_ground)

    print("[Wintermarkt] Building Narrow-Gauge Perimeter Track (ballast, sleepers, I-profile rails)...")
    build_track(track_data, mats, col_track)

    print("[Wintermarkt] Building 4-Sided Multi-Story Alpine Fachwerk Facades & Clock Tower...")
    build_perimeter_facades(mats, col_perimeter)

    print("[Wintermarkt] Building 14m Hero Christmas Tree, Ornaments, Fairy Lights & Switchbox...")
    build_hero_christmas_tree(field, mats, col_tree)

    print("[Wintermarkt] Building 6 Market Chalet Stalls & Winterbahn Boarding Platform...")
    stall_colliders = build_market_stalls(field, mats, col_stalls)

    print("[Wintermarkt] Building Streetlamps, 4 Fire Baskets, Snowmen, Firewood, Signs & Festoons...")
    furniture_meta = build_street_furniture(field, mats, col_furniture)

    print("[Wintermarkt] Building Ornate South Plaza Entrance Archway ('WINTERMARKT 1898')...")
    arch_colliders = build_south_entrance_archway(mats, col_furniture)

    print("[Wintermarkt] Building Simplified UCX_* Colliders in Colliders Collection...")
    build_colliders(stall_colliders, furniture_meta, arch_colliders, mats, col_colliders)

    # Bake genuine Cycles CPU Ambient Occlusion onto PlazaGround (UV_AO -> TEXCOORD_1)
    bake_plaza_ground_ao(ground_obj, col_colliders, mats)

    # Export christmas_market.glb with Draco compression, Y-up, and COLOR_0 on PlazaGround
    print(f"[Wintermarkt] Exporting {MARKET_GLB} ...")
    bpy.ops.export_scene.gltf(
        filepath=str(MARKET_GLB),
        export_format="GLB",
        export_yup=True,
        export_apply=False,
        export_vertex_color="NAME",
        export_vertex_color_name="Color",
        export_draco_mesh_compression_enable=True,
        export_draco_mesh_compression_level=6,
        export_image_format="JPEG",
        export_image_quality=88,
        export_materials="EXPORT",
        export_texcoords=True,
        export_normals=True,
    )

    # 4. Build & Export Steam Train Scene (`steam_train.glb`)
    print("[Wintermarkt] Building 0-4-0T Steam Locomotive, Coal Tender & Passenger Carriage...")
    build_steam_train_scene(tex_cache)

    elapsed = time.time() - t_start
    m_mb = MARKET_GLB.stat().st_size / (1024 * 1024)
    t_mb = TRAIN_GLB.stat().st_size / (1024 * 1024)
    print("=" * 72)
    print(f"[Wintermarkt] DONE in {elapsed:.2f}s!")
    print(f"  - {MARKET_GLB}: {m_mb:.2f} MB")
    print(f"  - {TRAIN_GLB}: {t_mb:.2f} MB")
    print(f"  - Combined GLB size: {m_mb + t_mb:.2f} MB (budget < 10.00 MB)")
    print(f"  - {TRACK_JSON}: {TRACK_JSON.stat().st_size} bytes")
    print("=" * 72)


if __name__ == "__main__":
    main()
