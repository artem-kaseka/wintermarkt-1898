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
) -> list[bmesh.types.BMFace]:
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
    thickness: float = 0.17,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    eave_dir: float = -1.0,
    nx: int = 14,
    ny: int = 5,
    seed: int = 1,
    mat_idx: int = 0,
) -> list[bmesh.types.BMFace]:
    """
    Build a thick, pillowy overhanging roof snow blanket with scalloped wind-sculpted eaves.
    eave_dir = -1.0 places the drooping scalloped snow cornice at local y = -slope_len/2;
    eave_dir = +1.0 places it at local y = +slope_len/2.
    """
    xf = Matrix.Translation(Vector(center)) @ Euler(rot, "XYZ").to_matrix().to_4x4()
    hw = width * 0.5
    hl = slope_len * 0.5

    top_grid: list[list[bmesh.types.BMVert]] = []
    bot_grid: list[list[bmesh.types.BMVert]] = []

    for j in range(ny + 1):
        vy = j / ny  # 0 -> -hl, 1 -> +hl
        dist_eave = vy if eave_dir < 0.0 else (1.0 - vy)  # 0 at eave, 1 at ridge
        eave_zone = max(0.0, 1.0 - dist_eave / 0.28)
        eave_curve = eave_zone * eave_zone
        top_row: list[bmesh.types.BMVert] = []
        bot_row: list[bmesh.types.BMVert] = []
        for i in range(nx + 1):
            ux = i / nx
            x = -hw + width * ux
            # Scalloped wind-sculpted eave projection & organic pillow thickness
            scallop = 0.5 + 0.5 * math.sin(ux * math.pi * 7.0 + seed * 1.4) * math.cos(ux * math.pi * 3.0 - seed * 0.6)
            drift = 0.18 * math.sin(ux * 11.0 + vy * 5.0 + seed) + 0.10 * math.cos(ux * 19.0 - vy * 8.0 + seed * 1.7)
            edge_x = math.sin(math.pi * ux) ** 0.28
            ridge_soft = 0.72 + 0.28 * (math.sin(math.pi * vy) ** 0.30)

            y_over = eave_dir * eave_curve * (0.07 + 0.11 * scallop)
            y = -hl + slope_len * vy + y_over

            # Droop the scalloped snow cornice softly downward past the roof edge
            z_droop = -eave_curve * (0.055 + 0.075 * scallop)
            t_local = thickness * (0.68 + 0.32 * edge_x) * ridge_soft * (1.0 + drift) + eave_curve * (0.045 * scallop)

            p_top = xf @ Vector((x, y, z_droop + t_local))
            p_bot = xf @ Vector((x, y - eave_dir * eave_curve * 0.02, z_droop - 0.015))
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

    # Stitch all 4 perimeter rims cleanly
    for i in range(nx):
        for j, rev in ((0, False), (ny, True)):
            quad = (
                (bot_grid[j][i], bot_grid[j][i + 1], top_grid[j][i + 1], top_grid[j][i])
                if not rev
                else (top_grid[j][i], top_grid[j][i + 1], bot_grid[j][i + 1], bot_grid[j][i])
            )
            f = bm.faces.new(quad)
            f.material_index = mat_idx
            faces.append(f)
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
    return faces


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
    Generate natural clusters of tapered crystalline hanging icicles along line p0 -> p1.
    Each cluster has a primary long icicle flanked by 1-2 shorter spears with a subtle melt taper.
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
        n_spears = rng.choice([2, 3, 3])
        hero_len = rng.uniform(min_len + (max_len - min_len) * 0.42, max_len)

        for si in range(n_spears):
            if si == 0:
                offset = 0.0
                ic_len = hero_len
                ic_r = rng.uniform(max_rad * 0.72, max_rad)
            else:
                side = -1.0 if si == 1 else 1.0
                offset = side * rng.uniform(0.035, 0.088)
                ic_len = hero_len * rng.uniform(0.38, 0.72)
                ic_r = max_rad * rng.uniform(0.45, 0.72)

            pos = c_pos + tangent * offset
            # 3-ring crystalline icicle profile: broad frozen root -> subtle melt waist -> needle point
            prof = [
                (0.002, -ic_len),
                (ic_r * 0.34, -ic_len * 0.48),
                (ic_r * 0.68, -ic_len * 0.18),
                (ic_r * 1.00, 0.025),
            ]
            faces.extend(
                bm_add_lathe(
                    bm,
                    prof,
                    center=(pos.x, pos.y, pos.z),
                    segments=5,
                    rot=(0.0, 0.0, rng.uniform(0.0, 1.25)),
                    mat_idx=mat_idx,
                    cap_bottom=False,
                    cap_top=True,
                )
            )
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
    Build a lush tufted evergreen pine wreath with a sculpted crimson velvet double-loop bow,
    hanging notched ribbon tails, and optional gold baubles / warm fairy pips.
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

    # Core evergreen ring with subtle organic radial variation
    n_pts = 18
    ring_pts = []
    ring_rads = []
    for i in range(n_pts):
        ang = 2.0 * math.pi * i / n_pts
        rr = radius * (1.0 + 0.05 * math.sin(ang * 3.0 + seed))
        ring_pts.append(c + u_dir * (rr * math.cos(ang)) + v_dir * (rr * math.sin(ang)))
        ring_rads.append(tube_r * rng.uniform(0.86, 1.15))
    bm_add_tube_along_points(bm, ring_pts, radius=ring_rads, segments=6, closed=True, mat_idx=mat_needles)

    # Staggered protruding fir-sprig needle tufts for authentic bushy wreath silhouette
    n_tufts = 12
    for ti in range(n_tufts):
        ang = 2.0 * math.pi * ti / n_tufts + rng.uniform(-0.12, 0.12)
        radial = u_dir * math.cos(ang) + v_dir * math.sin(ang)
        tp = c + radial * (radius + tube_r * 0.42) + n_dir * (tube_r * 0.35)
        bm_add_sphere(
            bm,
            (tp.x, tp.y, tp.z),
            tube_r * 0.78,
            u_segs=6,
            v_segs=4,
            scale=(1.0, 1.0, 1.0),
            mat_idx=mat_needles,
        )

    # Sculpted Crimson Velvet Double-Loop Bow + Center Knot + Flowing Ribbon Tails at bottom
    bow_c = c - v_dir * (radius * 0.94) + n_dir * (tube_r * 0.95)
    bw = radius * 0.44
    bm_add_sphere(bm, (bow_c.x, bow_c.y, bow_c.z), bw * 0.24, u_segs=8, v_segs=6, mat_idx=mat_bow)
    for side in (-1.0, 1.0):
        # Plump ribbon loop
        lp = bow_c + u_dir * (side * bw * 0.62) + v_dir * (bw * 0.14)
        bm_add_box(
            bm,
            (lp.x, lp.y, lp.z),
            (bw * 0.95, bw * 0.34, bw * 0.52),
            rot=(0.0, side * -0.22, bow_yaw),
            mat_idx=mat_bow,
            bevel=bw * 0.08,
        )
        # Flowing ribbon tail hanging downward
        tail_p = bow_c + u_dir * (side * bw * 0.38) - v_dir * (bw * 0.88) + n_dir * 0.01
        bm_add_box(
            bm,
            (tail_p.x, tail_p.y, tail_p.z),
            (bw * 0.32, bw * 0.14, bw * 1.45),
            rot=(0.0, side * 0.24, bow_yaw),
            mat_idx=mat_bow,
        )

    # Optional golden berries / baubles and warm fairy bulbs tucked into the pine boughs
    if mat_gold is not None:
        for gi in range(6):
            ga = gi * (math.pi / 3.0) + 0.35
            gp = c + (u_dir * math.cos(ga) + v_dir * math.sin(ga)) * radius + n_dir * (tube_r * 0.85)
            bm_add_sphere(bm, (gp.x, gp.y, gp.z), max(0.024, tube_r * 0.46), u_segs=7, v_segs=5, mat_idx=mat_gold)
    if mat_bulb is not None:
        for bi in range(6):
            ba = bi * (math.pi / 3.0) + 0.88
            bp = c + (u_dir * math.cos(ba) + v_dir * math.sin(ba)) * (radius * 0.96) + n_dir * (tube_r * 0.92)
            bm_add_sphere(bm, (bp.x, bp.y, bp.z), max(0.020, tube_r * 0.36), u_segs=6, v_segs=5, mat_idx=mat_bulb)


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
    n = 80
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

    # 1. Gravel Ballast Bed (trapezoidal cross-section y=0.0..0.055)
    bm_bal = bmesh.new()
    ballast_profile = [
        (-0.84, -0.02),
        (-0.58, 0.055),
        (0.58, 0.055),
        (0.84, -0.02),
    ]
    bm_add_extruded_profile(bm_bal, pts_b, tangents_b, ballast_profile, closed=True, mat_idx=0, uv_scale_u=0.6, uv_scale_v=1.5)
    create_mesh_object(
        "TrackBallast",
        bm_bal,
        col,
        materials=mats["Mat_Ballast"],
        smooth_angle_deg=42.0,
        keep_existing_uv=True,
    )

    # 2. Timber Sleepers + Iron Tie-Plates (spaced ~0.60m along closed loop)
    bm_slp = bmesh.new()
    total_len = track_data["_total_len"]
    num_sleepers = int(round(total_len / 0.60))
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
        # Twin cast-iron rail tie plates at +-half_gauge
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
    # I-profile (centered at rail centerline, z from 0.095 to exact 0.160)
    rail_cross = [
        (-0.028, 0.095),
        (-0.028, 0.104),
        (-0.008, 0.110),
        (-0.008, 0.138),
        (-0.019, 0.145),
        (-0.017, 0.158),
        (-0.009, 0.160),
        (0.009, 0.160),
        (0.017, 0.158),
        (0.019, 0.145),
        (0.008, 0.138),
        (0.008, 0.110),
        (0.028, 0.104),
        (0.028, 0.095),
    ]
    half_g = TRACK_GAUGE * 0.5
    for side_s in (-1.0, 1.0):
        offset_prof = [(ox + side_s * half_g, oz) for ox, oz in rail_cross]
        bm_add_extruded_profile(bm_rails, pts_b, tangents_b, offset_prof, closed=True, mat_idx=0, uv_scale_u=1.0, uv_scale_v=1.0)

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
        width=1.70,
        slope_len=0.70,
        thickness=0.11,
        rot=(0.22, 0.0, 0.0),
        eave_dir=-1.0,
        nx=6,
        ny=3,
        seed=seed + 3,
        mat_idx=4,
    )
    bm_add_icicle_cluster(
        bm,
        (door_x - 0.72, fy - 0.64, 2.34),
        (door_x + 0.72, fy - 0.64, 2.34),
        num_clusters=3,
        seed=seed + 5,
        mat_idx=9,
        min_len=0.12,
        max_len=0.28,
        max_rad=0.016,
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
            segments=7,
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
            segments=7,
            seed=seed + 17,
            mat_idx=4,
        )

    # Upper jettied plaster stories (+0.20m overhang per first jet)
    jet = 0.24
    upper_w = width + 0.04
    upper_d = depth + jet
    upper_cy = -jet * 0.5
    upper_fy = upper_cy - upper_d * 0.5
    upper_h = max(0.5, wall_top - h_ground)
    bm_add_box(bm, (0.0, upper_cy, h_ground + upper_h * 0.5), (upper_w, upper_d, upper_h), mat_idx=plaster_idx)

    # Corbel brackets under overhang
    n_corbels = max(4, int(width // 1.4) + 1)
    for ci in range(n_corbels):
        cx = -width * 0.45 + (width * 0.90) * (ci / max(1, n_corbels - 1))
        bm_add_box(bm, (cx, fy - 0.12, h_ground - 0.16), (0.16, 0.32, 0.32), rot=(0.45, 0.0, 0.0), mat_idx=1)

    # Protruding 3D Fachwerk half-timbering on front face
    beam_d = 0.10
    beam_w = 0.16
    bays = max(3, int(round(width / 2.2)))
    for st in range(stories - 1):
        z0 = h_ground + st * h_story
        z1 = z0 + h_story
        # Horizontal sill & wall plate beams
        bm_add_box(bm, (0.0, upper_fy - 0.02, z0 + 0.07), (upper_w + 0.04, beam_d, beam_w), mat_idx=1)
        bm_add_box(bm, (0.0, upper_fy - 0.02, z1 - 0.07), (upper_w + 0.04, beam_d, beam_w), mat_idx=1)
        bm_add_box(bm, (0.0, upper_fy - 0.02, z0 + 0.85), (upper_w + 0.02, beam_d * 0.85, beam_w * 0.8), mat_idx=1)
        # Vertical posts
        for bi in range(bays + 1):
            px = -upper_w * 0.5 + upper_w * (bi / bays)
            bm_add_box(bm, (px, upper_fy - 0.02, (z0 + z1) * 0.5), (beam_w, beam_d, h_story), mat_idx=1)
        # Authentic German Andreaskreuz (St. Andrew's X-braces) in lower window spandrel (z0..z0+0.85)
        bay_w = upper_w / bays
        spandrel_h = 0.72
        spandrel_cz = z0 + 0.45
        for side_s in (-1.0, 1.0):
            bx = side_s * (upper_w * 0.5 - bay_w * 0.5)
            diag_len = math.hypot(bay_w * 0.82, spandrel_h)
            ang = math.atan2(spandrel_h, bay_w * 0.82)
            bm_add_box(bm, (bx, upper_fy - 0.015, spandrel_cz), (diag_len, beam_d * 0.85, 0.11), rot=(0.0, ang, 0.0), mat_idx=1)
            bm_add_box(bm, (bx, upper_fy - 0.015, spandrel_cz), (diag_len, beam_d * 0.85, 0.11), rot=(0.0, -ang, 0.0), mat_idx=1)

        # Warm frosted windows with recessed 4-bar frames, sills, and open shutters in each bay
        for bi in range(bays):
            wx = -upper_w * 0.5 + (bi + 0.5) * bay_w
            wz = z0 + 1.48
            win_w = min(1.08, bay_w * 0.52)
            win_h = 1.28
            hw, hh = win_w * 0.5, win_h * 0.5
            # 4-bar recessed window casing frame (never occludes glass!)
            fr_t = 0.08
            bm_add_box(bm, (wx, upper_fy - 0.05, wz + hh + fr_t * 0.5), (win_w + fr_t * 2.0, 0.11, fr_t), mat_idx=1)
            bm_add_box(bm, (wx, upper_fy - 0.05, wz - hh - fr_t * 0.5), (win_w + fr_t * 2.0, 0.11, fr_t), mat_idx=1)
            bm_add_box(bm, (wx - hw - fr_t * 0.5, upper_fy - 0.05, wz), (fr_t, 0.11, win_h), mat_idx=1)
            bm_add_box(bm, (wx + hw + fr_t * 0.5, upper_fy - 0.05, wz), (fr_t, 0.11, win_h), mat_idx=1)
            # Projecting timber sill & snow ridge
            bm_add_box(bm, (wx, upper_fy - 0.11, wz - hh - 0.06), (win_w + 0.26, 0.18, 0.09), mat_idx=8)
            bm_add_box(bm, (wx, upper_fy - 0.12, wz - hh), (win_w + 0.22, 0.14, 0.05), mat_idx=4)
            # Frosted lit (or quiet evening) window quad with exact [0,1] UV, clearly outside plaster wall!
            q_y = upper_fy - 0.045
            v0 = bm.verts.new(Vector((wx - hw, q_y, wz - hh)))
            v1 = bm.verts.new(Vector((wx + hw, q_y, wz - hh)))
            v2 = bm.verts.new(Vector((wx + hw, q_y, wz + hh)))
            v3 = bm.verts.new(Vector((wx - hw, q_y, wz + hh)))
            wf = bm.faces.new((v0, v1, v2, v3))
            wf.material_index = 5 if rng.random() < 0.82 else 10
            apply_face_unit_uv(wf, uv_layer)
            # Open wooden shutters flanking window
            sh_w = win_w * 0.44
            for ss in (-1.0, 1.0):
                bm_add_box(
                    bm,
                    (wx + ss * (hw + sh_w * 0.5 + 0.08), upper_fy - 0.06, wz),
                    (sh_w, 0.05, win_h),
                    mat_idx=6,
                )

    # Ground floor shopfront lit window(s) away from door
    for side_s in (-1.0, 1.0):
        gwx = side_s * width * 0.28
        if abs(gwx - door_x) > 1.45:
            gw_w, gw_h = 1.45, 1.35
            wz = 1.50
            hw, hh = gw_w * 0.5, gw_h * 0.5
            fr_t = 0.09
            bm_add_box(bm, (gwx, fy - 0.05, wz + hh + fr_t * 0.5), (gw_w + fr_t * 2.0, 0.11, fr_t), mat_idx=1)
            bm_add_box(bm, (gwx, fy - 0.05, wz - hh - fr_t * 0.5), (gw_w + fr_t * 2.0, 0.11, fr_t), mat_idx=1)
            bm_add_box(bm, (gwx - hw - fr_t * 0.5, fy - 0.05, wz), (fr_t, 0.11, gw_h), mat_idx=1)
            bm_add_box(bm, (gwx + hw + fr_t * 0.5, fy - 0.05, wz), (fr_t, 0.11, gw_h), mat_idx=1)
            q_y = fy - 0.045
            v0 = bm.verts.new(Vector((gwx - hw, q_y, wz - hh)))
            v1 = bm.verts.new(Vector((gwx + hw, q_y, wz - hh)))
            v2 = bm.verts.new(Vector((gwx + hw, q_y, wz + hh)))
            v3 = bm.verts.new(Vector((gwx - hw, q_y, wz + hh)))
            wf = bm.faces.new((v0, v1, v2, v3))
            wf.material_index = 5
            apply_face_unit_uv(wf, uv_layer)

    # Steeply pitched roof + snow blanket + dormers + chimneys
    roof_h = rng.uniform(3.4, 4.8)
    eave_over = 0.65
    if gable_front:
        # Triangular front gable wall + ridge running front-to-back (Y)
        g_y0, g_y1 = upper_fy, upper_cy + upper_d * 0.5
        hw = upper_w * 0.5
        # Front & back gable triangles extruded
        fv0 = bm.verts.new(Vector((-hw, g_y0, wall_top)))
        fv1 = bm.verts.new(Vector((hw, g_y0, wall_top)))
        fv2 = bm.verts.new(Vector((0.0, g_y0, wall_top + roof_h)))
        bv0 = bm.verts.new(Vector((-hw, g_y1, wall_top)))
        bv1 = bm.verts.new(Vector((hw, g_y1, wall_top)))
        bv2 = bm.verts.new(Vector((0.0, g_y1, wall_top + roof_h)))
        for verts_f in [(fv0, fv1, fv2), (bv1, bv0, bv2), (fv1, bv1, bv2, fv2), (bv0, fv0, fv2, bv2)]:
            f = bm.faces.new(verts_f)
            f.material_index = plaster_idx
        # Gable Fachwerk framing + attic window
        bm_add_box(bm, (0.0, g_y0 - 0.03, wall_top + roof_h * 0.45), (0.16, 0.08, roof_h * 0.85), mat_idx=1)
        bm_add_box(bm, (0.0, g_y0 - 0.03, wall_top + roof_h * 0.48), (upper_w * 0.52, 0.08, 0.15), mat_idx=1)
        aw_w, aw_h = 0.85, 0.95
        wz = wall_top + roof_h * 0.34
        ahw, ahh = aw_w * 0.5, aw_h * 0.5
        bm_add_box(bm, (0.0, g_y0 - 0.06, wz + ahh + 0.04), (aw_w + 0.14, 0.10, 0.08), mat_idx=1)
        bm_add_box(bm, (0.0, g_y0 - 0.06, wz - ahh - 0.04), (aw_w + 0.14, 0.10, 0.08), mat_idx=1)
        bm_add_box(bm, (-ahw - 0.04, g_y0 - 0.06, wz), (0.08, 0.10, aw_h), mat_idx=1)
        bm_add_box(bm, (ahw + 0.04, g_y0 - 0.06, wz), (0.08, 0.10, aw_h), mat_idx=1)
        v0 = bm.verts.new(Vector((-ahw, g_y0 - 0.085, wz - ahh)))
        v1 = bm.verts.new(Vector((ahw, g_y0 - 0.085, wz - ahh)))
        v2 = bm.verts.new(Vector((ahw, g_y0 - 0.085, wz + ahh)))
        v3 = bm.verts.new(Vector((-ahw, g_y0 - 0.085, wz + ahh)))
        wf = bm.faces.new((v0, v1, v2, v3))
        wf.material_index = 5
        apply_face_unit_uv(wf, uv_layer)

        # Two pitched roof slopes + thick snow caps + front gable bargeboard icicles
        slope_len = math.hypot(hw + eave_over, roof_h + 0.25)
        slope_ang = math.atan2(roof_h, hw)
        roof_depth = upper_d + eave_over * 1.4
        front_gable_y = upper_cy - roof_depth * 0.5 + 0.06
        for side_s in (-1.0, 1.0):
            cx = side_s * (hw * 0.5 + 0.12)
            cz = wall_top + roof_h * 0.5 + 0.02
            bm_add_box(bm, (cx, upper_cy, cz), (slope_len, roof_depth, 0.18), rot=(0.0, side_s * slope_ang, 0.0), mat_idx=3)
            bm_add_box(bm, (cx, upper_cy, cz + 0.15), (slope_len + 0.06, roof_depth + 0.06, 0.18), rot=(0.0, side_s * slope_ang, 0.0), mat_idx=4)
            # Crystalline icicles hanging down the front pitched gable bargeboard overhangs
            p_peak = (side_s * 0.22, front_gable_y, wall_top + roof_h - 0.05)
            p_eave = (side_s * (hw + eave_over * 0.72), front_gable_y, wall_top - 0.24)
            bm_add_icicle_cluster(
                bm,
                p_peak,
                p_eave,
                num_clusters=4,
                seed=seed + (31 if side_s > 0 else 47),
                mat_idx=9,
                min_len=0.18,
                max_len=0.46,
                max_rad=0.024,
            )
        # Icicles along horizontal front sill overhang of jettied upper floor
        bm_add_icicle_cluster(
            bm,
            (-upper_w * 0.44, upper_fy - 0.05, h_ground - 0.04),
            (upper_w * 0.44, upper_fy - 0.05, h_ground - 0.04),
            num_clusters=5,
            seed=seed + 53,
            mat_idx=9,
            min_len=0.14,
            max_len=0.34,
            max_rad=0.018,
        )
    else:
        # Eave-front pitched roof (ridge parallel to street X)
        hd = upper_d * 0.5
        slope_len = math.hypot(hd + eave_over, roof_h + 0.25)
        slope_ang = math.atan2(roof_h, hd)
        roof_w = upper_w + 0.55
        # Side gable fills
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
                    nx=10,
                    ny=4,
                    seed=seed + 71,
                    mat_idx=4,
                )
            else:
                bm_add_box(bm, (0.0, cy, cz + 0.15), (roof_w + 0.05, slope_len + 0.06, 0.16), rot=(-side_s * slope_ang, 0.0, 0.0), mat_idx=4)

        # Clustered crystalline icicles along front roof overhang & jettied upper sill
        eave_y = upper_fy - eave_over * 0.78
        eave_z = wall_top - 0.22
        bm_add_icicle_cluster(
            bm,
            (-width * 0.46, eave_y - 0.04, eave_z),
            (width * 0.46, eave_y - 0.04, eave_z),
            num_clusters=max(6, int(width * 0.85)),
            seed=seed + 79,
            mat_idx=9,
            min_len=0.20,
            max_len=0.52,
            max_rad=0.025,
        )
        bm_add_icicle_cluster(
            bm,
            (-upper_w * 0.44, upper_fy - 0.05, h_ground - 0.04),
            (upper_w * 0.44, upper_fy - 0.05, h_ground - 0.04),
            num_clusters=4,
            seed=seed + 83,
            mat_idx=9,
            min_len=0.14,
            max_len=0.32,
            max_rad=0.018,
        )

        # 1 or 2 pitched dormer windows on front roof slope
        n_dormers = 2 if width > 8.5 else 1
        for di in range(n_dormers):
            dx = (-width * 0.22 + width * 0.44 * di) if n_dormers == 2 else 0.0
            dy = upper_fy + 0.55
            dz = wall_top + roof_h * 0.44
            bm_add_box(bm, (dx, dy, dz), (1.35, 1.45, 1.35), mat_idx=plaster_idx)
            bm_add_box(bm, (dx, dy - 0.72, dz), (0.95, 0.10, 0.95), mat_idx=1)
            v0 = bm.verts.new(Vector((dx - 0.40, dy - 0.77, dz - 0.40)))
            v1 = bm.verts.new(Vector((dx + 0.40, dy - 0.77, dz - 0.40)))
            v2 = bm.verts.new(Vector((dx + 0.40, dy - 0.77, dz + 0.40)))
            v3 = bm.verts.new(Vector((dx - 0.40, dy - 0.77, dz + 0.40)))
            df = bm.faces.new((v0, v1, v2, v3))
            df.material_index = 5
            apply_face_unit_uv(df, uv_layer)
            # Dormer mini pitched snow roof
            for ss in (-1.0, 1.0):
                bm_add_box(bm, (dx + ss * 0.42, dy - 0.12, dz + 0.86), (0.95, 1.72, 0.12), rot=(0.0, ss * 0.68, 0.0), mat_idx=3)
                bm_add_box(bm, (dx + ss * 0.42, dy - 0.12, dz + 0.96), (0.98, 1.76, 0.12), rot=(0.0, ss * 0.68, 0.0), mat_idx=4)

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
    bm_add_box(bm_t, (0.0, 0.0, 7.5), (5.4, 4.8, 15.2), mat_idx=0)
    bm_add_box(bm_t, (0.0, 0.0, 1.9), (5.6, 5.0, 3.9), mat_idx=2)
    bm_add_snowdrift_bank(bm_t, (-2.85, -2.48, 0.02), (2.85, -2.48, 0.02), width=0.95, height=0.52, outward_dir=(0.0, -1.0), segments=8, seed=311, mat_idx=4)
    for sx in (-1.0, 1.0):
        bm_add_snowdrift_mound(bm_t, (sx * 2.95, -2.55, 0.0), 0.85, 0.78, 0.44, u_segs=10, v_segs=5, seed=315 + int(sx), mat_idx=4)
    for zb in (4.0, 7.5, 11.0, 14.8):
        bm_add_box(bm_t, (0.0, 0.0, zb), (5.65, 5.05, 0.24), mat_idx=1)
    # Illuminated Rathaus clock face facing +Z Three.js (-Y Blender)
    bm_add_cylinder(bm_t, (0.0, -2.52, 12.6), 1.25, 1.25, 0.16, segments=24, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=5)
    bm_add_cylinder(bm_t, (0.0, -2.58, 12.6), 1.10, 1.10, 0.08, segments=24, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=6)
    # Clock hands
    bm_add_box(bm_t, (0.0, -2.64, 12.92), (0.08, 0.04, 0.72), mat_idx=1)
    bm_add_box(bm_t, (0.30, -2.64, 12.66), (0.62, 0.04, 0.09), rot=(0.0, -0.25, 0.0), mat_idx=1)
    # Steep belfry spire + snow cap
    bm_add_cylinder(bm_t, (0.0, 0.0, 18.6), 3.6, 0.10, 7.2, segments=4, rot=(0.0, 0.0, math.pi * 0.25), mat_idx=3)
    bm_add_cylinder(bm_t, (0.0, 0.0, 18.82), 3.65, 0.12, 7.1, segments=4, rot=(0.0, 0.0, math.pi * 0.25), mat_idx=4)
    bm_add_cylinder(bm_t, (0.0, 0.0, 22.8), 0.06, 0.02, 1.4, segments=8, mat_idx=5)
    bm_add_sphere(bm_t, (0.0, 0.0, 23.4), 0.18, u_segs=10, v_segs=8, mat_idx=5)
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
        ],
        location=to_blender(0.0, 0.0, -27.2),
        uv_scale=0.35,
        smooth_angle_deg=35.0,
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


def build_hero_christmas_tree(
    field: PlazaField,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> None:
    root = create_empty("HeroChristmasTree", to_blender(0.0, 0.0, 0.0), col, display_size=0.6)

    # 1. Octagonal Wooden Planter & Picket Fence (radius 3.4m) + Banked Organic Snowdrifts
    bm_planter = bmesh.new()
    planter_r = 3.40
    n_sides = 8
    # Retaining timber wall (octagonal ring of heavy beams) + corner posts + picket fence + snow mound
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

        # Lower planter box wall (sunk to z = -0.10 so zero gap on +0.12m crown)
        bm_add_box(bm_planter, (mid.x, mid.y, 0.28), (seg_len + 0.08, 0.24, 0.72), rot=(0.0, 0.0, yaw), mat_idx=0)
        # Wide wooden seating ledge cap + pillowy sculpted snow cushion
        bm_add_box(bm_planter, (mid.x, mid.y, 0.66), (seg_len + 0.14, 0.34, 0.08), rot=(0.0, 0.0, yaw), mat_idx=1)
        bm_add_box(bm_planter, (mid.x, mid.y, 0.72), (seg_len + 0.06, 0.28, 0.08), rot=(0.0, 0.0, yaw), mat_idx=2, bevel=0.025)

        # Banked organic snowdrift tucked naturally along exterior planter base (leave switchbox clear on south face i==5)
        wall_out = out_n * 0.11
        if i == 5:
            for u0, u1, sd in [(0.0, 0.30, 501), (0.70, 1.0, 502)]:
                q0 = p0.lerp(p1, u0) + wall_out
                q1 = p0.lerp(p1, u1) + wall_out
                bm_add_snowdrift_bank(
                    bm_planter,
                    (q0.x, q0.y, 0.08),
                    (q1.x, q1.y, 0.08),
                    width=0.52,
                    height=0.26,
                    outward_dir=(out_n.x, out_n.y),
                    segments=5,
                    seed=sd,
                    mat_idx=2,
                )
        else:
            q0 = p0 + wall_out
            q1 = p1 + wall_out
            bm_add_snowdrift_bank(
                bm_planter,
                (q0.x, q0.y, 0.08),
                (q1.x, q1.y, 0.08),
                width=0.64,
                height=0.31,
                outward_dir=(out_n.x, out_n.y),
                segments=7,
                seed=510 + i * 13,
                mat_idx=2,
            )

        # Top & mid fence rails
        bm_add_box(bm_planter, (mid.x, mid.y, 1.08), (seg_len, 0.09, 0.08), rot=(0.0, 0.0, yaw), mat_idx=0)
        bm_add_box(bm_planter, (mid.x, mid.y, 0.82), (seg_len, 0.07, 0.06), rot=(0.0, 0.0, yaw), mat_idx=0)

        # Pickets along segment
        for pk in range(1, 6):
            u = pk / 6.0
            pp = p0.lerp(p1, u)
            bm_add_box(bm_planter, (pp.x, pp.y, 0.88), (0.08, 0.05, 0.48), rot=(0.0, 0.0, yaw), mat_idx=0)

        # Corner post + turned ball finial + soft snow puff & corner snowdrift mound
        bm_add_box(bm_planter, (p0.x, p0.y, 0.62), (0.20, 0.20, 1.28), rot=(0.0, 0.0, a0), mat_idx=1)
        bm_add_sphere(bm_planter, (p0.x, p0.y, 1.32), 0.11, u_segs=10, v_segs=8, mat_idx=3)
        bm_add_sphere(bm_planter, (p0.x, p0.y, 1.40), 0.085, u_segs=8, v_segs=5, scale=(1.0, 1.0, 0.55), mat_idx=2)
        c_out = p0.normalized()
        bm_add_snowdrift_mound(
            bm_planter,
            (p0.x + c_out.x * 0.24, p0.y + c_out.y * 0.24, 0.08),
            0.48,
            0.48,
            0.25,
            u_segs=10,
            v_segs=5,
            seed=550 + i,
            mat_idx=2,
        )

        # Draped evergreen garland swag + crimson velvet bow along outer planter edge
        swag_pts = []
        for s_i in range(9):
            u = s_i / 8.0
            sp = p0.lerp(p1, u)
            out_dir = sp.normalized()
            sag = -0.22 * math.sin(math.pi * u)
            swag_pts.append(Vector((sp.x + out_dir.x * 0.14, sp.y + out_dir.y * 0.14, 1.05 + sag)))
        bm_add_tube_along_points(bm_planter, swag_pts, radius=0.082, segments=6, closed=False, mat_idx=4)
        # Velvet bow perched on each corner post tie
        bp_c = p0 + c_out * 0.16
        bm_add_box(bm_planter, (bp_c.x, bp_c.y, 1.06), (0.22, 0.10, 0.13), rot=(0.0, 0.0, a0 + math.pi * 0.5), mat_idx=5)

    # Mounded snow bed inside octagonal planter
    bm_add_lathe(
        bm_planter,
        [(0.01, 0.96), (1.1, 0.90), (2.3, 0.78), (3.32, 0.64), (3.34, 0.10)],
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
        smooth_angle_deg=42.0,
    )

    # 2. Tapered Furrowed Fir Bark Trunk + Lush 19-Tier Overlapping Nordmann Fir Branches + Contoured Snow Pillows
    bm_tree = bmesh.new()
    trunk_profile = [
        (0.45, 0.35),
        (0.38, 2.0),
        (0.31, 4.5),
        (0.24, 7.0),
        (0.18, 9.5),
        (0.11, 11.8),
        (0.05, 13.35),
    ]
    bm_add_lathe(bm_tree, trunk_profile, segments=14, mat_idx=0, cap_bottom=False, cap_top=True)

    # 19 lush overlapping whorled Nordmann fir tiers (z = 1.48m .. 13.30m) with sweeping lower skirt boughs
    rng = random.Random(189801)
    n_tiers = 19
    bauble_anchors: list[tuple[Vector, int]] = []  # (Blender pos, tier_idx)
    icicle_anchors: list[tuple[Vector, int]] = []
    wood_orn_anchors: list[Vector] = []

    for tier in range(n_tiers):
        u = tier / (n_tiers - 1)  # 0 at bottom, 1 at top
        z_base = 1.48 + u * 11.82
        tier_radius = (4.62 * ((1.0 - u) ** 0.87)) + 0.36
        n_boughs = max(5, int(round(14 - 8 * u)))
        phase = tier * 0.83 + rng.uniform(-0.14, 0.14)

        for bi in range(n_boughs):
            ang = phase + (2.0 * math.pi * bi) / n_boughs + rng.uniform(-0.11, 0.11)
            r_len = tier_radius * rng.uniform(0.91, 1.07)
            droop = 0.72 * (1.0 - 0.54 * u) + rng.uniform(0.0, 0.13)
            dir_xy = Vector((math.cos(ang), math.sin(ang), 0.0))

            # 5-part rich drooping branch cluster on lower/mid tiers; 3-part near narrow crown
            sub_specs = [
                (0.0, 1.00, 0.05),
                (0.42, 0.74, 0.24),
                (-0.42, 0.74, 0.24),
            ]
            if u < 0.62:
                sub_specs.extend([
                    (0.24, 0.48, 0.56),
                    (-0.24, 0.48, 0.56),
                ])

            for sub_idx, (yaw_off, sub_scale, start_frac) in enumerate(sub_specs):
                c_a = ang + yaw_off
                d_sub = Vector((math.cos(c_a), math.sin(c_a), 0.0))
                s_sub = Vector((-math.sin(c_a), math.cos(c_a), 0.0))
                p_start = dir_xy * (r_len * start_frac) + Vector((0.0, 0.0, z_base - droop * start_frac * 0.44))
                sub_len = r_len * sub_scale * (1.0 - start_frac * 0.60)

                n_sec = 4 if sub_idx == 0 else 3
                rings_needles = []
                rings_snow = []
                for si in range(n_sec + 1):
                    t = si / n_sec
                    # Graceful drooping snow-laden bough arch + natural upturned Nordmann fir tip
                    z_arc = -droop * (t * 0.94 - 0.16 * (t**2.6)) * sub_scale
                    center_p = p_start + d_sub * (sub_len * t) + Vector((0.0, 0.0, z_arc))
                    env = math.sin(math.pi * (0.14 + 0.80 * t))
                    w_sec = max(0.065, (0.76 * (1.0 - 0.56 * u) * sub_scale) * env)
                    h_sec = max(0.055, (0.40 * (1.0 - 0.50 * u) * sub_scale) * env)

                    # Full sculpted 4-point fir needle frond cross-section
                    v_l = bm_tree.verts.new(center_p - s_sub * w_sec - Vector((0, 0, h_sec * 0.34)))
                    v_t = bm_tree.verts.new(center_p + Vector((0, 0, h_sec * 0.74)))
                    v_r = bm_tree.verts.new(center_p + s_sub * w_sec - Vector((0, 0, h_sec * 0.34)))
                    v_b = bm_tree.verts.new(center_p - Vector((0, 0, h_sec * 0.82)))
                    rings_needles.append((v_l, v_t, v_r, v_b))

                    # Thick contoured organic snow pillow resting atop outer 75% of upper boughs
                    if sub_idx < 3:
                        pillow = 0.45 + 0.55 * math.sin(math.pi * max(0.0, min(1.0, (t - 0.10) / 0.90)))
                        sw = w_sec * (0.82 * pillow)
                        sh = h_sec * (0.58 * pillow)
                        vs_l = bm_tree.verts.new(center_p - s_sub * sw + Vector((0, 0, h_sec * 0.30)))
                        vs_t = bm_tree.verts.new(center_p + Vector((0, 0, h_sec * 0.84 + sh)))
                        vs_r = bm_tree.verts.new(center_p + s_sub * sw + Vector((0, 0, h_sec * 0.30)))
                        vs_m = bm_tree.verts.new(center_p + Vector((0, 0, h_sec * 0.40)))
                        rings_snow.append((vs_l, vs_t, vs_r, vs_m))

                for rings, m_idx in ((rings_needles, 1), (rings_snow, 2)):
                    if not rings:
                        continue
                    for si in range(len(rings) - 1):
                        r0, r1 = rings[si], rings[si + 1]
                        for k in range(4):
                            nk = (k + 1) % 4
                            f = bm_tree.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
                            f.material_index = m_idx
                    tip_f = bm_tree.faces.new(rings[-1])
                    tip_f.material_index = m_idx
                    base_f = bm_tree.faces.new(list(reversed(rings[0])))
                    base_f.material_index = m_idx

                # Record bauble, glass icicle drop & carved wood ornament anchors beneath outer bough tips
                if sub_idx == 0 and (tier % 2 == 0 or bi % 2 == 0):
                    tip_p = p_start + d_sub * (sub_len * 0.88) + Vector((0.0, 0.0, -droop * 0.78 - 0.16))
                    bauble_anchors.append((tip_p, tier))
                elif sub_idx in (1, 2) and (tier + bi) % 3 == 0 and tier < n_tiers - 2:
                    ic_p = p_start + d_sub * (sub_len * 0.86) + Vector((0.0, 0.0, -droop * 0.56 - 0.08))
                    icicle_anchors.append((ic_p, tier))
                elif sub_idx in (1, 2) and tier < 12 and rng.random() < 0.24:
                    mid_p = p_start + d_sub * (sub_len * 0.76) + Vector((0.0, 0.0, -droop * 0.52 - 0.14))
                    wood_orn_anchors.append(mid_p)

    # Seamless crown spire tapering directly into the base of TreeStar (z = 12.6 .. 13.68)
    bm_add_cylinder(bm_tree, (0.0, 0.0, 13.05), 0.76, 0.28, 0.92, segments=10, mat_idx=1)
    bm_add_cylinder(bm_tree, (0.0, 0.0, 13.16), 0.66, 0.22, 0.78, segments=10, mat_idx=2)
    bm_add_cylinder(bm_tree, (0.0, 0.0, 13.48), 0.36, 0.04, 0.56, segments=10, mat_idx=1)

    create_mesh_object(
        "HeroTreeFoliage",
        bm_tree,
        col,
        materials=[mats["Mat_FirBark"], mats["Mat_FirNeedles"], mats["Mat_Snow"]],
        parent=root,
        uv_scale=0.6,
        smooth_angle_deg=48.0,
    )

    # 3. Larger Reflective Hand-Blown Baubles + Hanging Glass Icicle Drops + Draped Gold/Crimson Spiral Garlands
    bm_orn = bmesh.new()
    # Material indices:
    # 0=Red, 1=Gold, 2=Silver, 3=Emerald, 4=Cobalt, 5=BrushedBrass, 6=SpruceTimber, 7=ToyRed, 8=ToyBlue, 9=VelvetRed, 10=Ice
    for idx, (bp, tier_i) in enumerate(bauble_anchors):
        t_frac = tier_i / max(1, n_tiers - 1)
        b_rad = rng.uniform(0.14, 0.21) * (1.0 - 0.30 * t_frac)
        mat_i = idx % 5
        shape_kind = idx % 4
        if shape_kind in (0, 1):
            # Classic generous hand-blown glass bauble sphere
            bm_add_sphere(bm_orn, (bp.x, bp.y, bp.z), b_rad, u_segs=12, v_segs=8, mat_idx=mat_i)
            cap_z = bp.z + b_rad * 0.96
        elif shape_kind == 2:
            # Sculpted vintage teardrop finial bauble
            fin_prof = [
                (0.006, -b_rad * 1.45),
                (b_rad * 0.42, -b_rad * 0.75),
                (b_rad * 0.95, -b_rad * 0.05),
                (b_rad * 0.86, b_rad * 0.55),
                (b_rad * 0.32, b_rad * 1.05),
                (b_rad * 0.16, b_rad * 1.25),
            ]
            bm_add_lathe(bm_orn, fin_prof, center=(bp.x, bp.y, bp.z), segments=12, mat_idx=mat_i)
            cap_z = bp.z + b_rad * 1.28
        else:
            # Ornate onion-dome glass ornament
            on_prof = [
                (0.008, -b_rad * 1.15),
                (b_rad * 0.85, -b_rad * 0.45),
                (b_rad * 1.04, b_rad * 0.15),
                (b_rad * 0.68, b_rad * 0.75),
                (b_rad * 0.22, b_rad * 1.12),
            ]
            bm_add_lathe(bm_orn, on_prof, center=(bp.x, bp.y, bp.z), segments=12, mat_idx=mat_i)
            cap_z = bp.z + b_rad * 1.15
        # Turned antique brass hanger cap
        bm_add_cylinder(bm_orn, (bp.x, bp.y, cap_z), b_rad * 0.25, b_rad * 0.20, b_rad * 0.34, segments=8, mat_idx=5)

    # Delicate hanging crystalline glass icicle drops suspended beneath outer fir tips
    for idx, (ip, tier_i) in enumerate(icicle_anchors[:76]):
        ic_len = rng.uniform(0.24, 0.42) * (1.0 - 0.25 * (tier_i / n_tiers))
        ic_r = rng.uniform(0.018, 0.028)
        ic_prof = [
            (0.002, -ic_len),
            (ic_r * 0.42, -ic_len * 0.52),
            (ic_r * 0.92, -ic_len * 0.20),
            (ic_r * 0.58, -ic_len * 0.04),
            (ic_r * 0.30, 0.02),
        ]
        bm_add_lathe(bm_orn, ic_prof, center=(ip.x, ip.y, ip.z), segments=5, mat_idx=10, cap_bottom=False, cap_top=True)
        bm_add_sphere(bm_orn, (ip.x, ip.y, ip.z + 0.025), 0.016, u_segs=6, v_segs=4, mat_idx=5)

    # Draped Golden Beaded Garland (Mat_BrushedBrass) + Crimson Velvet Spiral Ribbon Garland (Mat_VelvetRed)
    for g_idx, (turns_g, phase_off, r_pad, mat_g, rad_g, add_bows) in enumerate([
        (7.5, 0.0, 0.16, 5, 0.032, False),       # gleaming golden beaded garland nestled onto bough tips
        (6.5, math.pi, 0.20, 9, 0.038, True),    # rich crimson velvet ribbon garland with bows nestled on boughs
    ]):
        n_g = 190
        g_pts: list[Vector] = []
        g_rads: list[float] = []
        for i in range(n_g):
            u = i / (n_g - 1)
            zg = 1.72 + u * 10.95
            rg = (4.48 * ((1.0 - u) ** 0.87)) + r_pad
            th = phase_off + u * turns_g * 2.0 * math.pi
            # Graceful catenary swags dipping naturally between boughs
            swag_s = abs(math.sin(th * 2.5))
            sag = -0.22 * (1.0 - 0.48 * u) * swag_s
            g_pts.append(Vector((rg * math.cos(th), rg * math.sin(th), zg + sag)))
            g_rads.append(rad_g * (1.0 - 0.35 * u) * (0.85 + 0.30 * math.sin(i * 1.8)))
        bm_add_tube_along_points(bm_orn, g_pts, radius=g_rads, segments=6, closed=False, mat_idx=mat_g)

        if add_bows:
            # Festive sculpted crimson velvet bows perched at high crest points along the spiral
            for i in range(6, n_g - 10, 9):
                bp = g_pts[i]
                ang_out = math.atan2(bp.y, bp.x) + math.pi * 0.5
                out_v = Vector((bp.x, bp.y, 0.0)).normalized()
                b_pos = bp + out_v * 0.05
                sc = 1.0 - 0.38 * (i / n_g)
                bm_add_box(bm_orn, (b_pos.x, b_pos.y, b_pos.z + 0.03), (0.30 * sc, 0.10 * sc, 0.15 * sc), rot=(0.0, 0.0, ang_out), mat_idx=9, bevel=0.015)
                for s_t in (-1.0, 1.0):
                    tang = Vector((-out_v.y, out_v.x, 0.0)) * (s_t * 0.07 * sc)
                    tp = b_pos + tang - Vector((0.0, 0.0, 0.14 * sc))
                    bm_add_box(bm_orn, (tp.x, tp.y, tp.z), (0.08 * sc, 0.05 * sc, 0.24 * sc), rot=(0.0, s_t * 0.22, ang_out), mat_idx=9)

    # Carved golden wooden stars & painted wooden nutcracker ornaments
    for idx, wp in enumerate(wood_orn_anchors[:32]):
        ang_out = math.atan2(wp.y, wp.x) + math.pi * 0.5
        if idx % 2 == 0:
            _bm_add_star_3d(bm_orn, (wp.x, wp.y, wp.z), 0.18, 0.08, 0.045, points=5, rot=(0.0, 0.0, ang_out), mat_idx=6)
        else:
            bm_add_cylinder(bm_orn, (wp.x, wp.y, wp.z - 0.08), 0.052, 0.058, 0.17, segments=8, mat_idx=7)
            bm_add_sphere(bm_orn, (wp.x, wp.y, wp.z + 0.045), 0.052, u_segs=8, v_segs=6, mat_idx=6)
            bm_add_cylinder(bm_orn, (wp.x, wp.y, wp.z + 0.125), 0.058, 0.062, 0.12, segments=8, mat_idx=8)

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
        ],
        parent=root,
        uv_scale=1.5,
        smooth_angle_deg=45.0,
    )

    # 4. Spiral Fairy-Light Strand + Glowing Bulbs + 48 FairySocket_* Empties
    bm_lights = bmesh.new()
    turns = 8.5
    n_wire = 220
    wire_pts: list[Vector] = []
    for i in range(n_wire):
        u = i / (n_wire - 1)
        z = 1.65 + u * 11.15
        r = (4.48 * ((1.0 - u) ** 0.86)) + 0.44
        theta = u * turns * 2.0 * math.pi
        sag = -0.10 * abs(math.sin(theta * 3.0))
        wire_pts.append(Vector((r * math.cos(theta), r * math.sin(theta), z + sag)))

    bm_add_tube_along_points(bm_lights, wire_pts, radius=0.016, segments=5, closed=False, mat_idx=0)
    # Visible glowing bulbs every 2nd wire vertex
    for i in range(0, n_wire, 2):
        p = wire_pts[i]
        bm_add_sphere(bm_lights, (p.x, p.y, p.z - 0.03), 0.042, u_segs=7, v_segs=5, mat_idx=1)

    create_mesh_object(
        "HeroTreeFairyLights",
        bm_lights,
        col,
        materials=[mats["Mat_DarkTimber"], mats["Mat_WarmBulb"]],
        parent=root,
        smooth_angle_deg=50.0,
    )

    # 48 evenly distributed FairySocket_01..48 empties along the spiral
    n_sockets = 48
    for si in range(n_sockets):
        idx = int(round(si * (n_wire - 1) / (n_sockets - 1)))
        create_empty(f"FairySocket_{si + 1:02d}", wire_pts[idx], col, parent=root, display_size=0.14)

    # 5. Sculptural 3D Beveled 8-Pointed Glowing Bethlehem Topper Star (`TreeStar`) at exact 13.72m
    bm_star = bmesh.new()
    # Turned antique brass mounting spire + stepped collars
    spire_prof = [
        (0.072, -0.68), (0.056, -0.52), (0.088, -0.44), (0.048, -0.36), (0.040, -0.18), (0.064, -0.12),
    ]
    bm_add_lathe(bm_star, spire_prof, segments=12, mat_idx=0)

    # Primary & orthogonal deeply beveled 8-pointed Bethlehem stars (alternating tall cardinal & secondary diagonal rays)
    for plane_rot, r_card, r_diag, r_in, d_star, core_mat in [
        ((0.0, 0.0, 0.0), 0.84, 0.58, 0.24, 0.22, 1),
        ((0.0, 0.0, math.pi * 0.5), 0.78, 0.54, 0.22, 0.19, 1),
    ]:
        xf = Euler(plane_rot, "XYZ").to_matrix().to_4x4()
        vf = bm_star.verts.new(xf @ Vector((0.0, -d_star, 0.0)))
        vb = bm_star.verts.new(xf @ Vector((0.0, d_star, 0.0)))
        ring_v = []
        for si in range(16):
            ang = 2.0 * math.pi * si / 16.0 + math.pi * 0.5
            if si % 4 == 0:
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
            f1.material_index = core_mat
            f2.material_index = core_mat
        # Beveled antique brass outline ribs along all 8 rays for sculptural architectural definition
        for ri in range(8):
            ang = 2.0 * math.pi * ri / 8.0 + math.pi * 0.5
            rr = r_card if (ri % 2 == 0) else r_diag
            p_tip = xf @ Vector((rr * math.cos(ang), 0.0, rr * math.sin(ang)))
            bm_add_bar(bm_star, (0.0, 0.0, 0.0), (p_tip.x, p_tip.y, p_tip.z), width=0.036, thickness=0.036, mat_idx=0)
            bm_add_sphere(bm_star, (p_tip.x, p_tip.y, p_tip.z), 0.042, u_segs=8, v_segs=6, mat_idx=1)

    # 8 Diagonal 3D Moravian volumetric pyramid rays pointing into all 3D octants
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                d_vec = Vector((sx, sy, sz)).normalized()
                tip = d_vec * 0.48
                bm_add_bar(bm_star, (0.0, 0.0, 0.0), (tip.x, tip.y, tip.z), width=0.048, thickness=0.048, mat_idx=0)
                bm_add_sphere(bm_star, (tip.x, tip.y, tip.z), 0.038, u_segs=6, v_segs=5, mat_idx=1)

    # Concentric antique brass halo ring framing the radiant central jewel core
    halo_pts = [Vector((0.36 * math.cos(2.0 * math.pi * k / 24.0), 0.0, 0.36 * math.sin(2.0 * math.pi * k / 24.0))) for k in range(24)]
    bm_add_tube_along_points(bm_star, halo_pts, radius=0.022, segments=6, closed=True, mat_idx=0)
    bm_add_sphere(bm_star, (0.0, 0.0, 0.0), 0.21, u_segs=14, v_segs=10, mat_idx=1)

    create_mesh_object(
        "TreeStar",
        bm_star,
        col,
        materials=[mats["Mat_BrushedBrass"], mats["Mat_StarGlow"]],
        location=to_blender(0.0, 13.72, 0.0),
        parent=root,
        smooth_angle_deg=28.0,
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
        segments=8,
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
            segments=7,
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
            u_segs=10,
            v_segs=5,
            seed=seed + (21 if sx > 0 else 29),
            mat_idx=3,
        )
        bm_add_snowdrift_mound(
            bm,
            (sx * (hw + 0.16), hd + 0.14, 0.02),
            0.54,
            0.50,
            0.32,
            u_segs=10,
            v_segs=5,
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
        bm_add_box(bm, (sh_x, 0.0, 1.56), (0.055, 0.94, 0.98), mat_idx=1, bevel=0.008)
        bm_add_box(bm, (sh_x + sx * 0.015, 0.0, 1.56), (0.04, 0.78, 0.82), mat_idx=0)
        for hz in (1.28, 1.84):
            bm_add_box(bm, (sh_x + sx * 0.036, 0.0, hz), (0.018, 0.74, 0.055), mat_idx=4)

    # Front lower wainscot wall + projecting serving counter ledge + carved corbel brackets
    bm_add_box(bm, (0.0, -hd + t * 0.5, counter_h * 0.5 + 0.06), (width, t, counter_h - 0.06), mat_idx=0)
    bm_add_box(bm, (0.0, -hd - 0.16, counter_h + 0.04), (width + 0.14, 0.56, 0.08), mat_idx=1, bevel=0.015)
    for cx in (-hw + 0.32, 0.0, hw - 0.32):
        bm_add_box(bm, (cx, -hd - 0.18, counter_h - 0.15), (0.10, 0.34, 0.24), rot=(0.55, 0.0, 0.0), mat_idx=1)

    # Corner structural timber posts + front header fascia beam + Bavarian diagonal corner knee-braces
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            bm_add_box(bm, (sx * (hw - 0.09), sy * (hd - 0.09), wall_h * 0.5 + 0.12), (0.19, 0.19, wall_h + 0.08), mat_idx=1)
        # Decorative carved knee-braces angling from front corner posts to header beam & side eave plates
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
        # Forged wrought-iron corner joinery strap bracket on front post capital
        bm_add_box(bm, (sx * (hw - 0.09), -hd - 0.015, wall_h - 0.02), (0.21, 0.03, 0.18), mat_idx=4)
    bm_add_box(bm, (0.0, -hd + 0.08, wall_h + 0.02), (width + 0.20, 0.20, 0.22), mat_idx=1)

    # Rear shelving inside chalet
    for sz in (1.02, 1.56, 2.04):
        bm_add_box(bm, (0.0, hd - 0.36, sz), (width - 0.45, 0.42, 0.05), mat_idx=0)

    # Hinged wooden counter shutter propped open upward as awning + forged iron strap hinges & scroll brackets
    if has_shutter_canopy:
        shutter_h = 0.78
        sh_cy = -hd - 0.44
        sh_cz = wall_h - 0.22
        sh_rot = (0.30, 0.0, 0.0)
        bm_add_box(bm, (0.0, sh_cy, sh_cz), (width - 0.36, shutter_h, 0.055), rot=sh_rot, mat_idx=0)
        # Raised timber perimeter frame & cross-battens on underside of hinged shutter
        for sx in (-1.0, 1.0):
            bm_add_box(bm, (sx * (hw - 0.24), sh_cy, sh_cz - 0.03), (0.09, shutter_h - 0.04, 0.035), rot=sh_rot, mat_idx=1)
        bm_add_box(bm, (0.0, sh_cy, sh_cz - 0.03), (width - 0.42, 0.08, 0.035), rot=sh_rot, mat_idx=1)
        # 3 forged wrought-iron strap hinges along top shutter pivot
        for hx in (-hw + 0.42, 0.0, hw - 0.42):
            bm_add_box(bm, (hx, -hd - 0.20, wall_h - 0.14), (0.065, 0.38, 0.022), rot=sh_rot, mat_idx=4)
            bm_add_sphere(bm, (hx, -hd - 0.04, wall_h - 0.10), 0.022, u_segs=6, v_segs=5, mat_idx=10)
        # Forged wrought-iron stay rods + curved decorative scroll braces
        for sx in (-1.0, 1.0):
            px_s = sx * (hw - 0.24)
            bm_add_bar(bm, (px_s, -hd - 0.02, wall_h - 0.74), (px_s, -hd - 0.74, wall_h - 0.28), width=0.028, thickness=0.028, mat_idx=4)
            bm_add_wrought_iron_scroll(
                bm,
                (px_s, -hd - 0.04, wall_h - 0.62),
                (px_s, -hd - 0.56, wall_h - 0.24),
                bulge=(0.0, -0.08, -0.08),
                radius=0.014,
                steps=10,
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
        # Carved dark-timber gable trim beams
        bm_add_bar(bm, (sx * (hw + 0.01), -hd, roof_base_z), (sx * (hw + 0.01), 0.0, roof_base_z + roof_h), width=0.09, thickness=0.12, mat_idx=1)
        bm_add_bar(bm, (sx * (hw + 0.01), hd, roof_base_z), (sx * (hw + 0.01), 0.0, roof_base_z + roof_h), width=0.09, thickness=0.12, mat_idx=1)
        bm_add_box(bm, (sx * (hw + 0.01), 0.0, roof_base_z), (0.09, depth + 0.08, 0.12), mat_idx=1)
        # Festive evergreen pine wreath with crimson velvet bow centered on each chalet side gable!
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

    # Steeply pitched wooden shingle roof (front & back slopes) + thick scalloped pillowy snow blankets
    eave_f = 0.76
    eave_b = 0.50
    roof_w = width + 0.80
    slope_f = math.hypot(hd + eave_f, roof_h + 0.18)
    slope_b = math.hypot(hd + eave_b, roof_h + 0.18)
    ang_f = math.atan2(roof_h, hd)
    ang_b = math.atan2(roof_h, hd)

    # Front roof shingle deck + sculpted overhanging snow blanket with wind-scalloped eave
    bm_add_box(bm, (0.0, -(hd * 0.5 + 0.17), roof_base_z + roof_h * 0.5 - 0.04), (roof_w, slope_f, 0.12), rot=(ang_f, 0.0, 0.0), mat_idx=2)
    bm_add_snow_blanket_slope(
        bm,
        center=(0.0, -(hd * 0.5 + 0.18), roof_base_z + roof_h * 0.5 + 0.04),
        width=roof_w + 0.08,
        slope_len=slope_f + 0.10,
        thickness=0.20,
        rot=(ang_f, 0.0, 0.0),
        eave_dir=-1.0,
        nx=14,
        ny=5,
        seed=seed + 71,
        mat_idx=3,
    )
    # Back roof shingle deck + sculpted overhanging snow blanket
    bm_add_box(bm, (0.0, hd * 0.5 + 0.10, roof_base_z + roof_h * 0.5 - 0.02), (roof_w, slope_b, 0.12), rot=(-ang_b, 0.0, 0.0), mat_idx=2)
    bm_add_snow_blanket_slope(
        bm,
        center=(0.0, hd * 0.5 + 0.11, roof_base_z + roof_h * 0.5 + 0.06),
        width=roof_w + 0.08,
        slope_len=slope_b + 0.08,
        thickness=0.19,
        rot=(-ang_b, 0.0, 0.0),
        eave_dir=1.0,
        nx=12,
        ny=4,
        seed=seed + 79,
        mat_idx=3,
    )
    # Rounded pillow snow ridge roll + carved turned wooden roof finials at both gable peaks!
    bm_add_cylinder(bm, (0.0, 0.0, roof_base_z + roof_h + 0.17), 0.17, 0.17, roof_w + 0.10, segments=10, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=3)
    finial_prof = [(0.055, 0.0), (0.042, 0.16), (0.064, 0.26), (0.032, 0.42), (0.012, 0.56)]
    for sx in (-1.0, 1.0):
        fx_fin = sx * (roof_w * 0.5 - 0.08)
        bm_add_lathe(bm, finial_prof, center=(fx_fin, 0.0, roof_base_z + roof_h + 0.08), segments=8, mat_idx=1)
        bm_add_sphere(bm, (fx_fin, 0.0, roof_base_z + roof_h + 0.66), 0.048, u_segs=8, v_segs=6, mat_idx=10)

    # Carved Bavarian Scalloped Fascia Trim Board along the front chalet roof eave!
    fe_y = -(hd + eave_f * 0.85)
    fe_z = roof_base_z - 0.25
    bm_add_scalloped_fascia(
        bm,
        center=(0.0, fe_y + 0.04, fe_z - 0.02),
        width=roof_w - 0.06,
        board_h=0.22,
        thickness=0.045,
        num_scallops=max(12, int(round(roof_w * 3.2))),
        mat_idx=0,
    )

    # Rich clusters of tapered crystalline hanging icicles along front, rear & sloping side roof eaves!
    bm_add_icicle_cluster(
        bm,
        (-roof_w * 0.46, fe_y - 0.06, fe_z - 0.06),
        (roof_w * 0.46, fe_y - 0.06, fe_z - 0.06),
        num_clusters=9,
        seed=seed + 83,
        mat_idx=9,
        min_len=0.16,
        max_len=0.44,
        max_rad=0.022,
    )
    be_y = hd + eave_b * 0.85
    be_z = roof_base_z - 0.16
    bm_add_icicle_cluster(
        bm,
        (-roof_w * 0.44, be_y + 0.05, be_z - 0.04),
        (roof_w * 0.44, be_y + 0.05, be_z - 0.04),
        num_clusters=5,
        seed=seed + 89,
        mat_idx=9,
        min_len=0.14,
        max_len=0.34,
        max_rad=0.019,
    )
    for sx in (-1.0, 1.0):
        ex = sx * (roof_w * 0.5 - 0.03)
        bm_add_icicle_cluster(
            bm,
            (ex, fe_y + 0.08, fe_z - 0.02),
            (ex, -0.15, roof_base_z + roof_h - 0.10),
            num_clusters=4,
            seed=seed + (97 if sx > 0 else 103),
            mat_idx=9,
            min_len=0.14,
            max_len=0.34,
            max_rad=0.018,
        )

    # Interior warm tungsten pendant lamps (2 hanging fixtures)
    for lx in (-width * 0.24, width * 0.24):
        bm_add_cylinder(bm, (lx, -0.15, wall_h + 0.42), 0.012, 0.012, 0.65, segments=6, mat_idx=4)
        bm_add_cylinder(bm, (lx, -0.15, wall_h + 0.06), 0.22, 0.07, 0.14, segments=12, mat_idx=4)
        bm_add_sphere(bm, (lx, -0.15, wall_h - 0.02), 0.085, u_segs=10, v_segs=8, mat_idx=5)

    # Evergreen pine garland swag + sculpted crimson velvet bows + warm fairy bulbs across front eaves
    gar_pts = []
    for gi in range(17):
        u = gi / 16.0
        gx = -hw + width * u
        sag = -0.18 * abs(math.sin(math.pi * 2.0 * u))
        gar_pts.append(Vector((gx, -hd - 0.12, wall_h - 0.04 + sag)))
    bm_add_tube_along_points(bm, gar_pts, radius=0.082, segments=6, closed=False, mat_idx=6)
    for gi in range(1, 16, 2):
        gp = gar_pts[gi]
        bm_add_sphere(bm, (gp.x, gp.y - 0.06, gp.z - 0.03), 0.038, u_segs=6, v_segs=5, mat_idx=5)
    for bx in (-hw + 0.14, hw - 0.14):
        bm_add_box(bm, (bx, -hd - 0.18, wall_h - 0.04), (0.24, 0.08, 0.14), mat_idx=7, bevel=0.015)
        bm_add_box(bm, (bx - 0.05, -hd - 0.18, wall_h - 0.18), (0.06, 0.05, 0.22), rot=(0.0, 0.15, 0.0), mat_idx=7)
        bm_add_box(bm, (bx + 0.05, -hd - 0.18, wall_h - 0.18), (0.06, 0.05, 0.22), rot=(0.0, -0.15, 0.0), mat_idx=7)

    # Carved Bavarian Front Gable Dormer Pediment rising cleanly ABOVE the front roof slope!
    # Houses the crimson timber fascia signboard + hero festive evergreen pine wreath with ZERO roof clipping!
    ped_hw = 1.06
    ped_h = 0.98
    ped_fy = -(hd + 0.42)
    ped_by = 0.08
    ped_z0 = wall_h + 0.10
    # Lower dormer box bridging cleanly down into the sloped roof (zero gap!)
    bm_add_box(bm, (0.0, (ped_fy + ped_by) * 0.5, ped_z0 - 0.18), (ped_hw * 1.98, ped_by - ped_fy, 0.42), mat_idx=0)
    # Front gable triangle wall & side dormer cheeks extending cleanly back into main roof
    pf_l = bm.verts.new(Vector((-ped_hw, ped_fy, ped_z0)))
    pf_r = bm.verts.new(Vector((ped_hw, ped_fy, ped_z0)))
    pf_t = bm.verts.new(Vector((0.0, ped_fy, ped_z0 + ped_h)))
    pb_l = bm.verts.new(Vector((-ped_hw, ped_by, ped_z0)))
    pb_r = bm.verts.new(Vector((ped_hw, ped_by, ped_z0)))
    pb_t = bm.verts.new(Vector((0.0, ped_by, ped_z0 + ped_h)))
    for verts_f in [(pf_l, pf_r, pf_t), (pf_r, pb_r, pb_t, pf_t), (pb_l, pf_l, pf_t, pb_t)]:
        f_ped = bm.faces.new(verts_f)
        f_ped.material_index = 0
    # Carved dark-timber front gable bargeboards, vertical king-post & horizontal cornice beam
    bm_add_bar(bm, (-ped_hw - 0.12, ped_fy - 0.04, ped_z0 - 0.08), (0.0, ped_fy - 0.04, ped_z0 + ped_h + 0.04), width=0.085, thickness=0.095, mat_idx=1)
    bm_add_bar(bm, (ped_hw + 0.12, ped_fy - 0.04, ped_z0 - 0.08), (0.0, ped_fy - 0.04, ped_z0 + ped_h + 0.04), width=0.085, thickness=0.095, mat_idx=1)
    bm_add_box(bm, (0.0, ped_fy - 0.02, ped_z0 - 0.02), (ped_hw * 2.18, 0.11, 0.11), mat_idx=1)
    # Framed crimson chalet fascia signboard mounted cleanly across the lower pediment front!
    bm_add_box(bm, (0.0, ped_fy - 0.08, ped_z0 - 0.02), (ped_hw * 1.72, 0.07, 0.25), mat_idx=7, bevel=0.01)
    bm_add_box(bm, (0.0, ped_fy - 0.05, ped_z0 - 0.02), (ped_hw * 1.80, 0.06, 0.31), mat_idx=1)
    for sx in (-1.0, 1.0):
        for sz_off in (-0.09, 0.09):
            bm_add_sphere(bm, (sx * (ped_hw * 0.82), ped_fy - 0.12, ped_z0 - 0.02 + sz_off), 0.024, u_segs=6, v_segs=5, mat_idx=10)
    # Mini pitched shingle roof + thick snow cap crowning the front Bavarian pediment
    ped_depth = (ped_by - ped_fy) + 0.36
    ped_cy = (ped_fy + ped_by) * 0.5 - 0.12
    ped_slope = math.hypot(ped_hw + 0.26, ped_h + 0.08)
    ped_ang = math.atan2(ped_h, ped_hw)
    for sx in (-1.0, 1.0):
        bm_add_box(bm, (sx * (ped_hw * 0.5 + 0.06), ped_cy, ped_z0 + ped_h * 0.5 + 0.03), (ped_slope, ped_depth, 0.09), rot=(0.0, sx * ped_ang, 0.0), mat_idx=2)
        bm_add_box(bm, (sx * (ped_hw * 0.5 + 0.06), ped_cy, ped_z0 + ped_h * 0.5 + 0.12), (ped_slope + 0.05, ped_depth + 0.06, 0.12), rot=(0.0, sx * ped_ang, 0.0), mat_idx=3, bevel=0.02)
    bm_add_cylinder(bm, (0.0, ped_cy, ped_z0 + ped_h + 0.15), 0.12, 0.12, ped_depth + 0.08, segments=8, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=3)
    bm_add_lathe(bm, [(0.044, 0.0), (0.030, 0.18), (0.048, 0.28), (0.014, 0.44)], center=(0.0, ped_fy - 0.14, ped_z0 + ped_h + 0.14), segments=8, mat_idx=1)
    bm_add_sphere(bm, (0.0, ped_fy - 0.14, ped_z0 + ped_h + 0.60), 0.040, u_segs=8, v_segs=6, mat_idx=10)

    # Festive Hero Evergreen Pine Wreath with Crimson Velvet Bow mounted proudly in the front Bavarian gable peak!
    bm_add_pine_wreath(
        bm,
        center=(0.0, ped_fy - 0.08, ped_z0 + ped_h * 0.50),
        radius=0.25,
        tube_r=0.058,
        facing="-Y",
        seed=seed + 109,
        mat_needles=6,
        mat_bow=7,
        mat_gold=10,
        mat_bulb=5,
    )

    return bm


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

    # Hero Copper Cauldron (Interact_Stall1_Gluhwein) + Secondary Cauldron + Mugs + Garnishes + Chalkboard + Barrels
    bm_caul = bmesh.new()
    # Main copper cauldron on iron warming ring (centered on counter)
    bm_add_cylinder(bm_caul, (0.0, 0.0, 0.04), 0.27, 0.25, 0.08, segments=16, mat_idx=1)
    caul_prof = [(0.16, 0.06), (0.31, 0.16), (0.34, 0.30), (0.28, 0.44), (0.31, 0.49), (0.25, 0.49), (0.24, 0.40)]
    bm_add_lathe(bm_caul, caul_prof, center=(0.0, 0.0, 0.0), segments=20, mat_idx=0, cap_top=False)
    # Glowing spiced mulled wine liquid surface inside
    bm_add_cylinder(bm_caul, (0.0, 0.0, 0.41), 0.25, 0.25, 0.02, segments=16, mat_idx=3)
    # Brass ladle resting in cauldron
    bm_add_cylinder(bm_caul, (0.12, -0.06, 0.56), 0.012, 0.012, 0.44, segments=8, rot=(0.25, 0.45, 0.0), mat_idx=2)
    bm_add_sphere(bm_caul, (0.02, -0.02, 0.40), 0.065, u_segs=10, v_segs=6, mat_idx=2)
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

    # Additional Stall 1 props (second cauldron, mugs, cinnamon/orange bowl, chalkboard menu, oak barrels outside)
    bm_p1 = bmesh.new()
    # Second copper cauldron
    bm_add_lathe(bm_p1, [(r * 0.82, z * 0.85) for r, z in caul_prof], center=(0.58, -1.58, 1.00), segments=18, mat_idx=0, cap_top=False)
    bm_add_cylinder(bm_p1, (0.58, -1.58, 1.35), 0.20, 0.20, 0.02, segments=14, mat_idx=6)
    # Ceramic Gluhwein mugs along counter & stacked
    for mx, my, mz in [
        (-1.42, -1.62, 1.06), (-1.22, -1.68, 1.06), (-1.04, -1.58, 1.06),
        (-1.32, -1.64, 1.18), (1.12, -1.65, 1.06), (1.32, -1.58, 1.06), (1.50, -1.66, 1.06),
    ]:
        bm_add_cylinder(bm_p1, (mx, my, mz), 0.048, 0.052, 0.115, segments=12, mat_idx=2)
        bm_add_box(bm_p1, (mx + 0.055, my, mz), (0.035, 0.016, 0.065), mat_idx=2)
    # Wooden bowl of orange garnishes & cinnamon sticks
    bm_add_lathe(bm_p1, [(0.08, 0.0), (0.17, 0.04), (0.19, 0.10), (0.16, 0.10)], center=(0.12, -1.68, 1.00), segments=14, mat_idx=4)
    for ox, oy, oz in [(0.08, -1.68, 1.09), (0.16, -1.66, 1.09), (0.11, -1.72, 1.11)]:
        bm_add_sphere(bm_p1, (ox, oy, oz), 0.042, u_segs=8, v_segs=6, mat_idx=3)
    for ci in range(5):
        bm_add_cylinder(bm_p1, (0.28 + ci * 0.022, -1.72, 1.02), 0.009, 0.009, 0.14, segments=6, rot=(1.45, 0.0, 0.2 * ci), mat_idx=4)
    # Wine bottles lined on back shelves
    for bi in range(10):
        bx = -1.55 + bi * 0.34
        bm_add_cylinder(bm_p1, (bx, 1.12, 1.21), 0.045, 0.045, 0.24, segments=10, mat_idx=6)
        bm_add_cylinder(bm_p1, (bx, 1.12, 1.38), 0.022, 0.016, 0.12, segments=8, mat_idx=6)
    # Hinged A-frame chalkboard menu outside front-left
    cb_x, cb_y = -2.45, -2.05
    bm_add_box(bm_p1, (cb_x, cb_y - 0.16, 0.56), (0.68, 0.06, 1.12), rot=(-0.18, 0.0, 0.32), mat_idx=4)
    bm_add_box(bm_p1, (cb_x, cb_y - 0.18, 0.58), (0.56, 0.04, 0.90), rot=(-0.18, 0.0, 0.32), mat_idx=5)
    bm_add_box(bm_p1, (cb_x, cb_y + 0.16, 0.56), (0.68, 0.06, 1.12), rot=(0.18, 0.0, 0.32), mat_idx=4)
    # Two banded oak wine barrels outside front-right & side + warm glowing brass tabletop storm lanterns + base snow cushions
    barrel_prof = [(0.26, 0.0), (0.33, 0.22), (0.36, 0.48), (0.33, 0.74), (0.26, 0.96)]
    for b_idx, (bx, by) in enumerate([(2.32, -1.75), (2.55, -0.95)]):
        bm_add_lathe(bm_p1, barrel_prof, center=(bx, by, 0.0), segments=16, mat_idx=7)
        for hz, hr in [(0.14, 0.315), (0.48, 0.368), (0.82, 0.315)]:
            bm_add_cylinder(bm_p1, (bx, by, hz), hr, hr, 0.045, segments=16, mat_idx=1, cap_ends=False)
        # Ceramic Gluhwein mug resting near barrel rim
        bm_add_cylinder(bm_p1, (bx - 0.11, by - 0.08, 1.02), 0.048, 0.052, 0.11, segments=10, mat_idx=2)
        # Warm glowing antique brass tabletop storm lantern centered atop each oak barrel!
        bm_add_storm_lantern(
            bm_p1,
            center=(bx + 0.06, by + 0.04, 0.96),
            scale=0.92 if b_idx == 0 else 0.84,
            mat_brass=8,
            mat_bulb=9,
            mat_iron=1,
            hanging=False,
        )
        # Soft snow pillow tucked around base of oak barrel
        bm_add_snowdrift_mound(bm_p1, (bx + 0.14, by + 0.10, 0.01), 0.42, 0.40, 0.17, u_segs=10, v_segs=4, seed=181 + b_idx, mat_idx=10)

    create_mesh_object(
        "Stall_1_Props",
        bm_p1,
        col,
        materials=[
            mats["Mat_Copper"], mats["Mat_CastIron"], mats["Mat_CeramicMug"],
            mats["Mat_Orange"], mats["Mat_SpruceTimber"], mats["Mat_Chalkboard"],
            mats["Mat_VelvetRed"], mats["Mat_OakBarrel"],
            mats["Mat_BrushedBrass"], mats["Mat_WarmBulb"], mats["Mat_Snow"],
        ],
        parent=s1_root,
        uv_scale=1.0,
        smooth_angle_deg=40.0,
    )
    collider_info.append({"name": "UCX_Stall_1_Gluhwein", "tx": s1x, "tz": s1z, "yaw": s1_yaw, "w": 4.6, "d": 3.4, "h": 3.6})

    # -------------------------------------------------------------------------
    # STALL 2: Glasblaeserei (Hand-Blown Glass Ornaments) at (-7.5, 0, -12.5)
    # -------------------------------------------------------------------------
    s2_name, (s2x, _, s2z), (t2x, _, t2z) = STALL_SPECS[1]
    s2_root, s2_yaw = make_stall_root(s2_name, s2x, s2z, t2x, t2z)
    bm_s2 = _build_chalet_shell_bm(width=4.2, depth=2.9, wall_h=2.55, roof_h=1.45, seed=202)
    create_mesh_object("Stall_2_Shell", bm_s2, col, materials=shell_mats, parent=s2_root, uv_scale=0.55)

    # Backlit frosted display case (`Interact_Stall2_Ornaments`) + velvet tiered shelves
    bm_case = bmesh.new()
    bm_add_box(bm_case, (0.0, 0.0, 0.34), (1.35, 0.52, 0.68), mat_idx=0)  # velvet base & frame
    bm_add_box(bm_case, (0.0, 0.04, 0.38), (1.22, 0.42, 0.56), mat_idx=2)  # frosted backlit panel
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

    # Velvet tiered risers & glassblowing pipes
    bm_p2 = bmesh.new()
    for step_i, (sy, sz, sw) in enumerate([(-1.58, 1.04, 3.8), (-1.22, 1.14, 3.6), (1.02, 1.08, 3.6), (1.02, 1.62, 3.6)]):
        bm_add_box(bm_p2, (0.0, sy, sz), (sw, 0.38, 0.08), mat_idx=0)
    # Brass glassblowing pipes on side rack
    for pi in range(4):
        bm_add_cylinder(bm_p2, (1.65, -0.40 + pi * 0.22, 1.55), 0.014, 0.014, 1.35, segments=8, rot=(0.12, 0.08, 0.0), mat_idx=1)
    create_mesh_object(
        "Stall_2_VelvetShelves",
        bm_p2,
        col,
        materials=[mats["Mat_VelvetRed"], mats["Mat_BrushedBrass"]],
        parent=s2_root,
        smooth_angle_deg=35.0,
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
            # Classic glossy bauble sphere
            bm_add_sphere(bm_b, (0.0, 0.0, 0.0), 0.11, u_segs=16, v_segs=12, mat_idx=0)
            bm_add_cylinder(bm_b, (0.0, 0.0, 0.115), 0.028, 0.022, 0.04, segments=10, mat_idx=1)
        elif oi % 3 == 1:
            # Hand-blown teardrop finial ornament
            fin_prof = [(0.008, -0.15), (0.04, -0.08), (0.105, -0.01), (0.095, 0.06), (0.035, 0.12), (0.018, 0.16)]
            bm_add_lathe(bm_b, fin_prof, segments=16, mat_idx=0)
            bm_add_cylinder(bm_b, (0.0, 0.0, 0.165), 0.022, 0.018, 0.035, segments=10, mat_idx=1)
        else:
            # Ornate onion-dome glass bauble
            on_prof = [(0.01, -0.12), (0.09, -0.05), (0.115, 0.02), (0.075, 0.08), (0.025, 0.13)]
            bm_add_lathe(bm_b, on_prof, segments=16, mat_idx=0)
            bm_add_cylinder(bm_b, (0.0, 0.0, 0.14), 0.024, 0.020, 0.035, segments=10, mat_idx=1)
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
    # STALL 3: WoodToys (Wooden Christmas Carousel & Nutcrackers) at (7.5, 0, -12.5)
    # -------------------------------------------------------------------------
    s3_name, (s3x, _, s3z), (t3x, _, t3z) = STALL_SPECS[2]
    s3_root, s3_yaw = make_stall_root(s3_name, s3x, s3z, t3x, t3z)
    bm_s3 = _build_chalet_shell_bm(width=4.2, depth=2.9, wall_h=2.55, roof_h=1.45, seed=303)
    create_mesh_object("Stall_3_Shell", bm_s3, col, materials=shell_mats, parent=s3_root, uv_scale=0.55)

    # Stationary carved octagonal base of the Christmas Pyramid / Carousel (`Interact_Stall3_Toys`)
    bm_cbase = bmesh.new()
    bm_add_cylinder(bm_cbase, (0.0, 0.0, 0.06), 0.44, 0.40, 0.12, segments=8, mat_idx=0)
    # 4 corner brass candle holders around the base (classic Erzgebirge Christmas pyramid!)
    for ci in range(4):
        ca = ci * math.pi * 0.5 + math.pi * 0.25
        cx, cy = 0.46 * math.cos(ca), 0.46 * math.sin(ca)
        bm_add_cylinder(bm_cbase, (cx, cy, 0.08), 0.06, 0.05, 0.03, segments=10, mat_idx=1)
        bm_add_cylinder(bm_cbase, (cx, cy, 0.16), 0.022, 0.022, 0.14, segments=8, mat_idx=2)
        bm_add_sphere(bm_cbase, (cx, cy, 0.245), 0.022, u_segs=6, v_segs=5, mat_idx=3)
    # Outer arched wooden frame pillars supporting the top bearing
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
    # Central turned spire + rotating turntable platform
    bm_add_cylinder(bm_rot, (0.0, 0.0, 0.50), 0.025, 0.018, 0.98, segments=10, mat_idx=0)
    bm_add_cylinder(bm_rot, (0.0, 0.0, 0.15), 0.28, 0.28, 0.04, segments=16, mat_idx=1)
    # 4 miniature painted carousel horses / wooden figurines on brass poles
    for hi in range(4):
        ha = hi * math.pi * 0.5
        hx, hy = 0.20 * math.cos(ha), 0.20 * math.sin(ha)
        bm_add_cylinder(bm_rot, (hx, hy, 0.34), 0.008, 0.008, 0.36, segments=6, mat_idx=3)
        body_mat = 1 if (hi % 2 == 0) else 2
        bm_add_box(bm_rot, (hx, hy, 0.30), (0.06, 0.13, 0.07), rot=(0.0, 0.0, ha), mat_idx=body_mat)
        bm_add_box(bm_rot, (hx, hy, 0.37), (0.045, 0.05, 0.07), rot=(0.35, 0.0, ha), mat_idx=0)
    # Upper wooden propeller fan hub & 8 angled impeller blades (classic German Weihnachtspyramide!)
    bm_add_sphere(bm_rot, (0.0, 0.0, 1.00), 0.065, u_segs=10, v_segs=8, mat_idx=3)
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

    # Painted Nutcracker Soldiers, Spinning Tops, Workbench
    bm_p3 = bmesh.new()
    # 4 Painted Nutcracker soldiers flanking the counter & on shelves
    for nx, ny, nz, sc, coat_m in [
        (-1.35, -1.58, 1.00, 1.0, 1), (-0.98, -1.58, 1.00, 0.85, 2),
        (1.02, -1.58, 1.00, 0.90, 1), (1.38, -1.58, 1.00, 1.10, 2),
        (-1.20, 1.10, 1.04, 0.95, 1), (1.15, 1.10, 1.04, 0.95, 2),
    ]:
        # Base plinth, boots, tunic, head, beard, tall shako hat, brass buttons
        bm_add_cylinder(bm_p3, (nx, ny, nz + 0.03 * sc), 0.09 * sc, 0.09 * sc, 0.06 * sc, segments=10, mat_idx=0)
        bm_add_cylinder(bm_p3, (nx - 0.03 * sc, ny, nz + 0.14 * sc), 0.028 * sc, 0.028 * sc, 0.18 * sc, segments=8, mat_idx=4)
        bm_add_cylinder(bm_p3, (nx + 0.03 * sc, ny, nz + 0.14 * sc), 0.028 * sc, 0.028 * sc, 0.18 * sc, segments=8, mat_idx=4)
        bm_add_cylinder(bm_p3, (nx, ny, nz + 0.34 * sc), 0.075 * sc, 0.085 * sc, 0.24 * sc, segments=10, mat_idx=coat_m)
        bm_add_sphere(bm_p3, (nx, ny, nz + 0.51 * sc), 0.068 * sc, u_segs=10, v_segs=8, mat_idx=0)
        bm_add_box(bm_p3, (nx, ny - 0.065 * sc, nz + 0.47 * sc), (0.065 * sc, 0.03 * sc, 0.09 * sc), mat_idx=5)  # white beard
        bm_add_cylinder(bm_p3, (nx, ny, nz + 0.65 * sc), 0.072 * sc, 0.082 * sc, 0.17 * sc, segments=10, mat_idx=4)  # shako hat
        bm_add_box(bm_p3, (nx, ny - 0.078 * sc, nz + 0.35 * sc), (0.09 * sc, 0.02 * sc, 0.025 * sc), mat_idx=3)  # brass belt
    # Wooden spinning tops along front counter
    top_prof = [(0.004, 0.0), (0.055, 0.055), (0.052, 0.075), (0.014, 0.085), (0.012, 0.13)]
    for ti, (tx_l, ty_l) in enumerate([(-0.62, -1.72), (-0.48, -1.68), (0.52, -1.70), (0.68, -1.66)]):
        bm_add_lathe(bm_p3, top_prof, center=(tx_l, ty_l, 1.00), segments=12, mat_idx=1 if (ti % 2 == 0) else 2)
    # Woodcarver's workbench inside back-left
    bm_add_box(bm_p3, (-0.85, 0.45, 0.84), (1.35, 0.68, 0.09), mat_idx=0)
    for lx in (-1.42, -0.28):
        for ly in (0.18, 0.72):
            bm_add_box(bm_p3, (lx, ly, 0.48), (0.09, 0.09, 0.72), mat_idx=0)
    # Wood blocks & chisel on workbench
    bm_add_box(bm_p3, (-0.95, 0.42, 0.96), (0.18, 0.14, 0.16), rot=(0.0, 0.0, 0.25), mat_idx=0)
    bm_add_cylinder(bm_p3, (-0.62, 0.35, 0.90), 0.015, 0.012, 0.26, segments=6, rot=(1.55, 0.0, 0.6), mat_idx=3)

    create_mesh_object(
        "Stall_3_Props",
        bm_p3,
        col,
        materials=[mats["Mat_SpruceTimber"], mats["Mat_ToyRed"], mats["Mat_ToyBlue"], mats["Mat_BrushedBrass"], mats["Mat_CastIron"], mats["Mat_Icing"]],
        parent=s3_root,
        smooth_angle_deg=35.0,
    )
    collider_info.append({"name": "UCX_Stall_3_WoodToys", "tx": s3x, "tz": s3z, "yaw": s3_yaw, "w": 4.5, "d": 3.3, "h": 3.6})

    # -------------------------------------------------------------------------
    # STALL 4: Bakery (Charcoal Brazier, Lebkuchen Hearts, Pretzels) at (11.5, 0, -5.5)
    # -------------------------------------------------------------------------
    s4_name, (s4x, _, s4z), (t4x, _, t4z) = STALL_SPECS[3]
    s4_root, s4_yaw = make_stall_root(s4_name, s4x, s4z, t4x, t4z)
    bm_s4 = _build_chalet_shell_bm(width=4.3, depth=3.0, wall_h=2.55, roof_h=1.48, seed=404)
    create_mesh_object("Stall_4_Shell", bm_s4, col, materials=shell_mats, parent=s4_root, uv_scale=0.55)

    # Hanging Lebkuchen Gingerbread Hearts + Pretzel Racks (`Interact_Stall4_Bakery`)
    bm_bak = bmesh.new()
    # Countertop wooden pretzel display rack & golden twisted pretzels
    for rx in (-0.95, 0.95):
        bm_add_box(bm_bak, (rx, -1.56, 1.04), (0.48, 0.36, 0.05), mat_idx=0)
        bm_add_cylinder(bm_bak, (rx, -1.56, 1.36), 0.025, 0.020, 0.64, segments=8, mat_idx=0)
        for pz in (1.22, 1.42, 1.60):
            bm_add_cylinder(bm_bak, (rx, -1.56, pz), 0.012, 0.012, 0.38, segments=6, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=0)
            # Twisted pretzels hanging on pegs
            for side_s in (-0.14, 0.14):
                p_pts = []
                for k in range(13):
                    a = (k / 12.0) * 2.0 * math.pi
                    p_pts.append(Vector((rx + side_s + 0.055 * math.sin(a), -1.56 + 0.015 * math.sin(2 * a), pz - 0.06 + 0.048 * math.cos(a))))
                bm_add_tube_along_points(bm_bak, p_pts, radius=0.016, segments=6, closed=True, mat_idx=1)

    # Sugar-dusted Stollen loaves & wooden pastry tray centered on counter
    bm_add_box(bm_bak, (0.0, -1.58, 1.03), (0.92, 0.44, 0.04), mat_idx=0)
    for sx in (-0.24, 0.24):
        bm_add_sphere(bm_bak, (sx, -1.58, 1.11), 0.14, u_segs=12, v_segs=8, scale=(1.35, 0.80, 0.55), mat_idx=2)

    # 7 Hanging Gingerbread Lebkuchen Hearts on red satin ribbons across the front opening!
    for hi in range(7):
        hx = -1.50 + hi * 0.50
        hz = 2.05 - 0.08 * (hi % 2)
        hy = -1.54
        # Red ribbon up to header
        bm_add_box(bm_bak, (hx, hy, hz + 0.24), (0.022, 0.012, 0.42), mat_idx=3)
        # Heart silhouette (two upper lobes + lower diamond tip) + white icing rim
        bm_add_cylinder(bm_bak, (hx - 0.055, hy, hz + 0.03), 0.072, 0.072, 0.032, segments=12, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=1)
        bm_add_cylinder(bm_bak, (hx + 0.055, hy, hz + 0.03), 0.072, 0.072, 0.032, segments=12, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=1)
        bm_add_box(bm_bak, (hx, hy, hz - 0.025), (0.14, 0.032, 0.14), rot=(0.0, math.pi * 0.25, 0.0), mat_idx=1)
        # Icing border dot
        bm_add_sphere(bm_bak, (hx, hy - 0.02, hz + 0.01), 0.035, u_segs=8, v_segs=6, scale=(1.6, 0.4, 0.9), mat_idx=2)

    # Shift mesh vertices so Interact_Stall4_Bakery origin sits right at front serving counter!
    bmesh.ops.translate(bm_bak, verts=bm_bak.verts, vec=Vector((0.0, 1.56, -1.00)))
    create_mesh_object(
        "Interact_Stall4_Bakery",
        bm_bak,
        col,
        materials=[mats["Mat_SpruceTimber"], mats["Mat_Gingerbread"], mats["Mat_Icing"], mats["Mat_VelvetRed"]],
        location=Vector((0.0, -1.56, 1.00)),
        parent=s4_root,
        smooth_angle_deg=35.0,
    )

    # Outdoor glowing charcoal brazier for Stall 4 + `Socket_FirePit_Stall4`
    bm_brz = bmesh.new()
    # Cast-iron tripod + wide riveted iron roasting bowl + glowing charcoal ember mound + chestnut pan
    for li in range(3):
        la = li * (2.0 * math.pi / 3.0)
        bm_add_cylinder(bm_brz, (0.34 * math.cos(la), 0.34 * math.sin(la), 0.38), 0.032, 0.024, 0.80, segments=8, rot=(0.18 * math.sin(la), -0.18 * math.cos(la), 0.0), mat_idx=0)
    brazier_prof = [(0.24, 0.62), (0.48, 0.72), (0.56, 0.92), (0.52, 0.95), (0.44, 0.82), (0.20, 0.74)]
    bm_add_lathe(bm_brz, brazier_prof, segments=18, mat_idx=0)
    # Glowing charcoal coals heaped in brazier
    bm_add_sphere(bm_brz, (0.0, 0.0, 0.86), 0.40, u_segs=12, v_segs=8, scale=(1.0, 1.0, 0.36), mat_idx=1)
    for ci in range(8):
        ca = ci * 0.78
        cr = 0.14 + (ci % 3) * 0.08
        bm_add_box(bm_brz, (cr * math.cos(ca), cr * math.sin(ca), 0.96), (0.12, 0.08, 0.07), rot=(0.4 * ci, 0.3, ca), mat_idx=1)
    # Brass chestnut roasting grate ring
    bm_add_cylinder(bm_brz, (0.0, 0.0, 1.02), 0.42, 0.42, 0.03, segments=16, mat_idx=2, cap_ends=False)
    create_mesh_object(
        "Stall_4_Brazier",
        bm_brz,
        col,
        materials=[mats["Mat_CastIron"], mats["Mat_Embers"], mats["Mat_BrushedBrass"]],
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
    # STALL 5: Lanterns (Pierced-Brass Star Lanterns & Beeswax Candles) at (-11.0, 0, 7.0)
    # -------------------------------------------------------------------------
    s5_name, (s5x, _, s5z), (t5x, _, t5z) = STALL_SPECS[4]
    s5_root, s5_yaw = make_stall_root(s5_name, s5x, s5z, t5x, t5z)
    bm_s5 = _build_chalet_shell_bm(width=4.2, depth=2.9, wall_h=2.55, roof_h=1.45, seed=505)
    create_mesh_object("Stall_5_Shell", bm_s5, col, materials=shell_mats, parent=s5_root, uv_scale=0.55)

    # Hanging Pierced-Brass Star Lanterns + Stacked Beeswax Pillar Candles (`Interact_Stall5_Lanterns`)
    bm_lan = bmesh.new()
    # 7 staggered hanging pierced-brass star lanterns across front eaves & interior
    lantern_spots = [
        (-1.45, -1.58, 2.02, 0.19), (-0.85, -1.62, 1.88, 0.22), (-0.25, -1.56, 2.10, 0.18),
        (0.32, -1.62, 1.92, 0.23), (0.95, -1.58, 2.06, 0.19), (1.48, -1.60, 1.94, 0.21),
        (0.0, -0.45, 2.15, 0.26),
    ]
    for lx, ly, lz, lrad in lantern_spots:
        bm_add_cylinder(bm_lan, (lx, ly, (lz + 2.52) * 0.5), 0.008, 0.008, max(0.15, 2.52 - lz), segments=6, mat_idx=2)
        _bm_add_star_3d(bm_lan, (lx, ly, lz), outer_r=lrad, inner_r=lrad * 0.42, depth=lrad * 0.35, points=6, rot=(0.0, 0.0, 0.0), mat_idx=0)
        _bm_add_star_3d(bm_lan, (lx, ly, lz), outer_r=lrad * 0.92, inner_r=lrad * 0.36, depth=lrad * 0.30, points=6, rot=(0.0, 0.0, math.pi * 0.5), mat_idx=1)
        bm_add_sphere(bm_lan, (lx, ly, lz), lrad * 0.34, u_segs=8, v_segs=6, mat_idx=1)

    # Stacked clusters of golden beeswax pillar candles on wooden counter risers
    for cx, cy, cw in [(-1.25, -1.58, 0.95), (0.0, -1.58, 1.10), (1.25, -1.58, 0.95)]:
        bm_add_box(bm_lan, (cx, cy, 1.04), (cw, 0.40, 0.07), mat_idx=4)
    candle_defs = [
        (-1.50, -1.60, 0.055, 0.28), (-1.35, -1.54, 0.048, 0.22), (-1.18, -1.62, 0.062, 0.34), (-1.00, -1.56, 0.045, 0.19),
        (-0.34, -1.58, 0.065, 0.36), (-0.15, -1.62, 0.050, 0.24), (0.05, -1.54, 0.072, 0.40), (0.26, -1.60, 0.055, 0.27),
        (0.96, -1.56, 0.058, 0.30), (1.16, -1.62, 0.065, 0.35), (1.36, -1.55, 0.048, 0.21), (1.52, -1.60, 0.052, 0.26),
    ]
    for cx, cy, cr, ch in candle_defs:
        bm_add_cylinder(bm_lan, (cx, cy, 1.075 + ch * 0.5), cr, cr * 0.97, ch, segments=12, mat_idx=3)
        bm_add_cylinder(bm_lan, (cx, cy, 1.075 + ch + 0.015), 0.005, 0.004, 0.03, segments=5, mat_idx=2)
        bm_add_sphere(bm_lan, (cx, cy, 1.075 + ch + 0.038), 0.018, u_segs=6, v_segs=5, scale=(0.7, 0.7, 1.5), mat_idx=1)

    # Brass hurricane storm lanterns at counter corners
    for hx in (-1.75, 1.75):
        bm_add_cylinder(bm_lan, (hx, -1.60, 1.06), 0.10, 0.08, 0.08, segments=12, mat_idx=0)
        bm_add_cylinder(bm_lan, (hx, -1.60, 1.24), 0.075, 0.075, 0.28, segments=12, mat_idx=1)
        bm_add_cylinder(bm_lan, (hx, -1.60, 1.42), 0.11, 0.04, 0.10, segments=12, mat_idx=0)

    # Shift mesh vertices so Interact_Stall5_Lanterns origin sits right at front serving counter!
    bmesh.ops.translate(bm_lan, verts=bm_lan.verts, vec=Vector((0.0, 1.58, -1.00)))
    create_mesh_object(
        "Interact_Stall5_Lanterns",
        bm_lan,
        col,
        materials=[mats["Mat_BrushedBrass"], mats["Mat_WarmBulb"], mats["Mat_CastIron"], mats["Mat_Beeswax"], mats["Mat_SpruceTimber"]],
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
        center=(0.0, canopy_cy, canopy_z + 0.43),
        width=canopy_w + 0.76,
        slope_len=canopy_d + 0.56,
        thickness=0.21,
        rot=(0.24, 0.0, 0.0),
        eave_dir=-1.0,
        nx=18,
        ny=5,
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
        num_scallops=28,
        mat_idx=0,
    )
    # Carved wooden canopy roof finials with brass acorn caps at corners & center crest
    st_fin_prof = [(0.062, 0.0), (0.046, 0.18), (0.072, 0.28), (0.036, 0.46), (0.014, 0.62)]
    for fx in (-canopy_w * 0.5 - 0.22, 0.0, canopy_w * 0.5 + 0.22):
        bm_add_lathe(bm_plat, st_fin_prof, center=(fx, -1.30, canopy_z + 0.72), segments=10, mat_idx=1)
        bm_add_sphere(bm_plat, (fx, -1.30, canopy_z + 1.37), 0.056, u_segs=8, v_segs=6, mat_idx=7)
    # Lush clusters of tapered crystalline hanging icicles along front & side Winterbahn canopy eaves!
    bm_add_icicle_cluster(
        bm_plat,
        (-canopy_w * 0.49, canopy_fe_y - 0.05, canopy_fe_z - 0.08),
        (canopy_w * 0.49, canopy_fe_y - 0.05, canopy_fe_z - 0.08),
        num_clusters=15,
        seed=661,
        mat_idx=9,
        min_len=0.16,
        max_len=0.46,
        max_rad=0.022,
    )
    for sx in (-1.0, 1.0):
        ex = sx * (canopy_w * 0.5 + 0.32)
        bm_add_icicle_cluster(
            bm_plat,
            (ex, canopy_fe_y + 0.10, canopy_fe_z - 0.06),
            (ex, -1.35, canopy_z + 0.62),
            num_clusters=5,
            seed=670 + (1 if sx > 0 else 2),
            mat_idx=9,
            min_len=0.14,
            max_len=0.34,
            max_rad=0.018,
        )
    # Warm hanging station canopy lanterns (ornate brass storm lanterns on iron rods)
    for lx in (-2.85, 0.0, 2.85):
        bm_add_cylinder(bm_plat, (lx, -2.75, canopy_z + 0.14), 0.012, 0.012, 0.40, segments=6, mat_idx=5)
        bm_add_storm_lantern(bm_plat, (lx, -2.75, canopy_z - 0.22), scale=0.88, mat_brass=7, mat_bulb=6, mat_iron=5, hanging=True)

    # Two Slatted Wooden Station Benches with cast-iron scrollwork legs on platform
    for bx in (-3.25, 3.25):
        by = -2.18
        for lx_off in (-0.75, 0.75):
            bm_add_box(bm_plat, (bx + lx_off, by, plat_h + 0.24), (0.07, 0.54, 0.48), mat_idx=5)
            bm_add_box(bm_plat, (bx + lx_off, by + 0.22, plat_h + 0.56), (0.07, 0.08, 0.52), rot=(-0.16, 0.0, 0.0), mat_idx=5)
        for s_off in (-0.16, 0.0, 0.16):
            bm_add_box(bm_plat, (bx, by + s_off, plat_h + 0.48), (1.76, 0.12, 0.045), mat_idx=0)
        for b_off in (0.64, 0.78):
            bm_add_box(bm_plat, (bx, by + 0.24, plat_h + b_off), (1.76, 0.045, 0.11), rot=(-0.16, 0.0, 0.0), mat_idx=0)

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
    for fi, (fx, _, fz) in enumerate(FIRE_BASKET_POSITIONS):
        idx = fi + 1
        bm_fb = bmesh.new()
        # Wide iron ash dish + 4 tripod/quad legs + 10 flared vertical basket ribs + upper/lower iron hoops
        bm_add_cylinder(bm_fb, (0.0, 0.0, 0.10), 0.40, 0.44, 0.07, segments=14, mat_idx=0)
        for leg in range(4):
            la = leg * math.pi * 0.5 + math.pi * 0.25
            bm_add_cylinder(bm_fb, (0.36 * math.cos(la), 0.36 * math.sin(la), 0.18), 0.025, 0.025, 0.38, segments=6, mat_idx=0)
        for rib in range(10):
            ra = rib * (2.0 * math.pi / 10.0)
            bm_add_box(
                bm_fb,
                (0.32 * math.cos(ra), 0.32 * math.sin(ra), 0.54),
                (0.032, 0.024, 0.72),
                rot=(0.24 * math.sin(ra), -0.24 * math.cos(ra), ra),
                mat_idx=0,
            )
        bm_add_cylinder(bm_fb, (0.0, 0.0, 0.88), 0.42, 0.42, 0.045, segments=16, mat_idx=0, cap_ends=False)
        bm_add_cylinder(bm_fb, (0.0, 0.0, 0.28), 0.27, 0.27, 0.045, segments=16, mat_idx=0, cap_ends=False)
        # Glowing charcoal ember bed + crisscrossed burning firewood logs
        bm_add_sphere(bm_fb, (0.0, 0.0, 0.52), 0.28, u_segs=10, v_segs=8, scale=(1.0, 1.0, 0.65), mat_idx=1)
        for l_i in range(5):
            la = l_i * 1.25 + fi * 0.4
            bm_add_cylinder(
                bm_fb,
                (0.08 * math.cos(la), 0.08 * math.sin(la), 0.68),
                0.055,
                0.048,
                0.56,
                segments=7,
                rot=(0.48 * math.sin(la), -0.48 * math.cos(la), la),
                mat_idx=2 if (l_i % 2 == 0) else 1,
            )

        fb_obj = create_mesh_object(
            f"Interact_FireBasket_{idx}",
            bm_fb,
            col,
            materials=[mats["Mat_CastIron"], mats["Mat_Embers"], mats["Mat_FirBark"]],
            location=to_blender(fx, 0.0, fz),
            smooth_angle_deg=35.0,
        )
        create_empty(
            f"Socket_FireBasket_{idx}",
            Vector((0.0, 0.0, 0.88)),
            col,
            parent=fb_obj,
            display_size=0.22,
        )
        furniture_meta["fire_baskets"].append((fx, fz))

    # 3. 3 Festive Snowmen (`Snowman_1..3`)
    snowman_specs = [
        (3.8, -11.2, 0.4),
        (-13.8, 3.2, 1.3),
        (-5.8, 11.6, -0.5),
    ]
    for si, (sx, sz, syaw) in enumerate(snowman_specs):
        bm_sm = bmesh.new()
        bm_add_sphere(bm_sm, (0.0, 0.0, 0.45), 0.52, u_segs=14, v_segs=10, mat_idx=0)
        bm_add_sphere(bm_sm, (0.0, 0.0, 1.12), 0.38, u_segs=14, v_segs=10, mat_idx=0)
        bm_add_sphere(bm_sm, (0.0, 0.0, 1.64), 0.25, u_segs=12, v_segs=10, mat_idx=0)
        # Knit scarf
        bm_add_cylinder(bm_sm, (0.0, 0.0, 1.44), 0.27, 0.27, 0.11, segments=14, mat_idx=1)
        bm_add_box(bm_sm, (0.16, -0.26, 1.24), (0.11, 0.05, 0.36), rot=(0.25, 0.15, 0.0), mat_idx=1)
        # Carrot nose facing -Y Blender (+Z Three.js)
        bm_add_cylinder(bm_sm, (0.0, -0.32, 1.64), 0.038, 0.006, 0.22, segments=8, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        # Coal eyes & buttons
        for ex in (-0.09, 0.09):
            bm_add_sphere(bm_sm, (ex, -0.22, 1.72), 0.028, u_segs=6, v_segs=5, mat_idx=3)
        for bz in (0.98, 1.14, 1.28):
            bm_add_sphere(bm_sm, (0.0, -0.36, bz), 0.032, u_segs=6, v_segs=5, mat_idx=3)
        # Tilted vintage stovepipe hat
        bm_add_cylinder(bm_sm, (0.02, 0.0, 1.88), 0.30, 0.30, 0.04, segments=14, rot=(0.08, 0.12, 0.0), mat_idx=3)
        bm_add_cylinder(bm_sm, (0.04, 0.0, 2.06), 0.19, 0.21, 0.32, segments=14, rot=(0.08, 0.12, 0.0), mat_idx=3)
        # Twig arms
        for side_s in (-1.0, 1.0):
            bm_add_cylinder(bm_sm, (side_s * 0.52, 0.0, 1.22), 0.022, 0.012, 0.62, segments=6, rot=(0.0, side_s * 1.15, 0.0), mat_idx=4)
        create_mesh_object(
            f"Snowman_{si + 1}",
            bm_sm,
            col,
            materials=[mats["Mat_Snow"], mats["Mat_VelvetRed"], mats["Mat_Orange"], mats["Mat_CastIron"], mats["Mat_FirBark"]],
            location=to_blender(sx, 0.0, sz),
            rotation=(0.0, 0.0, syaw),
            smooth_angle_deg=45.0,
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
        bm_add_tube_along_points(bm_fest, pts, radius=0.012, segments=5, closed=False, mat_idx=0)
        for k in range(1, 12, 2):
            bp = pts[k]
            bm_add_sphere(bm_fest, (bp.x, bp.y, bp.z - 0.05), 0.042, u_segs=6, v_segs=5, mat_idx=1)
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
            bm_add_box(bm, (px, sy, 2.86), (0.24, 0.24, 3.68), mat_idx=1, bevel=0.015)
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
        bm_add_box(bm, (px + sx * 0.56, 0.0, 0.28), (0.48, 0.60, 0.72), mat_idx=2, bevel=0.02)
        bm_add_bar(bm, (px + sx * 0.62, 0.0, 0.64), (px + sx * 0.14, 0.0, 3.95), width=0.18, thickness=0.22, mat_idx=1)
        bm_add_box(bm, (px + sx * 0.56, 0.0, 0.68), (0.50, 0.62, 0.06), mat_idx=4, bevel=0.02)

        # Snow-dusted bushy evergreen spruce garland wrapping up each pier!
        sp_pts: list[Vector] = []
        for si in range(28):
            u = si / 27.0
            th = u * 3.0 * 2.0 * math.pi + (0.0 if sx < 0 else math.pi)
            gx = px + 0.34 * math.cos(th)
            gy = 0.42 * math.sin(th)
            gz = 1.12 + u * 3.25
            sp_pts.append(Vector((gx, gy, gz)))
        bm_add_tube_along_points(bm, sp_pts, radius=0.068, segments=6, closed=False, mat_idx=8)
        for si in range(1, 27):
            p = sp_pts[si]
            # Protruding evergreen needle sprig clusters for authentic bushy spruce silhouette
            off_x = 0.055 * math.cos(si * 2.3)
            off_y = 0.055 * math.sin(si * 2.3)
            bm_add_sphere(bm, (p.x + off_x, p.y + off_y, p.z), 0.072, u_segs=6, v_segs=4, scale=(1.15, 1.15, 0.85), mat_idx=8)
            if si % 3 == 2:
                bm_add_sphere(bm, (p.x, p.y, p.z + 0.065), 0.056, u_segs=6, v_segs=4, scale=(1.1, 1.1, 0.60), mat_idx=4)
                bm_add_sphere(bm, (p.x, p.y - 0.055, p.z), 0.036, u_segs=6, v_segs=5, mat_idx=7)

        # Ornate Wrought-Iron Scrollwork Arm + Glowing Front Lantern Globe greeting visitors at South face!
        arm_y0, arm_y1 = -0.34, -0.82
        bm_add_bar(bm, (px, arm_y0, 3.96), (px, arm_y1, 3.96), width=0.038, thickness=0.038, mat_idx=5)
        bm_add_wrought_iron_scroll(bm, (px, arm_y0, 3.38), (px, arm_y1 + 0.08, 3.96), bulge=(0.0, -0.14, -0.10), radius=0.020, steps=12, s_curve=True, mat_idx=5)
        bm_add_wrought_iron_scroll(bm, (px, arm_y0, 4.18), (px, arm_y1 + 0.14, 3.96), bulge=(0.0, -0.06, 0.08), radius=0.015, steps=8, s_curve=False, mat_idx=5)
        bm_add_storm_lantern(bm, (px, arm_y1, 3.66), scale=1.08, mat_brass=6, mat_bulb=7, mat_iron=5, hanging=True)

        # Inner Pier Shoulder Pendant Lantern hanging on curved wrought-iron scrollwork (x = +-2.52m, z = 3.88m -> well clear of head!)
        in_x0, in_x1 = px - sx * 0.14, px - sx * 0.72
        bm_add_wrought_iron_scroll(
            bm,
            (in_x0, 0.0, 3.74),
            (in_x1, 0.0, 4.28),
            bulge=(sx * -0.14, 0.0, -0.12),
            radius=0.020,
            steps=12,
            s_curve=True,
            mat_idx=5,
        )
        bm_add_cylinder(bm, (in_x1, 0.0, 4.16), 0.012, 0.012, 0.24, segments=6, mat_idx=5)
        bm_add_storm_lantern(bm, (in_x1, 0.0, 3.88), scale=1.04, mat_brass=6, mat_bulb=7, mat_iron=5, hanging=True)

        # Sculpted crimson velvet bow at pier capital
        bm_add_box(bm, (px, -0.44, 4.38), (0.34, 0.10, 0.18), mat_idx=9, bevel=0.02)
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
    bm_add_box(bm, (0.0, 0.0, 4.70), (total_beam_w, 0.78, 0.20), mat_idx=1, bevel=0.015)
    bm_add_box(bm, (0.0, 0.0, 5.50), (total_beam_w + 0.16, 0.84, 0.18), mat_idx=1, bevel=0.015)

    # Wrought-iron filigree scrollwork spandrels filling the corners between arch curve and tie beam!
    for sx in (-1.0, 1.0):
        bm_add_wrought_iron_scroll(
            bm,
            (sx * 2.95, 0.0, 4.26),
            (sx * 1.45, 0.0, 4.62),
            bulge=(0.0, 0.0, 0.12),
            radius=0.018,
            steps=12,
            s_curve=True,
            mat_idx=5,
        )
        for rx_sp, rz_sp, rr_sp in [(2.62, 4.46, 0.12), (2.22, 4.53, 0.10), (1.82, 4.58, 0.08)]:
            r_pts = [
                Vector((sx * rx_sp + rr_sp * math.cos(2.0 * math.pi * k / 12.0), 0.0, rz_sp + rr_sp * math.sin(2.0 * math.pi * k / 12.0)))
                for k in range(12)
            ]
            bm_add_tube_along_points(bm, r_pts, radius=0.014, segments=5, closed=True, mat_idx=5)

    # 3. Carved Dark-Timber Banner Header Framing (housing the double-sided 'WINTERMARKT · 1898' sign at z = 4.78 .. 5.44)
    banner_w = 5.00
    banner_h = 0.76
    banner_cz = 5.10
    # Outer heavy carved dark-timber frame around the signboard + gilded brass corner bosses
    bm_add_box(bm, (0.0, 0.0, banner_cz), (banner_w + 0.30, 0.24, banner_h + 0.22), mat_idx=1, bevel=0.018)
    for sx in (-1.0, 1.0):
        # Side lattice panels flanking the banner between x = +-2.65 and x = +-3.30
        bm_add_box(bm, (sx * 2.95, 0.0, banner_cz), (0.52, 0.16, banner_h), mat_idx=0)
        bm_add_bar(bm, (sx * 2.70, 0.0, banner_cz - 0.34), (sx * 3.20, 0.0, banner_cz + 0.34), width=0.08, thickness=0.20, mat_idx=1)
        bm_add_bar(bm, (sx * 3.20, 0.0, banner_cz - 0.34), (sx * 2.70, 0.0, banner_cz + 0.34), width=0.08, thickness=0.20, mat_idx=1)
        for sz_off in (-banner_h * 0.46, banner_h * 0.46):
            for fy in (-0.14, 0.14):
                bm_add_sphere(bm, (sx * (banner_w * 0.5 + 0.08), fy, banner_cz + sz_off), 0.048, u_segs=8, v_segs=6, mat_idx=6)

    # Lush Snow-Dusted Evergreen Garland Swags + Crimson Velvet Bows + Warm Fairy Bulbs across BOTH sides of the arch!
    for sy_side in (-0.42, 0.42):
        swag_pts: list[Vector] = []
        for gi in range(25):
            u = gi / 24.0
            gx = -3.10 + 6.20 * u
            base_z = 4.38 + 0.24 * math.sin(math.pi * u)
            sag = -0.18 * abs(math.sin(math.pi * 3.0 * u))
            swag_pts.append(Vector((gx, sy_side, base_z + sag)))
        bm_add_tube_along_points(bm, swag_pts, radius=0.088, segments=7, closed=False, mat_idx=8)
        for gi in range(1, 24):
            gp = swag_pts[gi]
            # Bushy evergreen pine tufts along lintel garland
            bm_add_sphere(bm, (gp.x, gp.y + (0.045 if sy_side > 0 else -0.045), gp.z + 0.02 * math.sin(gi * 2.1)), 0.085, u_segs=6, v_segs=4, scale=(1.15, 0.9, 0.9), mat_idx=8)
            if gi % 2 == 1:
                bm_add_sphere(bm, (gp.x, gp.y, gp.z + 0.082), 0.065, u_segs=6, v_segs=4, scale=(1.2, 0.9, 0.55), mat_idx=4)
                bm_add_sphere(bm, (gp.x, gp.y + (0.065 if sy_side > 0 else -0.065), gp.z - 0.055), 0.044, u_segs=6, v_segs=5, mat_idx=7)
        # Central festive crimson velvet bow positioned cleanly beneath the gold banner border
        bm_add_box(bm, (0.0, sy_side + (-0.06 if sy_side < 0 else 0.06), 4.54), (0.36, 0.12, 0.18), mat_idx=9, bevel=0.02)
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

    # Side triangular gable fills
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
            center=(0.0, cy, cz + 0.06),
            width=roof_w + 0.10,
            slope_len=slope_r + 0.12,
            thickness=0.19,
            rot=(-side_s * ang_r, 0.0, 0.0),
            eave_dir=side_s,
            nx=16,
            ny=4,
            seed=860 + (1 if side_s < 0 else 2),
            mat_idx=4,
        )
        # Carved Bavarian scalloped fascia trim board along both South & North archway eaves
        ey = side_s * (hd_r + 0.28)
        ez = roof_base_z - 0.14
        bm_add_scalloped_fascia(
            bm,
            center=(0.0, ey, ez),
            width=roof_w - 0.08,
            board_h=0.22,
            thickness=0.045,
            num_scallops=26,
            mat_idx=0,
        )
        # Crystalline hanging icicle clusters along both South & North archway eaves!
        bm_add_icicle_cluster(
            bm,
            (-roof_w * 0.47, ey + side_s * 0.08, ez - 0.06),
            (roof_w * 0.47, ey + side_s * 0.08, ez - 0.06),
            num_clusters=13,
            seed=870 + (1 if side_s < 0 else 2),
            mat_idx=10,
            min_len=0.16,
            max_len=0.44,
            max_rad=0.022,
        )

    # Rounded snow ridge roll + turned carved end finials with brass acorn caps
    bm_add_cylinder(bm, (0.0, 0.0, roof_base_z + roof_h + 0.14), 0.15, 0.15, roof_w + 0.10, segments=10, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=4)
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
) -> bmesh.types.BMesh:
    """
    Build a detailed 3D spoked steam train wheel centered at exact axle origin (0, 0, 0).
    Axle runs along Blender X (= Three.js X). Rolling forward toward +Z Three.js (-Y Blender)
    is pure +rotation.x around this exact pivot!
    Material indices:
      0: Mat_SteelRail (polished tire & inner flange)
      1: Mat_LocoCrimson (spoked cast center, hub & counterweight)
      2: Mat_BrushedBrass (hubcap & crankpin journal)
    flange_side: -1 if inner flange is at -X (Left wheel at +0.375), +1 if inner flange is at +X (Right wheel at -0.375).
    """
    bm = bmesh.new()
    tire_w = 0.082
    flange_r = radius + 0.026

    # Lathe around local Z, then rotate 90° around Y so axis becomes X!
    rot_x = (0.0, math.pi * 0.5, 0.0)
    # Outer steel tire & inner flange profile (in (r, axis_pos))
    if flange_side < 0:
        tire_prof = [
            (radius - 0.042, -tire_w * 0.5),
            (flange_r, -tire_w * 0.5),
            (flange_r, -tire_w * 0.5 + 0.018),
            (radius, -tire_w * 0.5 + 0.025),
            (radius, tire_w * 0.5),
            (radius - 0.042, tire_w * 0.5),
            (radius - 0.042, -tire_w * 0.5),
        ]
    else:
        tire_prof = [
            (radius - 0.042, -tire_w * 0.5),
            (radius, -tire_w * 0.5),
            (radius, tire_w * 0.5 - 0.025),
            (flange_r, tire_w * 0.5 - 0.018),
            (flange_r, tire_w * 0.5),
            (radius - 0.042, tire_w * 0.5),
            (radius - 0.042, -tire_w * 0.5),
        ]
    bm_add_lathe(bm, tire_prof, segments=28, rot=rot_x, mat_idx=0, cap_bottom=False, cap_top=False)

    # Cast crimson inner rim + central axle hub + brass hubcap
    bm_add_cylinder(bm, (0.0, 0.0, 0.0), 0.115 * (radius / 0.42), 0.115 * (radius / 0.42), tire_w + 0.018, segments=16, rot=rot_x, mat_idx=1)
    bm_add_cylinder(bm, (crank_side * (tire_w * 0.5 + 0.012), 0.0, 0.0), 0.062 * (radius / 0.42), 0.052 * (radius / 0.42), 0.026, segments=14, rot=rot_x, mat_idx=2)

    # Spokes radiating in YZ plane
    spoke_len = radius - 0.042
    for si in range(num_spokes):
        ang = 2.0 * math.pi * si / num_spokes
        mid_r = spoke_len * 0.52
        bm_add_box(
            bm,
            (0.0, mid_r * math.cos(ang), mid_r * math.sin(ang)),
            (0.036, spoke_len * 0.84, 0.026 * (radius / 0.42)),
            rot=(ang, 0.0, 0.0),
            mat_idx=1,
        )

    # Crescent counterweight sector opposite the crankpin + crankpin boss at exact CRANK_RADIUS (0.20m)
    if add_crankpin:
        # Counterweight arc on top half (z > 0)
        for ci in range(5):
            ca = math.pi * 0.5 + (ci - 2) * 0.22
            cw_r = radius * 0.72
            bm_add_box(bm, (0.0, cw_r * math.cos(ca), cw_r * math.sin(ca)), (0.056, 0.11, 0.11), rot=(ca, 0.0, 0.0), mat_idx=1)
        # Crankpin boss & polished brass journal pin at r = CRANK_RADIUS (0.20m) straight below hub
        bm_add_cylinder(bm, (crank_side * 0.035, 0.0, -CRANK_RADIUS), 0.052, 0.048, 0.06, segments=12, rot=rot_x, mat_idx=1)
        bm_add_cylinder(bm, (crank_side * 0.072, 0.0, -CRANK_RADIUS), 0.026, 0.026, 0.055, segments=12, rot=rot_x, mat_idx=2)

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
                bm_add_sphere(bm_loco, (sx, by_beam + s_dir * 0.075, sz_r), 0.018, u_segs=6, v_segs=5, mat_idx=1)
        for bx in (-0.42, 0.42):
            _add_spring_buffer(bm_loco, bx, by_beam, 0.62, s_dir, 1.0, mat_iron=1, mat_steel=8, mat_brass=2)
        _add_coupling_hook(bm_loco, by_beam, 0.62, s_dir, mat_iron=1)

    # Front Slatted Iron Cowcatcher (Pilot) built from exact 3D V-frame endpoints toward Three.js +Z (Blender -Y)
    p_top_l = (-0.60, -1.72, 0.44)
    p_top_r = (0.60, -1.72, 0.44)
    p_top_c = (0.0, -1.76, 0.44)
    p_bot_l = (-0.64, -1.72, 0.09)
    p_bot_r = (0.64, -1.72, 0.09)
    p_bot_nose = (0.0, -2.14, 0.09)
    bm_add_bar(bm_loco, p_top_l, p_top_r, width=0.075, thickness=0.075, mat_idx=1)
    bm_add_bar(bm_loco, p_bot_l, p_bot_nose, width=0.065, thickness=0.065, mat_idx=1)
    bm_add_bar(bm_loco, p_bot_r, p_bot_nose, width=0.065, thickness=0.065, mat_idx=1)
    bm_add_bar(bm_loco, p_bot_l, p_bot_r, width=0.055, thickness=0.055, mat_idx=1)
    bm_add_bar(bm_loco, p_top_c, p_bot_nose, width=0.055, thickness=0.055, mat_idx=1)
    for si in range(1, 6):
        u = si / 5.0
        for s_x in (-1.0, 1.0):
            top_p = (s_x * u * 0.58, -1.72 - (1.0 - u) * 0.04, 0.44)
            bot_p = (s_x * u * 0.62, -2.14 + u * 0.42, 0.09)
            bm_add_bar(bm_loco, top_p, bot_p, width=0.036, thickness=0.036, mat_idx=1)

    # Cylindrical Boiler Barrel (r=0.45m, center z=1.32m, Blender y from -1.02 to +0.28)
    bm_add_cylinder(bm_loco, (0.0, -0.36, 1.32), 0.45, 0.45, 1.32, segments=26, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=0)
    # Brushed Brass Boiler Bands wrapping the Brunswick-green barrel
    for band_y in (-0.98, -0.56, -0.14, 0.24):
        bm_add_cylinder(bm_loco, (0.0, band_y, 1.32), 0.466, 0.466, 0.046, segments=26, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
    # Brass Boiler Handrails + Turned Brass Stanchion Knobs + Curved Copper/Brass Feedwater Pipes along both sides
    for sx in (-1.0, 1.0):
        bm_add_cylinder(bm_loco, (sx * 0.50, -0.45, 1.50), 0.016, 0.016, 1.62, segments=8, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        for st_y in (-1.20, -0.68, -0.16, 0.22):
            bm_add_bar(bm_loco, (sx * 0.41, st_y, 1.46), (sx * 0.50, st_y, 1.50), width=0.022, thickness=0.022, mat_idx=2)
            bm_add_sphere(bm_loco, (sx * 0.50, st_y, 1.50), 0.026, u_segs=6, v_segs=5, mat_idx=2)
        # External curved brass injector steam delivery pipe hugging the boiler flank
        pipe_pts = [
            Vector((sx * 0.43, 0.26, 1.56)),
            Vector((sx * 0.49, 0.05, 1.58)),
            Vector((sx * 0.49, -0.78, 1.58)),
            Vector((sx * 0.44, -0.96, 1.44)),
        ]
        bm_add_tube_along_points(bm_loco, pipe_pts, radius=0.015, segments=6, closed=False, mat_idx=2)

    # Side Saddle Water Tanks (classic 0-4-0T Tank Engine silhouette with brass tank filler hatches & nameplates!)
    for sx in (-0.56, 0.56):
        bm_add_box(bm_loco, (sx, -0.26, 1.18), (0.28, 1.24, 0.66), mat_idx=0, bevel=0.025)
        bm_add_box(bm_loco, (sx + (0.145 if sx > 0 else -0.145), -0.26, 1.18), (0.015, 1.12, 0.50), mat_idx=3)
        bm_add_box(bm_loco, (sx + (0.155 if sx > 0 else -0.155), -0.26, 1.18), (0.018, 0.60, 0.15), mat_idx=2)  # brass nameplate
        # Brass tank water-filler cap on top of each saddle tank
        bm_add_cylinder(bm_loco, (sx, -0.62, 1.53), 0.085, 0.075, 0.05, segments=12, mat_idx=2)

    # Dark Forged-Iron Smokebox at Front (Blender y in [-1.46, -1.00]) + Domed Smokebox Door + Brass Dart & Hinges
    bm_add_cylinder(bm_loco, (0.0, -1.23, 1.32), 0.468, 0.468, 0.48, segments=26, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=1)
    bm_add_sphere(bm_loco, (0.0, -1.46, 1.32), 0.43, u_segs=20, v_segs=10, scale=(1.0, 0.28, 1.0), mat_idx=1)
    bm_add_cylinder(bm_loco, (0.0, -1.59, 1.32), 0.062, 0.062, 0.045, segments=12, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
    bm_add_box(bm_loco, (0.0, -1.615, 1.32), (0.24, 0.03, 0.03), rot=(0.0, 0.45, 0.0), mat_idx=2)
    bm_add_box(bm_loco, (0.0, -1.615, 1.32), (0.20, 0.03, 0.028), rot=(0.0, -0.55, 0.0), mat_idx=2)
    # Forged iron smokebox door hinge straps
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

    # Classic 1898 Flared Smokestack rising at Blender y = -1.24 (Three.js z = +1.24)
    stack_prof = [
        (0.22, 1.72), (0.165, 1.82), (0.135, 2.24), (0.205, 2.48),
        (0.235, 2.55), (0.185, 2.58), (0.13, 2.46),
    ]
    bm_add_lathe(bm_loco, stack_prof, center=(0.0, -1.24, 0.0), segments=22, mat_idx=1, cap_top=False)
    bm_add_cylinder(bm_loco, (0.0, -1.24, 2.56), 0.232, 0.236, 0.052, segments=22, mat_idx=2, cap_ends=False)  # polished brass crown rim

    # Gleaming Brass Locomotive Bell in Cast-Iron Yoke Cradle behind Smokestack
    for sx in (-0.11, 0.11):
        bm_add_cylinder(bm_loco, (sx, -0.88, 1.86), 0.018, 0.014, 0.24, segments=8, mat_idx=1)
    bm_add_cylinder(bm_loco, (0.0, -0.88, 1.98), 0.016, 0.016, 0.24, segments=8, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=1)
    loco_bell_prof = [(0.095, 1.78), (0.088, 1.81), (0.060, 1.88), (0.048, 1.95), (0.018, 1.98)]
    bm_add_lathe(bm_loco, loco_bell_prof, center=(0.0, -0.88, 0.0), segments=14, mat_idx=2, cap_bottom=False)

    # Grand Stepped & Fluted Antique Brass Steam Dome + Twin Ramsbottom Spring Safety Valves + Brass Whistle & Pipe + Sand Dome
    dome_prof = [
        (0.265, 1.71), (0.235, 1.77), (0.215, 1.84), (0.210, 2.12),
        (0.222, 2.16), (0.185, 2.25), (0.115, 2.31), (0.032, 2.34), (0.046, 2.37), (0.008, 2.41),
    ]
    bm_add_lathe(bm_loco, dome_prof, center=(0.0, -0.50, 0.0), segments=22, mat_idx=2)

    # Twin Brass Ramsbottom Safety Valves with turned columns, top balance lever arm & central coiled tension spring!
    bm_add_cylinder(bm_loco, (0.0, -0.15, 1.76), 0.14, 0.12, 0.10, segments=14, mat_idx=2)
    for svx in (-0.068, 0.068):
        sv_prof = [(0.042, 1.80), (0.034, 1.86), (0.032, 2.08), (0.046, 2.12), (0.036, 2.16), (0.018, 2.19)]
        bm_add_lathe(bm_loco, sv_prof, center=(svx, -0.15, 0.0), segments=12, mat_idx=2)
    # Safety valve balance lever arm & central vertical tension coil spring
    bm_add_box(bm_loco, (0.0, -0.15, 2.20), (0.22, 0.026, 0.026), mat_idx=2)
    for spz in range(5):
        bm_add_cylinder(bm_loco, (0.0, -0.15, 1.86 + spz * 0.058), 0.026, 0.026, 0.020, segments=10, mat_idx=8)
    # Sand dome behind safety valves
    bm_add_lathe(bm_loco, [(0.21, 1.72), (0.18, 1.96), (0.13, 2.08), (0.01, 2.12)], center=(0.0, 0.04, 0.0), segments=16, mat_idx=0)
    # Multi-chime brass whistle pipe curving smoothly from boiler crown up beside cab front!
    wh_pipe = [
        Vector((0.18, -0.02, 1.76)),
        Vector((0.18, 0.14, 1.96)),
        Vector((0.18, 0.28, 2.24)),
        Vector((0.18, 0.32, 2.58)),
    ]
    bm_add_tube_along_points(bm_loco, wh_pipe, radius=0.016, segments=8, closed=False, mat_idx=2)
    bm_add_lathe(bm_loco, [(0.022, 2.58), (0.040, 2.62), (0.038, 2.86), (0.046, 2.89), (0.012, 2.94)], center=(0.18, 0.32, 0.0), segments=12, mat_idx=2)

    # Gleaming Parabolic Brass Front Headlamp Housing centered dead-on Socket_Headlamp (Blender (0, -1.76, 1.78))
    bm_add_box(bm_loco, (0.0, -1.50, 1.59), (0.26, 0.28, 0.055), mat_idx=1)  # mounting shelf
    bm_add_wrought_iron_scroll(bm_loco, (0.0, -1.46, 1.40), (0.0, -1.62, 1.59), bulge=(0.0, -0.06, -0.05), radius=0.016, steps=10, s_curve=False, mat_idx=1)
    # Square beveled brass oil-lamp body + top vented brass chimney cowl & acorn finial
    bm_add_box(bm_loco, (0.0, -1.56, 1.78), (0.26, 0.24, 0.30), mat_idx=2, bevel=0.018)
    bm_add_lathe(
        bm_loco,
        [(0.092, 1.93), (0.072, 1.98), (0.105, 2.04), (0.068, 2.09), (0.012, 2.14)],
        center=(0.0, -1.56, 0.0),
        segments=14,
        mat_idx=2,
    )
    # Flared parabolic polished brass reflector cone opening forward (-Y Blender / +Z Three.js)
    para_prof = [
        (0.082, 0.0),
        (0.118, 0.055),
        (0.148, 0.115),
        (0.162, 0.155),
        (0.146, 0.155),
        (0.125, 0.095),
    ]
    bm_add_lathe(bm_loco, para_prof, center=(0.0, -1.64, 1.78), segments=20, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2, cap_top=False)
    # Recessed glowing curved warm glass reflector lens inside parabolic brass bezel!
    bm_add_sphere(bm_loco, (0.0, -1.74, 1.78), 0.132, u_segs=16, v_segs=10, scale=(1.0, 0.32, 1.0), mat_idx=5)

    # Open Locomotive Cab (Blender y in [+0.24, +1.54]) + Brass Cab Handrails + Engineer Controls + Glowing Open Firebox
    bm_add_box(bm_loco, (0.0, 0.28, 1.66), (1.38, 0.08, 1.56), mat_idx=0)
    for sx in (-0.36, 0.36):
        bm_add_cylinder(bm_loco, (sx, 0.24, 1.98), 0.185, 0.185, 0.12, segments=18, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        bm_add_cylinder(bm_loco, (sx, 0.24, 1.98), 0.145, 0.145, 0.13, segments=18, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=5)
    # Cab waist side panels + rear corner stanchions + curved brass cab boarding handrails & iron stirrup steps!
    for sx in (-1.0, 1.0):
        px_c = sx * 0.67
        bm_add_box(bm_loco, (px_c, 0.90, 1.24), (0.07, 1.28, 0.72), mat_idx=0)
        bm_add_box(bm_loco, (px_c, 0.90, 1.62), (0.09, 1.32, 0.05), mat_idx=2)  # brass sill
        bm_add_box(bm_loco, (px_c, 1.50, 1.98), (0.08, 0.08, 0.92), mat_idx=3)
        # Vertical curved brass cab boarding handrails flanking both cab entry sides
        for hy in (0.36, 1.48):
            hr_pts = [
                Vector((sx * 0.69, hy, 0.92)),
                Vector((sx * 0.77, hy, 1.00)),
                Vector((sx * 0.77, hy, 2.24)),
                Vector((sx * 0.69, hy, 2.34)),
            ]
            bm_add_tube_along_points(bm_loco, hr_pts, radius=0.017, segments=8, closed=False, mat_idx=2)
        # Forged cast-iron cab entry stirrup step hanging beneath running board
        bm_add_box(bm_loco, (sx * 0.70, 1.22, 0.56), (0.03, 0.36, 0.42), mat_idx=1)
        bm_add_box(bm_loco, (sx * 0.72, 1.22, 0.36), (0.14, 0.38, 0.035), mat_idx=1)

    # Curved vaulted cab roof + brass overhang rain lip + warm interior ceiling cab lamp
    roof_segs = 9
    roof_w = 1.60
    for ri in range(roof_segs):
        u0 = ri / roof_segs - 0.5
        u1 = (ri + 1) / roof_segs - 0.5
        um = (u0 + u1) * 0.5
        seg_w = roof_w / roof_segs
        z_arch = 2.48 + 0.18 * math.cos(um * math.pi)
        tilt = math.atan2(-0.18 * math.pi * math.sin(um * math.pi), roof_w)
        bm_add_box(bm_loco, (um * roof_w, 0.92, z_arch), (seg_w + 0.02, 1.56, 0.06), rot=(0.0, -tilt, 0.0), mat_idx=1)
    bm_add_cylinder(bm_loco, (0.0, 0.88, 2.54), 0.075, 0.055, 0.07, segments=10, mat_idx=2)
    bm_add_sphere(bm_loco, (0.0, 0.88, 2.47), 0.052, u_segs=8, v_segs=6, mat_idx=5)

    # Open Glowing Firebox Backhead inside Cab (Socket_Firebox at Blender (0, 0.58, 1.08) -> Three.js (0, 1.08, -0.58))
    bm_add_box(bm_loco, (0.0, 0.42, 1.24), (0.78, 0.26, 0.84), mat_idx=1, bevel=0.02)
    # Ornate arched brass firebox door surround + hinged iron firebox doors swung ajar!
    bm_add_box(bm_loco, (0.0, 0.55, 1.24), (0.50, 0.06, 0.06), mat_idx=2)
    bm_add_box(bm_loco, (0.0, 0.55, 0.92), (0.50, 0.06, 0.06), mat_idx=2)
    for sx in (-1.0, 1.0):
        bm_add_box(bm_loco, (sx * 0.22, 0.55, 1.08), (0.06, 0.06, 0.34), mat_idx=2)
        # Open swinging cast-iron firebox door leaf
        bm_add_box(bm_loco, (sx * 0.30, 0.62, 1.08), (0.18, 0.032, 0.28), rot=(0.0, 0.0, sx * 0.62), mat_idx=1)
    # Glowing radiant ember core + 3D heaped bed of glowing coals & half-lit anthracite lumps piled inside firebox!
    bm_add_box(bm_loco, (0.0, 0.52, 1.08), (0.40, 0.08, 0.26), mat_idx=4)
    bm_add_sphere(bm_loco, (0.0, 0.53, 1.00), 0.22, u_segs=10, v_segs=6, scale=(1.0, 0.55, 0.65), mat_idx=4)
    rng_fb = random.Random(189844)
    for ci in range(18):
        cx = rng_fb.uniform(-0.16, 0.16)
        cz = rng_fb.uniform(0.97, 1.15)
        cy = 0.53 + rng_fb.uniform(0.0, 0.045)
        cs = rng_fb.uniform(0.045, 0.082)
        bm_add_box(
            bm_loco,
            (cx, cy, cz),
            (cs, cs * 0.85, cs * 0.75),
            rot=(rng_fb.uniform(0, 3), rng_fb.uniform(0, 3), rng_fb.uniform(0, 3)),
            mat_idx=4 if (ci % 3 != 0) else 11,
        )
    # Vertical forged-iron firebox grate bars across heaped glowing coal bed
    for gx in (-0.14, -0.07, 0.0, 0.07, 0.14):
        bm_add_box(bm_loco, (gx, 0.585, 1.08), (0.015, 0.018, 0.28), mat_idx=1)
    # Cab engineer brass pressure gauge dial & brass regulator throttle lever above firebox
    bm_add_cylinder(bm_loco, (-0.16, 0.56, 1.54), 0.085, 0.085, 0.045, segments=14, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
    bm_add_cylinder(bm_loco, (-0.16, 0.58, 1.54), 0.068, 0.068, 0.02, segments=14, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=5)
    bm_add_cylinder(bm_loco, (0.14, 0.60, 1.52), 0.018, 0.016, 0.34, segments=8, rot=(0.35, -0.25, 0.0), mat_idx=2)
    bm_add_sphere(bm_loco, (0.18, 0.66, 1.67), 0.032, u_segs=8, v_segs=6, mat_idx=2)

    # Lateral Steam Cylinders & Slide-Bar Guides at Front (Blender y = -1.16, z = 0.42, x = +-0.54)
    for sx in (-1.0, 1.0):
        cx = sx * 0.54
        bm_add_cylinder(bm_loco, (cx, -1.16, WHEEL_RADIUS), 0.18, 0.18, 0.52, segments=16, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=1)
        bm_add_cylinder(bm_loco, (cx, -1.42, WHEEL_RADIUS), 0.192, 0.182, 0.055, segments=16, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        bm_add_cylinder(bm_loco, (cx, -0.90, WHEEL_RADIUS), 0.192, 0.182, 0.055, segments=16, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        bm_add_box(bm_loco, (cx * 0.94, -1.16, WHEEL_RADIUS + 0.22), (0.20, 0.40, 0.18), mat_idx=1)
        for sz_off in (-0.065, 0.065):
            bm_add_box(bm_loco, (cx, -0.66, WHEEL_RADIUS + sz_off), (0.032, 0.46, 0.024), mat_idx=8)

    # Steel Axles connecting L/R wheels
    for ay in (-0.72, 0.72):
        bm_add_cylinder(bm_loco, (0.0, ay, WHEEL_RADIUS), 0.055, 0.055, TRACK_GAUGE + 0.04, segments=12, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=8)

    create_mesh_object(
        "LocomotiveBody",
        bm_loco,
        col,
        materials=[
            mats["Mat_LocoBoiler"], mats["Mat_CastIron"], mats["Mat_BrushedBrass"],
            mats["Mat_LocoCrimson"], mats["Mat_Embers"], mats["Mat_WarmBulb"],
            mats["Mat_SpruceTimber"], mats["Mat_FirNeedles"], mats["Mat_SteelRail"],
            mats["Mat_GlassBauble_Gold"], mats["Mat_VelvetRed"], mats["Mat_Coal"],
        ],
        parent=loco_root,
        uv_scale=0.8,
        smooth_angle_deg=36.0,
    )

    # Locomotive Required Sockets (Exact Three.js Y-up placement!)
    create_empty("Socket_Chimney", to_blender(0.0, 2.60, 1.24), col, parent=loco_root, display_size=0.22)
    create_empty("Socket_Firebox", to_blender(0.0, 1.08, -0.58), col, parent=loco_root, display_size=0.20)
    create_empty("Socket_Headlamp", to_blender(0.0, 1.78, 1.76), col, parent=loco_root, display_size=0.20)
    create_empty("Socket_Cylinder_L", to_blender(0.66, 0.34, 1.16), col, parent=loco_root, display_size=0.18)
    create_empty("Socket_Cylinder_R", to_blender(-0.66, 0.34, 1.16), col, parent=loco_root, display_size=0.18)

    # 4 Spoked Driving Wheels (`Wheel_FL`, `Wheel_FR`, `Wheel_RL`, `Wheel_RR`, radius 0.42m, exact axle pivots!)
    wheel_mats = [mats["Mat_SteelRail"], mats["Mat_LocoCrimson"], mats["Mat_BrushedBrass"]]
    half_g = TRACK_GAUGE * 0.5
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

    # Articulated Coupling / Piston Rods (`Rod_L`, `Rod_R`, crank radius 0.20m)
    for rname, side_s in [("Rod_L", +1.0), ("Rod_R", -1.0)]:
        bm_rod = bmesh.new()
        bm_add_box(bm_rod, (0.0, 0.0, 0.0), (0.030, 1.54, 0.068), mat_idx=0, bevel=0.006)
        bm_add_box(bm_rod, (side_s * 0.012, 0.0, 0.0), (0.014, 1.24, 0.032), mat_idx=1)  # crimson flute recess
        for by_pin in (-0.72, 0.72):
            bm_add_cylinder(bm_rod, (0.0, by_pin, 0.0), 0.056, 0.056, 0.044, segments=12, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=2)
        bm_add_box(bm_rod, (side_s * 0.036, -0.94, 0.0), (0.026, 0.48, 0.046), mat_idx=0)
        bm_add_box(bm_rod, (side_s * 0.036, -1.16, 0.0), (0.055, 0.12, 0.095), mat_idx=2)  # crosshead block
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

    # Riveted Brunswick-green Tender Tank Walls with flared upper coping & brass side grab handrails
    bm_add_box(bm_ten, (0.0, 0.0, 0.96), (1.34, 1.94, 0.78), mat_idx=0, bevel=0.02)
    for sx in (-1.0, 1.0):
        px_t = sx * 0.68
        bm_add_box(bm_ten, (px_t, 0.0, 0.96), (0.02, 1.78, 0.56), mat_idx=3)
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

    # Glistening Heaped Anthracite Coal Load (mound + 45 faceted individual coal chunks!)
    bm_add_sphere(bm_ten, (0.0, 0.02, 1.34), 0.62, u_segs=14, v_segs=8, scale=(0.94, 1.36, 0.52), mat_idx=4)
    rng_c = random.Random(189809)
    for ci in range(45):
        cx = rng_c.uniform(-0.48, 0.48)
        cy = rng_c.uniform(-0.72, 0.72)
        dome_z = 1.40 + 0.24 * max(0.0, 1.0 - (cx / 0.58) ** 2 - (cy / 0.85) ** 2)
        sz = rng_c.uniform(0.09, 0.18)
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
        materials=[mats["Mat_LocoBoiler"], mats["Mat_CastIron"], mats["Mat_BrushedBrass"], mats["Mat_LocoCrimson"], mats["Mat_Coal"], mats["Mat_SteelRail"]],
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
        bm_tw = _build_spoked_wheel_bm(0.28, flange_side=f_side, num_spokes=10, add_crankpin=False, crank_side=c_side)
        create_mesh_object(tw_name, bm_tw, col, materials=wheel_mats, location=to_blender(twx, twy, twz), parent=tender_root, smooth_angle_deg=38.0)

    # =========================================================================
    # 3. PASSENGER CARRIAGE coupled behind CoalTender at Three.js (0, 0, -6.40)
    # =========================================================================
    car_root = create_empty("PassengerCarriage", to_blender(0.0, 0.0, -6.40), col, parent=train_root, display_size=0.45)
    bm_car = bmesh.new()
    # Material indices for PassengerCarriage:
    # 0: Mat_SpruceTimber (deck, benches, framing)
    # 1: Mat_LocoCrimson (wainscoted holiday panels)
    # 2: Mat_BrushedBrass (stanchions, lanterns, handrails, ceiling lamps)
    # 3: Mat_CastIron (chassis, bogies, roof frame, lantern scrollwork)
    # 4: Mat_VelvetRed (cushioned bench seats & festive bows)
    # 5: Mat_WarmBulb (carriage lantern globes, ceiling lamps & garland fairy bulbs)
    # 6: Mat_FirNeedles (evergreen garland swags)
    # 7: Mat_Snow (snow-dusted arched carriage roof)
    # 8: Mat_SteelRail (turned spring buffers, axles)
    # 9: Mat_GiftWrap_Red
    # 10: Mat_GiftWrap_Green
    # 11: Mat_GiftWrap_Blue
    # 12: Mat_GiftWrap_Gold (ribbons, sculpted multi-loop bows & gold baubles)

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

    # Front & Rear Wainscoted Bulkheads + Open-Sided Waist Panels (clear 360-degree view!)
    for by_end in (-1.86, 1.86):
        bm_add_box(bm_car, (0.0, by_end, 0.94), (1.48, 0.09, 0.68), mat_idx=1, bevel=0.01)
        bm_add_box(bm_car, (0.0, by_end, 1.30), (1.52, 0.12, 0.06), mat_idx=2)
    for sx in (-0.72, 0.72):
        bm_add_box(bm_car, (sx, -1.16, 0.92), (0.08, 1.35, 0.62), mat_idx=1)
        bm_add_box(bm_car, (sx, 1.16, 0.92), (0.08, 1.35, 0.62), mat_idx=1)
        bm_add_box(bm_car, (sx, 0.0, 0.84), (0.06, 0.98, 0.44), mat_idx=0)  # low boarding gate
        bm_add_box(bm_car, (sx, -1.16, 1.25), (0.10, 1.38, 0.05), mat_idx=2)
        bm_add_box(bm_car, (sx, 1.16, 1.25), (0.10, 1.38, 0.05), mat_idx=2)

    # 8 Turned Brass Roof Stanchions + Festive Crimson Velvet Bow Ties
    for sx in (-0.71, 0.71):
        for py in (-1.84, -0.52, 0.52, 1.84):
            bm_add_cylinder(bm_car, (sx, py, 1.72), 0.032, 0.028, 1.14, segments=10, mat_idx=2)
            bm_add_sphere(bm_car, (sx, py, 1.30), 0.048, u_segs=8, v_segs=6, mat_idx=2)
            bm_add_sphere(bm_car, (sx, py, 2.22), 0.044, u_segs=8, v_segs=6, mat_idx=2)

    # Arched Timber & Snow-Dusted Excursion Roof (z ~ 2.28 .. 2.48m) + Scalloped Crimson Eave Valance
    c_segs = 10
    c_w = 1.68
    for ci in range(c_segs):
        u0 = ci / c_segs - 0.5
        u1 = (ci + 1) / c_segs - 0.5
        um = (u0 + u1) * 0.5
        seg_w = c_w / c_segs
        z_a = 2.26 + 0.22 * math.cos(um * math.pi)
        tilt = math.atan2(-0.22 * math.pi * math.sin(um * math.pi), c_w)
        bm_add_box(bm_car, (um * c_w, 0.0, z_a), (seg_w + 0.02, 4.12, 0.06), rot=(0.0, -tilt, 0.0), mat_idx=0)
        bm_add_box(bm_car, (um * c_w, 0.0, z_a + 0.062), (seg_w + 0.035, 4.04, 0.075), rot=(0.0, -tilt, 0.0), mat_idx=7, bevel=0.015)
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
        bm_add_box(bm_car, (gx, gy, gz), (gw, gd, gh), rot=(0.0, 0.0, gyaw), mat_idx=gmat, bevel=0.012)
        # Crossed satin ribbon straps wrapping tightly around parcel
        bm_add_box(bm_car, (gx, gy, gz), (gw + 0.022, 0.052, gh + 0.022), rot=(0.0, 0.0, gyaw), mat_idx=rib_mat)
        bm_add_box(bm_car, (gx, gy, gz), (0.052, gd + 0.022, gh + 0.022), rot=(0.0, 0.0, gyaw), mat_idx=rib_mat)
        # Sculpted 3D 4-loop rosette ribbon bow + center knot perched on parcel top!
        top_z = gz + gh * 0.5 + 0.025
        bm_add_sphere(bm_car, (gx, gy, top_z), 0.032, u_segs=6, v_segs=5, mat_idx=rib_mat)
        for li in range(4):
            la = gyaw + li * (math.pi * 0.5) + math.pi * 0.25
            lx = gx + 0.055 * math.cos(la)
            ly = gy + 0.055 * math.sin(la)
            bm_add_box(bm_car, (lx, ly, top_z + 0.018), (0.085, 0.042, 0.045), rot=(0.28, 0.0, la), mat_idx=rib_mat, bevel=0.008)

    # Evergreen Garland Swags with Gold Baubles, Crimson Velvet Bows & Warm Fairy Bulbs along Both Roof Eaves!
    for sx in (-0.82, 0.82):
        g_pts = []
        for gi in range(25):
            u = gi / 24.0
            gy = -1.92 + 3.84 * u
            sag = -0.14 * abs(math.sin(u * 3.0 * math.pi))
            g_pts.append(Vector((sx, gy, 2.22 + sag)))
        bm_add_tube_along_points(bm_car, g_pts, radius=0.058, segments=6, closed=False, mat_idx=6)
        for gi in range(2, 23, 3):
            gp = g_pts[gi]
            bm_add_sphere(bm_car, (gp.x + (0.04 if sx > 0 else -0.04), gp.y, gp.z - 0.04), 0.036, u_segs=6, v_segs=5, mat_idx=5 if (gi % 2 == 0) else 12)
        for py_bow in (-1.84, -0.52, 0.52, 1.84):
            bm_add_box(bm_car, (sx + (0.04 if sx > 0 else -0.04), py_bow, 2.20), (0.05, 0.16, 0.10), mat_idx=4, bevel=0.01)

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

    create_mesh_object(
        "PassengerCarriageBody",
        bm_car,
        col,
        materials=[
            mats["Mat_SpruceTimber"], mats["Mat_LocoCrimson"], mats["Mat_BrushedBrass"],
            mats["Mat_CastIron"], mats["Mat_VelvetRed"], mats["Mat_WarmBulb"],
            mats["Mat_FirNeedles"], mats["Mat_Snow"], mats["Mat_SteelRail"],
            mats["Mat_GiftWrap_Red"], mats["Mat_GiftWrap_Green"], mats["Mat_GiftWrap_Blue"],
            mats["Mat_GiftWrap_Gold"],
        ],
        parent=car_root,
        uv_scale=0.85,
        smooth_angle_deg=36.0,
    )

    # 4 Spoked Carriage Wheels (r = 0.28m)
    for cw_name, (cwx, cwy, cwz), f_side, c_side in [
        ("CarriageWheel_FL", (+half_g, 0.28, +1.30), -1.0, +1.0),
        ("CarriageWheel_FR", (-half_g, 0.28, +1.30), +1.0, -1.0),
        ("CarriageWheel_RL", (+half_g, 0.28, -1.30), -1.0, +1.0),
        ("CarriageWheel_RR", (-half_g, 0.28, -1.30), +1.0, -1.0),
    ]:
        bm_cw = _build_spoked_wheel_bm(0.28, flange_side=f_side, num_spokes=10, add_crankpin=False, crank_side=c_side)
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
