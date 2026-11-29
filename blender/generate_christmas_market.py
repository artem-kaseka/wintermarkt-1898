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
AO_SAMPLES = 32 if ARGS.high_res else 20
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
    """European granite cobblestone pavers with mortar joints and damp sheen."""
    # Running-bond irregular cobble blocks + Voronoi organic variation
    rows, cols = 14, 10
    gy, gx = np.mgrid[0:res, 0:res].astype(np.float32) / res
    warp = (fbm_periodic(res, 8, 8, 3, 0.5, 11) - 0.5) * 0.018
    u = (gx + warp) * cols
    v = (gy + warp) * rows
    row_idx = np.floor(v).astype(np.int32)
    u_shift = u + (row_idx % 2) * 0.5
    fu = u_shift - np.floor(u_shift)
    fv = v - np.floor(v)

    # Rounded stone pillow height per block
    du = np.minimum(fu, 1.0 - fu)
    dv = np.minimum(fv, 1.0 - fv)
    edge = np.minimum(du * 2.0, dv * 2.0)
    stone_mask = np.clip((edge - 0.07) / 0.14, 0.0, 1.0)
    dome = np.sin(np.clip(fu, 0.0, 1.0) * math.pi) * np.sin(np.clip(fv, 0.0, 1.0) * math.pi)

    # Per-stone color variation
    rng = np.random.default_rng(1898)
    stone_tone = rng.uniform(0.0, 1.0, (rows + 2, cols + 2)).astype(np.float32)
    cid = stone_tone[row_idx % rows, np.floor(u_shift).astype(np.int32) % cols]

    micro = fbm_periodic(res, 24, 24, 4, 0.55, 22)
    height = stone_mask * (0.45 + 0.35 * dome + 0.20 * micro) + (1.0 - stone_mask) * (0.08 * micro)

    # Granite palette: cool slate grey, warm porphyry brown-grey, dark wet mortar
    base_r = 0.28 + 0.14 * cid + 0.08 * (micro - 0.5)
    base_g = 0.27 + 0.11 * cid + 0.07 * (micro - 0.5)
    base_b = 0.29 + 0.09 * (1.0 - cid) + 0.07 * (micro - 0.5)
    mortar = np.array([0.14, 0.13, 0.13], dtype=np.float32)
    stone_col = np.stack([base_r, base_g, base_b], axis=-1)
    col = stone_col * stone_mask[:, :, None] + mortar * (1.0 - stone_mask[:, :, None])

    ao = np.clip(0.45 + 0.55 * stone_mask, 0.35, 1.0)
    rough = np.clip(0.38 + 0.35 * (1.0 - stone_mask) + 0.18 * (micro - 0.5), 0.25, 0.92)
    metal = np.zeros_like(ao)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(height, strength=5.0)
    return col, orm, nrm


def tex_snow(res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Soft wind-drifted snow with cool crevice tint and crystalline sparkle."""
    drift = fbm_periodic(res, 6, 4, 4, 0.5, 31)
    grain = fbm_periodic(res, 48, 48, 3, 0.6, 39)
    rng = np.random.default_rng(42)
    sparkle = (rng.random((res, res), dtype=np.float32) > 0.985).astype(np.float32)

    height = 0.72 * drift + 0.28 * grain
    col = np.stack(
        [
            0.85 + 0.11 * drift + 0.04 * sparkle,
            0.89 + 0.09 * drift + 0.04 * sparkle,
            0.95 + 0.05 * drift + 0.03 * sparkle,
        ],
        axis=-1,
    )
    ao = np.clip(0.84 + 0.16 * drift, 0.75, 1.0)
    rough = np.clip(0.68 + 0.16 * grain - 0.42 * sparkle, 0.18, 0.92)
    metal = np.zeros_like(ao)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(height, strength=2.6)
    return col, orm, nrm


def tex_spruce_timber(res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warm aged Alpine spruce horizontal planks with grain & joints."""
    planks = 8
    gy, gx = np.mgrid[0:res, 0:res].astype(np.float32) / res
    v = gy * planks
    pid = np.floor(v).astype(np.int32) % planks
    fv = v - np.floor(v)
    seam = np.minimum(fv, 1.0 - fv)
    plank_mask = np.clip((seam - 0.025) / 0.035, 0.0, 1.0)

    rng = np.random.default_rng(55)
    plank_tone = rng.uniform(0.82, 1.15, planks).astype(np.float32)[pid]
    grain_warp = fbm_periodic(res, 6, 24, 4, 0.55, 61)
    rings = 0.5 + 0.5 * np.sin((gy * 42.0 + grain_warp * 5.0) * math.pi * 2.0)
    fine = fbm_periodic(res, 8, 64, 3, 0.5, 67)

    height = plank_mask * (0.55 + 0.22 * rings + 0.23 * fine)
    r = (0.31 + 0.09 * rings + 0.05 * fine) * plank_tone * (0.35 + 0.65 * plank_mask)
    g = (0.19 + 0.06 * rings + 0.03 * fine) * plank_tone * (0.35 + 0.65 * plank_mask)
    b = (0.10 + 0.03 * rings + 0.02 * fine) * plank_tone * (0.35 + 0.65 * plank_mask)
    col = np.stack([r, g, b], axis=-1)

    ao = np.clip(0.35 + 0.65 * plank_mask * (0.85 + 0.15 * rings), 0.3, 1.0)
    rough = np.clip(0.68 + 0.18 * (1.0 - rings) + 0.12 * (1.0 - plank_mask), 0.45, 0.96)
    metal = np.zeros_like(ao)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(height, strength=4.2)
    return col, orm, nrm


def tex_shingle_roof(res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Overlapping weathered Alpine larch roof shingles."""
    rows, cols = 12, 10
    gy, gx = np.mgrid[0:res, 0:res].astype(np.float32) / res
    v = gy * rows
    r_idx = np.floor(v).astype(np.int32)
    u = gx * cols + (r_idx % 2) * 0.5
    c_idx = np.floor(u).astype(np.int32)
    fu = u - np.floor(u)
    fv = v - np.floor(v)

    rng = np.random.default_rng(77)
    tone = rng.uniform(0.75, 1.18, (rows + 2, cols + 2)).astype(np.float32)
    tid = tone[r_idx % rows, c_idx % cols]
    grain = fbm_periodic(res, 40, 10, 3, 0.5, 83)

    gap_u = np.clip((np.minimum(fu, 1.0 - fu) - 0.02) / 0.03, 0.0, 1.0)
    step_v = np.clip(fv, 0.0, 1.0)
    shadow_v = np.clip(fv / 0.22, 0.32, 1.0)

    height = gap_u * (0.25 + 0.60 * (1.0 - step_v) + 0.15 * grain)
    col = np.stack(
        [
            (0.22 + 0.07 * grain) * tid * shadow_v * (0.45 + 0.55 * gap_u),
            (0.15 + 0.05 * grain) * tid * shadow_v * (0.45 + 0.55 * gap_u),
            (0.11 + 0.04 * grain) * tid * shadow_v * (0.45 + 0.55 * gap_u),
        ],
        axis=-1,
    )
    ao = np.clip(shadow_v * (0.45 + 0.55 * gap_u), 0.28, 1.0)
    rough = np.clip(0.76 + 0.14 * grain, 0.55, 0.96)
    metal = np.zeros_like(ao)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(height, strength=4.8)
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
    """Deep Brunswick heritage-green lacquered locomotive boiler steel with rivet seams."""
    gy, gx = np.mgrid[0:res, 0:res].astype(np.float32) / res
    oil = fbm_periodic(res, 10, 10, 4, 0.5, 191)
    # Plate seam & rivets along horizontal/vertical bands
    seam_x = np.abs(((gx * 4.0) % 1.0) - 0.5)
    seam_mask = (seam_x > 0.485).astype(np.float32)
    rv_y = ((gy * 32.0) % 1.0) - 0.5
    rv_x = np.abs(seam_x - 0.455)
    rivets = np.clip(1.0 - np.hypot(rv_x * 48.0, rv_y * 4.2), 0.0, 1.0)

    height = 0.50 + 0.06 * oil - 0.18 * seam_mask + 0.35 * rivets
    col = np.stack(
        [
            (0.05 + 0.03 * oil) * (1.0 - 0.35 * seam_mask),
            (0.18 + 0.06 * oil) * (1.0 - 0.35 * seam_mask),
            (0.11 + 0.04 * oil) * (1.0 - 0.35 * seam_mask),
        ],
        axis=-1,
    )
    ao = np.clip(0.88 - 0.35 * seam_mask + 0.10 * rivets, 0.50, 1.0)
    rough = np.clip(0.24 + 0.18 * oil + 0.20 * seam_mask, 0.18, 0.60)
    metal = np.full_like(ao, 0.72)
    orm = np.stack([ao, rough, metal], axis=-1)
    nrm = normal_from_height(height, strength=3.4)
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

    if uv_scale_xy != (1.0, 1.0):
        n_uv = nt.nodes.new("ShaderNodeUVMap")
        n_uv.uv_map = "UVMap"
        n_map = nt.nodes.new("ShaderNodeMapping")
        n_map.inputs["Scale"].default_value = (uv_scale_xy[0], uv_scale_xy[1], 1.0)
        nt.links.new(n_uv.outputs["UV"], n_map.inputs["Vector"])
        for tex_node in (n_col, n_orm, n_nrm):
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

    if emission_from_albedo and emission_strength > 0.0:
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
    }
    print(f"[Wintermarkt] Texture synthesis complete in {time.time() - t0:.2f}s.")
    return cache


def create_market_materials(tex_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict[str, bpy.types.Material]:
    mats: dict[str, bpy.types.Material] = {}
    mats["Mat_PlazaGround"] = make_textured_material("Mat_PlazaGround", *tex_cache["cobble"], normal_strength=1.15)
    mats["Mat_Snow"] = make_textured_material("Mat_Snow", *tex_cache["snow"], normal_strength=0.85, coat_weight=0.18, coat_roughness=0.25)
    mats["Mat_SpruceTimber"] = make_textured_material("Mat_SpruceTimber", *tex_cache["timber"], normal_strength=1.05)
    mats["Mat_ShingleRoof"] = make_textured_material("Mat_ShingleRoof", *tex_cache["shingle"], normal_strength=1.15)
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
    # Stone lintel & tiny snowy door awning
    bm_add_box(bm, (door_x, fy - 0.32, 2.40), (1.65, 0.65, 0.10), rot=(0.22, 0.0, 0.0), mat_idx=3)
    bm_add_box(bm, (door_x, fy - 0.34, 2.47), (1.68, 0.68, 0.09), rot=(0.22, 0.0, 0.0), mat_idx=4)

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

        # Two pitched roof slopes + thick snow caps
        slope_len = math.hypot(hw + eave_over, roof_h + 0.25)
        slope_ang = math.atan2(roof_h, hw)
        roof_depth = upper_d + eave_over * 1.4
        for side_s in (-1.0, 1.0):
            cx = side_s * (hw * 0.5 + 0.12)
            cz = wall_top + roof_h * 0.5 + 0.02
            bm_add_box(bm, (cx, upper_cy, cz), (slope_len, roof_depth, 0.18), rot=(0.0, side_s * slope_ang, 0.0), mat_idx=3)
            bm_add_box(bm, (cx, upper_cy, cz + 0.15), (slope_len + 0.06, roof_depth + 0.06, 0.16), rot=(0.0, side_s * slope_ang, 0.0), mat_idx=4)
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
            bm_add_box(bm, (0.0, cy, cz + 0.15), (roof_w + 0.05, slope_len + 0.06, 0.16), rot=(-side_s * slope_ang, 0.0, 0.0), mat_idx=4)

        # Snow cornice roll & icicles along front eave
        eave_y = upper_fy - eave_over * 0.72
        eave_z = wall_top - 0.18
        bm_add_cylinder(bm, (0.0, eave_y, eave_z + 0.12), 0.14, 0.14, roof_w, segments=8, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=4)
        for ic_i in range(int(width * 1.4)):
            ix = -width * 0.46 + (width * 0.92) * (ic_i / max(1, int(width * 1.4) - 1))
            ic_len = rng.uniform(0.18, 0.42)
            bm_add_cylinder(bm, (ix, eave_y - 0.05, eave_z - ic_len * 0.5), 0.004, 0.025, ic_len, segments=5, mat_idx=9)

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

    # 1. Octagonal Wooden Planter & Picket Fence (radius 3.4m)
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

        # Lower planter box wall (sunk to z = -0.10 so zero gap on +0.12m crown)
        bm_add_box(bm_planter, (mid.x, mid.y, 0.28), (seg_len + 0.08, 0.24, 0.72), rot=(0.0, 0.0, yaw), mat_idx=0)
        # Wide wooden seating ledge cap + snow edge
        bm_add_box(bm_planter, (mid.x, mid.y, 0.66), (seg_len + 0.14, 0.34, 0.08), rot=(0.0, 0.0, yaw), mat_idx=1)
        bm_add_box(bm_planter, (mid.x, mid.y, 0.72), (seg_len + 0.04, 0.26, 0.06), rot=(0.0, 0.0, yaw), mat_idx=2)

        # Top & mid fence rails
        bm_add_box(bm_planter, (mid.x, mid.y, 1.08), (seg_len, 0.09, 0.08), rot=(0.0, 0.0, yaw), mat_idx=0)
        bm_add_box(bm_planter, (mid.x, mid.y, 0.82), (seg_len, 0.07, 0.06), rot=(0.0, 0.0, yaw), mat_idx=0)

        # Pickets along segment
        for pk in range(1, 6):
            u = pk / 6.0
            pp = p0.lerp(p1, u)
            bm_add_box(bm_planter, (pp.x, pp.y, 0.88), (0.08, 0.05, 0.48), rot=(0.0, 0.0, yaw), mat_idx=0)

        # Corner post + turned ball finial + snow cap
        bm_add_box(bm_planter, (p0.x, p0.y, 0.62), (0.20, 0.20, 1.28), rot=(0.0, 0.0, a0), mat_idx=1)
        bm_add_sphere(bm_planter, (p0.x, p0.y, 1.32), 0.11, u_segs=10, v_segs=8, mat_idx=3)

        # Draped evergreen garland swag along outer planter edge
        swag_pts = []
        for s_i in range(9):
            u = s_i / 8.0
            sp = p0.lerp(p1, u)
            out_dir = sp.normalized()
            sag = -0.22 * math.sin(math.pi * u)
            swag_pts.append(Vector((sp.x + out_dir.x * 0.14, sp.y + out_dir.y * 0.14, 1.05 + sag)))
        bm_add_tube_along_points(bm_planter, swag_pts, radius=0.075, segments=6, closed=False, mat_idx=4)

    # Mounded snow bed inside octagonal planter
    bm_add_lathe(
        bm_planter,
        [(0.01, 0.92), (1.1, 0.86), (2.3, 0.74), (3.32, 0.62), (3.34, 0.10)],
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
        materials=[mats["Mat_SpruceTimber"], mats["Mat_DarkTimber"], mats["Mat_Snow"], mats["Mat_BrushedBrass"], mats["Mat_FirNeedles"]],
        parent=root,
        uv_scale=0.65,
        smooth_angle_deg=35.0,
    )

    # 2. Tapered Furrowed Fir Bark Trunk + Layered Whorled Nordmann Fir Branches + Snow Caps
    bm_tree = bmesh.new()
    # Trunk from z=0.4 to z=13.2
    trunk_profile = [
        (0.42, 0.35),
        (0.36, 2.0),
        (0.30, 4.5),
        (0.24, 7.0),
        (0.18, 9.5),
        (0.11, 11.8),
        (0.05, 13.3),
    ]
    bm_add_lathe(bm_tree, trunk_profile, segments=14, mat_idx=0, cap_bottom=False, cap_top=True)

    # 16 lush layered whorled bough tiers (z = 1.65m .. 13.25m) overlapping densely with no bare gaps
    rng = random.Random(189801)
    n_tiers = 16
    bauble_anchors: list[tuple[Vector, int]] = []  # (Blender pos, tier_idx)
    wood_orn_anchors: list[Vector] = []

    for tier in range(n_tiers):
        u = tier / (n_tiers - 1)  # 0 at bottom, 1 at top
        z_base = 1.65 + u * 11.60
        tier_radius = (4.55 * ((1.0 - u) ** 0.88)) + 0.36
        n_boughs = max(5, int(round(13 - 7 * u)))
        phase = tier * 0.78 + rng.uniform(-0.14, 0.14)

        for bi in range(n_boughs):
            ang = phase + (2.0 * math.pi * bi) / n_boughs + rng.uniform(-0.12, 0.12)
            r_len = tier_radius * rng.uniform(0.90, 1.07)
            droop = 0.64 * (1.0 - 0.52 * u) + rng.uniform(0.0, 0.12)

            dir_xy = Vector((math.cos(ang), math.sin(ang), 0.0))

            # Build rich 3D drooping bough cluster: central frond + 2 wide lateral sub-boughs
            for sub_idx, (yaw_off, sub_scale, start_frac) in enumerate([
                (0.0, 1.0, 0.06),
                (0.45, 0.68, 0.30),
                (-0.45, 0.68, 0.30),
            ]):
                c_a = ang + yaw_off
                d_sub = Vector((math.cos(c_a), math.sin(c_a), 0.0))
                s_sub = Vector((-math.sin(c_a), math.cos(c_a), 0.0))
                p_start = dir_xy * (r_len * start_frac) + Vector((0.0, 0.0, z_base - droop * start_frac * 0.42))
                sub_len = r_len * sub_scale * (1.0 - start_frac * 0.68)

                # Sculpted 4-section needle bough wedge (lush 3D full Nordmann fir frond)
                n_sec = 4
                rings_needles = []
                rings_snow = []
                for si in range(n_sec + 1):
                    t = si / n_sec
                    # Graceful downward snow-laden arch + slight upturned tip
                    z_arc = -droop * (t * 0.90 - 0.12 * (t**2.5)) * sub_scale
                    center_p = p_start + d_sub * (sub_len * t) + Vector((0.0, 0.0, z_arc))
                    w_sec = (0.68 * (1.0 - 0.58 * u) * sub_scale) * math.sin(math.pi * (0.16 + 0.78 * t))
                    h_sec = (0.36 * (1.0 - 0.52 * u) * sub_scale) * math.sin(math.pi * (0.16 + 0.78 * t))
                    w_sec = max(w_sec, 0.06)
                    h_sec = max(h_sec, 0.05)

                    # Full 4-point fir bough cross-section
                    v_l = bm_tree.verts.new(center_p - s_sub * w_sec - Vector((0, 0, h_sec * 0.32)))
                    v_t = bm_tree.verts.new(center_p + Vector((0, 0, h_sec * 0.72)))
                    v_r = bm_tree.verts.new(center_p + s_sub * w_sec - Vector((0, 0, h_sec * 0.32)))
                    v_b = bm_tree.verts.new(center_p - Vector((0, 0, h_sec * 0.78)))
                    rings_needles.append((v_l, v_t, v_r, v_b))

                    # Upper snow blanket sitting smoothly atop outer 75% of the bough
                    sw = w_sec * 0.76
                    sh = h_sec * 0.38
                    vs_l = bm_tree.verts.new(center_p - s_sub * sw + Vector((0, 0, h_sec * 0.28)))
                    vs_t = bm_tree.verts.new(center_p + Vector((0, 0, h_sec * 0.80 + sh)))
                    vs_r = bm_tree.verts.new(center_p + s_sub * sw + Vector((0, 0, h_sec * 0.28)))
                    vs_m = bm_tree.verts.new(center_p + Vector((0, 0, h_sec * 0.42)))
                    rings_snow.append((vs_l, vs_t, vs_r, vs_m))

                for rings, m_idx in ((rings_needles, 1), (rings_snow, 2)):
                    for si in range(n_sec):
                        r0, r1 = rings[si], rings[si + 1]
                        for k in range(4):
                            nk = (k + 1) % 4
                            f = bm_tree.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
                            f.material_index = m_idx
                    tip_f = bm_tree.faces.new(rings[-1])
                    tip_f.material_index = m_idx
                    base_f = bm_tree.faces.new(list(reversed(rings[0])))
                    base_f.material_index = m_idx

                # Record bauble hang point underneath outer bough tip
                if sub_idx == 0 and (tier % 2 == 0 or bi % 2 == 0):
                    tip_p = p_start + d_sub * (sub_len * 0.86) + Vector((0.0, 0.0, -droop * 0.76 - 0.14))
                    bauble_anchors.append((tip_p, tier))
                elif tier < 10 and rng.random() < 0.28:
                    mid_p = p_start + d_sub * (sub_len * 0.78) + Vector((0.0, 0.0, -droop * 0.55 - 0.12))
                    wood_orn_anchors.append(mid_p)

    # Seamless crown spire tapering directly into the base of TreeStar (z = 12.6 .. 13.68)
    bm_add_cylinder(bm_tree, (0.0, 0.0, 13.05), 0.72, 0.26, 0.90, segments=10, mat_idx=1)
    bm_add_cylinder(bm_tree, (0.0, 0.0, 13.15), 0.60, 0.20, 0.75, segments=10, mat_idx=2)
    bm_add_cylinder(bm_tree, (0.0, 0.0, 13.48), 0.34, 0.04, 0.55, segments=10, mat_idx=1)

    create_mesh_object(
        "HeroTreeFoliage",
        bm_tree,
        col,
        materials=[mats["Mat_FirBark"], mats["Mat_FirNeedles"], mats["Mat_Snow"]],
        parent=root,
        uv_scale=0.6,
        smooth_angle_deg=45.0,
    )

    # 3. Metallic Red / Gold / Silver Glass Baubles + Wooden Star & Nutcracker Ornaments
    bm_orn = bmesh.new()
    # mat indices: 0=Red, 1=Gold, 2=Silver, 3=Brass cap, 4=Spruce/Gold wood star, 5=ToyRed, 6=ToyBlue
    for idx, (bp, tier_i) in enumerate(bauble_anchors):
        b_rad = rng.uniform(0.11, 0.16) * (1.0 - 0.25 * (tier_i / n_tiers))
        mat_i = idx % 3
        bm_add_sphere(bm_orn, (bp.x, bp.y, bp.z), b_rad, u_segs=12, v_segs=8, mat_idx=mat_i)
        bm_add_cylinder(bm_orn, (bp.x, bp.y, bp.z + b_rad * 0.98), b_rad * 0.26, b_rad * 0.22, b_rad * 0.35, segments=8, mat_idx=3)

    for idx, wp in enumerate(wood_orn_anchors[:28]):
        ang_out = math.atan2(wp.y, wp.x) + math.pi * 0.5
        if idx % 2 == 0:
            # Carved golden wooden star pendant
            _bm_add_star_3d(bm_orn, (wp.x, wp.y, wp.z), 0.16, 0.07, 0.04, points=5, rot=(0.0, 0.0, ang_out), mat_idx=4)
        else:
            # Miniature painted wooden nutcracker ornament
            bm_add_cylinder(bm_orn, (wp.x, wp.y, wp.z - 0.08), 0.05, 0.055, 0.16, segments=8, mat_idx=5)
            bm_add_sphere(bm_orn, (wp.x, wp.y, wp.z + 0.04), 0.05, u_segs=8, v_segs=6, mat_idx=4)
            bm_add_cylinder(bm_orn, (wp.x, wp.y, wp.z + 0.12), 0.055, 0.06, 0.11, segments=8, mat_idx=6)

    create_mesh_object(
        "HeroTreeOrnaments",
        bm_orn,
        col,
        materials=[
            mats["Mat_GlassBauble_Red"],
            mats["Mat_GlassBauble_Gold"],
            mats["Mat_GlassBauble_Silver"],
            mats["Mat_BrushedBrass"],
            mats["Mat_SpruceTimber"],
            mats["Mat_ToyRed"],
            mats["Mat_ToyBlue"],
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
        r = (4.42 * ((1.0 - u) ** 0.86)) + 0.44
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

    # 5. Glowing Warm Brass Bethlehem Topper Star (`TreeStar`) reaching exact ~14.0m height
    bm_star = bmesh.new()
    # Brass mounting spire + faceted 8-pointed Moravian Bethlehem star + cross-orthogonal rays
    bm_add_cylinder(bm_star, (0.0, 0.0, -0.45), 0.055, 0.03, 0.48, segments=10, mat_idx=0)
    _bm_add_star_3d(bm_star, (0.0, 0.0, 0.0), outer_r=0.72, inner_r=0.26, depth=0.18, points=8, rot=(0.0, 0.0, 0.0), mat_idx=1)
    _bm_add_star_3d(bm_star, (0.0, 0.0, 0.0), outer_r=0.66, inner_r=0.22, depth=0.15, points=8, rot=(0.0, 0.0, math.pi * 0.5), mat_idx=0)
    bm_add_sphere(bm_star, (0.0, 0.0, 0.0), 0.18, u_segs=12, v_segs=8, mat_idx=1)
    create_mesh_object(
        "TreeStar",
        bm_star,
        col,
        materials=[mats["Mat_BrushedBrass"], mats["Mat_StarGlow"]],
        location=to_blender(0.0, 13.72, 0.0),
        parent=root,
        smooth_angle_deg=25.0,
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
) -> bmesh.types.BMesh:
    """
    Build a detailed Alpine wooden Christmas market chalet in local Blender coords:
      - Front counter faces -Y Blender (+Z Three.js)
      - Base plinth extends to z = -0.18 so stalls never float on ground crown.
    Material indices:
      0: Mat_SpruceTimber (walls/counter/posts)
      1: Mat_DarkTimber (trim/framing/beams)
      2: Mat_ShingleRoof (pitched shingle roof)
      3: Mat_Snow (thick sculpted snow blanket + overhang)
      4: Mat_CastIron (stay rods, brackets, lamp chain)
      5: Mat_WarmBulb (interior warm tungsten pendant + garland bulbs)
      6: Mat_FirNeedles (evergreen garland trim along eaves)
      7: Mat_VelvetRed (festive bows & fascia accents)
      8: Mat_StonePlinth (foundation base)
      9: Mat_Ice (eave icicles)
    """
    bm = bmesh.new()
    hw, hd = width * 0.5, depth * 0.5
    t = 0.14  # wall thickness

    # Foundation plinth & plank floor
    bm_add_box(bm, (0.0, 0.0, -0.04), (width + 0.16, depth + 0.16, 0.28), mat_idx=8)
    bm_add_box(bm, (0.0, 0.0, 0.12), (width - 0.08, depth - 0.08, 0.08), mat_idx=0)

    # Back wall, left wall, right wall
    bm_add_box(bm, (0.0, hd - t * 0.5, wall_h * 0.5 + 0.12), (width, t, wall_h), mat_idx=0)
    bm_add_box(bm, (-hw + t * 0.5, 0.0, wall_h * 0.5 + 0.12), (t, depth, wall_h), mat_idx=0)
    bm_add_box(bm, (hw - t * 0.5, 0.0, wall_h * 0.5 + 0.12), (t, depth, wall_h), mat_idx=0)

    # Front lower wainscot wall + projecting serving counter ledge
    bm_add_box(bm, (0.0, -hd + t * 0.5, counter_h * 0.5 + 0.06), (width, t, counter_h - 0.06), mat_idx=0)
    bm_add_box(bm, (0.0, -hd - 0.16, counter_h + 0.04), (width + 0.14, 0.56, 0.08), mat_idx=1, bevel=0.015)

    # Corner structural timber posts + front header fascia beam
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            bm_add_box(bm, (sx * (hw - 0.09), sy * (hd - 0.09), wall_h * 0.5 + 0.12), (0.19, 0.19, wall_h + 0.08), mat_idx=1)
    bm_add_box(bm, (0.0, -hd + 0.08, wall_h + 0.02), (width + 0.20, 0.20, 0.22), mat_idx=1)

    # Front painted timber fascia signboard
    bm_add_box(bm, (0.0, -hd - 0.08, wall_h + 0.26), (width * 0.72, 0.08, 0.34), mat_idx=7, bevel=0.01)
    bm_add_box(bm, (0.0, -hd - 0.04, wall_h + 0.26), (width * 0.76, 0.07, 0.40), mat_idx=1)

    # Rear shelving inside chalet
    for sz in (1.02, 1.56, 2.04):
        bm_add_box(bm, (0.0, hd - 0.36, sz), (width - 0.45, 0.42, 0.05), mat_idx=0)

    # Hinged wooden counter shutter propped open upward as awning + iron stay rods
    if has_shutter_canopy:
        shutter_h = wall_h - counter_h - 0.22
        ang = 1.18  # tilted open upward
        sh_cy = -hd - math.sin(ang) * (shutter_h * 0.5)
        sh_cz = wall_h - 0.08 + math.cos(ang) * (shutter_h * 0.18)
        bm_add_box(bm, (0.0, sh_cy, sh_cz), (width - 0.34, shutter_h, 0.06), rot=(0.35, 0.0, 0.0), mat_idx=0)
        bm_add_box(bm, (0.0, sh_cy, sh_cz + 0.06), (width - 0.30, shutter_h * 0.92, 0.07), rot=(0.35, 0.0, 0.0), mat_idx=3)
        for sx in (-1.0, 1.0):
            bm_add_cylinder(
                bm,
                (sx * (hw - 0.26), -hd - 0.44, wall_h - 0.36),
                0.016,
                0.016,
                0.95,
                segments=6,
                rot=(0.82, 0.0, 0.0),
                mat_idx=4,
            )

    # Side triangular gable fills under pitched roof
    roof_base_z = wall_h + 0.10
    for sx in (-1.0, 1.0):
        x_g = sx * (hw - 0.07)
        v0 = bm.verts.new(Vector((x_g, -hd, roof_base_z)))
        v1 = bm.verts.new(Vector((x_g, hd, roof_base_z)))
        v2 = bm.verts.new(Vector((x_g, 0.0, roof_base_z + roof_h)))
        f = bm.faces.new((v0, v1, v2) if sx > 0 else (v1, v0, v2))
        f.material_index = 0

    # Steeply pitched wooden shingle roof (front & back slopes) + thick snow blanket
    eave_f = 0.72
    eave_b = 0.48
    roof_w = width + 0.76
    slope_f = math.hypot(hd + eave_f, roof_h + 0.18)
    slope_b = math.hypot(hd + eave_b, roof_h + 0.18)
    ang_f = math.atan2(roof_h, hd)
    ang_b = math.atan2(roof_h, hd)

    # Front roof slope
    bm_add_box(bm, (0.0, -(hd * 0.5 + 0.16), roof_base_z + roof_h * 0.5 - 0.04), (roof_w, slope_f, 0.12), rot=(ang_f, 0.0, 0.0), mat_idx=2)
    bm_add_box(bm, (0.0, -(hd * 0.5 + 0.18), roof_base_z + roof_h * 0.5 + 0.09), (roof_w + 0.06, slope_f + 0.06, 0.15), rot=(ang_f, 0.0, 0.0), mat_idx=3)
    # Back roof slope
    bm_add_box(bm, (0.0, hd * 0.5 + 0.10, roof_base_z + roof_h * 0.5 - 0.02), (roof_w, slope_b, 0.12), rot=(-ang_b, 0.0, 0.0), mat_idx=2)
    bm_add_box(bm, (0.0, hd * 0.5 + 0.12, roof_base_z + roof_h * 0.5 + 0.11), (roof_w + 0.06, slope_b + 0.06, 0.15), rot=(-ang_b, 0.0, 0.0), mat_idx=3)
    # Snow ridge roll + front eave snow lip + icicles
    bm_add_cylinder(bm, (0.0, 0.0, roof_base_z + roof_h + 0.16), 0.16, 0.16, roof_w + 0.08, segments=8, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=3)
    fe_y = -(hd + eave_f * 0.85)
    fe_z = roof_base_z - 0.24
    bm_add_cylinder(bm, (0.0, fe_y, fe_z + 0.10), 0.11, 0.11, roof_w, segments=8, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=3)
    for k in range(11):
        ix = -roof_w * 0.44 + (roof_w * 0.88) * (k / 10.0)
        il = 0.14 + 0.14 * ((k * 7) % 3) / 2.0
        bm_add_cylinder(bm, (ix, fe_y - 0.04, fe_z - il * 0.5), 0.003, 0.018, il, segments=5, mat_idx=9)

    # Interior warm tungsten pendant lamps (2 hanging fixtures)
    for lx in (-width * 0.24, width * 0.24):
        bm_add_cylinder(bm, (lx, -0.15, wall_h + 0.42), 0.012, 0.012, 0.65, segments=6, mat_idx=4)
        bm_add_cylinder(bm, (lx, -0.15, wall_h + 0.06), 0.22, 0.07, 0.14, segments=12, mat_idx=4)
        bm_add_sphere(bm, (lx, -0.15, wall_h - 0.02), 0.085, u_segs=10, v_segs=8, mat_idx=5)

    # Evergreen pine garland swag + red velvet bows + warm fairy bulbs across front eaves
    gar_pts = []
    for gi in range(17):
        u = gi / 16.0
        gx = -hw + width * u
        sag = -0.18 * abs(math.sin(math.pi * 2.0 * u))
        gar_pts.append(Vector((gx, -hd - 0.12, wall_h - 0.04 + sag)))
    bm_add_tube_along_points(bm, gar_pts, radius=0.075, segments=6, closed=False, mat_idx=6)
    for gi in range(1, 16, 2):
        gp = gar_pts[gi]
        bm_add_sphere(bm, (gp.x, gp.y - 0.06, gp.z - 0.03), 0.036, u_segs=6, v_segs=5, mat_idx=5)
    for bx in (-hw + 0.12, 0.0, hw - 0.12):
        bm_add_box(bm, (bx, -hd - 0.18, wall_h - 0.04), (0.24, 0.08, 0.14), mat_idx=7)
        bm_add_box(bm, (bx - 0.05, -hd - 0.18, wall_h - 0.18), (0.06, 0.05, 0.22), rot=(0.0, 0.15, 0.0), mat_idx=7)
        bm_add_box(bm, (bx + 0.05, -hd - 0.18, wall_h - 0.18), (0.06, 0.05, 0.22), rot=(0.0, -0.15, 0.0), mat_idx=7)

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
    bm_s1 = _build_chalet_shell_bm(width=4.3, depth=3.0, wall_h=2.55, roof_h=1.48)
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
    # Two banded oak wine barrels outside front-right & side
    barrel_prof = [(0.26, 0.0), (0.33, 0.22), (0.36, 0.48), (0.33, 0.74), (0.26, 0.96)]
    for bx, by in [(2.32, -1.75), (2.55, -0.95)]:
        bm_add_lathe(bm_p1, barrel_prof, center=(bx, by, 0.0), segments=16, mat_idx=7)
        for hz, hr in [(0.14, 0.315), (0.48, 0.368), (0.82, 0.315)]:
            bm_add_cylinder(bm_p1, (bx, by, hz), hr, hr, 0.045, segments=16, mat_idx=1, cap_ends=False)
        bm_add_cylinder(bm_p1, (bx, by, 1.02), 0.048, 0.052, 0.11, segments=10, mat_idx=2)

    create_mesh_object(
        "Stall_1_Props",
        bm_p1,
        col,
        materials=[
            mats["Mat_Copper"], mats["Mat_CastIron"], mats["Mat_CeramicMug"],
            mats["Mat_Orange"], mats["Mat_SpruceTimber"], mats["Mat_Chalkboard"],
            mats["Mat_VelvetRed"], mats["Mat_OakBarrel"],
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
    bm_s2 = _build_chalet_shell_bm(width=4.2, depth=2.9, wall_h=2.55, roof_h=1.45)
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
    bm_s3 = _build_chalet_shell_bm(width=4.2, depth=2.9, wall_h=2.55, roof_h=1.45)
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
    bm_s4 = _build_chalet_shell_bm(width=4.3, depth=3.0, wall_h=2.55, roof_h=1.48)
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
    bm_s5 = _build_chalet_shell_bm(width=4.2, depth=2.9, wall_h=2.55, roof_h=1.45)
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
    bm_s6 = _build_chalet_shell_bm(width=5.2, depth=2.8, wall_h=2.75, roof_h=1.55, has_shutter_canopy=False)
    # Add brass ticket window grille bars across front opening
    for gi in range(9):
        gx = -1.6 + gi * 0.40
        bm_add_cylinder(bm_s6, (gx, -1.36, 1.85), 0.015, 0.015, 1.55, segments=6, mat_idx=4)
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
    # Track-side safety curb timber & snow edge
    bm_add_box(bm_plat, (0.0, plat_cy - plat_d * 0.5 + 0.09, plat_h + 0.01), (plat_w + 0.04, 0.18, 0.04), mat_idx=1)
    # Wide wooden access steps on West (x=-5.0) and East (x=+5.0) ends
    for sx in (-1.0, 1.0):
        bm_add_box(bm_plat, (sx * (plat_w * 0.5 + 0.28), plat_cy, 0.14), (0.56, 2.20, 0.14), mat_idx=0)
        bm_add_box(bm_plat, (sx * (plat_w * 0.5 + 0.68), plat_cy, 0.05), (0.36, 2.20, 0.10), mat_idx=0)
    # Rustic rear platform railings outside ticket booth width (|x| in [2.7, 4.9])
    for sx in (-1.0, 1.0):
        for rx in (sx * 2.85, sx * 3.85, sx * 4.85):
            bm_add_box(bm_plat, (rx, plat_cy + plat_d * 0.5 - 0.08, plat_h + 0.48), (0.11, 0.11, 0.96), mat_idx=1)
        bm_add_box(bm_plat, (sx * 3.85, plat_cy + plat_d * 0.5 - 0.08, plat_h + 0.92), (2.15, 0.09, 0.08), mat_idx=1)
        bm_add_box(bm_plat, (sx * 3.85, plat_cy + plat_d * 0.5 - 0.08, plat_h + 0.56), (2.15, 0.07, 0.06), mat_idx=0)

    # Timber Station Canopy sheltering the platform (4 carved posts with knee braces + pitched snow roof)
    canopy_w = 9.0
    canopy_d = 2.65
    canopy_cy = -2.65  # world z in [14.82, 17.47]
    post_y = -3.45     # world z = 16.95 (well back from train envelope z=17.68!)
    canopy_z = 3.30
    post_xs = [-4.2, -1.5, 1.5, 4.2]
    for px in post_xs:
        bm_add_box(bm_plat, (px, post_y, plat_h + (canopy_z - plat_h) * 0.5), (0.19, 0.19, canopy_z - plat_h), mat_idx=1)
        # Decorative diagonal knee braces
        for sx in (-1.0, 1.0):
            bm_add_box(bm_plat, (px + sx * 0.30, post_y, canopy_z - 0.34), (0.62, 0.12, 0.12), rot=(0.0, sx * 0.78, 0.0), mat_idx=1)
        bm_add_box(bm_plat, (px, post_y + 0.30, canopy_z - 0.34), (0.12, 0.62, 0.12), rot=(-0.78, 0.0, 0.0), mat_idx=1)
    # Canopy front & rear tie beams + pitched shingle roof + thick snow cap
    bm_add_box(bm_plat, (0.0, post_y, canopy_z), (canopy_w, 0.22, 0.24), mat_idx=1)
    bm_add_box(bm_plat, (0.0, -1.42, canopy_z + 0.42), (canopy_w, 0.22, 0.24), mat_idx=1)
    bm_add_box(bm_plat, (0.0, canopy_cy, canopy_z + 0.36), (canopy_w + 0.65, canopy_d + 0.45, 0.14), rot=(0.24, 0.0, 0.0), mat_idx=2)
    bm_add_box(bm_plat, (0.0, canopy_cy, canopy_z + 0.49), (canopy_w + 0.70, canopy_d + 0.48, 0.15), rot=(0.24, 0.0, 0.0), mat_idx=3)
    # Warm hanging station canopy lanterns
    for lx in (-2.85, 0.0, 2.85):
        bm_add_cylinder(bm_plat, (lx, -2.85, canopy_z + 0.05), 0.012, 0.012, 0.46, segments=6, mat_idx=5)
        bm_add_cylinder(bm_plat, (lx, -2.85, canopy_z - 0.18), 0.16, 0.07, 0.10, segments=10, mat_idx=5)
        bm_add_sphere(bm_plat, (lx, -2.85, canopy_z - 0.26), 0.08, u_segs=10, v_segs=8, mat_idx=6)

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

    # Vintage Double-Faced Station Clock suspended from front canopy center beam
    clk_y = post_y - 0.14
    clk_z = canopy_z - 0.54
    bm_add_box(bm_plat, (0.0, clk_y, canopy_z - 0.14), (0.08, 0.08, 0.42), mat_idx=5)
    bm_add_cylinder(bm_plat, (0.0, clk_y, clk_z), 0.42, 0.42, 0.18, segments=24, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=7)
    bm_add_cylinder(bm_plat, (0.0, clk_y, clk_z), 0.36, 0.36, 0.20, segments=24, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=8)
    for face_s in (-0.11, 0.11):
        bm_add_box(bm_plat, (0.0, clk_y + face_s, clk_z + 0.10), (0.03, 0.02, 0.24), mat_idx=5)
        bm_add_box(bm_plat, (0.09, clk_y + face_s, clk_z + 0.02), (0.18, 0.02, 0.032), rot=(0.0, -0.30, 0.0), mat_idx=5)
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
        ],
        parent=s6_root,
        uv_scale=0.6,
        smooth_angle_deg=35.0,
    )

    # Polished Brass Station Bell (`Interact_Stall6_Bell`) mounted on front-right canopy pillar
    bm_bell = bmesh.new()
    # Cast-iron wall scroll bracket + flared brass bell + clapper + pull rope
    bm_add_box(bm_bell, (0.0, 0.14, 0.16), (0.08, 0.32, 0.08), mat_idx=1)
    bm_add_box(bm_bell, (0.0, 0.22, 0.04), (0.07, 0.26, 0.07), rot=(-0.65, 0.0, 0.0), mat_idx=1)
    bell_prof = [
        (0.185, -0.24), (0.175, -0.21), (0.125, -0.11), (0.105, 0.02),
        (0.085, 0.10), (0.035, 0.14), (0.025, 0.18),
    ]
    bm_add_lathe(bm_bell, bell_prof, segments=20, mat_idx=0, cap_bottom=False)
    bm_add_sphere(bm_bell, (0.0, 0.0, -0.22), 0.038, u_segs=8, v_segs=6, mat_idx=0)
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
    lamp_positions = [
        (-5.6, -5.6), (0.0, -7.8), (5.6, -5.6),
        (-15.8, -9.8), (15.8, -9.8), (-16.2, 1.2), (16.2, 1.2),
        (-5.6, 8.8), (4.8, 12.6), (17.8, 13.8),
        (-15.5, 12.2), (0.0, 14.2),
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
        (-4.2, 12.6, -0.5),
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
    festoon_pairs = [
        (0, 1), (1, 2), (0, 3), (2, 4), (0, 7), (7, 8), (8, 11), (7, 11), (8, 9), (3, 5), (4, 6), (5, 10),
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
# PART 7: SIMPLIFIED UCX_* COLLIDERS (`Colliders` COLLECTION)
# =============================================================================

def build_colliders(
    stall_colliders: list[dict],
    furniture_meta: dict,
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


def build_steam_train_scene(tex_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
    """
    Build public/models/steam_train.glb rooted at SteamTrainRoot facing Three.js +Z (Blender -Y).
    Local y = 0.0 is the exact railhead contact plane so placing SteamTrainRoot at any point on
    track_spline.json (where y = 0.16) seats all wheel treads dead-on the steel rails!
    """
    reset_scene()
    mats = create_train_materials(tex_cache)
    col = get_collection("SteamTrain")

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
    # 2: Mat_BrushedBrass (bands, steam dome, headlamp, safety valves, handrails, trim)
    # 3: Mat_LocoCrimson (buffer beams, cab trim, pinstripes)
    # 4: Mat_Embers (open glowing firebox grate)
    # 5: Mat_WarmBulb (headlamp glowing lens + cab gauge light)
    # 6: Mat_SpruceTimber (cab footplate decking)
    # 7: Mat_FirNeedles (holiday wreath on smokebox front)
    # 8: Mat_SteelRail (piston slide bars & buffers)
    # 9: Mat_GlassBauble_Gold (wreath gold ornaments)

    # Main riveted cast-iron chassis frame plates & running boards
    bm_add_box(bm_loco, (0.0, 0.0, 0.56), (0.64, 3.25, 0.34), mat_idx=1)
    bm_add_box(bm_loco, (0.0, 0.0, 0.80), (1.42, 3.38, 0.08), mat_idx=1)
    bm_add_box(bm_loco, (0.0, 0.86, 0.85), (1.36, 1.38, 0.05), mat_idx=6)  # wooden cab floor

    # Front & Rear Crimson Buffer Beams + Twin Steel Spring Buffers + Coupler Hooks
    for by_beam, s_dir in [(-1.68, -1.0), (1.68, 1.0)]:
        bm_add_box(bm_loco, (0.0, by_beam, 0.62), (1.46, 0.14, 0.30), mat_idx=3)
        for bx in (-0.42, 0.42):
            bm_add_cylinder(bm_loco, (bx, by_beam + s_dir * 0.14, 0.62), 0.065, 0.055, 0.18, segments=12, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=1)
            bm_add_cylinder(bm_loco, (bx, by_beam + s_dir * 0.24, 0.62), 0.10, 0.10, 0.03, segments=14, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=8)
        bm_add_box(bm_loco, (0.0, by_beam + s_dir * 0.18, 0.58), (0.07, 0.24, 0.09), mat_idx=1)

    # Front Slatted Iron Cowcatcher (Pilot) built from exact 3D V-frame endpoints toward Three.js +Z (Blender -Y)
    p_top_l = (-0.60, -1.72, 0.44)
    p_top_r = (0.60, -1.72, 0.44)
    p_top_c = (0.0, -1.76, 0.44)
    p_bot_l = (-0.64, -1.72, 0.09)
    p_bot_r = (0.64, -1.72, 0.09)
    p_bot_nose = (0.0, -2.14, 0.09)
    # Upper crossbar + lower V-frame rails + rear cross-tie
    bm_add_bar(bm_loco, p_top_l, p_top_r, width=0.075, thickness=0.075, mat_idx=1)
    bm_add_bar(bm_loco, p_bot_l, p_bot_nose, width=0.065, thickness=0.065, mat_idx=1)
    bm_add_bar(bm_loco, p_bot_r, p_bot_nose, width=0.065, thickness=0.065, mat_idx=1)
    bm_add_bar(bm_loco, p_bot_l, p_bot_r, width=0.055, thickness=0.055, mat_idx=1)
    # Center prow ridge + 10 symmetrical slanted iron grate bars from top beam to lower V-edge
    bm_add_bar(bm_loco, p_top_c, p_bot_nose, width=0.055, thickness=0.055, mat_idx=1)
    for si in range(1, 6):
        u = si / 5.0
        for s_x in (-1.0, 1.0):
            top_p = (s_x * u * 0.58, -1.72 - (1.0 - u) * 0.04, 0.44)
            bot_p = (s_x * u * 0.62, -2.14 + u * 0.42, 0.09)
            bm_add_bar(bm_loco, top_p, bot_p, width=0.036, thickness=0.036, mat_idx=1)

    # Cylindrical Boiler Barrel (r=0.45m, center z=1.32m, Blender y from -1.02 to +0.28)
    bm_add_cylinder(bm_loco, (0.0, -0.36, 1.32), 0.45, 0.45, 1.32, segments=24, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=0)
    # Brushed Brass Boiler Bands wrapping the green barrel
    for band_y in (-0.98, -0.56, -0.14, 0.24):
        bm_add_cylinder(bm_loco, (0.0, band_y, 1.32), 0.464, 0.464, 0.045, segments=24, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
    # Brass Boiler Handrails along both sides
    for sx in (-0.50, 0.50):
        bm_add_cylinder(bm_loco, (sx, -0.45, 1.48), 0.015, 0.015, 1.56, segments=8, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)

    # Side Saddle Water Tanks (classic 0-4-0T Tank Engine silhouette!)
    for sx in (-0.56, 0.56):
        bm_add_box(bm_loco, (sx, -0.26, 1.18), (0.28, 1.24, 0.66), mat_idx=0, bevel=0.025)
        bm_add_box(bm_loco, (sx + (0.145 if sx > 0 else -0.145), -0.26, 1.18), (0.015, 1.12, 0.50), mat_idx=3)
        bm_add_box(bm_loco, (sx + (0.155 if sx > 0 else -0.155), -0.26, 1.18), (0.018, 0.58, 0.14), mat_idx=2)  # brass nameplate

    # Dark Forged-Iron Smokebox at Front (Blender y in [-1.46, -1.00]) + Domed Smokebox Door + Brass Dart
    bm_add_cylinder(bm_loco, (0.0, -1.23, 1.32), 0.465, 0.465, 0.48, segments=24, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=1)
    bm_add_sphere(bm_loco, (0.0, -1.46, 1.32), 0.43, u_segs=18, v_segs=10, scale=(1.0, 0.28, 1.0), mat_idx=1)
    bm_add_cylinder(bm_loco, (0.0, -1.59, 1.32), 0.06, 0.06, 0.04, segments=12, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
    bm_add_box(bm_loco, (0.0, -1.61, 1.32), (0.22, 0.03, 0.03), rot=(0.0, 0.45, 0.0), mat_idx=2)

    # Festive Evergreen Wreath & Red Ribbon Bow on Front Smokebox Door!
    wreath_pts = []
    for wi in range(18):
        wa = 2.0 * math.pi * wi / 18.0
        wreath_pts.append(Vector((0.26 * math.cos(wa), -1.55, 1.28 + 0.26 * math.sin(wa))))
    bm_add_tube_along_points(bm_loco, wreath_pts, radius=0.058, segments=6, closed=True, mat_idx=7)
    bm_add_box(bm_loco, (0.0, -1.60, 1.02), (0.22, 0.05, 0.12), mat_idx=3)
    for wi in range(6):
        wa = wi * (math.pi / 3.0) + 0.3
        bm_add_sphere(bm_loco, (0.26 * math.cos(wa), -1.60, 1.28 + 0.26 * math.sin(wa)), 0.032, u_segs=8, v_segs=6, mat_idx=9)

    # Classic 1898 Flared Smokestack rising at Blender y = -1.24 (Three.js z = +1.24)
    stack_prof = [
        (0.21, 1.72), (0.16, 1.82), (0.135, 2.24), (0.20, 2.48),
        (0.23, 2.55), (0.18, 2.58), (0.13, 2.46),
    ]
    bm_add_lathe(bm_loco, stack_prof, center=(0.0, -1.24, 0.0), segments=20, mat_idx=1, cap_top=False)
    bm_add_cylinder(bm_loco, (0.0, -1.24, 2.56), 0.228, 0.232, 0.045, segments=20, mat_idx=2, cap_ends=False)  # brass crown rim

    # Ornate Brass Steam Dome + Twin Safety Valves + Sand Dome
    dome_prof = [(0.24, 1.72), (0.21, 1.80), (0.20, 2.10), (0.17, 2.22), (0.10, 2.28), (0.01, 2.30)]
    bm_add_lathe(bm_loco, dome_prof, center=(0.0, -0.52, 0.0), segments=18, mat_idx=2)
    for svx in (-0.06, 0.06):
        bm_add_cylinder(bm_loco, (svx, -0.14, 1.92), 0.035, 0.032, 0.34, segments=10, mat_idx=2)
    bm_add_lathe(bm_loco, [(0.22, 1.72), (0.19, 1.96), (0.14, 2.08), (0.01, 2.12)], center=(0.0, -0.04, 0.0), segments=16, mat_idx=0)

    # Warm Brass Front Headlamp mounted on smokebox bracket (Three.js (0, 1.62, +1.58))
    bm_add_box(bm_loco, (0.0, -1.52, 1.62), (0.22, 0.24, 0.06), mat_idx=1)
    bm_add_box(bm_loco, (0.0, -1.58, 1.78), (0.24, 0.22, 0.28), mat_idx=2, bevel=0.015)
    bm_add_cylinder(bm_loco, (0.0, -1.70, 1.78), 0.115, 0.135, 0.08, segments=16, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
    bm_add_cylinder(bm_loco, (0.0, -1.73, 1.78), 0.10, 0.10, 0.03, segments=16, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=5)
    bm_add_cylinder(bm_loco, (0.0, -1.58, 1.96), 0.07, 0.09, 0.09, segments=12, mat_idx=2)

    # Open Locomotive Cab (Blender y in [+0.24, +1.54]) + Curved Roof + Spectacle Windows + Glowing Firebox Grate
    # Front cab bulkhead with twin brass-rimmed spectacle windows
    bm_add_box(bm_loco, (0.0, 0.28, 1.66), (1.38, 0.08, 1.56), mat_idx=0)
    for sx in (-0.36, 0.36):
        bm_add_cylinder(bm_loco, (sx, 0.24, 1.98), 0.18, 0.18, 0.12, segments=16, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        bm_add_cylinder(bm_loco, (sx, 0.24, 1.98), 0.14, 0.14, 0.13, segments=16, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=5)
    # Cab waist side panels + rear corner stanchions (open sides so driver & glowing firebox are clearly visible!)
    for sx in (-0.67, 0.67):
        bm_add_box(bm_loco, (sx, 0.90, 1.24), (0.07, 1.28, 0.72), mat_idx=0)
        bm_add_box(bm_loco, (sx, 0.90, 1.62), (0.09, 1.32, 0.05), mat_idx=2)  # brass sill
        bm_add_box(bm_loco, (sx, 1.50, 1.98), (0.08, 0.08, 0.92), mat_idx=3)
    # Curved vaulted cab roof (subtle arched profile)
    roof_segs = 9
    roof_w = 1.58
    for ri in range(roof_segs):
        u0 = ri / roof_segs - 0.5
        u1 = (ri + 1) / roof_segs - 0.5
        um = (u0 + u1) * 0.5
        seg_w = roof_w / roof_segs
        z_arch = 2.48 + 0.18 * math.cos(um * math.pi)
        tilt = math.atan2(-0.18 * math.pi * math.sin(um * math.pi), roof_w)
        bm_add_box(bm_loco, (um * roof_w, 0.92, z_arch), (seg_w + 0.02, 1.54, 0.06), rot=(0.0, -tilt, 0.0), mat_idx=1)
    # Brass steam whistle atop cab front
    bm_add_cylinder(bm_loco, (0.18, 0.34, 2.74), 0.032, 0.032, 0.26, segments=10, mat_idx=2)

    # Open Glowing Firebox Backhead inside Cab (Blender y = +0.38, z = 1.08 -> Three.js (0, 1.08, -0.38))
    bm_add_box(bm_loco, (0.0, 0.42, 1.18), (0.76, 0.24, 0.76), mat_idx=1, bevel=0.02)
    bm_add_box(bm_loco, (0.0, 0.54, 1.08), (0.48, 0.08, 0.34), mat_idx=2)  # brass firebox frame
    bm_add_box(bm_loco, (0.0, 0.56, 1.08), (0.40, 0.06, 0.26), mat_idx=4)  # intense glowing firebox embers!
    # Vertical iron firebox grate bars across glowing coals
    for gx in (-0.14, -0.07, 0.0, 0.07, 0.14):
        bm_add_box(bm_loco, (gx, 0.59, 1.08), (0.016, 0.02, 0.26), mat_idx=1)

    # Lateral Steam Cylinders & Slide-Bar Guides at Front (Blender y = -1.16, z = 0.42, x = +-0.54)
    for sx in (-1.0, 1.0):
        cx = sx * 0.54
        bm_add_cylinder(bm_loco, (cx, -1.16, WHEEL_RADIUS), 0.18, 0.18, 0.52, segments=16, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=1)
        bm_add_cylinder(bm_loco, (cx, -1.42, WHEEL_RADIUS), 0.19, 0.18, 0.05, segments=16, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        bm_add_cylinder(bm_loco, (cx, -0.90, WHEEL_RADIUS), 0.19, 0.18, 0.05, segments=16, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=2)
        # Upper valve chest box + steam chest feed pipe
        bm_add_box(bm_loco, (cx * 0.94, -1.16, WHEEL_RADIUS + 0.22), (0.20, 0.40, 0.18), mat_idx=1)
        # Twin polished steel crosshead slide bars extending back from cylinder toward front wheel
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
            mats["Mat_GlassBauble_Gold"],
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
    # Pivot cleanly at exact axle height (y = 0.42m), centered longitudinally at z = 0.0 so orbiting by +-0.20m
    # stays symmetrically inside the 0.42m driving wheel envelope [0.22, 0.62]!
    for rname, side_s in [("Rod_L", +1.0), ("Rod_R", -1.0)]:
        bm_rod = bmesh.new()
        # Horizontal fluted steel coupling bar spanning front & rear crankpins (wheelbase 1.44m)
        bm_add_box(bm_rod, (0.0, 0.0, 0.0), (0.030, 1.54, 0.068), mat_idx=0, bevel=0.006)
        bm_add_box(bm_rod, (side_s * 0.012, 0.0, 0.0), (0.014, 1.24, 0.032), mat_idx=1)  # crimson flute recess
        # Brass crankpin journal bearings at front (-0.72) and rear (+0.72)
        for by_pin in (-0.72, 0.72):
            bm_add_cylinder(bm_rod, (0.0, by_pin, 0.0), 0.056, 0.056, 0.044, segments=12, rot=(0.0, math.pi * 0.5, 0.0), mat_idx=2)
        # Forward piston connecting bar extending toward cylinder crosshead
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
    # Tender underframe + crimson buffer beams + drawbar coupler to locomotive + rear coupler
    bm_add_box(bm_ten, (0.0, 0.0, 0.46), (1.32, 2.04, 0.24), mat_idx=1)
    for by_b, sd in [(-1.04, -1.0), (1.04, 1.0)]:
        bm_add_box(bm_ten, (0.0, by_b, 0.50), (1.38, 0.12, 0.26), mat_idx=3)
        for bx in (-0.42, 0.42):
            bm_add_cylinder(bm_ten, (bx, by_b + sd * 0.12, 0.50), 0.055, 0.050, 0.15, segments=10, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=1)
            bm_add_cylinder(bm_ten, (bx, by_b + sd * 0.20, 0.50), 0.085, 0.085, 0.025, segments=12, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=5)
    # Heavy steel drawbar connecting Locomotive rear (+1.68 -> world z=-1.68) to Tender front (world z=-2.06)
    bm_add_box(bm_ten, (0.0, -1.24, 0.54), (0.09, 0.48, 0.06), mat_idx=1)

    # Riveted Brunswick-green Tender Tank Walls with flared upper brass-trimmed coping
    bm_add_box(bm_ten, (0.0, 0.0, 0.96), (1.34, 1.94, 0.78), mat_idx=0, bevel=0.02)
    # Crimson side pinstripe & flared top rim
    for sx in (-0.68, 0.68):
        bm_add_box(bm_ten, (sx, 0.0, 0.96), (0.02, 1.78, 0.56), mat_idx=3)
        bm_add_box(bm_ten, (sx * 1.03, 0.0, 1.38), (0.10, 2.02, 0.07), rot=(0.0, -0.35 if sx > 0 else 0.35, 0.0), mat_idx=0)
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
    # 2: Mat_BrushedBrass (stanchions, lanterns, handrails)
    # 3: Mat_CastIron (chassis, bogies, roof frame)
    # 4: Mat_VelvetRed (cushioned bench seats)
    # 5: Mat_WarmBulb (lantern globes + garland fairy bulbs)
    # 6: Mat_FirNeedles (evergreen garland swags)
    # 7: Mat_Snow (snow-dusted arched carriage roof)
    # 8: Mat_SteelRail (buffers, axles)
    # 9: Mat_GiftWrap_Red
    # 10: Mat_GiftWrap_Green
    # 11: Mat_GiftWrap_Blue
    # 12: Mat_GiftWrap_Gold (ribbons & gold baubles)

    # Riveted chassis underframe, crimson buffer beams, drawbar to tender, oak floor deck
    bm_add_box(bm_car, (0.0, 0.0, 0.44), (1.36, 3.85, 0.22), mat_idx=3)
    bm_add_box(bm_car, (0.0, 0.0, 0.58), (1.50, 3.92, 0.08), mat_idx=0)
    for by_b, sd in [(-1.98, -1.0), (1.98, 1.0)]:
        bm_add_box(bm_car, (0.0, by_b, 0.48), (1.46, 0.12, 0.24), mat_idx=1)
        for bx in (-0.42, 0.42):
            bm_add_cylinder(bm_car, (bx, by_b + sd * 0.12, 0.48), 0.055, 0.050, 0.14, segments=10, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=3)
            bm_add_cylinder(bm_car, (bx, by_b + sd * 0.20, 0.48), 0.085, 0.085, 0.025, segments=12, rot=(math.pi * 0.5, 0.0, 0.0), mat_idx=8)
    # Steel drawbar coupler to CoalTender rear
    bm_add_box(bm_car, (0.0, -2.14, 0.50), (0.09, 0.44, 0.06), mat_idx=3)
    # Side boarding footboard steps along both sides
    for sx in (-0.80, 0.80):
        bm_add_box(bm_car, (sx, 0.0, 0.32), (0.14, 3.45, 0.045), mat_idx=0)

    # Front & Rear Wainscoted Bulkheads + Open-Sided Waist Panels (clear 360-degree view!)
    for by_end in (-1.86, 1.86):
        bm_add_box(bm_car, (0.0, by_end, 0.94), (1.48, 0.09, 0.68), mat_idx=1)
        bm_add_box(bm_car, (0.0, by_end, 1.30), (1.52, 0.12, 0.06), mat_idx=2)
    for sx in (-0.72, 0.72):
        # Front & rear side waist sections leaving a wide central boarding opening
        bm_add_box(bm_car, (sx, -1.16, 0.92), (0.08, 1.35, 0.62), mat_idx=1)
        bm_add_box(bm_car, (sx, 1.16, 0.92), (0.08, 1.35, 0.62), mat_idx=1)
        bm_add_box(bm_car, (sx, 0.0, 0.84), (0.06, 0.98, 0.44), mat_idx=0)  # low boarding gate
        bm_add_box(bm_car, (sx, -1.16, 1.25), (0.10, 1.38, 0.05), mat_idx=2)
        bm_add_box(bm_car, (sx, 1.16, 1.25), (0.10, 1.38, 0.05), mat_idx=2)

    # 8 Turned Brass Roof Stanchions supporting the arched holiday canopy roof
    for sx in (-0.71, 0.71):
        for py in (-1.84, -0.52, 0.52, 1.84):
            bm_add_cylinder(bm_car, (sx, py, 1.72), 0.032, 0.028, 1.14, segments=10, mat_idx=2)
            bm_add_sphere(bm_car, (sx, py, 1.30), 0.046, u_segs=8, v_segs=6, mat_idx=2)

    # Arched Timber & Snow-Dusted Excursion Roof (z ~ 2.28 .. 2.48m)
    c_segs = 10
    c_w = 1.66
    for ci in range(c_segs):
        u0 = ci / c_segs - 0.5
        u1 = (ci + 1) / c_segs - 0.5
        um = (u0 + u1) * 0.5
        seg_w = c_w / c_segs
        z_a = 2.26 + 0.22 * math.cos(um * math.pi)
        tilt = math.atan2(-0.22 * math.pi * math.sin(um * math.pi), c_w)
        bm_add_box(bm_car, (um * c_w, 0.0, z_a), (seg_w + 0.02, 4.10, 0.06), rot=(0.0, -tilt, 0.0), mat_idx=0)
        bm_add_box(bm_car, (um * c_w, 0.0, z_a + 0.055), (seg_w + 0.03, 4.02, 0.06), rot=(0.0, -tilt, 0.0), mat_idx=7)

    # Cushioned Velvet Passenger Bench Seats (front bench where Socket_PassengerSeat sits + facing bench!)
    # Bench 1 (at local y = -0.25 -> Three.js z = +0.25, facing forward +Z!)
    bm_add_box(bm_car, (0.0, -0.22, 0.86), (1.28, 0.52, 0.10), mat_idx=0)
    bm_add_box(bm_car, (0.0, -0.24, 0.94), (1.24, 0.46, 0.09), mat_idx=4, bevel=0.02)
    bm_add_box(bm_car, (0.0, 0.04, 1.18), (1.26, 0.08, 0.48), rot=(0.14, 0.0, 0.0), mat_idx=4, bevel=0.015)
    # Bench 2 (front facing rear at local y = -1.48)
    bm_add_box(bm_car, (0.0, -1.52, 0.86), (1.28, 0.48, 0.10), mat_idx=0)
    bm_add_box(bm_car, (0.0, -1.50, 0.94), (1.24, 0.42, 0.09), mat_idx=4, bevel=0.02)
    bm_add_box(bm_car, (0.0, -1.76, 1.16), (1.26, 0.08, 0.44), rot=(-0.12, 0.0, 0.0), mat_idx=4, bevel=0.015)

    # Wrapped Holiday Gift Crates & Ribbons stacked in rear excursion compartment (local y in [+0.65, +1.68])
    gift_specs = [
        (-0.34, 1.18, 0.84, (0.48, 0.48, 0.44), 0.08, 9),
        (0.28, 1.24, 0.86, (0.54, 0.52, 0.48), -0.12, 10),
        (-0.08, 1.54, 0.80, (0.42, 0.36, 0.36), 0.22, 11),
        (-0.28, 1.16, 1.22, (0.36, 0.34, 0.32), -0.25, 11),
        (0.24, 1.26, 1.26, (0.38, 0.38, 0.32), 0.18, 9),
        (0.02, 0.78, 0.78, (0.44, 0.34, 0.32), 0.05, 10),
    ]
    for gx, gy, gz, (gw, gd, gh), gyaw, gmat in gift_specs:
        bm_add_box(bm_car, (gx, gy, gz), (gw, gd, gh), rot=(0.0, 0.0, gyaw), mat_idx=gmat)
        # Crossed gold satin gift ribbons + bow on top
        bm_add_box(bm_car, (gx, gy, gz), (gw + 0.02, 0.05, gh + 0.02), rot=(0.0, 0.0, gyaw), mat_idx=12)
        bm_add_box(bm_car, (gx, gy, gz), (0.05, gd + 0.02, gh + 0.02), rot=(0.0, 0.0, gyaw), mat_idx=12)
        bm_add_sphere(bm_car, (gx, gy, gz + gh * 0.5 + 0.03), 0.06, u_segs=8, v_segs=6, scale=(1.5, 0.8, 0.7), mat_idx=12)

    # Evergreen Garland Swags with Gold Baubles & Warm Fairy Bulbs along Both Roof Eaves!
    for sx in (-0.82, 0.82):
        g_pts = []
        for gi in range(25):
            u = gi / 24.0
            gy = -1.92 + 3.84 * u
            sag = -0.14 * abs(math.sin(u * 3.0 * math.pi))
            g_pts.append(Vector((sx, gy, 2.22 + sag)))
        bm_add_tube_along_points(bm_car, g_pts, radius=0.055, segments=6, closed=False, mat_idx=6)
        for gi in range(2, 23, 3):
            gp = g_pts[gi]
            bm_add_sphere(bm_car, (gp.x + (0.04 if sx > 0 else -0.04), gp.y, gp.z - 0.04), 0.035, u_segs=6, v_segs=5, mat_idx=5 if (gi % 2 == 0) else 12)

    # Front & Rear Warm Brass Lantern Posts mounted on Bulkheads
    for ly_post, ly_dir in [(-1.90, -1.0), (1.90, 1.0)]:
        bm_add_cylinder(bm_car, (0.0, ly_post, 1.56), 0.024, 0.024, 0.52, segments=8, mat_idx=2)
        bm_add_cylinder(bm_car, (0.0, ly_post + ly_dir * 0.08, 1.88), 0.095, 0.12, 0.24, segments=8, mat_idx=5)
        bm_add_cylinder(bm_car, (0.0, ly_post + ly_dir * 0.08, 2.04), 0.14, 0.04, 0.09, segments=8, mat_idx=2)
        bm_add_cylinder(bm_car, (0.0, ly_post + ly_dir * 0.08, 1.74), 0.10, 0.08, 0.05, segments=8, mat_idx=2)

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

    print("[Wintermarkt] Building Simplified UCX_* Colliders in Colliders Collection...")
    build_colliders(stall_colliders, furniture_meta, mats, col_colliders)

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
    print(f"  - Combined GLB size: {m_mb + t_mb:.2f} MB (budget < 15.00 MB)")
    print(f"  - {TRACK_JSON}: {TRACK_JSON.stat().st_size} bytes")
    print("=" * 72)


if __name__ == "__main__":
    main()
