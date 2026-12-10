"""GLB 网格预览渲染器（纯 numpy 软件光栅化，不依赖 OpenGL）。
用法:
  python glb_preview.py <model.glb> [--out DIR] [--size 512]

输出:
  <name>_预览_四视角.png   4 个 3/4 角度
  <name>_四视图_正交.png   前/后/左/右正交视图
"""
import argparse
import os
import sys

import numpy as np
import trimesh
from PIL import Image, ImageDraw

BG = np.array([0.965, 0.965, 0.972])


def load_mesh(path):
    obj = trimesh.load(path, force="scene")
    if isinstance(obj, trimesh.Scene):
        geoms = [g for g in obj.geometry.values() if hasattr(g, "vertices")]
        if not geoms:
            raise RuntimeError("GLB 中没有网格几何体")
        mesh = trimesh.util.concatenate(geoms) if len(geoms) > 1 else geoms[0]
    else:
        mesh = obj
    if mesh.vertices.shape[0] == 0 or mesh.faces.shape[0] == 0:
        raise RuntimeError("网格为空")
    return mesh


def render(mesh, yaw_deg, pitch_deg, size):
    V = mesh.vertices.astype(np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)

    center = (V.max(0) + V.min(0)) / 2.0
    V = V - center
    ext = np.abs(V).max()
    if ext <= 0:
        ext = 1.0
    V = V / ext

    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    cp, sp = np.cos(pitch), np.sin(pitch)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Vr = V @ Ry.T @ Rx.T

    scale = size * 0.44
    px = Vr[:, 0] * scale + size / 2.0
    py = -Vr[:, 1] * scale + size / 2.0
    pz = Vr[:, 2]

    v0, v1, v2 = Vr[F[:, 0]], Vr[F[:, 1]], Vr[F[:, 2]]
    nrm = np.cross(v1 - v0, v2 - v0)
    ln = np.linalg.norm(nrm, axis=1)
    ln[ln == 0] = 1.0
    nrm = nrm / ln[:, None]

    L = np.array([0.45, 0.62, 0.65])
    L /= np.linalg.norm(L)
    shade = 0.20 + 0.80 * np.clip(nrm @ L, 0.0, 1.0)
    # 侧向补光
    L2 = np.array([-0.7, 0.15, 0.4])
    L2 /= np.linalg.norm(L2)
    shade = shade + 0.18 * np.clip(nrm @ L2, 0.0, 1.0)
    shade = np.clip(shade, 0.0, 1.25)

    img = np.tile(BG, (size, size, 1))
    zbuf = np.full((size, size), -1e9)

    base_tint = np.array([0.90, 0.90, 0.94])

    # 顶点色（若存在）
    vcol = None
    try:
        if getattr(mesh.visual, "kind", None) == "vertex":
            vc = np.asarray(mesh.visual.vertex_colors)
            if vc is not None and len(vc) == mesh.vertices.shape[0]:
                vcol = np.clip(vc[:, :3].astype(np.float64) / 255.0, 0.0, 1.0)
    except Exception:
        vcol = None

    if vcol is not None:
        face_tint = np.stack([vcol[F[:, 0]], vcol[F[:, 1]], vcol[F[:, 2]]], axis=1).mean(axis=1)
    else:
        face_tint = np.tile(base_tint, (F.shape[0], 1))

    # UV 贴图（若存在）
    uv = None
    tex = None
    try:
        if getattr(mesh.visual, "kind", None) == "texture":
            _uv = np.asarray(mesh.visual.uv, dtype=np.float64)
            if _uv is not None and len(_uv) == mesh.vertices.shape[0]:
                mat = mesh.visual.material
                _img = getattr(mat, "baseColorTexture", None)
                if _img is None:
                    _img = getattr(mat, "image", None)
                if _img is not None:
                    tex = np.asarray(_img.convert("RGB").resize((1024, 1024))).astype(np.float64) / 255.0
                    uv = _uv
    except Exception:
        uv, tex = None, None

    for i in range(F.shape[0]):
        x0, y0, z0 = px[F[i, 0]], py[F[i, 0]], pz[F[i, 0]]
        x1, y1, z1 = px[F[i, 1]], py[F[i, 1]], pz[F[i, 1]]
        x2, y2, z2 = px[F[i, 2]], py[F[i, 2]], pz[F[i, 2]]

        minx = max(int(np.floor(min(x0, x1, x2))), 0)
        maxx = min(int(np.ceil(max(x0, x1, x2))), size - 1)
        miny = max(int(np.floor(min(y0, y1, y2))), 0)
        maxy = min(int(np.ceil(max(y0, y1, y2))), size - 1)
        if maxx < minx or maxy < miny:
            continue

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-12:
            continue

        xs = np.arange(minx, maxx + 1)
        ys = np.arange(miny, maxy + 1)
        X, Y = np.meshgrid(xs, ys)

        w0 = ((y1 - y2) * (X - x2) + (x2 - x1) * (Y - y2)) / denom
        w1 = ((y2 - y0) * (X - x2) + (x0 - x2) * (Y - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not inside.any():
            continue

        z = w0 * z0 + w1 * z1 + w2 * z2
        sub_z = zbuf[miny:maxy + 1, minx:maxx + 1]
        hit = inside & (z > sub_z)
        if not hit.any():
            continue

        sub_z[hit] = z[hit]
        sub_img = img[miny:maxy + 1, minx:maxx + 1]

        if tex is not None:
            Th, Tw = tex.shape[:2]
            uu = w0 * uv[F[i, 0], 0] + w1 * uv[F[i, 1], 0] + w2 * uv[F[i, 2], 0]
            vv = w0 * uv[F[i, 0], 1] + w1 * uv[F[i, 1], 1] + w2 * uv[F[i, 2], 1]
            tj = np.clip((uu * (Tw - 1)).astype(int), 0, Tw - 1)
            ti = np.clip(((1.0 - vv) * (Th - 1)).astype(int), 0, Th - 1)
            colmap = np.clip(tex[ti, tj] * shade[i], 0.0, 1.0)
            sub_img[hit] = colmap[hit]
        else:
            col = np.clip(face_tint[i] * shade[i], 0.0, 1.0)
            sub_img[hit] = col

    return np.clip(img, 0.0, 1.0)


def edge_overlay(img, mesh, yaw_deg, pitch_deg, size):
    """叠加轮廓线，让结构更清楚。"""
    V = mesh.vertices.astype(np.float64)
    center = (V.max(0) + V.min(0)) / 2.0
    V = V - center
    ext = np.abs(V).max() or 1.0
    V = V / ext

    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    cp, sp = np.cos(pitch), np.sin(pitch)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Vr = V @ Ry.T @ Rx.T
    scale = size * 0.44
    px = Vr[:, 0] * scale + size / 2.0
    py = -Vr[:, 1] * scale + size / 2.0

    pil = Image.fromarray((img * 255).astype(np.uint8))
    d = ImageDraw.Draw(pil, "RGBA")
    edges = mesh.edges_unique
    step = max(1, len(edges) // 6000)
    for a, b in edges[::step]:
        d.line([(px[a], py[a]), (px[b], py[b])], fill=(90, 100, 120, 35), width=1)
    return np.asarray(pil).astype(np.float64) / 255.0


def label(img, text, size):
    pil = Image.fromarray((img * 255).astype(np.uint8))
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, size, 26], fill=(250, 250, 252))
    d.text((10, 7), text, fill=(70, 76, 90))
    return np.asarray(pil).astype(np.float64) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("--out", default=None)
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    mesh = load_mesh(args.glb)
    n_v, n_f = mesh.vertices.shape[0], mesh.faces.shape[0]
    bbox = mesh.bounds
    print("顶点 %d / 面 %d" % (n_v, n_f))
    print("包围盒 min=%s max=%s" % (np.round(bbox[0], 4).tolist(), np.round(bbox[1], 4).tolist()))

    out_dir = args.out or os.path.dirname(os.path.abspath(args.glb))
    base = os.path.splitext(os.path.basename(args.glb))[0]
    S = args.size

    tiles = []
    for name, yaw, pitch in [("front 3/4", 28, 12), ("side", 90, 8), ("back 3/4", 200, 12), ("high angle", 35, 45)]:
        im = render(mesh, yaw, pitch, S)
        im = edge_overlay(im, mesh, yaw, pitch, S)
        tiles.append(label(im, name, S))
    sheet = np.zeros((S * 2, S * 2, 3))
    for idx, t in enumerate(tiles):
        r, c = divmod(idx, 2)
        sheet[r * S:(r + 1) * S, c * S:(c + 1) * S] = t
    p1 = os.path.join(out_dir, base + "_预览_四视角.png")
    Image.fromarray((sheet * 255).astype(np.uint8)).save(p1)
    print("已输出", p1)

    tiles = []
    for name, yaw, pitch in [("front", 0, 0), ("back", 180, 0), ("left", 90, 0), ("right", 270, 0)]:
        im = render(mesh, yaw, pitch, S)
        im = edge_overlay(im, mesh, yaw, pitch, S)
        tiles.append(label(im, name, S))
    sheet = np.zeros((S * 2, S * 2, 3))
    for idx, t in enumerate(tiles):
        r, c = divmod(idx, 2)
        sheet[r * S:(r + 1) * S, c * S:(c + 1) * S] = t
    p2 = os.path.join(out_dir, base + "_四视图_正交.png")
    Image.fromarray((sheet * 255).astype(np.uint8)).save(p2)
    print("已输出", p2)


if __name__ == "__main__":
    main()
