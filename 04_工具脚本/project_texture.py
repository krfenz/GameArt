"""给白模穿贴图：正面精确投影 + 侧面逐行边缘色。
单视图只有正面信息，所以：
  - 正面（z-buffer 可见且法线朝前）：按原图精确采样
  - 侧面/背面：取该高度上物体轮廓的边缘色，头部就是头发色、身体就是衣服色
  这比统一填灰自然得多。

输出：
  <base>_vc.glb   顶点色版（体积小，无贴图文件）
  <base>_uv.glb   贴图版（原图右侧追加一列逐行边缘色条带，侧面 UV 指向条带）

用法:
  python project_texture.py <model.glb> <source.png> [--out base]
"""
import argparse
import os

import numpy as np
import trimesh
from PIL import Image

EDGE_STRIP_W = 48  # 贴图右侧追加的条带宽度（一半左边缘色、一半右边缘色）


def load_mesh(path):
    obj = trimesh.load(path, force="scene")
    if isinstance(obj, trimesh.Scene):
        geoms = [g for g in obj.geometry.values() if hasattr(g, "vertices")]
        mesh = trimesh.util.concatenate(geoms) if len(geoms) > 1 else geoms[0]
    else:
        mesh = obj
    return mesh


def build_mask(arr, thresh=90):
    H, W = arr.shape[:2]
    corners = np.concatenate([arr[:8, :8].reshape(-1, 3), arr[:8, -8:].reshape(-1, 3),
                              arr[-8:, :8].reshape(-1, 3), arr[-8:, -8:].reshape(-1, 3)])
    bg = np.median(corners, axis=0)
    dist = np.abs(arr.astype(np.int16) - bg).sum(axis=2)
    return dist > thresh, bg


def bbox_from_mask(mask):
    H, W = mask.shape
    cols = np.where(mask.sum(axis=0) > H * 0.03)[0]
    rows = np.where(mask.sum(axis=1) > W * 0.03)[0]
    if len(cols) == 0 or len(rows) == 0:
        ys, xs = np.where(mask)
        return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    return int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("source")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    mesh = load_mesh(args.glb)
    img = Image.open(args.source).convert("RGB")
    arr = np.asarray(img)
    H, W = arr.shape[:2]

    mask, bg_color = build_mask(arr)
    x0, y0, x1, y1 = bbox_from_mask(mask)
    print("前景框 (%d,%d)-(%d,%d)  图片 %dx%d" % (x0, y0, x1, y1, W, H))

    # 逐行左右边缘色
    left_edge = np.tile(bg_color, (H, 1)).astype(np.float64)
    right_edge = np.tile(bg_color, (H, 1)).astype(np.float64)
    last_l = last_r = bg_color.astype(np.float64)
    for y in range(y0, y1 + 1):
        row = mask[y, x0:x1 + 1]
        idx = np.where(row)[0]
        if len(idx) > 0:
            last_l = arr[y, x0 + idx[0]].astype(np.float64)
            last_r = arr[y, x0 + idx[-1]].astype(np.float64)
        left_edge[y] = last_l
        right_edge[y] = last_r
    print("边缘色采样完成")

    V = np.asarray(mesh.vertices, dtype=np.float64)
    N = np.asarray(mesh.vertex_normals, dtype=np.float64)
    vmin, vmax = V.min(0), V.max(0)
    span = np.maximum(vmax - vmin, 1e-9)

    u = (V[:, 0] - vmin[0]) / span[0]
    v = (V[:, 1] - vmin[1]) / span[1]

    # z-buffer 可见性：每个投影栅格只认 z 最大的顶点
    GRID = 512
    gi = np.clip((u * (GRID - 1)).astype(int), 0, GRID - 1)
    gj = np.clip((v * (GRID - 1)).astype(int), 0, GRID - 1)
    key = gj * GRID + gi
    order = np.lexsort((-V[:, 2], key))
    key_sorted = key[order]
    _, first_idx = np.unique(key_sorted, return_index=True)
    visible = np.zeros(len(V), dtype=bool)
    visible[order[first_idx]] = True
    front = visible & (N[:, 2] > 0.0)

    # 正面采样
    px = np.clip((x0 + u * (x1 - x0)).astype(int), 0, W - 1)
    py = np.clip(((1.0 - v) * (y1 - y0) + y0).astype(int), 0, H - 1)
    proj_color = arr[py, px].astype(np.float64) / 255.0

    # 侧面：按该高度的左右边缘色
    is_left = V[:, 0] < ((vmin[0] + vmax[0]) * 0.5)
    side_color = np.where(is_left[:, None], left_edge[py], right_edge[py]) / 255.0

    colors = np.where(front[:, None], proj_color, side_color)

    # 轻微边缘压暗，增加体积感
    rim = np.clip(1.0 - np.abs(N[:, 2]), 0, 1) * 0.10
    colors = np.clip(colors * (1.0 - rim[:, None]), 0, 1)

    mesh_vc = mesh.copy()
    mesh_vc.visual = trimesh.visual.ColorVisuals(
        mesh=mesh_vc, vertex_colors=np.hstack([colors, np.ones((len(colors), 1))]))
    base = args.out or args.glb.replace(".glb", "_tex")
    out_vc = base + "_vc.glb"
    mesh_vc.export(out_vc)
    print("顶点色版: %s (%.2f MB)" % (out_vc, os.path.getsize(out_vc) / 1024 / 1024))

    # UV 版：右侧追加条带，左半存左边缘色、右半存右边缘色
    half = EDGE_STRIP_W // 2
    strip = np.zeros((H, EDGE_STRIP_W, 3), dtype=np.uint8)
    strip[:, :half] = left_edge.astype(np.uint8)[:, None, :]
    strip[:, half:] = right_edge.astype(np.uint8)[:, None, :]
    tex = np.concatenate([arr, strip], axis=1)
    W2 = tex.shape[1]

    uv = np.zeros((len(V), 2), dtype=np.float64)
    u_front = (x0 + u * (x1 - x0)) / W2
    v_front = 1.0 - (((1.0 - v) * (y1 - y0) + y0) / H)
    uv[:, 0] = u_front
    uv[:, 1] = v_front
    # 侧面 UV 指向条带：左边缘 → 条带左半中心，右边缘 → 条带右半中心
    u_strip_left = (W + half * 0.5) / W2
    u_strip_right = (W + half + half * 0.5) / W2
    uv[~front, 0] = np.where(is_left[~front], u_strip_left, u_strip_right)
    uv[~front, 1] = v_front[~front]

    mesh_uv = mesh.copy()
    mesh_uv.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(tex))
    out_uv = base + "_uv.glb"
    mesh_uv.export(out_uv)
    print("贴图版: %s (%.2f MB)" % (out_uv, os.path.getsize(out_uv) / 1024 / 1024))


if __name__ == "__main__":
    main()
