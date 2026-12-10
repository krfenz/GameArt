# -*- coding: utf-8 -*-
"""
pixel_sprite.py  —— 把生成的图压成"真像素精灵"

八方旅人规格（CGWORLD 官方访谈 / dotartplay 教程）：
  基础尺寸 18x32 像素（头13 / 身11 / 腿8）
  色数：肌3 / 发5 / 上衣8 / 下装7 + 轮廓色
  1px selout（选择性描边，把边缘往墨色压）
  3/4 略侧向视角，画全身

用法：
  python pixel_sprite.py 输入.png --w 18 --h 32 --colors 16 --out 输出前缀
  批量：python pixel_sprite.py 目录 --w 24 --h 40 --colors 16 --out 前缀
"""
import argparse
import os
import sys
import numpy as np
from PIL import Image


# ---------- 背景抠除 ----------
def despill_green(img, strength=0.85):
    """
    绿幕抠图后，边缘会残留一圈绿（subpixel 混合导致）。
    规则：对不透明像素，若 G 明显高于 (R+B)/2，把 G 压到该值。
    外轮廓那圈再做一次重压，否则缩小到像素网格后绿边会被放大成 1~2px 的脏边。
    """
    a = np.array(img).astype(np.float32)
    rgb = a[:, :, :3]
    al = a[:, :, 3]

    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    limit = (r + b) / 2.0
    over = np.clip(g - limit, 0, None)
    g_new = g - over * strength

    solid = al > 32
    h, w = al.shape
    sh = np.zeros_like(solid); sh[1:, :] = solid[:-1, :]
    xh = np.zeros_like(solid); xh[:, 1:] = solid[:, :-1]
    sh2 = np.zeros_like(solid); sh2[:-1, :] = solid[1:, :]
    xh2 = np.zeros_like(solid); xh2[:, :-1] = solid[:, 1:]
    edge = solid & ~(sh & xh & sh2 & xh2)

    g_new = np.where(edge, g - over * 0.98, g_new)
    g_new = np.where(solid, np.clip(g_new, 0, 255), g)

    a[:, :, 1] = g_new
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), 'RGBA')


def remove_bg(img, tol=28, mode='auto'):
    """
    抠背景：先从四角/四边中点估计背景色，然后**只从画面边缘 flood fill**，
    把与边缘连通的背景色删掉。
    这样被人物包围的白色区域（白鞋、白卫衣）不会被误伤 —— 这是纯距离阈值做不到的。
    """
    from collections import deque
    a = np.array(img.convert('RGBA')).astype(np.int16)
    h, w = a.shape[:2]
    rgb = a[:, :, :3]

    pts = np.array([rgb[0, 0], rgb[0, w - 1], rgb[h - 1, 0], rgb[h - 1, w - 1],
                    rgb[0, w // 2], rgb[h - 1, w // 2],
                    rgb[h // 2, 0], rgb[h // 2, w - 1]])
    bg = np.median(pts, axis=0)

    dist = np.abs(rgb - bg).sum(axis=2)
    cand = dist < tol * 3

    visited = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            if cand[y, x] and not visited[y, x]:
                visited[y, x] = True; q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if cand[y, x] and not visited[y, x]:
                visited[y, x] = True; q.append((y, x))

    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and cand[ny, nx] and not visited[ny, nx]:
                visited[ny, nx] = True; q.append((ny, nx))

    alpha = a[:, :, 3].copy()
    alpha[visited] = 0
    a[:, :, 3] = np.clip(alpha, 0, 255)
    return Image.fromarray(a.astype(np.uint8), 'RGBA')


def crop_subject(img, pad=1):
    a = np.array(img)
    al = a[:, :, 3]
    ys, xs = np.where(al > 16)
    if len(ys) == 0:
        return img
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    y0 = max(0, y0 - pad); x0 = max(0, x0 - pad)
    y1 = min(a.shape[0] - 1, y1 + pad); x1 = min(a.shape[1] - 1, x1 + pad)
    return img.crop((x0, y0, x1 + 1, y1 + 1))


def keep_largest_component(img, down=4):
    """
    生成图常混入色块/杂物（比如画面边上多一块颜色）。
    这里做连通域分析，只保留最大主体，其余抠透明。
    在 1/down 尺度上算，快且够准。
    """
    from collections import deque
    sw, sh = max(1, img.width // down), max(1, img.height // down)
    small = img.resize((sw, sh), Image.BOX)
    solid = np.array(small)[:, :, 3] > 40
    h, w = solid.shape

    seen = np.zeros_like(solid, dtype=bool)
    comps = []
    for sy in range(h):
        for sx in range(w):
            if not solid[sy, sx] or seen[sy, sx]:
                continue
            q = deque([(sy, sx)]); seen[sy, sx] = True
            cells = []
            while q:
                y, x = q.popleft(); cells.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and solid[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True; q.append((ny, nx))
            comps.append(cells)

    if len(comps) <= 1:
        return img

    comps.sort(key=len, reverse=True)
    biggest = comps[0]
    if len(biggest) < 10:
        return img

    mask = np.zeros((h, w), dtype=np.uint8)
    for y, x in biggest:
        mask[y, x] = 255
    full = np.array(Image.fromarray(mask).resize((img.width, img.height),
                                                Image.NEAREST)) > 127

    arr = np.array(img)
    arr[:, :, 3] = np.where(full, arr[:, :, 3], 0)
    return Image.fromarray(arr, 'RGBA')


# ---------- 降采样到像素网格 ----------
def to_grid(img, tw, th, pad=True):
    """
    把主体等比放进 tw x th 的目标网格（脚底对齐），绝不拉伸变形。
      1. area(BOX) 等比降到 2 倍目标内
      2. 居中贴到透明画布，底部对齐
      3. nearest 落到目标网格
    area 降采样能自然聚色、减少毛刺，比 LANCZOS 更适合像素化。
    """
    sw, sh = img.size
    scale = min((tw * 2) / sw, (th * 2) / sh)
    nw = max(1, int(round(sw * scale)))
    nh = max(1, int(round(sh * scale)))
    mid = img.resize((nw, nh), Image.BOX)

    if not pad:
        return mid.resize((tw, th), Image.NEAREST)

    canvas = Image.new('RGBA', (tw * 2, th * 2), (0, 0, 0, 0))
    canvas.paste(mid, ((tw * 2 - nw) // 2, th * 2 - nh))
    return canvas.resize((tw, th), Image.NEAREST)


def clean_sprite(img, min_island=1):
    """
    像素画清理：
      1. 去掉孤立像素（四周无同色邻居的浮点）
      2. 填掉单像素空洞（四周都是实心而自己是透明）
    """
    a = np.array(img).astype(np.uint8)
    rgb = a[:, :, :3].copy()
    al = a[:, :, 3]
    solid = al > 32
    h, w = solid.shape

    def nbr_count(mask, y, x):
        c = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx]:
                    c += 1
        return c

    # 去孤立
    new_solid = solid.copy()
    for y in range(h):
        for x in range(w):
            if solid[y, x] and nbr_count(solid, y, x) <= min_island:
                new_solid[y, x] = False
    # 填洞
    filled = new_solid.copy()
    for y in range(h):
        for x in range(w):
            if not new_solid[y, x] and nbr_count(new_solid, y, x) >= 7:
                filled[y, x] = True

    al_new = np.where(filled, 255, 0).astype(np.uint8)
    a[:, :, 3] = np.where(new_solid, 255, 0).astype(np.uint8)
    # 被填的洞用周围众数色
    for y in range(h):
        for x in range(w):
            if filled[y, x] and not new_solid[y, x]:
                cols = []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w and new_solid[ny, nx]:
                            cols.append(rgb[ny, nx])
                if cols:
                    rgb[y, x] = np.median(np.array(cols), axis=0).astype(np.uint8)
                    a[y, x, 3] = 255
    a[:, :, :3] = rgb
    return Image.fromarray(a, 'RGBA')


# ---------- 色板量化（保持 alpha） ----------
def quantize_palette(img, ncolors=16):
    a = np.array(img)
    rgb = a[:, :, :3]
    al = a[:, :, 3]
    mask = al > 32
    if mask.sum() == 0:
        return img

    px = rgb[mask].reshape(-1, 3).astype(np.float32)
    # k-means（纯 numpy，避免依赖 sklearn）
    k = min(ncolors, len(np.unique(px, axis=0)))
    rng = np.random.default_rng(7)
    # 用 k-means++ 思路初始化：先随机取点，再迭代
    idx = rng.choice(len(px), size=k, replace=False)
    cent = px[idx].copy()

    for _ in range(24):
        d = ((px[:, None, :] - cent[None, :, :]) ** 2).sum(axis=2)
        lab = d.argmin(axis=1)
        for i in range(k):
            sel = px[lab == i]
            if len(sel) > 0:
                cent[i] = sel.mean(axis=0)
    cent = np.clip(cent, 0, 255)

    out = rgb.copy()
    out[mask] = cent[lab].astype(np.uint8)
    a[:, :, :3] = out
    return Image.fromarray(a, 'RGBA')


# ---------- 1px selout 选择性描边 ----------
def selout(img, strength=0.55, only_outer=True):
    """
    把每个"块"的边缘像素颜色往暗压，形成 1px 描边。
    only_outer=True 时只对与透明相邻的外轮廓做，避免内部纹理糊成一坨。
    """
    a = np.array(img).astype(np.float32)
    rgb = a[:, :, :3]
    al = a[:, :, 3]
    h, w = al.shape

    solid = al > 32
    # 外轮廓：自身不透明、上下左右有透明
    outer = np.zeros_like(solid)
    sh = np.zeros_like(solid); sh[1:, :] = solid[:-1, :]
    xh = np.zeros_like(solid); xh[:, 1:] = solid[:, :-1]
    sh2 = np.zeros_like(solid); sh2[:-1, :] = solid[1:, :]
    xh2 = np.zeros_like(solid); xh2[:, :-1] = solid[:, 1:]
    edge = solid & ~(sh & xh & sh2 & xh2)

    target = edge if only_outer else np.ones_like(solid, dtype=bool)

    # 找每个边缘像素的"内侧邻居"作为参考色，往墨色方向压
    ink = np.array([22, 20, 28], dtype=np.float32)  # 八方旅人不用纯黑，用偏冷墨色
    res = rgb.copy()
    for y in range(h):
        for x in range(w):
            if not target[y, x]:
                continue
            res[y, x] = rgb[y, x] * (1 - strength) + ink * strength

    a[:, :, :3] = np.clip(res, 0, 255)
    return Image.fromarray(a.astype(np.uint8), 'RGBA')


# ---------- 输出 ----------
def save_variants(img, out_prefix, scale=8):
    d = os.path.dirname(out_prefix)
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)
    img.save(out_prefix + '_raw.png')
    big = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    big.save(out_prefix + '_x%d.png' % scale)
    return out_prefix + '_raw.png', out_prefix + '_x%d.png' % scale


def process_one(path, tw, th, ncolors, out_prefix, do_selout=True,
                bg_mode='auto', tol=28, do_clean=True, do_lcc=False):
    img = Image.open(path).convert('RGBA')
    img = remove_bg(img, tol=tol, mode=bg_mode)
    img = despill_green(img)
    if do_lcc:
        img = keep_largest_component(img)
    img = crop_subject(img)
    img = to_grid(img, tw, th)
    img = quantize_palette(img, ncolors)
    if do_clean:
        img = clean_sprite(img)
    if do_selout:
        img = selout(img, strength=0.55)
    return save_variants(img, out_prefix), img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('--w', type=int, default=18)
    ap.add_argument('--h', type=int, default=32)
    ap.add_argument('--colors', type=int, default=16)
    ap.add_argument('--out', required=True, help='输出前缀（含目录）')
    ap.add_argument('--scale', type=int, default=8)
    ap.add_argument('--no-selout', action='store_true')
    ap.add_argument('--bg', default='auto', choices=['auto', 'light', 'green'])
    ap.add_argument('--tol', type=int, default=28)
    args = ap.parse_args()

    src = args.src
    if os.path.isdir(src):
        files = sorted([f for f in os.listdir(src)
                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))])
        os.makedirs(args.out, exist_ok=True)
        for f in files:
            stem = os.path.splitext(f)[0]
            pre = os.path.join(args.out, stem)
            try:
                (r, b), im = process_one(os.path.join(src, f), args.w, args.h,
                                         args.colors, pre, not args.no_selout,
                                         args.bg, args.tol)
                print('OK  %-28s -> %dx%d' % (f, im.width, im.height))
            except Exception as e:
                print('ERR %-28s %s' % (f, e))
    else:
        (r, b), im = process_one(src, args.w, args.h, args.colors, args.out,
                                 not args.no_selout, args.bg, args.tol)
        print('OK  -> %s (%dx%d)' % (r, im.width, im.height))
        print('OK  -> %s' % b)


if __name__ == '__main__':
    main()
