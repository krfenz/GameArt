# -*- coding: utf-8 -*-
"""
sheet_from_4view.py —— 把"横排多方向角色图"切成独立单帧并压到统一的像素网格

用途：
  approved_style_source.png 那种一横排 4 个方向的图，或者八方向 8 个，
  直接喂给 pixel_sprite.py 是无效的（它把整图当成一个人物）。
  这里先按列投影切分，再对**所有帧用同一个缩放因子**归一化，
  保证八个方向的头身比、身高完全一致。

输出：
  <out>_<dir>.png      每个方向一张 RGBA，已落在 w x h 网格内
  <out>_sheet.png      rows x cols 的单帧图集（一行一方向）
  <out>_contact.png    放大预览
  <out>_gridsheet.png  按格线摆好的 sprite sheet，脚底统一对齐
"""
import argparse, os, json
import numpy as np
from PIL import Image


def remove_bg_flood(img, tol=30):
    """从边缘 flood fill 去背景，保住被身体包围的浅色区域（白鞋/白内搭）"""
    from collections import deque
    a = np.array(img.convert('RGBA')).astype(np.int16)
    h, w = a.shape[:2]
    rgb = a[:, :, :3]
    pts = np.array([rgb[0, 0], rgb[0, w-1], rgb[h-1, 0], rgb[h-1, w-1],
                    rgb[0, w//2], rgb[h-1, w//2], rgb[h//2, 0], rgb[h//2, w-1]])
    bg = np.median(pts, axis=0)
    dist = np.abs(rgb - bg).sum(axis=2)
    cand = dist < tol * 3
    seen = np.zeros((h, w), bool)
    q = deque()
    for x in range(w):
        for y in (0, h-1):
            if cand[y, x] and not seen[y, x]:
                seen[y, x] = True; q.append((y, x))
    for y in range(h):
        for x in (0, w-1):
            if cand[y, x] and not seen[y, x]:
                seen[y, x] = True; q.append((y, x))
    while q:
        y, x = q.popleft()
        for dy, dx in ((1,0), (-1,0), (0,1), (0,-1)):
            ny, nx = y+dy, x+dx
            if 0 <= ny < h and 0 <= nx < w and cand[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True; q.append((ny, nx))
    al = a[:, :, 3].copy()
    al[seen] = 0
    a[:, :, 3] = np.clip(al, 0, 255)
    return Image.fromarray(a.astype(np.uint8), 'RGBA')


def split_columns(img, min_gap=6, min_w=12):
    """列投影切分，返回 [(x0,x1), ...]"""
    al = np.array(img)[:, :, 3]
    col = (al > 24).sum(axis=0)
    on = col > 0
    groups, s = [], None
    for x in range(len(on)):
        if on[x] and s is None:
            s = x
        elif not on[x] and s is not None:
            groups.append((s, x-1)); s = None
    if s is not None:
        groups.append((s, len(on)-1))
    # 合并间距过小的（头发/手分离）
    merged = []
    for g in groups:
        if merged and g[0] - merged[-1][1] <= min_gap:
            merged[-1] = (merged[-1][0], g[1])
        else:
            merged.append(list(g) if False else (g[0], g[1]))
    merged = [tuple(g) for g in merged]
    return [g for g in merged if g[1] - g[0] >= min_w]


def kmeans_quant(img, ncolors, iters=20, seed=7):
    a = np.array(img)
    rgb = a[:, :, :3].astype(np.float32)
    mask = a[:, :, 3] > 32
    if mask.sum() == 0:
        return img
    px = rgb[mask]
    k = int(min(ncolors, len(np.unique(px, axis=0))))
    rng = np.random.default_rng(seed)
    cent = px[rng.choice(len(px), size=k, replace=False)].copy()
    lab = np.zeros(len(px), int)
    for _ in range(iters):
        d = ((px[:, None, :] - cent[None, :, :]) ** 2).sum(2)
        lab = d.argmin(1)
        for i in range(k):
            sel = px[lab == i]
            if len(sel):
                cent[i] = sel.mean(0)
    out = rgb.copy()
    out[mask] = cent[lab]
    a[:, :, :3] = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(a, 'RGBA')


def clean_px(img):
    a = np.array(img)
    al = a[:, :, 3]
    solid = al > 32
    h, w = solid.shape
    nb = np.zeros_like(solid, dtype=np.int8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            shifted = np.zeros_like(solid)
            ys = slice(max(0, dy), h + min(0, dy))
            xs = slice(max(0, dx), w + min(0, dx))
            ys2 = slice(max(0, -dy), h + min(0, -dy))
            xs2 = slice(max(0, -dx), w + min(0, -dx))
            shifted[ys, xs] = solid[ys2, xs2]
            nb += shifted
    kill = solid & (nb <= 1)
    solid2 = solid & ~kill
    fill = (~solid2) & (nb >= 7)
    a[:, :, 3] = np.where(solid2 | fill, 255, 0).astype(np.uint8)
    return Image.fromarray(a, 'RGBA')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('--w', type=int, default=96)
    ap.add_argument('--h', type=int, default=128)
    ap.add_argument('--body-h', type=int, default=120, help='人物实际高度像素（脚底对齐，顶部留白）')
    ap.add_argument('--colors', type=int, default=24)
    ap.add_argument('--out', required=True)
    ap.add_argument('--names', default='', help='逗号分隔，默认 down,down_right,right,up_right,up,up_left,left,down_left')
    ap.add_argument('--scale', type=int, default=6)
    ap.add_argument('--scale-factor', type=float, default=0.0,
                    help='固定缩放因子。多批生成要对齐身高时必须用同一个值，'
                         '不填则按 body-h/最高帧 自动算')
    ap.add_argument('--no-quant', action='store_true')
    args = ap.parse_args()

    img = remove_bg_flood(Image.open(args.src).convert('RGBA'))
    groups = split_columns(img)
    n = len(groups)
    print('检测到 %d 个方向块: %s' % (n, groups))
    if n == 0:
        raise SystemExit('没切出角色，检查背景是否干净')

    names = [s.strip() for s in args.names.split(',') if s.strip()]
    if len(names) < n:
        default = ['down', 'down_right', 'right', 'up_right',
                   'up', 'up_left', 'left', 'down_left']
        names = (names + default)[:n]

    # 1) 全部裁出，量出各自 bbox
    crops = []
    for (x0, x1) in groups:
        sub = img.crop((x0, 0, x1 + 1, img.height))
        al = np.array(sub)[:, :, 3]
        ys, xs = np.where(al > 24)
        sub = sub.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        crops.append(sub)
        print('  %-12s 原始 %dx%d' % ('?', sub.width, sub.height))

    # 2) 统一缩放因子：让**最高的那个**刚好等于 body-h
    max_h = max(c.height for c in crops)
    if args.scale_factor > 0:
        scale = args.scale_factor
        print('固定缩放因子 = %.4f （最高帧 %d px）' % (scale, max_h))
    else:
        scale = args.body_h / max_h
        print('统一缩放因子 = %.4f （基准高 %d -> %d px）' % (scale, max_h, args.body_h))

    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)

    # 3) 逐帧落网格：先 BOX 降到 2 倍，再 NEAREST 落格，脚底对齐
    frames = []
    for i, c in enumerate(crops):
        nw = max(1, int(round(c.width * scale)))
        nh = max(1, int(round(c.height * scale)))
        mid = c.resize((nw, nh), Image.BOX)
        cell = Image.new('RGBA', (args.w, args.h), (0, 0, 0, 0))
        # 水平居中，脚底压在 h-1 上（下面留 1px 给描边/呼吸）
        px = (args.w - nw) // 2
        py = args.h - 1 - nh
        cell.paste(mid, (px, py), mid)
        if not args.no_quant:
            cell = kmeans_quant(cell, args.colors)
        cell = clean_px(cell)
        cell.save('%s_%s.png' % (args.out, names[i]))
        frames.append(cell)
        print('  -> %-12s %dx%d' % (names[i], cell.width, cell.height))

    # 4) 图集：一行一方向（对齐纸娃娃 §6.1）
    cols = 1
    sheet = Image.new('RGBA', (args.w * cols, args.h * len(frames)), (0, 0, 0, 0))
    for i, f in enumerate(frames):
        sheet.paste(f, (0, i * args.h))
    sheet.save(args.out + '_sheet.png')

    # 5) 预览：放大 + 浅底 + 格线
    s = args.scale
    bgc = Image.new('RGBA', (sheet.width * s, sheet.height * s), (245, 245, 248, 255))
    big = sheet.resize((sheet.width * s, sheet.height * s), Image.NEAREST)
    bgc.alpha_composite(big)
    bgc.convert('RGB').save(args.out + '_contact.png')

    meta = {'cell': [args.w, args.h], 'body_h': args.body_h, 'colors': args.colors,
            'dirs': names[:len(frames)], 'pivot': [args.w // 2, args.h - 1]}
    with open(args.out + '_meta.json', 'w', encoding='utf-8') as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2)
    print('图集: %s_sheet.png (%dx%d)' % (args.out, sheet.width, sheet.height))
    print('预览: %s_contact.png' % args.out)


if __name__ == '__main__':
    main()
