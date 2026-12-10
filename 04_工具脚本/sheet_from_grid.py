# -*- coding: utf-8 -*-
"""
sheet_from_grid.py —— 把规则网格（N列 x M行）的动画源图切成 48x64 原生帧

策划案里 walk/attack/react/interact 的源图都是固定网格：
  walk     6 列 x 4 行，cell 256x256
  attack   8 列 x 4 行，cell 192x256
  react    6 列 x 4 行，cell 256x256
但生成模型经常把画布做成方的（1536x1536），cell 实际不是 256x256。
所以这里不信任标称 cell，**按 cols/rows 均分画布**，再逐格检测真实 bbox。

关键：所有帧共用一个缩放因子（以最高的那帧对齐 body-h），
否则每格各自缩放会导致角色在各帧之间忽大忽小，播放时抽搐。
"""
import argparse, os, json
import numpy as np
from PIL import Image

DIRS4 = ['down', 'up', 'right', 'left']


def remove_bg_flood(img, tol=30):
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


def kmeans_quant(img, ncolors, iters=18, seed=7):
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
            sh = np.zeros_like(solid)
            ys, xs = slice(max(0, dy), h+min(0, dy)), slice(max(0, dx), w+min(0, dx))
            ys2, xs2 = slice(max(0, -dy), h+min(0, -dy)), slice(max(0, -dx), w+min(0, -dx))
            sh[ys, xs] = solid[ys2, xs2]
            nb += sh
    solid2 = solid & ~(solid & (nb <= 1))
    fill = (~solid2) & (nb >= 7)
    a[:, :, 3] = np.where(solid2 | fill, 255, 0).astype(np.uint8)
    return Image.fromarray(a, 'RGBA')


def kill_white(img, thr=246):
    """
    把接近纯白的像素直接透明化。
    生成图脚底常带一块纯白地面残余，remove_bg_flood 从四边扩散进不去
    （被角色挡住），最后就留在脚边成一个白方块。角色本身最亮的米白
    也在 240 左右，所以阈值卡到 246 只吃背景。
    """
    a = np.array(img)
    rgb = a[:, :, :3].astype(np.int16)
    white = (rgb[:, :, 0] >= thr) & (rgb[:, :, 1] >= thr) & (rgb[:, :, 2] >= thr)
    a[:, :, 3] = np.where(white, 0, a[:, :, 3]).astype(np.uint8)
    return Image.fromarray(a, 'RGBA')


def largest_component(img, min_ratio=0.02):
    """
    只保留最大的连通块。
    跑动/倒地类生成图脚下会画一条地面投影横线，它和角色不相连，
    flood 删背景删不掉，缩放后会变成脚下一条灰杠——放大看极脏。
    """
    from collections import deque
    a = np.array(img)
    al = a[:, :, 3]
    solid = al > 32
    if solid.sum() == 0:
        return img
    h, w = solid.shape
    seen = np.zeros((h, w), bool)
    best, best_n = None, 0
    ys0, xs0 = np.where(solid)
    for sy, sx in zip(ys0, xs0):
        if seen[sy, sx]:
            continue
        q = deque([(sy, sx)]); seen[sy, sx] = True
        comp = []
        while q:
            y, x = q.popleft(); comp.append((y, x))
            for dy, dx in ((1,0), (-1,0), (0,1), (0,-1)):
                ny, nx = y+dy, x+dx
                if 0 <= ny < h and 0 <= nx < w and solid[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True; q.append((ny, nx))
        if len(comp) > best_n:
            best_n, best = len(comp), comp
    if best is None:
        return img
    keep = np.zeros((h, w), bool)
    for y, x in best:
        keep[y, x] = True
    a[:, :, 3] = np.where(keep, al, 0).astype(np.uint8)
    return Image.fromarray(a, 'RGBA')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--cols', type=int, required=True)
    ap.add_argument('--rows', type=int, required=True)
    ap.add_argument('--w', type=int, default=48)
    ap.add_argument('--h', type=int, default=64)
    ap.add_argument('--body-h', type=int, default=56, help='原生人物高度像素')
    ap.add_argument('--colors', type=int, default=24)
    ap.add_argument('--out', required=True)
    ap.add_argument('--scale', type=int, default=8)
    ap.add_argument('--dirs', default='down,up,right,left')
    ap.add_argument('--flip-rows', default='', help='要水平镜像的行号(0起)，逗号分隔。'
                                                   '生成模型常把 LEFT 也画成朝右，用这个修')
    ap.add_argument('--per-frame', action='store_true',
                    help='每帧独立缩放到 body-h。walk 这类循环里角色高度应基本恒定，'
                         '用共用缩放会因源图各帧画得大小不一而抽搐')
    ap.add_argument('--row-order', default='',
                    help='输出行到源图行的映射，如 0,1,3,2 表示第3输出行取源图第3行、'
                         '第4输出行取源图第2行。生成模型经常把 RIGHT/LEFT 两行顺序搞反')
    args = ap.parse_args()

    img = kill_white(remove_bg_flood(Image.open(args.src).convert('RGBA')))
    W, H = img.size
    cw, ch = W / args.cols, H / args.rows
    print('画布 %dx%d -> 伪 cell %.1fx%.1f （%d列 x %d行）' % (W, H, cw, ch, args.cols, args.rows))

    cells = []
    for r in range(args.rows):
        row = []
        for c in range(args.cols):
            x0, y0 = int(round(c*cw)), int(round(r*ch))
            x1, y1 = int(round((c+1)*cw)), int(round((r+1)*ch))
            sub = largest_component(img.crop((x0, y0, x1, y1)))
            al = np.array(sub)[:, :, 3]
            ys, xs = np.where(al > 24)
            if len(ys) == 0:
                row.append(None)
                continue
            row.append(sub.crop((xs.min(), ys.min(), xs.max()+1, ys.max()+1)))
        cells.append(row)

    heights = [c.height for row in cells for c in row if c]
    if not heights:
        raise SystemExit('全是空格子')
    max_h = max(heights)
    widest = max(c.width for row in cells for c in row if c)
    # 宽度也要卡：倒地/横躺那帧比站立宽得多，只按身高缩放会被 48 宽的格子裁掉头
    scale = min(args.body_h / max_h, (args.w - 2) / widest)
    print('最高帧 %d px -> 共用缩放 %.4f（目标身高 %d，最宽帧 %d px）'
          % (max_h, scale, args.body_h, widest))
    if args.per_frame:
        print('per-frame 模式：每帧独立缩放到 %d px' % args.body_h)

    flipset = set(int(x) for x in args.flip_rows.split(',') if x.strip() != '')

    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)

    dirs = [s.strip() for s in args.dirs.split(',')]
    sheet = Image.new('RGBA', (args.w*args.cols, args.h*args.rows), (0, 0, 0, 0))
    meta_frames = []

    order = ([int(x) for x in args.row_order.split(',')]
             if args.row_order.strip() else list(range(args.rows)))

    for r in range(args.rows):
        dname = dirs[r] if r < len(dirs) else 'row%d' % r
        src_r = order[r] if r < len(order) else r
        for c in range(args.cols):
            cell = cells[src_r][c]
            if cell is None:
                continue
            if r in flipset:
                cell = cell.transpose(Image.FLIP_LEFT_RIGHT)
            sc = (args.body_h / cell.height) if args.per_frame else scale
            nw = max(1, int(round(cell.width*sc)))
            nh = max(1, int(round(cell.height*sc)))
            mid = cell.resize((nw, nh), Image.BOX)
            out = Image.new('RGBA', (args.w, args.h), (0, 0, 0, 0))
            px = (args.w-nw)//2
            py = args.h-1-nh
            out.paste(mid, (px, py), mid)
            out = kmeans_quant(out, args.colors)
            out = clean_px(out)
            sheet.paste(out, (c*args.w, r*args.h))
            meta_frames.append({'dir': dname, 'frame': c,
                                'bbox_src': [cell.width, cell.height]})
            out.save('%s_%s_%02d.png' % (args.out, dname, c))

    sheet.save(args.out + '_sheet.png')

    s = args.scale
    prev = Image.new('RGBA', (sheet.width*s, sheet.height*s), (245, 245, 248, 255))
    prev.alpha_composite(sheet.resize((sheet.width*s, sheet.height*s), Image.NEAREST))
    prev.convert('RGB').save(args.out + '_x%d.png' % s)

    json.dump({'cols': args.cols, 'rows': args.rows, 'cell': [args.w, args.h],
               'body_h': args.body_h, 'colors': args.colors,
               'dirs': dirs, 'pivot': [args.w//2, args.h-1],
               'frames': meta_frames},
              open(args.out + '_meta.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    print('图集 %s_sheet.png (%dx%d)' % (args.out, sheet.width, sheet.height))


if __name__ == '__main__':
    main()
