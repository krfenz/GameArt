# -*- coding: utf-8 -*-
"""
sheet_auto.py —— 不依赖固定网格，自动检测每个角色块并切成原生帧

为什么需要：
  策划案的 walk/react/attack 源图标称是"6列x4行、cell 256x256"，
  但生成模型实际排布经常不守规矩 —— 蹲下、躺倒、出拳这些大幅度姿势会
  跨出格子边界，按等分网格硬切就会把角色拦腰切断（头在一格、脚在下一格）。

做法：
  1. 在 1/4 尺度上做连通域检测，得到每个独立图形的外接框
  2. 按外接框中心 y 聚类成 N 行
  3. 每行内按中心 x 排序，作为该行的帧序列
  4. 校验每行帧数是否一致，不一致就报出来（不静默补齐）
  5. 所有帧共用一个缩放因子（或逐帧），脚底压基线

用法：
  python sheet_auto.py --src react.png --rows 4 --w 48 --h 64 --body-h 56 --out ...\\hero_react
"""
import argparse, os, json
from collections import deque
import numpy as np
from PIL import Image

DIRS4 = ['down', 'up', 'right', 'left']


def components(mask, min_area):
    """连通域检测（4邻域），返回每个连通域的 bbox 列表"""
    h, w = mask.shape
    seen = np.zeros((h, w), bool)
    boxes = []
    for sy in range(h):
        row = mask[sy]
        if not row.any():
            continue
        for sx in range(w):
            if not row[sx] or seen[sy, sx]:
                continue
            q = deque([(sy, sx)])
            seen[sy, sx] = True
            x0 = x1 = sx
            y0 = y1 = sy
            area = 0
            while q:
                y, x = q.popleft()
                area += 1
                if x < x0: x0 = x
                if x > x1: x1 = x
                if y < y0: y0 = y
                if y > y1: y1 = y
                for dy, dx in ((1,0), (-1,0), (0,1), (0,-1)):
                    ny, nx = y+dy, x+dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            if area >= min_area:
                boxes.append((x0, y0, x1, y1, area))
    return boxes


def remove_bg_flood(img, tol=30):
    a = np.array(img.convert('RGBA')).astype(np.int16)
    h, w = a.shape[:2]
    rgb = a[:, :, :3]
    pts = np.array([rgb[0,0], rgb[0,w-1], rgb[h-1,0], rgb[h-1,w-1],
                    rgb[0,w//2], rgb[h-1,w//2], rgb[h//2,0], rgb[h//2,w-1]])
    bg = np.median(pts, axis=0)
    cand = np.abs(rgb - bg).sum(axis=2) < tol*3
    seen = np.zeros((h, w), bool)
    q = deque()
    for x in range(w):
        for y in (0, h-1):
            if cand[y,x] and not seen[y,x]:
                seen[y,x] = True; q.append((y,x))
    for y in range(h):
        for x in (0, w-1):
            if cand[y,x] and not seen[y,x]:
                seen[y,x] = True; q.append((y,x))
    while q:
        y, x = q.popleft()
        for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
            ny, nx = y+dy, x+dx
            if 0 <= ny < h and 0 <= nx < w and cand[ny,nx] and not seen[ny,nx]:
                seen[ny,nx] = True; q.append((ny,nx))
    al = a[:,:,3].copy(); al[seen] = 0; a[:,:,3] = np.clip(al,0,255)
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
    out = rgb.copy(); out[mask] = cent[lab]
    a[:, :, :3] = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(a, 'RGBA')


def clean_px(img):
    """
    像素清理：去孤立像素 + 填单像素洞。
    不做这一步，48x64 这种小尺寸下会留下大量半透明杂点，
    放大看就是"糊"。工程的成体素材都是干净的大色块。
    """
    a = np.array(img)
    al = a[:, :, 3]
    solid = al > 96          # 阈值提高：压低半透明羽化边
    h, w = solid.shape
    nb = np.zeros((h, w), dtype=np.int8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            sh = np.zeros((h, w), bool)
            ys, xs = slice(max(0, dy), h + min(0, dy)), slice(max(0, dx), w + min(0, dx))
            ys2, xs2 = slice(max(0, -dy), h + min(0, -dy)), slice(max(0, -dx), w + min(0, -dx))
            sh[ys, xs] = solid[ys2, xs2]
            nb += sh
    solid2 = solid & ~(solid & (nb <= 1))
    a[:, :, 3] = np.where(solid2, 255, 0).astype(np.uint8)
    return Image.fromarray(a, 'RGBA')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--rows', type=int, required=True)
    ap.add_argument('--w', type=int, default=48)
    ap.add_argument('--h', type=int, default=64)
    ap.add_argument('--body-h', type=int, default=56)
    ap.add_argument('--colors', type=int, default=24)
    ap.add_argument('--out', required=True)
    ap.add_argument('--scale', type=int, default=8)
    ap.add_argument('--dirs', default='down,up,right,left')
    ap.add_argument('--min-area', type=int, default=60, help='1/4尺度下的最小连通域面积')
    ap.add_argument('--flip-rows', default='', help='要水平镜像的输出行号(0起)，逗号分隔')
    ap.add_argument('--limit-rows', type=int, default=0,
                    help='只输出前 N 行。工程惯例是 3 向(down/up/right)，left 由引擎镜像，'
                         '所以这里填 3 就能得到和 walk_3dir.png 一样的布局')
    ap.add_argument('--clean', action='store_true',
                    help='去孤立像素/压低羽化边。小尺寸下不清理会发糊')
    args = ap.parse_args()

    img = remove_bg_flood(Image.open(args.src).convert('RGBA'))
    a = np.array(img)
    al = (a[:, :, 3] > 24).astype(np.uint8)
    small = np.array(Image.fromarray(al*255).resize(
        (img.width//4, img.height//4), Image.BOX)) > 40

    boxes = components(small, args.min_area)
    print('检测到 %d 个连通块' % len(boxes))
    if not boxes:
        raise SystemExit('没检测到角色')

    # 放大回原图坐标
    real = [(x0*4, y0*4, x1*4+4, y1*4+4, ar) for x0, y0, x1, y1, ar in boxes]
    for b in real:
        b_w, b_h = b[2]-b[0], b[3]-b[1]
        if b_w > 400 or b_h > 500:
            print('  警告：疑似粘连块 宽%d 高%d @(%d,%d)' % (b_w, b_h, b[0], b[1]))

    cy = np.array([(b[1]+b[3])/2 for b in real])
    order = np.argsort(cy)
    # 按 y 聚类成 rows 组（等数量切分，比 kmeans 稳）
    per = len(order) / args.rows
    rows = []
    for r in range(args.rows):
        idx = order[int(r*per):int((r+1)*per)]
        row = [real[i] for i in idx]
        row.sort(key=lambda b: b[0])
        rows.append(row)
        print('  行%d: %d 个块' % (r, len(row)))

    counts = [len(r) for r in rows]
    if len(set(counts)) > 1:
        print('  !! 各行帧数不一致 %s，按最少的那行截断' % counts)
    n_frames = min(counts)
    print('最终每行 %d 帧' % n_frames)

    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)

    dirs = [s.strip() for s in args.dirs.split(',')]
    flipset = set(int(x) for x in args.flip_rows.split(',') if x.strip() != '')
    if flipset:
        print('  镜像行: %s' % sorted(flipset))
    n_out = args.limit_rows if args.limit_rows else args.rows
    n_out = min(n_out, args.rows)
    sheet = Image.new('RGBA', (args.w*n_frames, args.h*n_out), (0, 0, 0, 0))

    for r in range(n_out):
        dname = dirs[r] if r < len(dirs) else 'row%d' % r
        for c in range(n_frames):
            x0, y0, x1, y1, _ = rows[r][c]
            cell = img.crop((x0, y0, x1, y1))
            if r in flipset:
                cell = cell.transpose(Image.FLIP_LEFT_RIGHT)
            # 高度和宽度都要约束：躺倒的姿势宽度远超站立，只按高度缩放会被格子裁掉半边
            sc = min(args.body_h / cell.height, (args.w - 1) / cell.width)
            nw = max(1, int(round(cell.width*sc)))
            nh = max(1, int(round(cell.height*sc)))
            mid = cell.resize((nw, nh), Image.BOX)
            out = Image.new('RGBA', (args.w, args.h), (0, 0, 0, 0))
            out.paste(mid, ((args.w-nw)//2, args.h-1-nh), mid)
            if args.clean:
                out = clean_px(out)
            out = kmeans_quant(out, args.colors)
            sheet.paste(out, (c*args.w, r*args.h))
            out.save('%s_%s_%02d.png' % (args.out, dname, c))

    sheet.save(args.out + '_sheet.png')
    s = args.scale
    prev = Image.new('RGBA', (sheet.width*s, sheet.height*s), (245,245,248,255))
    prev.alpha_composite(sheet.resize((sheet.width*s, sheet.height*s), Image.NEAREST))
    prev.convert('RGB').save(args.out + '_x%d.png' % s)

    json.dump({'cell': [args.w, args.h], 'body_h': args.body_h, 'colors': args.colors,
               'dirs': dirs, 'frames_per_dir': n_frames, 'pivot': [args.w//2, args.h-1]},
              open(args.out + '_meta.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    print('图集 %s_sheet.png (%dx%d)' % (args.out, sheet.width, sheet.height))


if __name__ == '__main__':
    main()
