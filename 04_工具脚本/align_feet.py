# -*- coding: utf-8 -*-
"""
align_feet.py —— 八方向帧的脚底重心对齐

为什么必须做：
  sheet_from_4view.py 是按 bbox 水平居中贴图的，但侧面帧的 bbox 包含
  身后甩出的头发、身前探出的手臂，bbox 中心并不等于"脚底承重点"。
  八帧分别居中 → 播放时角色会左右抖。

做法：
  取每帧最低 feet_rows 行不透明像素的**水平加权中心**当作承重点 x，
  平移到画布中线；同时把最低像素行压到 feet_y，保证统一的地面线。
"""
import argparse, os, json
import numpy as np
from PIL import Image

STD8 = ['down', 'down_right', 'right', 'up_right', 'up', 'up_left', 'left', 'down_left']


def feet_center(alpha, rows=8):
    solid = alpha > 24
    ys = np.where(solid.any(axis=1))[0]
    if len(ys) == 0:
        return None, None
    ymax = ys.max()
    y0 = max(0, ymax - rows + 1)
    band = solid[y0:ymax + 1]
    xs_w = band.sum(axis=0).astype(np.float64)
    if xs_w.sum() == 0:
        return None, ymax
    xs = np.arange(len(xs_w))
    cx = float((xs_w * xs).sum() / xs_w.sum())
    return cx, ymax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--prefix', required=True, help='如 hero8')
    ap.add_argument('--names', default=','.join(STD8))
    ap.add_argument('--w', type=int, default=96)
    ap.add_argument('--h', type=int, default=128)
    ap.add_argument('--feet-y', type=int, default=126, help='脚底所在行（下面留 1~2 px 给描边）')
    ap.add_argument('--out', required=True)
    ap.add_argument('--scale', type=int, default=5)
    args = ap.parse_args()

    names = [s.strip() for s in args.names.split(',') if s.strip()]
    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)

    frames, report = [], []
    for n in names:
        p = os.path.join(args.dir, '%s_%s.png' % (args.prefix, n))
        im = Image.open(p).convert('RGBA')
        a = np.array(im)
        cx, ymax = feet_center(a[:, :, 3])
        if cx is None:
            print('跳过空帧 %s' % n); continue
        dx = int(round(args.w / 2 - cx))
        dy = args.feet_y - int(ymax)
        canvas = Image.new('RGBA', (args.w, args.h), (0, 0, 0, 0))
        canvas.paste(im, (dx, dy), im)
        frames.append((n, canvas))
        report.append({'dir': n, 'shift': [dx, dy], 'feet_cx_before': round(cx, 1)})
        print('%-11s 承重点x=%.1f -> %d  dy=%+d' % (n, cx, args.w // 2, dy))

    sheet = Image.new('RGBA', (args.w, args.h * len(frames)), (0, 0, 0, 0))
    for i, (n, im) in enumerate(frames):
        sheet.paste(im, (0, i * args.h))
        im.save('%s_%s.png' % (args.out, n))
    sheet.save(args.out + '_8dir.png')

    s = args.scale
    rowp = Image.new('RGBA', (args.w * s * len(frames), args.h * s), (245, 245, 248, 255))
    for i, (n, im) in enumerate(frames):
        rowp.alpha_composite(im.resize((args.w * s, args.h * s), Image.NEAREST), (i * args.w * s, 0))
    rowp.convert('RGB').save(args.out + '_8dir_row.png')

    # 地面参考线版本，肉眼验对齐
    ref = rowp.copy()
    from PIL import ImageDraw
    dr = ImageDraw.Draw(ref)
    gy = args.feet_y * s
    dr.line([(0, gy), (ref.width, gy)], fill=(255, 80, 80, 255), width=2)
    ref.convert('RGB').save(args.out + '_8dir_row_guide.png')

    json.dump({'cell': [args.w, args.h], 'feet_y': args.feet_y,
               'pivot': [args.w // 2, args.feet_y], 'shifts': report},
              open(args.out + '_meta.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('输出 %s_8dir.png (%dx%d)' % (args.out, args.w, args.h * len(frames)))


if __name__ == '__main__':
    main()
