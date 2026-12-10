# -*- coding: utf-8 -*-
"""
check_facing.py —— 逐行检测源图里角色的真实朝向

为什么需要：生成模型给出的行顺序常常和 prompt 要求的不一致，
肉眼看缩略图又容易误判（尤其侧脸和背身）。
这里用**肤色像素在头部的水平重心**判断脸朝哪边，统计每行多数帧的结论。

判定逻辑：
  取头部区域（人物 bbox 上方 45%）的肤色像素，
  肤色重心相对躯干中线的偏移 > 阈值 → 判定朝左/朝右
  偏移在阈值内 → 判定正面/背面（看不出侧向）
"""
import argparse, os
import numpy as np
from PIL import Image


def load(src):
    return np.array(Image.open(src).convert('RGBA')).astype(int)


def facing_of(cell, thr=0.06):
    al = cell[:, :, 3] > 32
    if al.sum() < 50:
        return None
    rgb = cell[:, :, :3]
    skin = ((rgb[:, :, 0] > 150) & (rgb[:, :, 1] > 100) & (rgb[:, :, 1] < 205) &
            (rgb[:, :, 2] < 175) & (rgb[:, :, 0] > rgb[:, :, 2] + 25) & al)
    ys, xs = np.where(al)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    head_end = y0 + (y1 - y0) * 0.45

    sy, sx = np.where(skin)
    m = sy <= head_end
    if m.sum() < 15:
        return 'front_or_back'
    body_cx = (x0 + x1) / 2.0
    face_cx = sx[m].mean()
    span = max(1.0, (x1 - x0))
    off = (face_cx - body_cx) / span
    if off > thr:
        return 'right'
    if off < -thr:
        return 'left'
    return 'front_or_back'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--cols', type=int, required=True)
    ap.add_argument('--rows', type=int, required=True)
    args = ap.parse_args()

    a = load(args.src)
    H, W = a.shape[:2]
    ch, cw = H / args.rows, W / args.cols
    print('%s  %dx%d  伪cell %.0fx%.0f' % (os.path.basename(args.src), W, H, cw, ch))

    for r in range(args.rows):
        votes = {}
        for c in range(args.cols):
            y0, y1 = int(r*ch), int((r+1)*ch)
            x0, x1 = int(c*cw), int((c+1)*cw)
            cell = a[y0:y1, x0:x1]
            f = facing_of(cell)
            if f:
                votes[f] = votes.get(f, 0) + 1
        main_dir = max(votes, key=votes.get) if votes else '?'
        print('  行%d -> %-14s  票型 %s' % (r, main_dir, votes))


if __name__ == '__main__':
    main()
