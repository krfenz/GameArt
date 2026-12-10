# -*- coding: utf-8 -*-
"""
anim_gen.py —— 基于八方向单帧，程序化生成动画帧（v2 无撕裂版）

v1 的错误：把人物按头/躯干/腿分段后各自搬移，搬走的位置留下透明，
段与段之间就裂开一道缝，缩小后看是白色横线，进游戏会透出背景。
根因是"搬移"这个模型本身错了 —— 人体是连续的，不会凭空少一块。

v2 改为**纵向延展（stretch）**：
  位移某一段时，空出来的行用该段边界行的像素重复填充，
  相当于裤子被拉长/压短 1~2 px。3 头身尺度下完全看不出来。

三段切分（按人物实际高度比例算，不硬编码）：
  upper  top      ~ waist   躯干+头，承担重心起伏
  shin   waist    ~ ankle   小腿，基本不动
  foot   ankle    ~ bottom  脚，抬脚时整体上移

动作曲线（每帧一组 dy_upper / lift_left / lift_right）：
  idle  4 帧  只有上半身 0/-1，脚完全不动
  walk  6 帧  上半身轻微起伏 + 左右脚交替抬 0~3px
  run   6 帧  幅度加大，上半身前倾感更强
"""
import argparse, os, json
import numpy as np
from PIL import Image

STD8 = ['down', 'down_right', 'right', 'up_right', 'up', 'up_left', 'left', 'down_left']

CURVES = {
    # mode: 'upper' 只有上半身动（呼吸，脚不该离地）
    #       'full'  整帧上下颠（走路/跑步有腾空，脚离地是对的）
    'idle': {
        'mode': 'upper',
        'frames': [(0, 0, 0), (-1, 0, 0), (-1, 0, 0), (0, 0, 0)],
        'fps': 6,
    },
    'walk': {
        'mode': 'full',
        'frames': [
            (0, 0, 3), (-1, 1, 2), (-2, 2, 1),
            (-1, 3, 0), (0, 2, 1), (-1, 1, 2),
        ],
        'fps': 10,
    },
    'run': {
        'mode': 'full',
        'frames': [
            (0, 0, 5), (-2, 2, 4), (-3, 4, 2),
            (-1, 5, 0), (0, 3, 2), (-2, 1, 4),
        ],
        'fps': 14,
    },
}


def stretch_band(arr, y0, y1, dy, x0=0, x1=None, fill_bottom=True, fill_top=False):
    """
    把 [y0,y1) 整段垂直位移 dy。

    fill_bottom / fill_top 决定空出的行怎么处理：
      身体段   → True  用边界行纵向延展，保持连续，绝不能透背景
      脚       → False 上移后下方留**透明**，这才是"脚离地"
    两者混淆会出现两种坏结果：身体裂开露背景，或者脚永远踩在地上像滑冰。
    """
    if dy == 0:
        return
    h = arr.shape[0]
    if x1 is None:
        x1 = arr.shape[1]
    y0 = max(0, y0); y1 = min(h, y1)
    if y1 <= y0:
        return

    band = arr[y0:y1, x0:x1].copy()
    top_row = band[0:1, :, :].copy()
    bot_row = band[-1:, :, :].copy()
    arr[y0:y1, x0:x1] = 0

    ny0, ny1 = y0 + dy, y1 + dy
    # 搬移，越界裁剪
    cy0, cy1 = max(0, ny0), min(h, ny1)
    src_off = cy0 - ny0
    if cy1 > cy0:
        arr[cy0:cy1, x0:x1] = band[src_off:src_off + (cy1 - cy0), :, :]

    # 填缝：段内原本有内容、现在空掉的行，用边界行延展
    if dy < 0:                      # 上移 → 底部空出
        if fill_bottom:
            gy0, gy1 = max(y0, ny1), y1
            if gy1 > gy0:
                arr[gy0:gy1, x0:x1] = bot_row
    else:                           # 下移 → 顶部空出
        if fill_top:
            gy0, gy1 = y0, min(y1, ny0)
            if gy1 > gy0:
                arr[gy0:gy1, x0:x1] = top_row


def make_frame(base, dy_upper, lift_l, lift_r, geo, mode='full'):
    a = np.array(base).copy()
    waist, ankle, xmid = geo['waist'], geo['ankle'], geo['xmid']
    top, bottom = geo['top'], geo['bottom']

    if mode == 'upper':
        # 呼吸：只动上半身，下半身钉在地上，空出的部分延展填充
        stretch_band(a, top, waist, dy_upper)
    else:
        # 走/跑：整帧上下颠，下方留透明 → 这是正常的腾空
        stretch_band(a, top, bottom, dy_upper, fill_bottom=False)

    # 左右脚分别抬起（上移）。下方留透明 = 脚真正离地
    if lift_l:
        stretch_band(a, ankle, a.shape[0], -lift_l, 0, xmid, fill_bottom=False)
    if lift_r:
        stretch_band(a, ankle, a.shape[0], -lift_r, xmid, a.shape[1], fill_bottom=False)

    return Image.fromarray(a, 'RGBA')


def measure_geo(img):
    al = np.array(img)[:, :, 3]
    ys, xs = np.where(al > 24)
    top, bottom = int(ys.min()), int(ys.max())
    H = bottom - top + 1
    return {
        'top': top,
        'bottom': bottom,
        'xmid': int(round((xs.min() + xs.max()) / 2)),
        'waist': top + int(round(H * 0.72)),          # 腰线 / 腿根
        'ankle': bottom - int(round(H * 0.095)),      # 脚踝
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--prefix', default='hero')
    ap.add_argument('--actions', default='idle,walk,run')
    ap.add_argument('--out', required=True)
    ap.add_argument('--scale', type=int, default=5)
    args = ap.parse_args()

    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)

    bases = {}
    for n in STD8:
        p = os.path.join(args.src, '%s_%s.png' % (args.prefix, n))
        if os.path.exists(p):
            bases[n] = Image.open(p).convert('RGBA')
    if not bases:
        raise SystemExit('没找到单帧')

    w, h = bases['down'].size
    geo = measure_geo(bases['down'])
    print('几何: top=%d waist=%d ankle=%d xmid=%d'
          % (geo['top'], geo['waist'], geo['ankle'], geo['xmid']))

    actions = [s.strip() for s in args.actions.split(',') if s.strip()]
    manifest = {}

    for act in actions:
        if act not in CURVES:
            print('跳过 %s' % act); continue
        curve = CURVES[act]
        fr = curve['frames']
        n = len(fr)

        sheet = Image.new('RGBA', (w * n, h * 8), (0, 0, 0, 0))
        down_frames = []
        for ri, dn in enumerate(STD8):
            if dn not in bases:
                continue
            cols = []
            for ci, (du, ll, rr) in enumerate(fr):
                f = make_frame(bases[dn], du, ll, rr, geo, curve.get('mode', 'full'))
                sheet.paste(f, (ci * w, ri * h))
                cols.append(f)
            if dn == 'down':
                down_frames = cols
            fd = os.path.join(d, 'frames_%s_%s' % (act, dn))
            os.makedirs(fd, exist_ok=True)
            for ci, f in enumerate(cols):
                f.save(os.path.join(fd, '%02d.png' % ci))

        sheet.save('%s_%s_8dir.png' % (args.out, act))

        s = args.scale
        row = Image.new('RGBA', (w * s * n, h * s), (245, 245, 248, 255))
        for ci, f in enumerate(down_frames):
            row.alpha_composite(f.resize((w * s, h * s), Image.NEAREST), (ci * w * s, 0))
        row.convert('RGB').save('%s_%s_row.png' % (args.out, act))

        manifest[act] = {'frames': n, 'fps': curve['fps'],
                         'cell': [w, h], 'loop': True, 'order': STD8}
        print('%-5s %d 帧 %dx%d' % (act, n, w * n, h * 8))

    json.dump(manifest, open(args.out + '_anim.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    print('meta: %s_anim.json' % args.out)


if __name__ == '__main__':
    main()
