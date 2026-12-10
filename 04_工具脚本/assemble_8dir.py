# -*- coding: utf-8 -*-
"""
assemble_8dir.py —— 把四向帧 + 对角帧合成标准八方向 sprite sheet

八方向标准顺序（纸娃娃 §6.1，一行一方向）：
  down / down_right / right / up_right / up / up_left / left / down_left

缺帧的补齐规则（按优先级）：
  1. 同名帧直接取
  2. 对角缺 → 同侧镜像（up_left ← up_right 镜像，down_left ← down_right 镜像）
  3. 对角缺且无镜像源 → 用相邻正侧 45° 近似（会在 meta 里标记 approximate）

输出：
  <out>_8dir.png       96 x 1024（8 行 x 1 列），cell 尺寸取自源图
  <out>_8dir_row.png   横排放大预览
  <out>_8dir_meta.json
"""
import argparse, os, json
from PIL import Image

STD8 = ['down', 'down_right', 'right', 'up_right', 'up', 'up_left', 'left', 'down_left']
MIRROR = {'up_left': 'up_right', 'down_left': 'down_right',
          'up_right': 'up_left', 'down_right': 'down_left'}


def load_dir(d, prefix=''):
    out = {}
    if not d or not os.path.isdir(d):
        return out
    for n in STD8:
        for pat in (('%s_%s.png' % (prefix, n)) if prefix else ('%s.png' % n),):
            p = os.path.join(d, pat)
            if os.path.exists(p):
                out[n] = Image.open(p).convert('RGBA')
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True, help='四向目录')
    ap.add_argument('--b', default='', help='对角目录')
    ap.add_argument('--prefix-a', default='hero')
    ap.add_argument('--prefix-b', default='d')
    ap.add_argument('--out', required=True)
    ap.add_argument('--scale', type=int, default=5)
    args = ap.parse_args()

    pool = load_dir(args.a, args.prefix_a)
    pool.update(load_dir(args.b, args.prefix_b))
    print('直接可用: %s' % sorted(pool.keys()))

    notes = {}
    for n in STD8:
        if n in pool:
            continue
        src = MIRROR.get(n)
        if src and src in pool:
            pool[n] = pool[src].transpose(Image.FLIP_LEFT_RIGHT)
            notes[n] = 'mirror of %s' % src
        else:
            near = {'down_right': 'right', 'up_right': 'right',
                    'up_left': 'left', 'down_left': 'left'}[n]
            if near in pool:
                pool[n] = pool[near]
                notes[n] = 'approximate from %s' % near

    missing = [n for n in STD8 if n not in pool]
    if missing:
        raise SystemExit('仍缺方向: %s' % missing)

    w, h = pool['down'].size
    for n in STD8:
        if pool[n].size != (w, h):
            pool[n] = pool[n].resize((w, h), Image.NEAREST)

    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)

    sheet = Image.new('RGBA', (w, h * 8), (0, 0, 0, 0))
    for i, n in enumerate(STD8):
        sheet.paste(pool[n], (0, i * h))
        pool[n].save('%s_%s.png' % (args.out, n))
    sheet.save(args.out + '_8dir.png')

    s = args.scale
    # 竖排版预览（按 8 方向顺序堆叠）
    colp = Image.new('RGBA', (w * s, h * s * 8), (245, 245, 248, 255))
    colp.alpha_composite(sheet.resize((w * s, h * s * 8), Image.NEAREST))
    colp.convert('RGB').save(args.out + '_8dir_col.png')

    # 横排版预览（一行八格，最容易看方向对不对）
    rowp = Image.new('RGBA', (w * s * 8, h * s), (245, 245, 248, 255))
    for i, n in enumerate(STD8):
        rowp.alpha_composite(pool[n].resize((w * s, h * s), Image.NEAREST), (i * w * s, 0))
    rowp.convert('RGB').save(args.out + '_8dir_row.png')

    json.dump({'order': STD8, 'cell': [w, h], 'pivot': [w // 2, h - 1],
               'patched': notes}, open(args.out + '_8dir_meta.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    print('八向图集: %s_8dir.png (%dx%d)' % (args.out, w, h * 8))
    print('补帧说明: %s' % notes)


if __name__ == '__main__':
    main()
