# -*- coding: utf-8 -*-
"""
relabel_dirs.py —— 修正方向帧的顺序与朝向

生成模型经常把"正/背/右/左"画成"正/背/右/右"，需要：
  1. 按实际内容重新命名
  2. 缺的那一侧用镜像补（sprite 常用手段，光照会反，需接受）
  3. 按标准顺序 down/right/up/left 重排输出

用法：
  python relabel_dirs.py --dir G:\...\sv4 --map down,up,right,right --flip 3 --out G:\...\sv4fix
"""
import argparse, os, json
from PIL import Image

STD4 = ['down', 'right', 'up', 'left']
STD8 = ['down', 'down_right', 'right', 'up_right', 'up', 'up_left', 'left', 'down_left']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True, help='含 hero_<name>.png 的目录')
    ap.add_argument('--prefix', default='hero')
    ap.add_argument('--map', required=True, help='每个输入帧的真实朝向，逗号分隔')
    ap.add_argument('--flip', default='', help='要水平翻转的输入帧索引，逗号分隔')
    ap.add_argument('--out', required=True, help='输出前缀（含目录）')
    ap.add_argument('--scale', type=int, default=6)
    ap.add_argument('--emit', default='4', choices=['4', '8'], help='输出四向还是八向')
    args = ap.parse_args()

    order_in = [s.strip() for s in args.map.split(',')]
    flipset = set(int(x) for x in args.flip.split(',') if x.strip() != '')

    # 按顺序读 hero_<原始名>
    orig = ['down', 'down_right', 'right', 'up_right', 'up', 'up_left', 'left', 'down_left']
    loaded = []
    for i, real in enumerate(order_in):
        p = os.path.join(args.dir, '%s_%s.png' % (args.prefix, orig[i]))
        if not os.path.exists(p):
            print('跳过缺失: %s' % p); continue
        im = Image.open(p).convert('RGBA')
        if i in flipset:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
            # 镜像后朝向反转，名字跟着改，否则会和未翻转的帧重名
            real = {'right': 'left', 'left': 'right'}.get(real, real)
            print('翻转 #%d -> %s' % (i, real))
        loaded.append((real, im))

    have = {n: im for n, im in loaded}
    print('可用方向: %s' % list(have.keys()))

    targets = STD4 if args.emit == '4' else STD8
    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)

    w, h = loaded[0][1].size
    frames = []
    missing = []
    for t in targets:
        if t in have:
            frames.append((t, have[t]))
        else:
            # 对角缺失时用相邻侧向近似：down_right ~ right，up_right ~ right 等
            alias = {'down_right': 'right', 'up_right': 'right',
                     'up_left': 'left', 'down_left': 'left'}.get(t)
            if alias and alias in have:
                frames.append((t, have[alias]))
                missing.append(t)
                print('对角 %s 暂用 %s 占位' % (t, alias))
            else:
                print('!! 缺 %s 且无法占位' % t)

    sheet = Image.new('RGBA', (w, h * len(frames)), (0, 0, 0, 0))
    for i, (n, im) in enumerate(frames):
        im.save('%s_%s.png' % (args.out, n))
        sheet.paste(im, (0, i * h))
    sheet.save(args.out + '_sheet.png')

    s = args.scale
    bg = Image.new('RGBA', (w * s, sheet.height * s), (245, 245, 248, 255))
    bg.alpha_composite(sheet.resize((w * s, sheet.height * s), Image.NEAREST))
    bg.convert('RGB').save(args.out + '_contact.png')

    # 横向一排的预览，方便肉眼比方向
    hb = Image.new('RGBA', (w * s * len(frames), h * s), (245, 245, 248, 255))
    for i, (n, im) in enumerate(frames):
        hb.alpha_composite(im.resize((w * s, h * s), Image.NEAREST), (i * w * s, 0))
    hb.convert('RGB').save(args.out + '_row.png')

    json.dump({'dirs': [n for n, _ in frames], 'alias': missing,
               'cell': [w, h], 'pivot': [w // 2, h - 1]},
              open(args.out + '_meta.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    print('输出 %s_sheet.png (%dx%d)，%d 帧' % (args.out, w, h * len(frames), len(frames)))


if __name__ == '__main__':
    main()
