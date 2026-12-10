# -*- coding: utf-8 -*-
"""
export_godot.py —— 把动画图集导出成 Godot 4 的 SpriteFrames(.tres) 资源

产物结构对齐策划案 art_manifest.json 的约定：
  frame_size [48,64]、pivot [24,60]、directions down/up/right/left

生成两种资源，二选一用：
  AnimatedSprite2D 用 .tres（每方向一个动画，内嵌 AtlasTexture）
  也可以直接拿 <name>_<action>.png 图集自己在引擎里切

用法：
  python export_godot.py --dir 动画目录 --out 输出目录 --base-name hero
"""
import argparse, os, json
from PIL import Image

ACTIONS = [
    # (动作id, 文件名后缀, 帧数, fps, 是否循环)
    ('idle',   'idle',   1, 2,  True),
    ('walk',   'walk',   6, 10, True),
    ('run',    'run',    6, 14, True),
    ('attack', 'attack', 5, 12, False),
    ('react',  'react',  6, 8,  False),
]
DIRS = ['down', 'up', 'right', 'left']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--base-name', default='hero')
    ap.add_argument('--res-path', default='res://Sprites/Player/Hero')
    ap.add_argument('--w', type=int, default=48, help='单帧宽（48 或 96）')
    ap.add_argument('--h', type=int, default=64, help='单帧高（64 或 128）')
    ap.add_argument('--pivot-y', type=int, default=60, help='脚底基线 y')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    W, H = args.w, args.h
    manifest = {'frame_size': [W, H], 'pivot': [W // 2, args.pivot_y],
                'directions': DIRS, 'animations': []}

    res_lines = []
    ext_ids = {}
    sub_id = 0
    anim_blocks = []

    for act, suffix, nframes, fps, loop in ACTIONS:
        sheet_path = os.path.join(args.dir, '%s_4dir.png' % suffix)
        if not os.path.exists(sheet_path):
            print('跳过缺失: %s' % sheet_path)
            continue
        im = Image.open(sheet_path)
        cols = im.width // W
        rows = im.height // H
        # 两种布局：
        #   1 行 N 列且 N==4  → 方向在列上，每方向仅 1 帧（master/idle 那种）
        #   其余              → 方向在行上，行内是帧序列（walk/run/attack/react）
        dir_on_cols = (rows == 1 and cols == len(DIRS))
        print('%-6s 图集 %dx%d -> %d列 x %d行  [方向在%s]'
              % (act, im.width, im.height, cols, rows, '列' if dir_on_cols else '行'))

        ext_id = 'tex_%s' % act
        ext_ids[ext_id] = '%s/%s_%s_sheet.png' % (args.res_path, args.base_name, suffix)

        combos = ([(dn, ri, 1) for ri, dn in enumerate(DIRS[:cols])] if dir_on_cols
                  else [(dn, ri, min(cols, nframes)) for ri, dn in enumerate(DIRS[:rows])])

        for dn, ri, nf in combos:
            frames = []
            for ci in range(nf):
                sub_id += 1
                sid = 'Atlas_%s_%s_%d' % (act, dn, ci)
                rx = ci * W if not dir_on_cols else ri * W
                ry = ri * H if not dir_on_cols else 0
                res_lines.append(
                    '[sub_resource type="AtlasTexture" id="%s"]\n'
                    'atlas = ExtResource("%s")\n'
                    'region = Rect2(%d, %d, %d, %d)\n' % (sid, ext_id, rx, ry, W, H))
                frames.append('{"duration": %.4f, "texture": SubResource("%s")}' % (1.0 / fps, sid))
            anim_blocks.append(
                '{\n"frames": [%s],\n"loop": %s,\n"name": &"%s_%s",\n"speed": %.1f\n}'
                % (', '.join(frames), 'true' if loop else 'false', act, dn, float(fps)))
            manifest['animations'].append({'id': '%s_%s' % (act, dn), 'action': act,
                                           'dir': dn, 'frames': len(frames),
                                           'fps': fps, 'loop': loop})

    ext_block = '\n'.join(
        '[ext_resource type="Texture2D" path="%s" id="%s"]' % (p, i)
        for i, p in ext_ids.items())

    tres = ('[gd_resource type="SpriteFrames" load_steps=%d format=3]\n\n'
            % (len(ext_ids) + sub_id + 1))
    tres += ext_block + '\n\n'
    tres += '\n'.join(res_lines) + '\n\n'
    tres += '[resource]\nanimations = [%s]\n' % ',\n'.join(anim_blocks)

    out_tres = os.path.join(args.out, '%s_frames.tres' % args.base_name)
    open(out_tres, 'w', encoding='utf-8').write(tres)
    json.dump(manifest, open(os.path.join(args.out, '%s_manifest.json' % args.base_name),
                             'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('-> %s' % out_tres)
    print('-> %s_manifest.json（%d 个动画）' % (args.base_name, len(manifest['animations'])))


if __name__ == '__main__':
    main()
