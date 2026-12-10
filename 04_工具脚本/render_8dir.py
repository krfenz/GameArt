# -*- coding: utf-8 -*-
"""
render_8dir.py —— 用 3D 低模渲染八方向角色图

为什么这么做：
  AI 逐张生成 8 个朝向，角色一致性必然崩（脸、发型、衣服每张都不一样）。
  纸娃娃 + 八向动画要求「同一角色、同一比例、同一配色」，只有 3D 低模转 8 机位能做到。

  yaw=0    → down      正面朝相机（南）
  yaw=45   → down_right
  yaw=90   → right     朝右（东）
  yaw=135  → up_right
  yaw=180  → up        背面（北）
  yaw=225  → up_left
  yaw=270  → left      朝左（西）
  yaw=315  → down_left

用法:
  python render_8dir.py <model.glb> <outdir> [--size 512] [--pitch -8]
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb_preview as gp

ANGLES = [
    (0,   "down"),
    (45,  "down_right"),
    (90,  "right"),
    (135, "up_right"),
    (180, "up"),
    (225, "up_left"),
    (270, "left"),
    (315, "down_left"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("outdir")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--pitch", type=float, default=-8.0)
    ap.add_argument("--prefix", default=None)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    mesh = gp.load_mesh(args.glb)
    base = args.prefix or os.path.splitext(os.path.basename(args.glb))[0]

    tiles = []
    for yaw, name in ANGLES:
        img = gp.render(mesh, yaw, args.pitch, args.size)
        pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        path = os.path.join(args.outdir, f"{base}_{name}.png")
        pil.save(path)
        tiles.append(pil)
        print(f"[OK] {name:12s} yaw={yaw:3d} -> {path}")

    # 拼一张 8 联对照图（2 行 × 4 列）
    s = args.size
    sheet = Image.new("RGB", (s * 4, s * 2), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 4) * s, (i // 4) * s))
    sheet_path = os.path.join(args.outdir, f"{base}_8dir_contact.png")
    sheet.save(sheet_path)
    print(f"[OK] contact sheet -> {sheet_path}")


if __name__ == "__main__":
    main()
