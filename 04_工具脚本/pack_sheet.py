# -*- coding: utf-8 -*-
"""
pack_sheet.py —— 把八方向单帧拼成纸娃娃规范的 sprite sheet

纸娃娃规范 §6.1：每个 PNG 是「一行一方向」，列是帧序号。
当前只有 idle 1 帧 → 输出 96 x (128*8)。

用法:
  python pack_sheet.py <输入目录> <输出png> [--order down,down_right,...]
"""
import argparse
import os

from PIL import Image

DEFAULT_ORDER = ["down", "down_right", "right", "up_right",
                 "up", "up_left", "left", "down_left"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indir")
    ap.add_argument("out")
    ap.add_argument("--order", default=",".join(DEFAULT_ORDER))
    ap.add_argument("--prefix", default="hero_")
    ap.add_argument("--suffix", default="_raw")
    args = ap.parse_args()

    order = [s.strip() for s in args.order.split(",") if s.strip()]
    tiles = []
    for name in order:
        p = os.path.join(args.indir, f"{args.prefix}{name}{args.suffix}.png")
        if not os.path.exists(p):
            raise SystemExit(f"缺图: {p}")
        tiles.append(Image.open(p).convert("RGBA"))

    w, h = tiles[0].size
    for t in tiles:
        if t.size != (w, h):
            raise SystemExit(f"尺寸不一致: {t.size} vs {(w, h)}")

    sheet = Image.new("RGBA", (w, h * len(tiles)), (0, 0, 0, 0))
    for i, t in enumerate(tiles):
        sheet.paste(t, (0, i * h))
    sheet.save(args.out)
    print(f"[OK] {len(tiles)} 方向 -> {args.out}  画布 {sheet.size[0]}x{sheet.size[1]}")

    # 放大 4 倍预览
    prev = sheet.resize((sheet.width * 4, sheet.height * 4), Image.NEAREST)
    prev_path = args.out.replace(".png", "_x4.png")
    prev.save(prev_path)
    print(f"[OK] 预览 -> {prev_path}")


if __name__ == "__main__":
    main()
