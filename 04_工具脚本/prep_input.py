"""3D 输入图预处理：把参考图整成「单体 + 纯白底 + 无阴影」，
这是 image-to-3D 质量最大的一道杠杆——背景里的地面、阴影、杂物都会被模型当成几何。

用法:
  python prep_input.py <src.png> [--out out.png] [--size 1024] [--thresh 70] [--pad 0.08]
"""
import argparse

import numpy as np
from PIL import Image, ImageFilter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default=None)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--thresh", type=int, default=70, help="与背景色的差异阈值，越大越严格")
    ap.add_argument("--pad", type=float, default=0.08, help="四周留白比例")
    args = ap.parse_args()

    img = Image.open(args.src).convert("RGB")
    arr = np.asarray(img).astype(np.int16)
    H, W = arr.shape[:2]

    corners = np.concatenate([arr[:8, :8].reshape(-1, 3), arr[:8, -8:].reshape(-1, 3),
                              arr[-8:, :8].reshape(-1, 3), arr[-8:, -8:].reshape(-1, 3)])
    bg = np.median(corners, axis=0)
    dist = np.abs(arr - bg).sum(axis=2)
    mask = (dist > args.thresh).astype(np.uint8) * 255

    # 形态学清理：先开运算去掉细碎噪点，再闭运算补齐主体内部
    m = Image.fromarray(mask)
    m = m.filter(ImageFilter.MinFilter(3))
    m = m.filter(ImageFilter.MaxFilter(5))
    mask = np.asarray(m) > 127

    if mask.sum() < 100:
        print("警告：没检测到前景，原样输出")
        Image.open(args.src).convert("RGB").save(args.out or args.src.replace(".png", "_prep.png"))
        return

    rows = np.where(mask.sum(axis=1) > W * 0.02)[0]
    cols = np.where(mask.sum(axis=0) > H * 0.02)[0]
    x0, y0, x1, y1 = cols[0], rows[0], cols[-1], rows[-1]
    print("前景框 (%d,%d)-(%d,%d)  原图 %dx%d" % (x0, y0, x1, y1, W, H))

    # 背景涂白
    out = arr.astype(np.uint8).copy()
    out[~mask] = 255
    pil = Image.fromarray(out)

    # 裁剪 + 正方形留白
    bw, bh = x1 - x0, y1 - y0
    side = max(bw, bh)
    pad = int(side * args.pad)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    side_p = side + pad * 2
    left, top = cx - side_p // 2, cy - side_p // 2
    left, top = max(left, -side_p // 2), max(top, -side_p // 2)

    canvas = Image.new("RGB", (side_p, side_p), (255, 255, 255))
    canvas.paste(pil, (-left, -top))
    canvas = canvas.resize((args.size, args.size), Image.LANCZOS)

    dst = args.out or args.src.rsplit(".", 1)[0] + "_prep.png"
    canvas.save(dst)
    print("已输出", dst, "%dx%d" % (args.size, args.size))


if __name__ == "__main__":
    main()
