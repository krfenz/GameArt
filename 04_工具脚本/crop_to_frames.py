"""把 AI 出的像素图裁成 Godot 可用的 48x64 帧。
- 去背景（按四角主色近似抠掉）
- 按列投影自动切分多个角色
- 每个角色等比缩放到目标高度，居中放到 48x64 画布，脚底对齐 y=60
用法:
  python crop_to_frames.py <输入图.png> [--out DIR] [--frame 48x64] [--feet 60] [--height 56]
"""
import os, sys
from collections import Counter
import numpy as np
from PIL import Image

FRAME_W, FRAME_H = 48, 64
FEET_Y = 60
BODY_H = 56


def strip_bg(im: Image.Image, tol=26) -> Image.Image:
    """抠背景：只抠「与画面边缘连通的背景色/近白色」区域。
    这样角色内部的白色衣服、白球鞋不会被误伤，白描边却能带走。"""
    from collections import deque

    rgba = im.convert("RGBA")
    a = np.array(rgba)
    h, w = a.shape[:2]
    corners = [tuple(a[0, 0, :3]), tuple(a[0, w - 1, :3]), tuple(a[h - 1, 0, :3]), tuple(a[h - 1, w - 1, :3])]
    bg = np.array(Counter(corners).most_common(1)[0][0], dtype=int)

    rgb = a[:, :, :3].astype(int)
    near_bg = np.abs(rgb - bg).sum(axis=2) <= tol * 3
    near_white = rgb.min(axis=2) >= (255 - tol * 2)      # 近白（白描边/白底）
    cand = near_bg | near_white

    # 从四边出发 BFS，只吃连通到边缘的候选像素
    seen = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            if cand[y, x] and not seen[y, x]:
                seen[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if cand[y, x] and not seen[y, x]:
                seen[y, x] = True
                q.append((y, x))
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and cand[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                q.append((ny, nx))

    a[:, :, 3] = np.where(seen, 0, a[:, :, 3])
    return Image.fromarray(a, "RGBA")


def split_columns(im: Image.Image, min_gap=2, min_w=6):
    """列投影切分：找 alpha>0 的连续列段。"""
    a = np.array(im)
    col = (a[:, :, 3] > 8).any(axis=0)
    segs, start, gap = [], None, 0
    for x, on in enumerate(col):
        if on:
            if start is None:
                start = x
            gap = 0
        else:
            if start is not None:
                gap += 1
                if gap >= min_gap:
                    if x - gap - start + 1 >= min_w:
                        segs.append((start, x - gap))
                    start = None
    if start is not None and len(col) - start >= min_w:
        segs.append((start, len(col) - 1))
    return segs


def fit_to_frame(sprite: Image.Image) -> Image.Image:
    """等比缩到 BODY_H 高，水平居中，脚底对齐 FEET_Y。"""
    bbox = sprite.getbbox()
    if not bbox:
        return None
    sprite = sprite.crop(bbox)
    w, h = sprite.size
    scale = BODY_H / h
    nw, nh = max(1, round(w * scale)), BODY_H
    sprite = sprite.resize((nw, nh), Image.NEAREST)
    if nw > FRAME_W - 2:
        sprite = sprite.resize((FRAME_W - 2, max(1, round(nh * (FRAME_W - 2) / nw))), Image.NEAREST)
        nh = sprite.size[1]
    canvas = Image.new("RGBA", (FRAME_W, FRAME_H), (0, 0, 0, 0))
    x = (FRAME_W - sprite.size[0]) // 2
    y = FEET_Y - sprite.size[1]
    canvas.alpha_composite(sprite, (max(0, x), max(0, y)))
    return canvas


def main():
    src = sys.argv[1]
    out = None
    frame_w, frame_h, feet, body = FRAME_W, FRAME_H, FEET_Y, BODY_H
    args = sys.argv[2:]
    for i, a in enumerate(args):
        if a == "--out":
            out = args[i + 1]
        elif a == "--frame":
            frame_w, frame_h = map(int, args[i + 1].lower().split("x"))
        elif a == "--feet":
            feet = int(args[i + 1])
        elif a == "--height":
            body = int(args[i + 1])

    out = out or os.path.join(os.path.dirname(src), "frames")
    os.makedirs(out, exist_ok=True)

    im = Image.open(src)
    clean = strip_bg(im)
    segs = split_columns(clean)
    base = os.path.splitext(os.path.basename(src))[0]
    print(f"检测到 {len(segs)} 个候选区域")

    n = 0
    for i, (x0, x1) in enumerate(segs):
        piece = clean.crop((x0, 0, x1 + 1, clean.height))
        bb = piece.getbbox()
        if not bb or (bb[2] - bb[0]) < 4 or (bb[3] - bb[1]) < 10:
            continue
        fr = fit_to_frame(piece)
        if fr is None:
            continue
        n += 1
        p = os.path.join(out, f"{base}_f{i:02d}.png")
        fr.save(p)
        print("  ->", p, fr.size)
    print(f"完成，输出 {n} 帧到 {out}")


if __name__ == "__main__":
    main()
