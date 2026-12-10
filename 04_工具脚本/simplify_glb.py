"""GLB 减面工具：把 Hunyuan3D 出来的高模压到游戏可用面数。
用法:
  python simplify_glb.py <in.glb> [--out X.glb] [--target 6000] [--render]
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import trimesh
import fast_simplification


def load(path):
    obj = trimesh.load(path, force="scene")
    if isinstance(obj, trimesh.Scene):
        geoms = [g for g in obj.geometry.values() if hasattr(g, "vertices")]
        mesh = trimesh.util.concatenate(geoms) if len(geoms) > 1 else geoms[0]
    else:
        mesh = obj
    return mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("--out", default=None)
    ap.add_argument("--target", type=int, default=6000)
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()

    mesh = load(args.glb)
    v = np.asarray(mesh.vertices, dtype=np.float32)
    f = np.asarray(mesh.faces, dtype=np.int32)
    before = len(f)
    print("原始: 顶点 %d, 面 %d" % (len(v), before))

    if before <= args.target:
        print("面数已低于目标，跳过减面")
        out = args.out or args.glb.replace(".glb", "_low.glb")
        mesh.export(out)
        print("已输出", out)
        return

    ratio = 1.0 - (args.target / before)
    nv, nf = fast_simplification.simplify(v, f, target_reduction=ratio)
    print("减面后: 顶点 %d, 面 %d (减少 %.1f%%)" % (len(nv), len(nf), (1 - len(nf) / before) * 100))

    m2 = trimesh.Trimesh(vertices=nv, faces=nf, process=True)
    try:
        m2.update_faces(m2.nondegenerate_faces())
        m2.update_faces(m2.unique_faces())
        m2.merge_vertices()
        m2.fix_normals()
    except Exception as e:
        print("清理告警:", e)

    # 剔除远离主体的小碎片（体素抽面常见）
    try:
        parts = m2.split(only_watertight=False)
        if len(parts) > 1:
            areas = np.array([p.area for p in parts])
            keep = [p for p, a in zip(parts, areas) if a > areas.max() * 0.015]
            dropped = len(parts) - len(keep)
            if dropped > 0 and len(keep) >= 1:
                m2 = trimesh.util.concatenate(keep) if len(keep) > 1 else keep[0]
                print("剔除碎片: %d 块" % dropped)
    except Exception as e:
        print("碎片清理告警:", e)

    print("清理后: 顶点 %d, 面 %d" % (len(m2.vertices), len(m2.faces)))
    out = args.out or args.glb.replace(".glb", "_low.glb")
    m2.export(out)
    print("已输出", out, "(%.2f MB)" % (os.path.getsize(out) / 1024 / 1024))

    if args.render:
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "glb_preview.py")
        subprocess.run([sys.executable, script, out, "--out", os.path.dirname(os.path.abspath(out)), "--size", "512"])


if __name__ == "__main__":
    main()
