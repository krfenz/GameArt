# -*- coding: utf-8 -*-
"""
gen_sprite.py —— 2D 像素精灵生成器（ComfyUI API，纯标准库）

设计依据（八方旅人官方规格）：
  - 角色在 18x32 像素网格上作画，头13 / 身11 / 腿8
  - 3/4 略侧向视角，必须画全身（不是完全侧脸）
  - 色数：肌3 / 发5 / 上衣8 / 下装7 + 1px selout
  - 本项目落点：源图生成 -> 降到 32x56 像素网格 -> 放进 48x64 画布

用法:
  python gen_sprite.py --dirs front,side,back --seeds 1,2 --out G:\\...\\输出
"""
import argparse
import json
import os
import time
import urllib.request

HOST = "http://127.0.0.1:8188"

# ---------------- 提示词模板 ----------------
DIR_WORD = {
    "front": "facing the viewer directly, three-quarter front view",
    "side":  "facing right in three-quarter side view, body slightly turned",
    "back":  "seen from behind, back of the head visible, three-quarter back view",
}

ANIME_TMPL = (
    "full body illustration of one single modern city teenager, {outfit}, "
    "standing straight, arms slightly away from body, feet together, "
    "{dirw}, "
    "complete figure from head to shoes, character centered filling the frame, "
    "clean lineart, flat cel shading, simple clean design, "
    "solid flat chromakey green background #00FF00, uniform pure green backdrop, "
    "no shadow, no floor, no props"
)

POS_TMPL = (
    "pixel art sprite, one single game character, {outfit}, "
    "full body from head to shoes, standing straight, arms away from body, "
    "{dirw}, "
    "the character fills the whole frame from top to bottom, big character, centered, "
    "16-bit RPG character sprite, octopath traveler HD-2D style, "
    "flat hard edged shading, limited color palette of 16 colors, "
    "crisp one pixel dark outline, square pixels, no anti alias, "
    "solid pure white background, no shadow, no floor, no scenery"
)

NEG = (
    "multiple characters, two people, several figures, character turnaround sheet, "
    "multiple views, grid of poses, cropped, cut off head, cut off feet, "
    "small character, tiny figure, character far away, wide shot, full scene, "
    "abstract shapes, random pixels, color noise, scattered colors, "
    "textured background, gradient background, gray background, patterned background, "
    "blurry, anti alias, smooth gradient, soft shading, airbrush, "
    "3d render, realistic, photograph, painting, oil painting, watercolor, anime, "
    "text, letters, watermark, signature, logo, frame, border, "
    "detailed background, scenery, floor, cast shadow, drop shadow, "
    "extra limbs, extra arms, deformed, mutated, long neck, big head"
)


ANIME_NEG = (
    "multiple characters, two people, several figures, turnaround sheet, multiple views, "
    "cropped, cut off head, cut off feet, close up, portrait only, "
    "small character, tiny figure, wide shot, full scene, landscape, "
    "white background, grey background, gradient background, textured background, "
    "detailed background, scenery, floor, shadow, prop, weapon, "
    "3d render, realistic, photograph, blurry, "
    "text, letters, watermark, signature, logo, frame, border, "
    "extra limbs, extra arms, deformed, mutated, big head, long neck, "
    "complex busy clothing, many accessories, layered cape, floating cloth"
)


def post(path, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(HOST + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def get(path):
    with urllib.request.urlopen(HOST + path, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def build(job):
    ckpt = job["ckpt"]
    lora = job.get("lora", "")
    lora_w = float(job.get("lora_w", 0.85))
    w, h = int(job["w"]), int(job["h"])

    g = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
    }
    model_ref, clip_ref = ["1", 0], ["1", 1]

    if lora:
        g["2"] = {"class_type": "LoraLoader",
                  "inputs": {"model": ["1", 0], "clip": ["1", 1],
                             "lora_name": lora,
                             "strength_model": lora_w, "strength_clip": lora_w}}
        model_ref, clip_ref = ["2", 0], ["2", 1]

    g["3"] = {"class_type": "CLIPTextEncode",
              "inputs": {"text": job["prompt"], "clip": clip_ref}}
    g["4"] = {"class_type": "CLIPTextEncode",
              "inputs": {"text": job["negative"], "clip": clip_ref}}
    g["5"] = {"class_type": "EmptyLatentImage",
              "inputs": {"width": w, "height": h, "batch_size": 1}}
    g["6"] = {"class_type": "KSampler",
              "inputs": {"seed": int(job["seed"]), "steps": int(job.get("steps", 26)),
                         "cfg": float(job.get("cfg", 7.5)),
                         "sampler_name": job.get("sampler", "euler_ancestral"),
                         "scheduler": job.get("scheduler", "normal"),
                         "denoise": 1.0,
                         "model": model_ref, "positive": ["3", 0],
                         "negative": ["4", 0], "latent_image": ["5", 0]}}
    g["7"] = {"class_type": "VAEDecode",
              "inputs": {"samples": ["6", 0], "vae": ["1", 2]}}
    g["8"] = {"class_type": "SaveImage",
              "inputs": {"images": ["7", 0], "filename_prefix": job["prefix"]}}
    return g


def run(job, timeout=420):
    r = post("/prompt", {"prompt": build(job)})
    pid = r["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(1.2)
        h = get(f"/history/{pid}")
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("completed") or st.get("status_str") == "success":
                files = []
                for _, o in h[pid]["outputs"].items():
                    for im in o.get("images", []):
                        files.append(im["filename"])
                return files
            if st.get("status_str") == "error":
                raise RuntimeError(json.dumps(st, ensure_ascii=False)[:600])
    raise TimeoutError(job["prefix"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lora", default="")
    ap.add_argument("--lora-w", type=float, default=0.85)
    ap.add_argument("--dirs", default="front")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--outfit", default="light grey hoodie, dark navy jeans, white sneakers, short dark blue hair")
    ap.add_argument("--w", type=int, default=512)
    ap.add_argument("--h", type=int, default=768)
    ap.add_argument("--steps", type=int, default=26)
    ap.add_argument("--cfg", type=float, default=7.5)
    ap.add_argument("--sampler", default="euler_ancestral")
    ap.add_argument("--prefix", default="sprite")
    ap.add_argument("--tag", default="")
    ap.add_argument("--style", default="pixel", choices=["pixel", "anime"],
                    help="pixel=直接出像素风(配像素LoRA) anime=干净动漫底图(供pixelify用)")
    args = ap.parse_args()

    tmpl = ANIME_TMPL if args.style == "anime" else POS_TMPL
    neg = ANIME_NEG if args.style == "anime" else NEG

    dirs = [d.strip() for d in args.dirs.split(",") if d.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    jobs = []
    for d in dirs:
        for sd in seeds:
            name = f"{args.prefix}_{d}_s{sd}" + (f"_{args.tag}" if args.tag else "")
            jobs.append({
                "ckpt": args.ckpt,
                "lora": args.lora,
                "lora_w": args.lora_w,
                "prompt": tmpl.format(outfit=args.outfit, dirw=DIR_WORD[d]),
                "negative": neg,
                "w": args.w, "h": args.h,
                "steps": args.steps, "cfg": args.cfg,
                "sampler": args.sampler,
                "seed": sd,
                "prefix": name,
            })

    ok, fail = [], []
    for j in jobs:
        try:
            f = run(j)
            ok.append((j["prefix"], f))
            print(f"[OK]   {j['prefix']} -> {f}", flush=True)
        except Exception as e:
            fail.append((j["prefix"], str(e)))
            print(f"[FAIL] {j['prefix']}: {e}", flush=True)

    print("==DONE==", json.dumps({"ok": ok, "fail": fail}, ensure_ascii=False))


if __name__ == "__main__":
    main()
