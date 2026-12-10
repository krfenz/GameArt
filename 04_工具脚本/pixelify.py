# -*- coding: utf-8 -*-
"""
pixelify.py —— 两步法第 2 步：把插画转成像素精灵（img2img 风格迁移）

为什么这样做：
  直接 txt2img + 像素 LoRA，LoRA 的"像素游戏"先验会把画面拉成整个场景（UI框+多个NPC）。
  正确做法是先由动漫模型画出构图准确的单人形体，再用低 denoise（0.45~0.65）
  只改画风不改构图 —— 这是业界做 sprite 的通行套路。

用法:
  python pixelify.py --ckpt v1-5-pruned-emaonly.safetensors \
      --lora PixelArtRedmond-Lite64.safetensors --lora-w 0.9 \
      --input E:\\in --out-prefix px --denoise 0.55 --seeds 1,2
"""
import argparse
import json
import os
import time
import urllib.request

HOST = "http://127.0.0.1:8188"

POS = (
    "pixel art sprite, 16 bit character sprite, flat hard edged shading, "
    "limited color palette, crisp one pixel dark outline, square pixels, "
    "no anti alias, keep the background flat and untextured"
)
NEG = (
    "blurry, anti alias, smooth gradient, soft shading, airbrush, painting, "
    "3d render, realistic, photograph, noise, textured background, "
    "multiple characters, text, watermark, shadow, floor"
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
    g = {
        "1": {"class_type": "CheckpointLoaderSimple",
              "inputs": {"ckpt_name": job["ckpt"]}},
        "2": {"class_type": "LoraLoader",
              "inputs": {"model": ["1", 0], "clip": ["1", 1],
                         "lora_name": job["lora"],
                         "strength_model": job["lora_w"],
                         "strength_clip": job["lora_w"]}},
        "3": {"class_type": "CLIPTextEncode",
              "inputs": {"text": POS, "clip": ["2", 1]}},
        "4": {"class_type": "CLIPTextEncode",
              "inputs": {"text": NEG, "clip": ["2", 1]}},
        "5": {"class_type": "LoadImage", "inputs": {"image": job["image"]}},
        "6": {"class_type": "VAEEncode",
              "inputs": {"pixels": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "KSampler",
              "inputs": {"seed": job["seed"], "steps": 28, "cfg": 7.5,
                         "sampler_name": "euler_ancestral", "scheduler": "normal",
                         "denoise": job["denoise"],
                         "model": ["2", 0], "positive": ["3", 0],
                         "negative": ["4", 0], "latent_image": ["6", 0]}},
        "8": {"class_type": "VAEDecode",
              "inputs": {"samples": ["7", 0], "vae": ["1", 2]}},
        "9": {"class_type": "SaveImage",
              "inputs": {"images": ["8", 0], "filename_prefix": job["prefix"]}},
    }
    return g


def run(job, timeout=420):
    pid = post("/prompt", {"prompt": build(job)})["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(1.2)
        h = get(f"/history/{pid}")
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("completed") or st.get("status_str") == "success":
                out = []
                for _, o in h[pid]["outputs"].items():
                    for im in o.get("images", []):
                        out.append(im["filename"])
                return out
            if st.get("status_str") == "error":
                raise RuntimeError(json.dumps(st, ensure_ascii=False)[:600])
    raise TimeoutError(job["prefix"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--lora-w", type=float, default=0.9)
    ap.add_argument("--input", required=True, help="输入图文件名（ComfyUI input 目录内）或本地绝对路径")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--denoise", type=float, default=0.55)
    ap.add_argument("--seeds", default="1,2")
    args = ap.parse_args()

    image = args.input
    # 若是本地绝对路径，先拷进 ComfyUI input 目录（LoadImage 只认 input 目录）
    if os.path.isabs(image) and os.path.exists(image):
        dst = os.path.join(r"G:\AIApp\comfyui\ComfyUI\input", os.path.basename(image))
        if os.path.abspath(image) != os.path.abspath(dst):
            with open(image, "rb") as f_in, open(dst, "wb") as f_out:
                f_out.write(f_in.read())
        image = os.path.basename(image)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    for sd in seeds:
        job = {"ckpt": args.ckpt, "lora": args.lora, "lora_w": args.lora_w,
               "image": image, "seed": sd, "denoise": args.denoise,
               "prefix": f"{args.out_prefix}_d{str(args.denoise).replace('.','')}_s{sd}"}
        try:
            f = run(job)
            print(f"[OK]   {job['prefix']} -> {f}", flush=True)
        except Exception as e:
            print(f"[FAIL] {job['prefix']}: {e}", flush=True)
    print("==DONE==")


if __name__ == "__main__":
    main()
