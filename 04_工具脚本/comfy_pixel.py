"""像素角色生成链：出图 -> NEAREST 降采样 -> 调色板量化 -> 双路保存。
用法: python comfy_pixel.py <jobs.json>
job 额外字段: px (目标像素高, 默认64), colors(量化色数, 默认24)
"""
import json, sys, time, urllib.request

HOST = "http://127.0.0.1:8188"


def post(p, d):
    req = urllib.request.Request(HOST + p, data=json.dumps(d).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())


def get(p):
    return json.loads(urllib.request.urlopen(HOST + p, timeout=30).read())


def build(job):
    ckpt = job.get("ckpt", "v1-5-pruned-emaonly.safetensors")
    w, h = int(job.get("w", 512)), int(job.get("h", 512))
    px = int(job.get("px", 64))
    colors = int(job.get("colors", 24))
    g = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": job["prompt"], "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": job.get("negative", ""), "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {
            "seed": int(job.get("seed", 1)), "steps": int(job.get("steps", 28)),
            "cfg": float(job.get("cfg", 7.0)),
            "sampler_name": job.get("sampler", "euler_ancestral"), "scheduler": "normal",
            "denoise": 1.0, "model": ["1", 0], "positive": ["2", 0],
            "negative": ["3", 0], "latent_image": ["4", 0]}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        # 原图存档
        "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0],
              "filename_prefix": job["name"] + "_raw"}},
        # 第一次降采样：按目标像素高等比缩（整图等比，保持身体比例）
        "8": {"class_type": "ImageScale", "inputs": {
            "image": ["6", 0], "upscale_method": "nearest-exact",
            "width": px, "height": px, "crop": "disabled"}},
        # 调色板量化
        "9": {"class_type": "ImageQuantize", "inputs": {
            "image": ["8", 0], "colors": colors, "dither": "none"}},
        # 放大预览（NEAREST，方便看像素格）
        "10": {"class_type": "ImageScale", "inputs": {
            "image": ["9", 0], "upscale_method": "nearest-exact",
            "width": px * 6, "height": px * 6, "crop": "disabled"}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["9", 0],
               "filename_prefix": job["name"] + f"_{px}px"}},
        "12": {"class_type": "SaveImage", "inputs": {"images": ["10", 0],
               "filename_prefix": job["name"] + f"_{px}px_preview6x"}},
    }
    return g


def run(job):
    pid = post("/prompt", {"prompt": build(job)})["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < 300:
        time.sleep(1.5)
        h = get(f"/history/{pid}")
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("completed") or st.get("status_str") == "success":
                out = []
                for o in h[pid]["outputs"].values():
                    out += [i["filename"] for i in o.get("images", [])]
                return out
            if st.get("status_str") == "error":
                raise RuntimeError(json.dumps(st, ensure_ascii=False)[:600])
    raise TimeoutError(job["name"])


if __name__ == "__main__":
    jobs = json.load(open(sys.argv[1], encoding="utf-8"))
    for j in jobs:
        try:
            print(f"[OK] {j['name']} -> {run(j)}", flush=True)
        except Exception as e:
            print(f"[FAIL] {j['name']}: {e}", flush=True)
    print("==DONE==")
