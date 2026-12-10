"""极简 ComfyUI txt2img 调用器（仅标准库）。
用法:
  python comfy_run.py <jobs.json> [--out DIR]
jobs.json: [{"name": "...", "prompt": "...", "negative": "...", "w": 512, "h": 512, "steps": 24, "cfg": 7.0, "seed": 1, "ckpt": "..."}]
"""
import json, os, sys, time, urllib.request, urllib.error

HOST = "http://127.0.0.1:8188"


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
    ckpt = job.get("ckpt", "v1-5-pruned-emaonly.safetensors")
    w, h = int(job.get("w", 512)), int(job.get("h", 512))
    g = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "2": {"class_type": "CLIPTextEncode",
              "inputs": {"text": job["prompt"], "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode",
              "inputs": {"text": job.get("negative", ""), "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "5": {"class_type": "KSampler",
              "inputs": {"seed": int(job.get("seed", 1)), "steps": int(job.get("steps", 24)),
                         "cfg": float(job.get("cfg", 7.0)),
                         "sampler_name": job.get("sampler", "euler_ancestral"),
                         "scheduler": "normal", "denoise": 1.0,
                         "model": ["1", 0], "positive": ["2", 0],
                         "negative": ["3", 0], "latent_image": ["4", 0]}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage",
              "inputs": {"images": ["6", 0], "filename_prefix": job["name"]}},
    }
    return g


def run(job):
    r = post("/prompt", {"prompt": build(job)})
    pid = r["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < 300:
        time.sleep(1.5)
        h = get(f"/history/{pid}")
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("completed") or st.get("status_str") == "success":
                outs = h[pid]["outputs"]
                files = []
                for nid, o in outs.items():
                    for im in o.get("images", []):
                        files.append(im["filename"])
                return files
            if st.get("status_str") == "error":
                raise RuntimeError(json.dumps(st, ensure_ascii=False)[:800])
    raise TimeoutError(f"{job['name']} 超时")


def main():
    jobs = json.load(open(sys.argv[1], encoding="utf-8"))
    ok, fail = [], []
    for j in jobs:
        try:
            f = run(j)
            ok.append((j["name"], f))
            print(f"[OK] {j['name']} -> {f}", flush=True)
        except Exception as e:
            fail.append((j["name"], str(e)))
            print(f"[FAIL] {j['name']}: {e}", flush=True)
    print("==DONE==", json.dumps({"ok": ok, "fail": fail}, ensure_ascii=False))


if __name__ == "__main__":
    main()
