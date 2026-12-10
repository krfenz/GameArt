"""Hunyuan3D 图转 3D 调用器（纯标准库）。
用法:
  python comfy_run_3d.py <jobs_3d_xx.json> [octree=256] [steps=8] [image=xx.png] [prefix=3d/xx] [timeout=1800]
"""
import json
import sys
import time
import urllib.error
import urllib.request

HOST = "http://127.0.0.1:8188"


def post(path, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(HOST + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def get(path):
    with urllib.request.urlopen(HOST + path, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    jobs_path = sys.argv[1]
    over = {}
    for arg in sys.argv[2:]:
        if "=" in arg:
            k, v = arg.split("=", 1)
            over[k] = v

    doc = json.load(open(jobs_path, encoding="utf-8"))
    prompt = doc["prompt"]

    if "image" in over:
        prompt["3"]["inputs"]["image"] = over["image"]
    if "steps" in over:
        prompt["8"]["inputs"]["steps"] = int(over["steps"])
    if "cfg" in over:
        prompt["8"]["inputs"]["cfg"] = float(over["cfg"])
    if "seed" in over:
        prompt["8"]["inputs"]["seed"] = int(over["seed"])
    if "guidance" in over:
        prompt["6"]["inputs"]["guidance"] = float(over["guidance"])
    if "shift" in over:
        prompt["2"]["inputs"]["shift"] = float(over["shift"])
    if "resolution" in over:
        prompt["7"]["inputs"]["resolution"] = int(over["resolution"])
    if "octree" in over:
        prompt["9"]["inputs"]["octree_resolution"] = int(over["octree"])
    if "chunks" in over:
        prompt["9"]["inputs"]["num_chunks"] = int(over["chunks"])
    if "threshold" in over:
        prompt["10"]["inputs"]["threshold"] = float(over["threshold"])
    if "ctrl_after_generate" in over:
        pass
    ckpt = over.get("ckpt")
    if ckpt:
        prompt["1"]["inputs"]["ckpt_name"] = ckpt
    prefix = over.get("prefix", prompt["11"]["inputs"]["filename_prefix"])
    prompt["11"]["inputs"]["filename_prefix"] = prefix

    timeout = int(over.get("timeout", 1800))

    print("[提交] image=%s ckpt=%s steps=%s octree=%s prefix=%s" % (
        prompt["3"]["inputs"]["image"], prompt["1"]["inputs"]["ckpt_name"],
        prompt["8"]["inputs"]["steps"], prompt["9"]["inputs"]["octree_resolution"], prefix), flush=True)

    t0 = time.time()
    try:
        pid = post("/prompt", {"prompt": prompt})["prompt_id"]
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "ignore")
        print("[提交失败] HTTP %s\n%s" % (e.code, body[:3000]), flush=True)
        sys.exit(2)

    print("[任务] %s" % pid, flush=True)
    last_note = 0
    while time.time() - t0 < timeout:
        time.sleep(3)
        try:
            hist = get("/history/%s" % pid)
        except Exception:
            continue
        if pid in hist:
            rec = hist[pid]
            st = rec.get("status", {})
            if st.get("status_str") == "error" or st.get("completed") is False and st.get("messages"):
                msgs = st.get("messages", [])
                err = [m for m in msgs if "error" in str(m[0]).lower()]
                print("[失败] " + json.dumps(err or msgs, ensure_ascii=False)[:3000], flush=True)
                sys.exit(3)
            if st.get("completed"):
                outs = rec.get("outputs", {})
                print("[完成] 用时 %.1fs" % (time.time() - t0), flush=True)
                print(json.dumps(outs, ensure_ascii=False)[:2000], flush=True)
                sys.exit(0)
        el = int(time.time() - t0)
        if el - last_note >= 30:
            last_note = el
            try:
                q = get("/queue")
                run = len(q.get("queue_running", []))
                pend = len(q.get("queue_pending", []))
                print("[等待] %ss  运行中=%s 排队=%s" % (el, run, pend), flush=True)
            except Exception:
                print("[等待] %ss" % el, flush=True)

    print("[超时] %ss" % timeout, flush=True)
    sys.exit(4)


if __name__ == "__main__":
    main()
