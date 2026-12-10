"""生成可拖入 ComfyUI 界面的 UI 格式工作流 JSON。
两个版本：
  A = 纯 SD1.5（现在就能跑，不含 LoRA）
  B = 装好像素 LoRA 后的正式版
"""
import json, os

OUT = r"C:\Users\33130\DoubaoWork\chats\2026-12-10\new-chat\comfy_tools"
CKPT = "v1-5-pruned-emaonly.safetensors"
LORA = "pixel_art_64x.safetensors"

POS = ("pixel art game sprite of one single character, full body standing straight facing the viewer, "
       "chibi young man, 3 heads tall, short dark blue-violet hair, dark teal work jacket, off-white tee, "
       "dark grey pants, brown sneakers, calm neutral face, big readable anime eyes, crisp pixel edges, "
       "flat white background, no border, no text, full figure head to shoes, centered, 32-bit rpg sprite, "
       "pixel_art")
NEG = ("photo, 3d render, blurry, multiple characters, cropped, cut off, text, watermark, "
       "realistic anatomy, gradient background, border, frame, armor, fantasy")


class WF:
    def __init__(self):
        self.nodes, self.links = [], []
        self.nid, self.lid = 0, 0

    def node(self, type_, pos, size, inputs, outputs, widgets, props=None, mode=0, title=None):
        self.nid += 1
        n = {"id": self.nid, "type": type_, "pos": pos,
             "size": {"0": size[0], "1": size[1]}, "flags": {}, "order": self.nid - 1,
             "mode": mode, "inputs": [], "outputs": [],
             "properties": props or {"Node name for S&R": type_},
             "widgets_values": widgets}
        if title:
            n["title"] = title
        for i, (nm, tp) in enumerate(inputs):
            n["inputs"].append({"name": nm, "type": tp, "link": None})
        for i, (nm, tp) in enumerate(outputs):
            n["outputs"].append({"name": nm, "type": tp, "links": [], "slot_index": i})
        self.nodes.append(n)
        return n

    def link(self, a, aslot, b, bslot):
        """a 的输出 aslot 连到 b 的输入 bslot"""
        self.lid += 1
        tp = a["outputs"][aslot]["type"]
        a["outputs"][aslot]["links"].append(self.lid)
        b["inputs"][bslot]["link"] = self.lid
        self.links.append([self.lid, a["id"], aslot, b["id"], bslot, tp])

    def dump(self, path):
        d = {"last_node_id": self.nid, "last_link_id": self.lid, "nodes": self.nodes,
             "links": self.links, "groups": [], "config": {}, "extra": {}, "version": 0.4}
        # 清理空 links 数组字段（ComfyUI 可接受，但保持整洁）
        for n in d["nodes"]:
            for o in n["outputs"]:
                if not o["links"]:
                    del o["links"]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
        print("写出:", path)


def build(with_lora: bool, path: str):
    w = WF()
    ck = w.node("CheckpointLoaderSimple", [80, 160], [315, 100], [],
                [("MODEL", "MODEL"), ("CLIP", "CLIP"), ("VAE", "VAE")],
                [CKPT], title="① 加载底模（先换 AnythingV5/MeinaMix）")

    if with_lora:
        lo = w.node("LoraLoader", [440, 140], [315, 130],
                    [("model", "MODEL"), ("clip", "CLIP")],
                    [("MODEL", "MODEL"), ("CLIP", "CLIP")],
                    [LORA, 0.85, 0.85],
                    title="② 像素 LoRA（0.7~1.0 之间调）")
        w.link(ck, 0, lo, 0)
        w.link(ck, 1, lo, 1)
        clip_src, model_src = lo, lo
    else:
        clip_src, model_src = ck, ck

    pos = w.node("CLIPTextEncode", [80, 400], [420, 180], [("clip", "CLIP")], [("CONDITIONING", "CONDITIONING")],
                 [POS], title="③ 正向提示词")
    neg = w.node("CLIPTextEncode", [80, 640], [420, 160], [("clip", "CLIP")], [("CONDITIONING", "CONDITIONING")],
                 [NEG], title="④ 负向提示词")
    w.link(clip_src, 1, pos, 0)
    w.link(clip_src, 1, neg, 0)

    lat = w.node("EmptyLatentImage", [80, 850], [315, 110], [], [("LATENT", "LATENT")],
                 [512, 512, 1], title="⑤ 画布 512（SD1.5 甜点）")

    ks = w.node("KSampler", [600, 400], [315, 260],
                [("model", "MODEL"), ("positive", "CONDITIONING"),
                 ("negative", "CONDITIONING"), ("latent_image", "LATENT")],
                [("LATENT", "LATENT")],
                [12345, "randomize", 30, 7.0, "euler_ancestral", "normal", 1.0],
                title="⑥ 采样（steps 30 / cfg 7）")
    w.link(model_src, 0, ks, 0)
    w.link(pos, 0, ks, 1)
    w.link(neg, 0, ks, 2)
    w.link(lat, 0, ks, 3)

    vd = w.node("VAEDecode", [960, 400], [210, 50], [("samples", "LATENT"), ("vae", "VAE")],
                [("IMAGE", "IMAGE")], [], title="⑦ 解码")
    w.link(ks, 0, vd, 0)
    w.link(ck, 2, vd, 1)

    raw = w.node("SaveImage", [1240, 200], [380, 420], [("images", "IMAGE")], [],
                 ["pixel_raw"], title="⑧ 原图存档（512）")
    w.link(vd, 0, raw, 0)

    sc = w.node("ImageScale", [1240, 660], [315, 130], [("image", "IMAGE")], [("IMAGE", "IMAGE")],
                ["nearest-exact", 64, 64, "disabled"],
                title="⑨ 降到 64px（必须是 nearest-exact）")
    w.link(vd, 0, sc, 0)

    qt = w.node("ImageQuantize", [1620, 660], [315, 110], [("image", "IMAGE")], [("IMAGE", "IMAGE")],
                [24, "none"], title="⑩ 量化到 24 色（项目色板）")
    w.link(sc, 0, qt, 0)

    s64 = w.node("SaveImage", [2000, 560], [360, 260], [("images", "IMAGE")], [],
                 ["pixel_64"], title="⑪ 成品 64px（交付这版）")
    w.link(qt, 0, s64, 0)

    up = w.node("ImageScale", [1620, 860], [315, 130], [("image", "IMAGE")], [("IMAGE", "IMAGE")],
                ["nearest-exact", 384, 384, "disabled"],
                title="⑫ 放大 6 倍做预览（不交付）")
    w.link(qt, 0, up, 0)

    prev = w.node("SaveImage", [2000, 880], [360, 300], [("images", "IMAGE")], [],
                  ["pixel_preview6x"], title="⑬ 预览图")
    w.link(up, 0, prev, 0)

    w.dump(path)


if __name__ == "__main__":
    build(False, os.path.join(OUT, "像素角色_工作流A_纯SD1.5可跑.json"))
    build(True, os.path.join(OUT, "像素角色_工作流B_装LoRA后正式版.json"))
