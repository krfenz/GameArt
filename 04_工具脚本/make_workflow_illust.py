"""生成立绘专用 ComfyUI 工作流（UI 格式）。
链路：底模 → 提示词 → 512x768 初采 → Latent 放大到 768x1152 → 二次采样(denoise .5) → 保存
这是 SD1.5 出竖版立绘最稳的做法：一次直出 768x1152 容易出双头/断肢。
"""
import json, os

OUT = r"C:\Users\33130\DoubaoWork\chats\2026-12-10\new-chat\comfy_tools"

POS = ("masterpiece, best quality, highly detailed, 1girl, solo, full body standing, "
       "looking at viewer, calm expression, japanese anime game character, "
       "chestnut long hair, red hair ribbon, cream hooded long coat with red trim, "
       "dark grey high neck sweater, dark grey shorts, brown leather boots, leather waist bag, "
       "soft gradient shading, rich fabric folds, detailed hair strands, clean lineart, "
       "plain light beige background, warm and cool color contrast")
NEG = ("embedding:EasyNegativeV2, lowres, bad anatomy, bad hands, extra fingers, fewer fingers, "
       "missing limbs, extra limbs, mutated hands, poorly drawn face, deformed, blurry, "
       "pixel art, 3d render, photorealistic, multiple girls, cropped, out of frame, "
       "text, watermark, signature, worst quality, low quality")

CKPT = "Counterfeit-V3.0_fix_fp16.safetensors"


class WF:
    def __init__(self):
        self.nodes, self.links, self.nid, self.lid = [], [], 0, 0

    def node(self, type_, pos, size, inputs, outputs, widgets, title=None, mode=0):
        self.nid += 1
        n = {"id": self.nid, "type": type_, "pos": pos,
             "size": {"0": size[0], "1": size[1]}, "flags": {}, "order": self.nid - 1,
             "mode": mode, "inputs": [], "outputs": [],
             "properties": {"Node name for S&R": type_}, "widgets_values": widgets}
        if title:
            n["title"] = title
        for nm, tp in inputs:
            n["inputs"].append({"name": nm, "type": tp, "link": None})
        for i, (nm, tp) in enumerate(outputs):
            n["outputs"].append({"name": nm, "type": tp, "links": [], "slot_index": i})
        self.nodes.append(n)
        return n

    def link(self, a, aslot, b, bslot):
        self.lid += 1
        tp = a["outputs"][aslot]["type"]
        a["outputs"][aslot]["links"].append(self.lid)
        b["inputs"][bslot]["link"] = self.lid
        self.links.append([self.lid, a["id"], aslot, b["id"], bslot, tp])

    def dump(self, path):
        d = {"last_node_id": self.nid, "last_link_id": self.lid, "nodes": self.nodes,
             "links": self.links, "groups": [], "config": {}, "extra": {}, "version": 0.4}
        for n in d["nodes"]:
            for o in n["outputs"]:
                if not o["links"]:
                    del o["links"]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
        print("写出:", path)


w = WF()
ck = w.node("CheckpointLoaderSimple", [60, 200], [320, 100], [],
            [("MODEL", "MODEL"), ("CLIP", "CLIP"), ("VAE", "VAE")],
            [CKPT], title="① 底模 Counterfeit V3（动漫立绘）")

pos = w.node("CLIPTextEncode", [60, 380], [460, 260], [("clip", "CLIP")],
             [("CONDITIONING", "CONDITIONING")], [POS], title="② 正向词（改这里）")
neg = w.node("CLIPTextEncode", [60, 690], [460, 240], [("clip", "CLIP")],
             [("CONDITIONING", "CONDITIONING")], [NEG], title="③ 负向词（含 EasyNegative）")
w.link(ck, 1, pos, 0)
w.link(ck, 1, neg, 0)

lat = w.node("EmptyLatentImage", [60, 970], [320, 110], [], [("LATENT", "LATENT")],
             [512, 768, 1], title="④ 初采画布 512×768（SD1.5 安全区）")

ks1 = w.node("KSampler", [620, 380], [320, 270],
             [("model", "MODEL"), ("positive", "CONDITIONING"),
              ("negative", "CONDITIONING"), ("latent_image", "LATENT")],
             [("LATENT", "LATENT")],
             [20241210, "randomize", 28, 7.0, "dpmpp_2m", "karras", 1.0],
             title="⑤ 初采（28步 / cfg7 / dpmpp_2m）")
w.link(ck, 0, ks1, 0)
w.link(pos, 0, ks1, 1)
w.link(neg, 0, ks1, 2)
w.link(lat, 0, ks1, 3)

up = w.node("LatentUpscale", [620, 700], [320, 130], [("samples", "LATENT")],
            [("LATENT", "LATENT")],
            ["nearest-exact", 768, 1152, "disabled"],
            title="⑥ Latent 放大到 768×1152")
w.link(ks1, 0, up, 0)

ks2 = w.node("KSampler", [1020, 380], [320, 270],
             [("model", "MODEL"), ("positive", "CONDITIONING"),
              ("negative", "CONDITIONING"), ("latent_image", "LATENT")],
             [("LATENT", "LATENT")],
             [20241210, "fixed", 20, 7.0, "dpmpp_2m", "karras", 0.5],
             title="⑦ 二次采样（denoise 0.5 补细节）")
w.link(ck, 0, ks2, 0)
w.link(pos, 0, ks2, 1)
w.link(neg, 0, ks2, 2)
w.link(up, 0, ks2, 3)

vd = w.node("VAEDecode", [1400, 380], [220, 50], [("samples", "LATENT"), ("vae", "VAE")],
            [("IMAGE", "IMAGE")], [], title="⑧ 解码")
w.link(ks2, 0, vd, 0)
w.link(ck, 2, vd, 1)

sv = w.node("SaveImage", [1400, 500], [420, 500], [("images", "IMAGE")], [],
            ["illust"], title="⑨ 保存立绘")
w.link(vd, 0, sv, 0)

w.dump(os.path.join(OUT, "立绘_工作流_动漫日系.json"))
