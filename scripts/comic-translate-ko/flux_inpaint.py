"""FLUX.2-klein 4B(GGUF Q4_K_M) 확산 인페인트. BallonsTranslator의 flux2-klein 인페인터를 떼어 왔다(bt_vendor/flux_inpaint_pipeline.py).
전용 가상환경에서만 돈다(diffusers·gguf·accelerate. 시스템 파이썬의 torch를 빌려 씀):
  ~/.cache/comic-translate-ko/flux-venv/Scripts/python.exe flux_inpaint.py IMG MASK OUT [--maxres 1024] [--steps 8] [--pad 160]
IMG RGB, MASK 0/255(흰 곳을 채움). 마스크 둘레 pad px를 잘라 긴 변 maxres 이하로 줄여 돌리고, 마스크 자리에만 붙인다.
여러 쌍을 한 번에: --batch LIST.txt (줄마다 "IMG MASK OUT"), 모델을 한 번만 올린다.
"""
import os, sys, argparse, time
import numpy as np
import cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MD = os.environ.get("CTK_FLUX_DIR", os.path.join(os.path.expanduser("~"), "Downloads", "번역 관련", "Ballonstranslator_win_minium", "data", "models"))
_pipe = None; _emb = None


def load(device="cuda"):
    global _pipe, _emb
    if _pipe is None:
        import torch
        sys.path.insert(0, os.path.join(HERE, "bt_vendor"))
        from flux_inpaint_pipeline import Flux2KleinInpaintPipeline, Flux2Transformer2DModel, AutoencoderKLFlux2
        from safetensors.torch import load_file
        from diffusers import GGUFQuantizationConfig
        tr = Flux2Transformer2DModel.from_single_file(os.path.join(MD, "flux-2-klein-4b-Q4_K_M.gguf"),
                                                      quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
                                                      torch_dtype=torch.bfloat16, config=os.path.join(MD, "flux-2-klein-4b", "transformer", "config.json"))
        _emb = load_file(os.path.join(MD, "flux2_inpaint_prompt.safetensors"))["prompt_embeds"].to(dtype=torch.bfloat16, device=device)
        vae = AutoencoderKLFlux2.from_pretrained(os.path.join(MD, "flux-2-vae")).to(device=device, dtype=torch.bfloat16)
        _pipe = Flux2KleinInpaintPipeline.from_pretrained(os.path.join(MD, "flux-2-klein-4b"), text_encoder=None, tokenizer=None,
                                                          vae=vae, transformer=tr, local_files_only=True).to(device=device)
    return _pipe


def _rs(a, size):
    h, w = a.shape[:2]; th, tw = size
    return a.copy() if (h, w) == (th, tw) else cv2.resize(a, (tw, th), interpolation=cv2.INTER_AREA if th * tw < h * w else cv2.INTER_LINEAR)


def color_match(c, ri, m, ring=(6, 40), sigma=50):
    """확산 결과(ri)를 원본(c)에 맞춘다: 마스크 둘레 고리에서 (원본 - 결과) 차이를 재서, 부드러운 차이 지도로 마스크 안에 더한다.
    flux는 VAE를 거치며 바탕색이 조금 바뀌어, 마스크 자리만 원본과 색이 달라 '유령 글자'가 보였다(11 연필 메모, 2026-11-18)."""
    mm = m > 127
    e = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    rg = (cv2.dilate(mm.astype(np.uint8), e(ring[1])) > 0) & ~(cv2.dilate(mm.astype(np.uint8), e(ring[0])) > 0)
    if rg.sum() < 50:
        return ri
    d = (c.astype(np.float32) - ri.astype(np.float32)) * rg[..., None]
    w = cv2.GaussianBlur(rg.astype(np.float32), (0, 0), sigma)
    f = np.stack([cv2.GaussianBlur(d[..., k], (0, 0), sigma) for k in range(3)], -1)
    g = d[rg].mean(0)                                     # 고리에서 먼 곳은 전체 평균으로
    a = np.clip(w / .05, 0, 1)[..., None]
    f = np.where(w[..., None] > 1e-4, f / np.maximum(w, 1e-4)[..., None], g) * a + g * (1 - a)
    return np.clip(ri.astype(np.float32) + f, 0, 255).astype(np.uint8)


def inpaint(img, mask, maxres=1024, steps=8, pad=160, match=True, seed=0):
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return img.copy()
    IH, IW = img.shape[:2]
    y0, y1, x0, x1 = max(0, ys.min() - pad), min(IH, ys.max() + pad), max(0, xs.min() - pad), min(IW, xs.max() + pad)
    c, m = img[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    h, w = c.shape[:2]; r = min(1, maxres / max(h, w))
    th, tw = max(16, int(round(h * r / 16)) * 16), max(16, int(round(w * r / 16)) * 16)
    ci, mi = _rs(c, (th, tw)), _rs(m, (th, tw))
    mi = cv2.dilate((mi > 127).astype(np.uint8) * 255, np.ones((3, 3), np.uint8))      # 줄이며 가장자리가 새지 않게
    p = load()
    import torch
    gen = torch.Generator(device=p.device).manual_seed(seed)        # 시드 고정: 안 하면 돌릴 때마다 없던 꼬리 등을 새로 지어냈다(09)
    out = p(image=ci, mask=mi, prompt_embeds=_emb, height=th, width=tw, num_inference_steps=steps, generator=gen,
            guidance_scale=1, return_dict=False, output_type="numpy")
    ri = np.round(np.asarray(out[0]).reshape(th, tw, 3) * 255).clip(0, 255).astype(np.uint8)      # (1,h,w,3) 또는 (h,w,3)
    ri = _rs(ri, (h, w))
    if match:
        ri = color_match(c, ri, m)
    res = img.copy(); sel = m > 127
    res[y0:y1, x0:x1][sel] = ri[sel]
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("img", nargs="?"); ap.add_argument("mask", nargs="?"); ap.add_argument("out", nargs="?")
    ap.add_argument("--maxres", type=int, default=1024); ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--pad", type=int, default=160); ap.add_argument("--batch")
    ap.add_argument("--no-match", action="store_true", help="둘레 색 맞추기를 끈다")
    a = ap.parse_args()
    jobs = [l.split("\t") for l in open(a.batch, encoding="utf-8").read().splitlines() if l.strip()] if a.batch else [(a.img, a.mask, a.out)]
    t = time.time(); load(); print(f"[flux] 모델 올림 {time.time() - t:.1f}s", flush=True)
    for ip, mp, op in jobs:
        im = np.array(Image.open(ip).convert("RGB")); mk = np.array(Image.open(mp).convert("L"))
        t = time.time(); r = inpaint(im, mk, a.maxres, a.steps, a.pad, match=not a.no_match)
        Image.fromarray(r).save(op); print(f"[flux] {os.path.basename(op)} {time.time() - t:.1f}s", flush=True)
