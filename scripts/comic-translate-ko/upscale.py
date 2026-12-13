"""Real-ESRGAN(anime 6B) 4x 업스케일 후 목표 배율로 Lanczos 축소.

usage: python upscale.py MODEL.pth IN.jpg OUT.png [--scale 2]
"""
import argparse, sys
import numpy as np
import torch
from PIL import Image
from spandrel import ModelLoader

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--scale", type=float, default=2.0)
ap.add_argument("--tile", type=int, default=256, help="타일 경계가 바뀌면 결과도 미세하게 바뀌므로 CPU·GPU 모두 256 유지")
ap.add_argument("--cpu", action="store_true", help="GPU가 있어도 CPU로")
a = ap.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
torch.set_num_threads(max(1, torch.get_num_threads()))
m = ModelLoader().load_from_file(a.model).eval().to(dev)  # fp32 유지(half는 결과가 미세하게 달라짐)
s = m.scale
img = Image.open(a.src).convert("RGB")
x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.).permute(2, 0, 1)[None]
_, _, H, W = x.shape
out = torch.zeros(1, 3, H * s, W * s)
pad, t = 16, a.tile
print("device", dev, "tile", t, file=sys.stderr)
with torch.inference_mode():
    for y0 in range(0, H, t):
        for x0 in range(0, W, t):
            y1, x1 = min(y0 + t, H), min(x0 + t, W)
            py0, px0 = max(0, y0 - pad), max(0, x0 - pad)
            py1, px1 = min(H, y1 + pad), min(W, x1 + pad)
            r = m(x[:, :, py0:py1, px0:px1].to(dev)).cpu()
            out[:, :, y0*s:y1*s, x0*s:x1*s] = r[:, :, (y0-py0)*s:(y0-py0+y1-y0)*s, (x0-px0)*s:(x0-px0+x1-x0)*s]
            print(f"\r{y0}/{H}", end="", file=sys.stderr)
arr = (out[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255 + .5).astype(np.uint8)
# anime_6B는 연회색 단색 바탕(≈238)을 흰색(254)으로 날린다(마도카 팬 만화 칸 바탕, 2026-11-23).
# 원본을 그냥 키운 값이 고른 연회색(200~247, 무채색)이고 ESRGAN이 거의 흰색으로 바꾼 픽셀만 원본 톤으로 되돌린다.
# 선 둘레는 원본 값이 200 아래이거나 고르지 않아 건드리지 않는다. 끄기: 환경변수 CTK_KEEP_TONE=0
import os
if os.environ.get("CTK_KEEP_TONE", "1") != "0":
    import cv2
    bic = np.asarray(img.resize((W * s, H * s), Image.BICUBIC), dtype=np.int16)
    g = bic.mean(2)
    k = np.ones((2 * s + 1, 2 * s + 1), np.uint8)
    flat = (cv2.dilate(g.astype(np.uint8), k).astype(np.int16) - cv2.erode(g.astype(np.uint8), k)) < 12
    tone = (bic.min(2) >= 200) & (bic.max(2) <= 247) & (bic.max(2) - bic.min(2) < 10) & flat & (arr.min(2) >= 243)
    if tone.mean() > 0.01:   # 쪽의 1% 넘게 날아갔을 때만(흰 종이의 JPEG 얼룩 몇 점은 그대로)
        arr[tone] = bic[tone].astype(np.uint8)
        # 선 둘레(원본을 키운 값이 흐려 고르지 않은 띠)는 이웃 회색 값으로: 안 채우면 선마다 흰 띠가 남았다
        tv = np.where(tone, g, 0).astype(np.uint8)
        tvd = cv2.dilate(tv, np.ones((12 * s + 1, 12 * s + 1), np.uint8))
        rim = (tvd > 0) & ~tone & (arr.min(2) >= 243) & (bic.max(2) <= 247) & (bic.min(2) >= 150) & (bic.max(2) - bic.min(2) < 10)
        arr[rim] = tvd[rim][:, None]
        print(f"\n[tone] 업스케일이 날린 연회색 바탕 {tone.mean():.1%}를 원본 톤으로 되돌렸다", file=sys.stderr)
res = Image.fromarray(arr)
if a.scale != s:
    res = res.resize((round(W * a.scale), round(H * a.scale)), Image.LANCZOS)
res.save(a.dst)
print("\nsaved", a.dst, res.size, file=sys.stderr)
