"""좌표 재기 한 번에: 3배 눈금 크롭 + 어두운 덩어리 bbox 목록.

  python -I locate.py WORK 쪽 x0 y0 x1 y1 [--src out|orig] [--thr 450]
  좌표는 출력 좌표(_up4.png px). 결과: WORK/review/crops/<쪽>_loc_<x0>_<y0>.png 와 표준 출력 bbox 목록
  (rect 가장자리에 닿는 덩어리는 '가장자리'로 표시: 지나가는 선·인물이라 hk.inside가 빼는 것)
겐지로 2편(2026-11-16)에서 크롭·눈금·덩어리 뽑기를 따로 15번쯤 부른 것을 한 번으로 줄이려고 만들었다.
"""
import argparse, os, sys, numpy as np, cv2
from PIL import Image, ImageDraw
try: sys.stdout.reconfigure(encoding="utf-8")   # Windows 기본 cp949면 Git Bash 등에서 한글이 깨졌다
except Exception: pass
ap = argparse.ArgumentParser(); ap.add_argument("work"); ap.add_argument("p")
ap.add_argument("box", nargs=4, type=int); ap.add_argument("--src", default="orig"); ap.add_argument("--thr", type=int, default=450)
a = ap.parse_args(); x0, y0, x1, y1 = a.box
src = os.path.join(a.work, a.p + "_up4.png") if a.src == "orig" else os.path.join(a.work, "out", a.p + ".png")
im = Image.open(src).convert("RGB"); o = np.array(im)
m = (o[y0:y1, x0:x1].astype(int).sum(2) < a.thr).astype(np.uint8)
n, l, st, _ = cv2.connectedComponentsWithStats(m)
W, H = x1 - x0, y1 - y0
rows = []
for i in range(1, n):
    bx, by, bw, bh, ar = map(int, st[i])
    if ar < 15: continue
    edge = bx == 0 or by == 0 or bx + bw >= W or by + bh >= H
    rows.append((by, bx, f"[{bx+x0},{by+y0},{bx+bw+x0},{by+bh+y0}] 넓이 {ar}" + (" 가장자리" if edge else "")))
for r in sorted(rows)[:60]: print(r[2])
k = 3; c = im.crop((x0, y0, x1, y1)); c = c.resize((c.width * k, c.height * k), Image.NEAREST); d = ImageDraw.Draw(c)
for x in range((x0 // 10 + 1) * 10, x1, 10):
    d.line([((x - x0) * k, 0), ((x - x0) * k, c.height)], fill=(255, 0, 0) if x % 50 == 0 else (255, 205, 205))
    if x % 50 == 0: d.text(((x - x0) * k + 2, 2), str(x), fill=(255, 0, 0))
for y in range((y0 // 10 + 1) * 10, y1, 10):
    d.line([(0, (y - y0) * k), (c.width, (y - y0) * k)], fill=(0, 0, 255) if y % 50 == 0 else (205, 205, 255))
    if y % 50 == 0: d.text((2, (y - y0) * k + 2), str(y), fill=(0, 0, 255))
od = os.path.join(a.work, "review", "crops"); os.makedirs(od, exist_ok=True)
out = os.path.join(od, f"{a.p}_loc_{x0}_{y0}.png"); c.save(out); print("눈금 크롭:", out)
