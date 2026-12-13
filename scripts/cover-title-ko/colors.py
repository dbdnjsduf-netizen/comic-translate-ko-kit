"""글자 채움색 측정: 박스 안 채도·밝기 높은 픽셀의 중앙값, 최빈값, 어두운/밝은 쪽 값.

사용: python -I colors.py IMG 이름=x0,y0,x1,y1 [이름=...] [--smin 100 --vmin 120]
검은 작은 글자는 --smin 0 --vmax 90 처럼 쓴다.
"""
import argparse, sys
import cv2, numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("img"); ap.add_argument("boxes", nargs="+")
ap.add_argument("--smin", type=int, default=100); ap.add_argument("--vmin", type=int, default=120)
ap.add_argument("--vmax", type=int, default=255)
a = ap.parse_args()
bgr = cv2.imdecode(np.fromfile(a.img, np.uint8), cv2.IMREAD_COLOR)
rgb = bgr[..., ::-1]; hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
for b in a.boxes:
    name, r = b.split("=")
    x0, y0, x1, y1 = map(int, r.split(","))
    px = rgb[y0:y1, x0:x1].reshape(-1, 3); h = hsv[y0:y1, x0:x1].reshape(-1, 3)
    sel = px[(h[:, 1] >= a.smin) & (h[:, 2] >= a.vmin) & (h[:, 2] <= a.vmax)]
    if not len(sel):
        print(name, "없음"); continue
    v, c = np.unique(sel, axis=0, return_counts=True)
    s = sel.astype(int).sum(1); q = np.percentile(s, [15, 85])
    print(f"{name}: median={tuple(np.median(sel, 0).astype(int))} mode={tuple(v[np.argmax(c)])} "
          f"dark={tuple(np.median(sel[s <= q[0]], 0).astype(int))} light={tuple(np.median(sel[s >= q[1]], 0).astype(int))}")
