"""표지 제목 글자 마스크 만들기.

원리: 제목 글자는 '글자색 → 흰 테두리 → 검은 테두리' 구조라서, 두꺼운 흰 테두리 연결영역의
바깥 윤곽을 채우면 글자 전체(속 구멍 포함)가 잡힌다. 안쪽에 채도 높은 색이나 진한 색이
일정 비율 이상 있어야 글자로 인정한다(배경의 흰 물체 제외).

사용:
  python -I mask.py IMG OUT_DIR --roi 0,0,460,2000 --roi 1090,0,1438,2000
         [--box 40,1460,345,1740:0,15,150,200]   # 테두리가 가장자리/회색에 잘린 글자: 박스 안 색 범위(h0,h1,smin,vmin)로 직접 잡기
         [--white-v 225 --white-s 40 --min-ring 800 --min-glyph 3000 --text-ratio 0.25 --grow 25]
출력: OUT_DIR/mask.png, OUT_DIR/maskvis.png(절반 크기 미리보기, 파란색=지울 곳)
"""
import argparse, os
import cv2, numpy as np


def load(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def board_mask(im, tol=4, min_area=5000):
    """평평한 회색(128) 가림판: 넓게 이어진 덩어리만(그림 속 우연한 회색 점 제외)."""
    g = (np.abs(im.astype(int) - 128).max(2) < tol).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(g, 8)
    return np.isin(lab, [i for i in range(1, n) if st[i, 4] >= min_area])


def save(p, img):
    cv2.imencode(os.path.splitext(p)[1], img)[1].tofile(p)


ap = argparse.ArgumentParser()
ap.add_argument("img"); ap.add_argument("out")
ap.add_argument("--roi", action="append", default=[], help="x0,y0,x1,y1 (없으면 전체)")
ap.add_argument("--box", action="append", default=[], help="x0,y0,x1,y1:h0,h1,smin,vmin")
ap.add_argument("--white-v", type=int, default=225)
ap.add_argument("--white-s", type=int, default=40)
ap.add_argument("--min-ring", type=int, default=800)
ap.add_argument("--min-glyph", type=int, default=3000)
ap.add_argument("--text-ratio", type=float, default=0.25)
ap.add_argument("--grow", type=int, default=25, help="검은 바깥 테두리까지 덮도록 넓히는 커널 지름")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

im = load(a.img); H, W = im.shape[:2]
hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
flat_gray = board_mask(im, 6)
white = ((hsv[..., 2] > a.white_v) & (hsv[..., 1] < a.white_s)).astype(np.uint8)
roi = np.zeros((H, W), np.uint8)
for r in a.roi:
    x0, y0, x1, y1 = map(int, r.split(",")); roi[y0:y1, x0:x1] = 1
if not a.roi:
    roi[:] = 1
white &= roi

n, lab, st, _ = cv2.connectedComponentsWithStats(white, 8)
keep = np.isin(lab, [i for i in range(1, n) if st[i, 4] > a.min_ring]).astype(np.uint8)
cnts, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
textish = (hsv[..., 1] > 90) | (hsv[..., 2] < 90)
fill = np.zeros((H, W), np.uint8)
for c in cnts:
    if cv2.contourArea(c) <= a.min_glyph:
        continue
    t = np.zeros_like(fill); cv2.drawContours(t, [c], -1, 1, -1)
    ratio = textish[t > 0].mean()
    x, y, w, h = cv2.boundingRect(c)
    print(f"glyph? bbox=[{x},{y},{w},{h}] text_ratio={ratio:.2f} {'O' if ratio > a.text_ratio else 'x'}")
    if ratio > a.text_ratio:
        fill |= t

for b in a.box:
    rect, rng = b.split(":")
    x0, y0, x1, y1 = map(int, rect.split(",")); h0, h1, smin, vmin = map(int, rng.split(","))
    sub = hsv[y0:y1, x0:x1]
    col = ((sub[..., 0] >= h0) & (sub[..., 0] <= h1) & (sub[..., 1] >= smin) & (sub[..., 2] >= vmin)).astype(np.uint8)
    col = cv2.morphologyEx(col, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    fill[y0:y1, x0:x1] |= col

save(os.path.join(a.out, "mask_core.png"), fill * 255)   # 흰 테두리 바깥선까지(deglow.py용)
m = cv2.dilate(fill, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (a.grow, a.grow)))
m[flat_gray] = 0
save(os.path.join(a.out, "mask.png"), m * 255)
vis = im.copy(); sel = m > 0
vis[sel] = (vis[sel] * 0.4 + np.array([255, 0, 0]) * 0.6).astype(np.uint8)
save(os.path.join(a.out, "maskvis.png"), cv2.resize(vis, (W // 2, H // 2)))
print("mask pixels:", int(sel.sum()))
