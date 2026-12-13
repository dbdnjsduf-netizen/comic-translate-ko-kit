"""큰 제목 글자 자리를 LaMa로 복원.

큰 구멍은 원본 해상도로 돌리면 회색 얼룩이 된다. 축소(기본 0.4)해서 돌리고 키워서 마스크 자리에만 붙인다.
평평한 회색(128) 가림 영역이 있으면 LaMa가 그 회색을 끌어와 칠하므로, 회색도 마스크에 넣어
'모르는 곳'으로 취급하게 하고 결과는 글자 자리에만 쓴다(회색은 그대로 남는다).

사용: python -I inpaint.py IMG MASK OUT.png [--scale 0.4] [--no-gray]
"""
import argparse, os
import cv2, numpy as np, torch
from spandrel import ModelLoader


def board_mask(im, tol=4, min_area=5000):
    """평평한 회색(128) 가림판: 넓게 이어진 덩어리만(그림 속 우연한 회색 점 제외)."""
    g = (np.abs(im.astype(int) - 128).max(2) < tol).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(g, 8)
    return np.isin(lab, [i for i in range(1, n) if st[i, 4] >= min_area])


def load(p, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(p, np.uint8), flag)


ap = argparse.ArgumentParser()
ap.add_argument("img"); ap.add_argument("mask"); ap.add_argument("out")
ap.add_argument("--scale", type=float, default=0.4)
ap.add_argument("--no-gray", action="store_true", help="회색 가림 영역을 마스크에 넣지 않음")
ap.add_argument("--model", default=os.path.expanduser("~/.cache/comic-translate-ko/models/big-lama.pt"))
a = ap.parse_args()

im = load(a.img); m0 = load(a.mask, cv2.IMREAD_GRAYSCALE)
m = m0.copy()
gray = board_mask(im).astype(np.uint8) * 255
if not a.no_gray:
    m = np.maximum(m, cv2.dilate(gray, np.ones((5, 5), np.uint8)))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ModelLoader().load_from_file(a.model).eval().to(dev)
H, W = im.shape[:2]
h, w = max(8, int(H * a.scale) // 8 * 8), max(8, int(W * a.scale) // 8 * 8)
s = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
ms = cv2.dilate(cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8))
t = torch.from_numpy(s[..., ::-1].copy()).permute(2, 0, 1)[None].float().div(255).to(dev)
mt = torch.from_numpy((ms > 127).astype(np.float32))[None, None].to(dev)
with torch.no_grad():
    out = model(t, mt)
o = (out[0].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)[..., ::-1]
o = cv2.resize(o, (W, H), interpolation=cv2.INTER_CUBIC)
res = im.copy(); res[m0 > 127] = o[m0 > 127]
if not a.no_gray:
    # 회색판에 바로 붙은 복원 픽셀은 흰 점선 자국이 남기 쉽다 -> 회색을 3px 넓혀 덮는다
    seam = (cv2.dilate(gray, np.ones((7, 7), np.uint8)) > 0) & (m0 > 127)
    res[seam] = 128
cv2.imencode(os.path.splitext(a.out)[1], res)[1].tofile(a.out)
small = os.path.splitext(a.out)[0] + "_s.png"
cv2.imencode(".png", cv2.resize(res, (W // 2, H // 2)))[1].tofile(small)
print("saved", a.out, small)
