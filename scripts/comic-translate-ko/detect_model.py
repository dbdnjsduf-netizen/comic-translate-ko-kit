"""말풍선 + 글자 검출(모델 방식). detect.py 와 같은 형식(det.json / det.npz / annot.png)을 만든다.

comic-translate 의 RT-DETR-v2 검출기(ogkalu/comic-text-and-bubble-detector, Apache-2.0)로
풍선 상자·풍선 안 글자 상자·풍선 밖 글자 상자를 찾고, 상자 안에서만 픽셀 단위로 처리한다.
- 풍선 내부: 풍선 상자 안에서 바탕색과 이어진 가장 큰 영역(+그 안의 구멍)
- 글자 마스크: 글자 상자(조금 넓힘) 안에서 바탕색과 차이 나는 픽셀 전부(회색 글씨·점·따옴표 포함)
- 풍선 밖 글자(text_free): 상자를 풍선처럼 쓰고, 기울어진 글은 각도(angle)를 기록
렌더러는 det.json 의 "mode": "model" 을 보고 글자 마스크만 지운다(풍선 전체를 칠하지 않음).

usage: python detect_model.py IMG.png OUT_PREFIX [--thr 0.3] [--models DIR]
"""
import argparse, json, os
import cv2
import numpy as np

def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
def imwrite(p, im):
    cv2.imencode(os.path.splitext(p)[1] or ".png", im)[1].tofile(p)

ap = argparse.ArgumentParser()
ap.add_argument("img"); ap.add_argument("out")
ap.add_argument("--thr", type=float, default=0.3)
ap.add_argument("--models", default=os.path.join(os.path.expanduser("~"), ".cache", "comic-translate-ko", "models"))
ap.add_argument("--ink", type=int, default=40, help="바탕색과 이만큼(채널 최대차) 다르면 글자 픽셀")
a = ap.parse_args()

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection
M = os.path.join(a.models, "ctbd")
proc = AutoImageProcessor.from_pretrained(M)
model = AutoModelForObjectDetection.from_pretrained(M).eval()

img = imread(a.img)
H, W = img.shape[:2]
pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
with torch.inference_mode():
    out = model(**proc(images=pil, return_tensors="pt"))
res = proc.post_process_object_detection(out, threshold=a.thr, target_sizes=[(H, W)])[0]
dets = []
for s, l, b in zip(res["scores"].tolist(), res["labels"].tolist(), res["boxes"].tolist()):
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 > 3 and y1 - y0 > 3:
        dets.append((int(l), float(s), [x0, y0, x1, y1]))

# 겹치는 같은 종류 상자 정리(NMS 비슷하게: 큰 쪽 우선, 70% 이상 겹치면 버림)
def inter(p, q):
    return max(0, min(p[2], q[2]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[1], q[1]))
def area(p):
    return (p[2] - p[0]) * (p[3] - p[1])
keep = []
for d in sorted(dets, key=lambda d: -d[1]):
    if all(not (k[0] == d[0] or {k[0], d[0]} == {1, 2}) or inter(k[2], d[2]) < 0.7 * min(area(k[2]), area(d[2])) for k in keep):
        keep.append(d)
bubbles_b = [[max(0, d[2][0] - 8), max(0, d[2][1] - 8), min(W, d[2][2] + 8), min(H, d[2][3] + 8)]
             for d in keep if d[0] == 0]   # 모델 상자가 풍선 가장자리를 살짝 자를 때가 있어 넓힌다
texts = [(d[0], d[2]) for d in keep if d[0] in (1, 2)]

def mode_color(pix):
    """가장 흔한 색(8단계 양자화 후 최빈값 칸의 중앙값)."""
    q = (pix // 32).astype(np.int32)
    key = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
    k = np.bincount(key).argmax()
    return np.median(pix[key == k], 0)

bubble_map = np.zeros((H, W), np.int16)
block_map = np.zeros((H, W), np.int16)
bubbles, blocks = [], []

def bubble_interior(box, text_boxes):
    """풍선 상자 안에서 바탕색과 이어진 영역(글자 상자 주변을 가장 많이 덮는 연결 성분) + 그 안의 구멍."""
    x0, y0, x1, y1 = box
    sub = img[y0:y1, x0:x1]
    tm = np.zeros(sub.shape[:2], bool)
    for t in text_boxes:
        tm[max(0, t[1] - y0):max(0, t[3] - y0), max(0, t[0] - x0):max(0, t[2] - x0)] = True
    pix = sub[tm] if tm.sum() > 50 else sub.reshape(-1, 3)   # 글자 상자 안은 획이 가늘어 바탕색이 최빈값
    bg = mode_color(pix.reshape(-1, 3))
    dif = np.abs(sub.astype(np.int16) - bg.astype(np.int16)).max(2)
    light = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) >= 150
    near = ((dif < 30) | (light & (dif < 140))).astype(np.uint8)   # 그라데이션 풍선(밝은 쪽으로 색이 변함)도 한 영역으로
    n, lab = cv2.connectedComponents(near, connectivity=4)
    if n < 2:
        return None, bg
    score = np.bincount(lab[cv2.dilate(tm.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0], minlength=n)
    score[0] = 0
    k = int(score.argmax()) if score.max() > 0 else 1 + int(np.bincount(lab.ravel())[1:].argmax())
    comp = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    return filled.astype(bool), bg

def ink_in(box, bg, allowed=None, pad=3):
    """상자(조금 넓힘) 안에서 바탕색과 다른 픽셀."""
    x0, y0, x1, y1 = box
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    m = np.zeros((H, W), bool)
    sub_ = img[y0:y1, x0:x1]
    d0 = np.abs(sub_.astype(np.int16) - np.asarray(bg, np.int16)).max(2) >= a.ink
    d = d0 & (np.abs(sub_.astype(np.int16) - cv2.medianBlur(sub_, 21).astype(np.int16)).max(2) >= a.ink * 0.6)   # 그라데이션 바탕 제외
    # 굵은 글자는 획 속의 국소 대비가 없어 위 조건에서 빠진다(큰 글자가 안 지워지던 원인).
    # 가장자리가 잡힌 덩어리 중 색이 고르고 상자보다 작은 것은 속까지 글자로 본다(바탕 그라데이션·그림 덩어리 제외)
    n0_, lab0_ = cv2.connectedComponents(d0.astype(np.uint8), connectivity=8)
    if n0_ > 1 and d.any():
        area0_ = np.bincount(lab0_.ravel(), minlength=n0_)
        gray0_ = cv2.cvtColor(sub_, cv2.COLOR_BGR2GRAY)
        fill0_ = np.zeros(n0_, bool)
        for i_ in np.unique(lab0_[d]):
            if i_ and area0_[i_] <= .65 * d0.size and np.std(gray0_[lab0_ == i_]) < 42:
                fill0_[i_] = True
        d |= fill0_[lab0_]
    m[y0:y1, x0:x1] = d
    if allowed is not None:
        m &= allowed
    # 상자 밖으로 크게 삐져나가는 획(제목 글자·그림 선)은 글자가 아니다: 상자를 넓힌 영역에서 연결 성분을 보고 버린다
    X0, Y0, X1, Y1 = max(0, x0 - 30), max(0, y0 - 30), min(W, x1 + 30), min(H, y1 + 30)
    s2_ = img[Y0:Y1, X0:X1]
    big = np.abs(s2_.astype(np.int16) - np.asarray(bg, np.int16)).max(2) >= a.ink
    big &= np.abs(s2_.astype(np.int16) - cv2.medianBlur(s2_, 21).astype(np.int16)).max(2) >= a.ink * 0.6
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(big.astype(np.uint8), connectivity=8)
    bad = np.zeros(n_, bool)
    for j in range(1, n_):
        bx, by, bw_, bh_ = st_[j, :4]
        out_ = max(0, (x0 - X0) - bx) + max(0, bx + bw_ - (x1 - X0)) + max(0, (y0 - Y0) - by) + max(0, by + bh_ - (y1 - Y0))
        if out_ > 6 and bh_ > 12:   # 검은 획(풍선 테두리에 붙은 글자)은 살리고 회색 큰 글자(제목·작가명)만 버린다
            px_ = img[Y0:Y1, X0:X1][lab_ == j].astype(np.int16)
            bad[j] = np.median(px_.max(1)) > 90 and np.median(px_.max(1) - px_.min(1)) < 40   # 무채색 회색만(형광펜 등 색 영역 제외)
    m[Y0:Y1, X0:X1] &= ~bad[lab_]
    return m

def contains(bb, tb):
    cx, cy = (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2
    return bb[0] <= cx <= bb[2] and bb[1] <= cy <= bb[3]

assigned = set()
for bb in sorted(bubbles_b, key=area):          # 작은 풍선부터(겹칠 때 안쪽 풍선 우선)
    mine = [i for i, (c, tb) in enumerate(texts) if i not in assigned and contains(bb, tb)]
    if not mine:
        continue
    filled, bg = bubble_interior(bb, [texts[i][1] for i in mine])
    if filled is None:
        continue
    reg = np.zeros((H, W), bool)
    reg[bb[1]:bb[3], bb[0]:bb[2]] = filled
    # 테두리에 닿은 글자는 구멍이 아니라 테두리의 홈이 된다 -> 닫힘으로 메운 홈 중 글자 상자 안쪽만 풍선에 포함(꼬리 이음새 보호)
    closed = cv2.morphologyEx(reg.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))).astype(bool)
    tbm = np.zeros((H, W), bool)
    for i in mine:
        x0_, y0_, x1_, y1_ = texts[i][1]; tbm[max(0, y0_ - 8):y1_ + 8, max(0, x0_ - 8):x1_ + 8] = True
    reg |= closed & tbm
    bw, bh = bb[2] - bb[0], bb[3] - bb[1]
    sub_r = reg[bb[1]:bb[3], bb[0]:bb[2]]
    edge = np.concatenate([sub_r[0], sub_r[-1], sub_r[:, 0], sub_r[:, -1]]).mean()
    if edge > 0.08 or sub_r.mean() > 0.86:
        # 점선 풍선이 같은 색 바탕(페이지 여백 등)으로 새어 나감(넓힌 상자 테두리에 닿음) -> 모델 상자에 내접하는 타원으로 제한
        ell = np.zeros((H, W), np.uint8)
        cv2.ellipse(ell, (((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2), (bw - 16, bh - 16), 0), 255, -1)
        reg &= (ell > 0) | tbm
    reg &= bubble_map == 0
    if reg.sum() < 50:
        continue
    bid = len(bubbles)
    bubble_map[reg] = bid + 1
    ys, xs = np.nonzero(reg)
    bubbles.append(dict(id=bid, bbox=[int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)],
                        bg=[int(v) for v in bg[::-1]]))
    first = len(blocks)
    for i in mine:
        assigned.add(i)
        # 상자에 가깝게(점선 풍선의 점선 제외), 이어진 옆 풍선 영역에 걸친 글자도 포함
        ink = ink_in(texts[i][1], bg, reg | (bubble_map > 0), pad=3) & (block_map == 0)
        tb = texts[i][1]
        blocks.append(dict(bubble=bid, bbox=[tb[0], tb[1], tb[2] - tb[0], tb[3] - tb[1]], kind="bubble"))
        block_map[ink] = len(blocks)
    # 글자 상자가 실제 글보다 좁을 때: 풍선 안쪽(테두리에서 4px 이상)에 남은 글자 픽셀을 가장 가까운 덩어리에 붙인다
    inner = cv2.erode(reg.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    rest = inner & (np.abs(img.astype(np.int16) - np.asarray(bg, np.int16)).max(2) >= a.ink) & (block_map == 0)
    if rest.any():
        ys_, xs_ = np.nonzero(rest); Y0_, Y1_, X0_, X1_ = ys_.min(), ys_.max() + 1, xs_.min(), xs_.max() + 1
        sub_ = img[Y0_:Y1_, X0_:X1_]
        loc = np.zeros((H, W), bool)
        loc[Y0_:Y1_, X0_:X1_] = np.abs(sub_.astype(np.int16) - cv2.medianBlur(sub_, 21).astype(np.int16)).max(2) >= a.ink * 0.6
        rest &= loc
    if rest.any() and len(blocks) > first:
        ids = np.arange(first + 1, len(blocks) + 1)
        dd = np.stack([cv2.distanceTransform((block_map != k).astype(np.uint8), cv2.DIST_L2, 3)[rest] for k in ids])
        ok_ = dd.min(0) < 40
        ys_, xs_ = np.nonzero(rest)
        block_map[ys_[ok_], xs_[ok_]] = ids[dd.argmin(0)[ok_]]

for i, (c, tb) in enumerate(texts):              # 풍선 밖 글자(또는 풍선을 못 찾은 글자)
    if i in assigned:
        continue
    x0, y0, x1, y1 = tb
    p = 4
    X0, Y0, X1, Y1 = max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p)
    bg = mode_color(img[Y0:Y1, X0:X1].reshape(-1, 3))
    reg = np.zeros((H, W), bool); reg[Y0:Y1, X0:X1] = True
    reg &= bubble_map == 0
    ink = ink_in(tb, bg, reg, pad=1) & (block_map == 0)   # 풍선 밖: 상자에 딱 맞게(점선 테두리 등 보호)
    # 글자 끝이 상자를 몇 px 넘는 경우(세리프 윗부분 등): 이어진 같은 덩어리는 여유 영역까지 포함한다
    df_ = np.abs(img[Y0:Y1, X0:X1].astype(np.int16) - np.asarray(bg, np.int16)).max(2) >= a.ink
    nf_, lf_ = cv2.connectedComponents(df_.astype(np.uint8), connectivity=8)
    idf_ = np.unique(lf_[ink[Y0:Y1, X0:X1]]); idf_ = idf_[idf_ > 0]
    if len(idf_):
        ink[Y0:Y1, X0:X1] |= np.isin(lf_, idf_) & reg[Y0:Y1, X0:X1] & (block_map[Y0:Y1, X0:X1] == 0)
    if ink.sum() < 15:
        continue
    bid = len(bubbles)
    bubble_map[reg] = bid + 1
    bubbles.append(dict(id=bid, bbox=[X0, Y0, X1 - X0, Y1 - Y0], bg=[int(v) for v in bg[::-1]], free=True))
    ys, xs = np.nonzero(ink)
    # 기울기: 각도를 바꿔 가며 글줄 방향 투영 히스토그램이 가장 뾰족해지는 각도(문서 deskew 방식)
    best = (-1, 0.0)
    for ang_ in np.arange(-30, 30.01, 0.5):
        t_ = np.deg2rad(ang_)
        yp = -xs * np.sin(t_) + ys * np.cos(t_)
        hist = np.bincount(((yp - yp.min()) / 2).astype(int))
        sc = float((hist.astype(np.float64) ** 2).sum())
        if sc > best[0]:
            best = (sc, float(ang_))
    ang = best[1]; t_ = np.deg2rad(ang)
    xr = xs * np.cos(t_) + ys * np.sin(t_); yr = -xs * np.sin(t_) + ys * np.cos(t_)
    rw, rh = float(np.ptp(xr) + 1), float(np.ptp(yr) + 1)
    mx, my = (xr.max() + xr.min()) / 2, (yr.max() + yr.min()) / 2
    cx, cy = mx * np.cos(t_) - my * np.sin(t_), mx * np.sin(t_) + my * np.cos(t_)
    blk = dict(bubble=bid, bbox=[x0, y0, x1 - x0, y1 - y0], kind="free")
    # 탐색 범위 끝(±30)에 걸린 값은 못 잰 것이다. 세로쓰기 글줄(세로로 긴 상자)이 이렇게 잡혀 가로 글이 대각선으로 누웠다(6年生 142쪽)
    if 2 <= abs(ang) < 29.5 and not (y1 - y0 > 2.2 * (x1 - x0)):
        blk.update(angle=round(float(ang), 1), rect=[round(float(cx), 1), round(float(cy), 1), round(float(rw), 1), round(float(rh), 1)])
    blocks.append(blk)
    block_map[ink] = len(blocks)

# 위→아래(행 단위), 왼→오 정렬 후 재번호
order = sorted(range(len(blocks)), key=lambda k: (blocks[k]["bbox"][1] // 80, blocks[k]["bbox"][0]))
remap = np.zeros(len(blocks) + 1, np.int16)
new_blocks = []
for new, old in enumerate(order):
    b = blocks[old]; b["id"] = new; new_blocks.append(b); remap[old + 1] = new + 1
block_map = remap[block_map]
np.savez_compressed(a.out + ".det.npz", bubble=bubble_map, block=block_map)
json.dump(dict(image=a.img, size=[W, H], mode="model", bubbles=bubbles, blocks=new_blocks),
          open(a.out + ".det.json", "w", encoding="utf-8"), indent=1)

ann = img.copy()
ov = ann.copy()
ov[bubble_map > 0] = (0.6 * ov[bubble_map > 0] + 0.4 * np.array([255, 220, 120])).astype(np.uint8)
ov[block_map > 0] = (0, 0, 220)
ann = ov
for b in new_blocks:
    x, y, w, h = b["bbox"]
    col = (0, 0, 255) if b["kind"] == "bubble" else (0, 150, 0)
    cv2.rectangle(ann, (x - 2, y - 2), (x + w + 2, y + h + 2), col, 2)
    p = (x - 4, y - 6)
    cv2.putText(ann, str(b["id"]), p, cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 5)
    cv2.putText(ann, str(b["id"]), p, cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2)
imwrite(a.out + ".annot.png", ann)
print(len(bubbles), "bubbles,", len(new_blocks), "text blocks (model)")
