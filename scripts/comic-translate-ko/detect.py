"""말풍선 + 글자 덩어리(text block) 자동 검출.

1) 흰색 연결영역 중 내부에 어두운 '구멍'(글자)이 있는 것을 말풍선으로 잡는다.
2) 구멍을 팽창시켜 글자 덩어리로 묶는다. 붙어 있는 말풍선(연결 풍선)도 덩어리별로 나뉜다.
3) 번역은 덩어리(block) 단위로 넣는다. 번호 매긴 미리보기 이미지를 보고 JSON을 작성.

usage: python detect.py IMG.png OUT_PREFIX [--white 215] [--min-area 400] [--join 19]
  -> OUT_PREFIX.det.json, OUT_PREFIX.det.npz(마스크), OUT_PREFIX.annot.png
"""
import argparse, json, os
import cv2
import numpy as np

def imread(p):  # cv2.imread 는 Windows 한글 경로를 못 연다
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
def imwrite(p, im):
    cv2.imencode(os.path.splitext(p)[1] or ".png", im)[1].tofile(p)

ap = argparse.ArgumentParser()
ap.add_argument("img"); ap.add_argument("out")
ap.add_argument("--white", type=int, default=215)
ap.add_argument("--min-area", type=int, default=400)
ap.add_argument("--join", type=int, default=19, help="글자→덩어리 묶기 팽창 크기(px, 2배 업스케일 기준)")
ap.add_argument("--color", action="store_true", help="색 말풍선·내레이션 상자·페이지 여백에 걸친 점선 풍선까지 찾는다")
a = ap.parse_args()

img = imread(a.img)
H, W = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
val = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]

bubble_map = np.zeros((H, W), np.int16)   # 말풍선 내부(흰 영역+글자) = bubble id+1
block_map = np.zeros((H, W), np.int16)    # 글자 덩어리 픽셀 = block id+1
bubbles, blocks = [], []
kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (a.join, a.join))

def text_holes(holes, ox, oy, cap):
    """구멍 중 글자처럼 작고 어두운 것만 남긴다(캐릭터·소품은 색이 칠해져 있어 어두운 비율이 낮다).
    반환: (확실한 글자, 글자일 수도 있는 작은 구멍 전체, 큰 구멍=그림)"""
    m, gl, gs, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
    keep = np.zeros_like(holes); weak = np.zeros_like(holes); big = np.zeros_like(holes)
    for j in range(1, m):
        x, y, w, h, ar = gs[j]
        sub = gl[y:y + h, x:x + w] == j
        if ar > cap:
            big[y:y + h, x:x + w][sub] = 1
            continue
        dk = (val[oy + y:oy + y + h, ox + x:ox + x + w][sub] < 120).mean()
        if dk >= 0.12:
            weak[y:y + h, x:x + w][sub] = 1
        if dk >= 0.35 and ar >= 3:
            keep[y:y + h, x:x + w][sub] = 1
    return keep, weak, big

def add_bubble(region, ink, ox, oy):
    """크롭 좌표의 풍선 영역·글자 마스크를 등록하고 글자를 덩어리로 나눈다."""
    region = region.astype(bool) & (bubble_map[oy:oy + region.shape[0], ox:ox + region.shape[1]] == 0)
    if not region.any():
        return
    bid = len(bubbles)
    bubble_map[oy:oy + region.shape[0], ox:ox + region.shape[1]][region] = bid + 1
    ys, xs = np.nonzero(region)
    bubbles.append(dict(id=bid, bbox=[int(ox + xs.min()), int(oy + ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)]))
    grp = cv2.dilate(ink, kern) & region.astype(np.uint8)
    m, gl = cv2.connectedComponents(grp, connectivity=8)
    for j in range(1, m):
        ik = (gl == j) & (ink > 0)
        if ik.sum() < 25:
            continue
        ys, xs = np.nonzero(ik)
        blocks.append(dict(bubble=bid, bbox=[int(ox + xs.min()), int(oy + ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)]))
        block_map[oy:oy + ik.shape[0], ox:ox + ik.shape[1]][ik] = len(blocks)

if a.color:
    # 색 말풍선·내레이션 상자: 밝고 평탄한 영역을 flood fill로 나눈다(흰 풍선도 함께 잡힌다).
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    ffmask = np.zeros((H + 2, W + 2), np.uint8)
    lab = np.zeros((H, W), np.int32)
    regs = []
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | (1 << 8)   # 이웃 픽셀 기준(풍선의 은은한 그라데이션 허용)
    for y in range(1, H - 1, 5):
        for x in range(1, W - 1, 5):
            if ffmask[y + 1, x + 1] or val[y, x] < 150 or grad[y, x] > 10:
                continue
            cnt, _, _, (rx, ry, rw, rh) = cv2.floodFill(img, ffmask, (x, y), 0, (4,) * 3, (4,) * 3, flags)
            sub = lab[ry:ry + rh, rx:rx + rw]
            new = (ffmask[ry + 1:ry + rh + 1, rx + 1:rx + rw + 1] > 0) & (sub == 0)
            if cnt >= a.min_area:
                regs.append((len(regs) + 1, rx, ry, rw, rh, cnt)); sub[new] = len(regs)
            else:
                sub[new] = -1
    for rid, rx, ry, rw, rh, cnt in sorted(regs, key=lambda r: r[5]):   # 작은 영역부터(안쪽 풍선 우선)
        comp = (lab[ry:ry + rh, rx:rx + rw] == rid).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = np.zeros_like(comp)
        cv2.drawContours(filled, cnts, -1, 1, -1)
        holes = filled & (1 - comp)
        if rw > W * 0.9 or rh > H * 0.5:
            # 페이지 여백과 이어진 점선 풍선: 여백 속 글자 덩어리를 찾아 글자 주변 흰 부분만 풍선으로 쓴다
            ink, _, _ = text_holes(holes, rx, ry, 6000)
            m, gl = cv2.connectedComponents(cv2.dilate(ink, kern), connectivity=8)
            for j in range(1, m):
                c = gl == j
                ik = (ink > 0) & c
                ys, xs = np.nonzero(ik)
                if len(xs) < 150 or np.ptp(ys) > H * 0.3:
                    continue
                reg = (cv2.dilate(ik.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) & comp) | ik
                add_bubble(reg, ik.astype(np.uint8), rx, ry)
            continue
        strong, weak, big = text_holes(holes, rx, ry, max(4000, int(filled.sum() * 0.6)))
        if strong.sum() < 30:
            continue
        # 풍선 = 윤곽 안 전체에서 큰 그림만 뺀 것(옅은 글자·잔여물도 지워지게), 글자 = 작은 구멍
        add_bubble(filled & (1 - big), weak, rx, ry)
    n = 0
else:
    white = ((gray >= a.white) & (sat < 40)).astype(np.uint8)
    n, lab = cv2.connectedComponents(white, connectivity=4)
    stats = cv2.connectedComponentsWithStats(white, connectivity=4)[2]
for i in range(1, n):
    x, y, w, h, area = stats[i]
    if area < a.min_area or w > W * 0.9 or h > H * 0.5:
        continue
    comp = (lab == i).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    holes = filled & (1 - comp)
    if holes.sum() < 30:
        continue
    bid = len(bubbles)
    bubble_map[filled > 0] = bid + 1
    bubbles.append(dict(id=bid, bbox=[int(x), int(y), int(w), int(h)]))
    grp = cv2.dilate(holes, kern) & filled
    m, gl, gs, _ = cv2.connectedComponentsWithStats(grp, connectivity=8)
    for j in range(1, m):
        ink = (gl == j) & (holes > 0)
        if ink.sum() < 25:
            continue
        ys, xs = np.nonzero(ink)
        blk = dict(bubble=bid, bbox=[int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)])
        block_map[ink] = len(blocks) + 1
        blocks.append(blk)

# 위→아래(행 단위), 왼→오 정렬 후 재번호
order = sorted(range(len(blocks)), key=lambda k: (blocks[k]["bbox"][1] // 80, blocks[k]["bbox"][0]))
remap = np.zeros(len(blocks) + 1, np.int16)
new_blocks = []
for new, old in enumerate(order):
    b = blocks[old]; b["id"] = new; new_blocks.append(b); remap[old + 1] = new + 1
block_map = remap[block_map]
np.savez_compressed(a.out + ".det.npz", bubble=bubble_map, block=block_map)
json.dump(dict(image=a.img, size=[W, H], bubbles=bubbles, blocks=new_blocks),
          open(a.out + ".det.json", "w", encoding="utf-8"), indent=1)

ann = img.copy()
ov = ann.copy()
ov[bubble_map > 0] = (0.6 * ov[bubble_map > 0] + 0.4 * np.array([255, 220, 120])).astype(np.uint8)
ann = ov
for b in new_blocks:
    x, y, w, h = b["bbox"]
    cv2.rectangle(ann, (x - 3, y - 3), (x + w + 3, y + h + 3), (0, 0, 255), 2)
    p = (x - 4, y - 6)
    cv2.putText(ann, str(b["id"]), p, cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 5)
    cv2.putText(ann, str(b["id"]), p, cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
imwrite(a.out + ".annot.png", ann)
print(len(bubbles), "bubbles,", len(new_blocks), "text blocks")
