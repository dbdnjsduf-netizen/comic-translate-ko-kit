"""간판·장면 글자 자동 처리: 번역문과 대략적인 위치만 주면 scene_text.py 설정을 스스로 만든다.

trans.json "signs": [{"block": 번호 또는 "roi": [x,y,w,h](2배 좌표), "text": "몽키\\n버거", "ink": "red"}, ...]
  ink(글자색 이름, 사람이 보고 적는다): red pink orange yellow paleyellow green blue purple white black mono(흑백 섞임). hollow: true = 속이 빈 외곽선 글자
  자동으로 정하는 것: 글자 색 범위, 지울 영역, 글자가 들어갈 틀, 줄 나눔(세로 간판 포함), 글꼴, 재질(먹선 유무), 복원 방식.
  항목에 font, material, color, bg, hand, box, text_quad, sel 등을 적으면 그 값이 우선한다.
  자동 항목은 결과가 나쁘면(간판 이탈, 겹침, 글자가 지나치게 작거나 큼, 잘림) scene_text가 원문으로 되돌리고 보고한다.

usage:
  python scene_auto.py plan WORK [--pages a,b]      # signs -> scene (scene이 이미 있는 페이지는 건드리지 않는다. --force면 덮어씀)
  python scene_auto.py all WORK OUT [--pages a,b]   # plan + scene_text 실행 + 페이지당 검수 이미지 한 장(WORK/review/<p>.png)
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # scripts/ (이 파일은 시험용이라 experimental/로 옮겼다)
sys.path.insert(0, HERE)
import lettering as LT

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
# 글자색 이름(사람이 보고 적는 값). 픽셀만으로 글자와 바탕을 가리는 것은 자주 틀려서 이것만은 눈으로 정한다
INKS = {"red": {"hue": [[0, 10], [170, 180]], "smin": 100, "vmin": 100}, "pink": {"hue": [[0, 12], [165, 180]], "smin": 35, "vmin": 110},
        "orange": {"hue": [[8, 20]], "smin": 110, "vmin": 120}, "yellow": {"hue": [[20, 36]], "smin": 90, "vmin": 170},
        "paleyellow": {"hue": [[20, 40]], "smin": 60, "smax": 170, "vmin": 200}, "green": {"hue": [[30, 75]], "smin": 40, "vmin": 80},
        "blue": {"hue": [[95, 125]], "smin": 60, "vmin": 70}, "purple": {"hue": [[118, 165]], "smin": 45, "vmin": 60},
        "white": {"smax": 40, "vmin": 215}, "black": {"vmax": 100}, "mono": {"smax": 70}}


def clusters(crop, k=4):
    L = LT.lab(crop)
    px = L.reshape(-1, 3)
    _, _, cen = cv2.kmeans(px[::max(1, len(px) // 15000)], k, None, CRIT, 3, cv2.KMEANS_PP_CENTERS)
    return np.stack([np.sqrt(((L - c) ** 2).sum(-1)) for c in cen], 0).argmin(0), cen


def pick_ink(crop):
    """글자 색 무리를 고른다. 테두리에 가장 많은 색 = 바탕. 검은 먹선보다 그 안의 색 글자를 우선한다. 반환: (글자 마스크, 바탕 Lab, sel 설정)"""
    H, W = crop.shape[:2]
    lbl, cen = clusters(crop)
    b = max(2, int(min(H, W) * .08))
    edge = np.ones((H, W), bool); edge[b:H - b, b:W - b] = False
    mx, my = max(1, int(W * .2)), max(1, int(H * .2))     # 바탕 = 안쪽에서 가장 많은 색(영역 테두리에는 건물 등 다른 색이 섞인다)
    bgc = int(np.bincount(lbl[my:H - my, mx:W - mx].ravel(), minlength=len(cen)).argmax())
    cands = []
    for i in range(len(cen)):
        m = lbl == i
        if i == bgc or m.mean() < .01:
            continue
        n, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
        comps = int((st[1:, 4] >= max(12, .002 * H * W)).sum())
        touch = (m & edge).sum() / max(1, edge.sum())
        de = float(np.linalg.norm(cen[i] - cen[bgc]))
        chroma = float(np.hypot(cen[i][1] - 128, cen[i][2] - 128))
        if de < 22:                   # 바탕의 번진 색은 글자가 아니다
            continue
        cands.append(dict(i=i, de=de, score=de * min(m.mean(), .35) * (1 - min(touch * 3, .9)) * max(1, min(comps, 6)), L=float(cen[i][0]), chroma=chroma, area=float(m.mean())))
    if not cands:
        return None, cen[bgc], None
    cands.sort(key=lambda c: -c["score"])
    top = cands[0]
    if top["L"] < 70:              # 검은 먹선이 뽑혔으면 그 안의 색 글자를 쓴다
        col = [c for c in cands[1:] if c["chroma"] > 22 and c["de"] > 30 and c["area"] >= .6 * top["area"]]
        if col:
            top = col[0]
    m = lbl == top["i"]
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(np.int32)
    S, V, Hh = hsv[..., 1][m], hsv[..., 2][m], hsv[..., 0][m]
    if np.median(S) > 60:
        ang = Hh / 180 * 2 * np.pi
        h0 = int(round(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2 * np.pi) * 180)) % 180
        lo, hi = h0 - 14, h0 + 14
        hue = [[max(0, lo), min(180, hi)]] + ([[180 + lo, 180]] if lo < 0 else []) + ([[0, hi - 180]] if hi > 180 else [])
        sel = {"hue": hue, "smin": max(40, int(np.percentile(S, 10)) - 10), "vmin": max(60, int(np.percentile(V, 10)) - 15)}
    elif np.median(V) < 110:
        sel = {"vmax": min(130, int(np.percentile(V, 90)) + 15)}
    else:
        sel = {"smax": min(80, int(np.percentile(S, 90)) + 15), "vmin": max(120, int(np.percentile(V, 10)) - 15)}
    return m, cen[bgc], sel


def plan_item(up4, sg, det):
    """2배 좌표 입력. 반환: scene 항목"""
    if "block" in sg:
        x, y, w, h = next(b for b in det["blocks"] if b["id"] == sg["block"])["bbox"]
        roi = [x - 2, y - 2, w + 4, h + 4]
    else:
        roi = list(sg["roi"])
    IH, IW = up4.shape[:2]
    x, y, w, h = [int(v * 2) for v in roi]
    x, y = max(0, x), max(0, y); w, h = min(w, IW - x), min(h, IH - y)
    crop = up4[y:y + h, x:x + w]
    if sg.get("ink"):
        sel = dict(INKS[sg["ink"]]) if isinstance(sg["ink"], str) else sg["ink"]
        m = np.ones(crop.shape[:2], bool)                  # 아래에서 sel로 다시 계산한다
        bg = None
    else:
        m, bg, sel = pick_ink(crop)
        if m is None:
            return None
    hsv_ = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(np.int32)    # 무리 하나가 아니라 색 범위 전체로 글자를 잡는다(옅은 획까지)
    hm_ = np.ones(m.shape, bool)
    if "hue" in sel:
        hm_ = np.any([(hsv_[..., 0] >= a_) & (hsv_[..., 0] <= b_) for a_, b_ in sel["hue"]], 0)
    for key_, arr_, op_ in (("smin", hsv_[..., 1], np.greater_equal), ("smax", hsv_[..., 1], np.less_equal), ("vmin", hsv_[..., 2], np.greater_equal), ("vmax", hsv_[..., 2], np.less_equal)):
        if key_ in sel:
            hm_ &= op_(arr_, sel[key_])
    m8 = cv2.morphologyEx(hm_.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m8, 8)
    big = [i for i in range(1, n) if st[i, 4] >= max(12, .004 * m8.sum())]
    if not big:
        return None
    med_h = float(np.median([st[i, 3] for i in big]))
    keep = [i for i in big if not ((st[i, 0] <= 1 or st[i, 1] <= 1 or st[i, 0] + st[i, 2] >= w - 1 or st[i, 1] + st[i, 3] >= h - 1) and st[i, 3] > 1.6 * med_h)]   # 영역 테두리에 걸친 큰 덩어리는 그림
    if not keep:
        return None
    m8 = np.isin(lb, keep).astype(np.uint8)
    if bg is None:                                         # 바탕 = 글자가 아닌 안쪽 픽셀에서 가장 많은 색
        lbl_, cen_ = clusters(crop, 3)
        mask_ = cv2.dilate(hm_.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
        mx_, my_ = max(1, int(w * .15)), max(1, int(h * .15))
        inner_ = np.zeros(mask_.shape, bool); inner_[my_:h - my_, mx_:w - mx_] = True
        pick_ = lbl_[mask_ & inner_] if (mask_ & inner_).sum() >= 30 else lbl_[mask_]
        bg = cen_[int(np.bincount(pick_, minlength=len(cen_)).argmax())]
    ys, xs = np.nonzero(m8)
    bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    # 먹선 테두리 유무
    d = cv2.distanceTransform(1 - m8, cv2.DIST_L2, 3)
    V = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)[..., 2]
    ink_w = 0
    for r in range(1, 9):                                     # 바로 옆 픽셀은 번져 있으니 몇 겹 안쪽까지 본다
        band = (d > r - 1) & (d <= r)
        if band.sum() >= 20 and (V[band] < 95).mean() >= .4:
            ink_w += 1
    fill = [int(v) for v in np.median(crop[m8 > 0], 0)]
    # 글자 틀: 글자 범위에서 바탕 면을 벗어나는 줄·칸을 깎는다
    pad = 48
    X0, Y0, X1, Y1 = max(0, x - pad), max(0, y - pad), min(IW, x + w + pad), min(IH, y + h + pad)
    big = up4[Y0:Y1, X0:X1]
    near = np.sqrt(((LT.lab(big) - bg) ** 2).sum(-1)) < 20
    ink_big = np.zeros(near.shape, np.uint8); ink_big[y - Y0:y - Y0 + h, x - X0:x - X0 + w] = m8
    near = (near | (cv2.dilate(ink_big, np.ones((5, 5), np.uint8)) > 0)).astype(np.uint8)
    nl, ll = cv2.connectedComponents(near, connectivity=4)
    ids = np.unique(ll[ink_big > 0]); ids = ids[ids > 0]
    surf = np.isin(ll, ids)
    sx0, sy0, sx1, sy1 = bx0 + x - X0, by0 + y - Y0, bx1 + x - X0, by1 + y - Y0
    limx, limy = int((sx1 - sx0) * .3), int((sy1 - sy0) * .3)
    for _ in range(limx):
        if surf[sy0:sy1, sx1 - 1].mean() < .85: sx1 -= 1
        elif surf[sy0:sy1, sx0].mean() < .85: sx0 += 1
        else: break
    for _ in range(limy):
        if surf[sy1 - 1, sx0:sx1].mean() < .85: sy1 -= 1
        elif surf[sy0, sx0:sx1].mean() < .85: sy0 += 1
        else: break
    ix, iy = int((sx1 - sx0) * .06), int((sy1 - sy0) * .06)
    bw, bh = (sx1 - sx0) / 2, (sy1 - sy0) / 2
    box = [round(((sx0 + ix) + X0) / 2), round(((sy0 + iy) + Y0) / 2), max(6, round(bw - ix)), max(6, round(bh - iy))]
    # 줄 나눔·글꼴
    text = sg["text"]
    spec = dict(roi=[int(v) for v in roi], box=box, max_h=int((by1 - by0) / 2 * 1.3 + 4), dil=3, sel=sel, color=fill, auto=True)
    tall = bh > 3.2 * bw
    if tall and "\n" not in text:
        spec.update(lines=[{"text": c} for c in text if c.strip()], leading=2.1, stretch=True)
        nline = len(spec["lines"])
    else:
        spec["text"] = text; nline = text.count("\n") + 1
    per_ = float((m8 & (1 - cv2.erode(m8, np.ones((3, 3), np.uint8)))).sum())
    r = (2 * float(m8.sum()) / max(1.0, per_)) / max(1.0, (by1 - by0) / max(1, nline))   # 획 굵기 / 글자 높이
    spec["font"] = ("BlackHanSans-Regular.ttf" if r >= .24 else "Jalnan2TTF.ttf" if r >= .17 else "DoHyeon-Regular.ttf" if r >= .1 else "Gaegu-Bold.ttf")
    # 복원: 둘레가 고르면 실제 면 색으로, 복잡하면 LaMa
    ring = cv2.dilate(m8, LT.ek(10)).astype(bool) & ~cv2.dilate(m8, LT.ek(3)).astype(bool)
    flat = ring.sum() > 30 and float(np.mean(np.sqrt(((LT.lab(crop)[ring] - bg) ** 2).sum(-1)) < 16)) > .65
    if flat:
        spec["bg"] = "surface"
    else:
        spec["flat"] = False
    bg_rgb = [int(v) for v in cv2.cvtColor(np.clip(bg, 0, 255).astype(np.uint8)[None, None], cv2.COLOR_LAB2RGB)[0, 0]]
    if sg.get("hollow"):                                   # 속이 빈 외곽선 글자
        spec.update(fill_holes=True, material="inked", hand=.3, color=bg_rgb, fx={"ink": {"width": 3, "color": tuple(fill)}})
    elif ink_w:
        spec.update(material="inked", hand=.35, fx={"ink": {"width": max(2, min(ink_w, 4))}})
    else:
        spec.update(material="none", hand=.3 if spec["font"] == "Gaegu-Bold.ttf" else 0, fx={"crisp": 1.8})
    spec.update({k: v for k, v in sg.items() if k not in ("block", "roi", "ink", "hollow")})
    if sg.get("fx"):
        spec["fx"] = sg["fx"]
    return spec


def pages(work):
    return sorted(os.path.basename(f)[:-11] for f in glob.glob(os.path.join(work, "*.trans.json")) if not f.endswith(".base.trans.json"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["plan", "all"]); ap.add_argument("work"); ap.add_argument("out", nargs="?")
    ap.add_argument("--pages"); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    only = set(a.pages.split(",")) if a.pages else None
    for p in pages(a.work):
        if only and p not in only:
            continue
        f = os.path.join(a.work, p + ".trans.json")
        t = json.load(open(f, encoding="utf-8"))
        if not t.get("signs") or (t.get("scene") and not a.force):
            continue
        up4 = np.array(Image.open(os.path.join(a.work, p + "_up4.png")).convert("RGB"))
        dj = os.path.join(a.work, p + ".det.json")
        det = json.load(open(dj, encoding="utf-8")) if os.path.exists(dj) else {"blocks": []}
        scene = []
        for sg in t["signs"]:
            sp = plan_item(up4, sg, det)
            if sp is None:
                print(f"  {p}: '{sg.get('text')}' 글자 색을 못 찾음 -> 건너뜀(원문 유지)")
                t.setdefault("notes", []).append({"roi": sg.get("roi"), "what": sg.get("text", ""), "how": "자동 처리 실패, 원문 유지"})
                continue
            scene.append(sp)
        t["scene"] = scene
        json.dump(t, open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"{p}: 간판 {len(scene)}개 자동 설정")
    if a.cmd == "all":
        if not a.out:
            ap.error("all 에는 OUT 이 필요하다")
        cmd = [sys.executable, "-I", os.path.join(HERE, "scene_text.py"), "run", a.work, a.out] + (["--pages", a.pages] if a.pages else [])
        subprocess.run(cmd, check=True)
        R = os.path.join(a.work, "review"); os.makedirs(R, exist_ok=True)
        for p in pages(a.work):
            if only and p not in only:
                continue
            o = os.path.join(a.out, p + ".png")
            if not os.path.exists(o):
                continue
            x = Image.open(os.path.join(a.work, p + "_up4.png")).convert("RGB"); y = Image.open(o).convert("RGB").resize(x.size)
            s = Image.new("RGB", (x.width * 2 + 10, x.height), "white"); s.paste(x, (0, 0)); s.paste(y, (x.width + 10, 0))
            k = min(1, 1500 / s.width)
            s.resize((int(s.width * k), int(s.height * k)), Image.LANCZOS).save(os.path.join(R, p + ".png"))
        print("검수 이미지 ->", R)


if __name__ == "__main__":
    main()
