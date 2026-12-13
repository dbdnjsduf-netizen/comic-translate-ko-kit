"""글자 원형 재현 식자: 장식 효과음·큰 강조 대사·표지판의 글자 하나하나를 재서 한글로 옮긴다.

render.py / sfx_auto.py 결과(OUT/<p>.png, 4배) 위에 덧그린다. 대상 글자는 렌더 때 건드리지 않게 둔다(블록 "" / sfx에서 제외).

trans.json "sfx_art": [{"roi": [x,y,w,h](2배 좌표), "text": "콰아아앙!", ...옵션}]
  자동으로 재는 것: 기울기, 이탤릭(전단), 글자별 위치, 위·아래 윤곽(곡선·크기 변화), 글자별 색과 그 안의 음영,
  외곽선 겹수·색·두께, 획 굵기에 맞는 글꼴. 원문 글자 덩어리 수 >= 한글 글자 수면 글자별로 칸을 나눈다.
옵션:
  sel: 글자 픽셀 선택(기본 자동). {"hue":[[0,6],[23,33]], "smin":85, "smax":40, "vmin":90, "vmax":200} (OpenCV HSV, hue 범위 여러 개 가능)
  font: "black"|"round"|"hand"|"gothic"|파일경로(주지 않으면 원문 폭·획 굵기에 맞는 글꼴을 자동 선택), angle: 기울기(도) 고정, shear: 전단 고정, outline: "none" 또는 [[r,g,b,폭px@4배],...](안쪽부터)
  color: [r,g,b] 단색 강제, dil: 지우기 여유(px@4배, 기본 3), rois: [[x,y,w,h],...] 글자 선택 영역 추가,
  flat_h: true면 위아래 윤곽 대신 전체 높이 하나로 맞춤(세로로 지나치게 늘어질 때)
  (먹선 손그림·단색 칠 그림용) bg: "surface" = LaMa 대신 실제 면 색으로 메우고 글자에 붙은 먹선까지 지운다, max_h: 긴 선으로 볼 기준(2배 px),
  material: "inked" = 먹선 외곽선·손그림 흔들림·단색 채움(색은 원문 중앙값), ink: {"width":px@4배,"color":[r,g,b]},
  max_stretch: 글자를 옆으로 늘리는 한계(기본 1.3, 세로쓰기 1.2), hand: 0~1 글자마다 기울기·위치를 조금씩 흔든다, wobble·crisp: 흔들림 px·선명도 배수, keep: [[x,y,w,h],...] 지우지도 덮지도 않을 영역(앞을 가린 인물 등)
  세로 원문은 기본으로 가로로 바꿔 넣는다(dx·dy·h_size로 조정). vertical: true = 세로쓰기 그대로(가로로 못 넣는 좁은 곳만). 글자를 세운 채 위에서 아래로 쌓고, 글줄의 기울기만 따른다(angle은 글줄 방향, 90이 수직). 기본 flat_h
  (지우기) deglow: true 또는 {"color":[r,g,b],"max_d":px@4배,"strength":0~1,"redraw":false} = 글자 바깥 빛번짐을 재서 역산으로 걷어내고 새 글자에 다시 입힌다,
  lama_scale: 0.25~1 또는 "auto"(기본, inked는 1) = 줄여서 LaMa를 돌려 큰 구멍의 뭉개짐을 막는다. 1이면 원본 해상도

usage:
  python sfx_art.py run WORK OUT [--pages a,b] [--no-webp]   # WORK/sfx_art_check/ 에 원본|결과 비교 시트
"""
import argparse, glob, json, os, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import lettering as LT
import stage

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WARN = []            # 이번 실행의 경고(항목별로 <p>.sfx_art.json에 남겨 qa 보고서에 나오게 한다)


def warn(tag, msg):
    WARN.append(msg); print(f"  [warn] {tag}: {msg}", flush=True)
ASSETS = os.path.expanduser("~/.cache/comic-translate-ko")
FONTS = {"black": "BlackHanSans-Regular.ttf", "round": "NanumSquareRoundEB.ttf", "hand": "Gaegu-Bold.ttf", "gothic": "NanumGothic-ExtraBold.ttf"}
_model = None


def lama(img, mask, scale=1.0):
    """RGB uint8, mask 0/255 -> 마스크 자리 복원. scale<1이면 줄여서 복원하고 키워서 마스크 자리에만 붙인다.
    기본은 만화용 lama_large_512px(lama_manga.py, 2026-11-18 비교: 넓은 구멍·망점·선화에서 더 낫고 빠름). CTK_LAMA=big 이면 big-lama."""
    global _model
    import lama_manga
    if lama_manga.enabled():
        return lama_manga.lama(img, mask, scale)
    import torch
    from spandrel import ModelLoader
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if _model is None:
        _model = ModelLoader().load_from_file(os.path.join(ASSETS, "models", "big-lama.pt")).eval().to(dev)
    ys, xs = np.nonzero(mask)
    p = int(120 / scale); IH, IW = img.shape[:2]                # 줄여도 둘러싼 맥락의 양이 같도록
    y0, y1, x0, x1 = max(0, ys.min() - p), min(IH, ys.max() + p), max(0, xs.min() - p), min(IW, xs.max() + p)
    c, m = img[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    H0, W0 = c.shape[:2]
    if scale < 1:
        size = (max(8, int(W0 * scale)), max(8, int(H0 * scale)))
        c = cv2.resize(c, size, interpolation=cv2.INTER_AREA)
        ms = cv2.dilate(cv2.resize(m, size, interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8))   # 축소로 마스크 가장자리가 새지 않게
    else:
        ms = m
    h, w = c.shape[:2]; ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
    c2 = cv2.copyMakeBorder(c, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    m2 = cv2.copyMakeBorder(ms, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
    with torch.inference_mode():
        ti = torch.from_numpy(c2.astype(np.float32) / 255).permute(2, 0, 1)[None].to(dev)
        tm = torch.from_numpy((m2 > 0).astype(np.float32))[None, None].to(dev)
        r = _model(ti, tm)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    r = (r[:h, :w] * 255 + .5).astype(np.uint8)
    if scale < 1:
        r = cv2.resize(r, (W0, H0), interpolation=cv2.INTER_CUBIC)
    out = img.copy(); sel = m > 0
    out[y0:y1, x0:x1][sel] = r[sel]
    return out


def pick_scale(spec, mask):
    """lama_scale 해석. "auto"(기본, inked 제외)는 구멍의 가장 넓은 반폭이 LaMa가 잘 메우는 크기(약 28px)가 되게 줄인다."""
    v = spec.get("lama_scale", 1.0 if spec.get("material") == "inked" else "auto")
    if v != "auto":
        return float(np.clip(v, .25, 1))
    r = float(cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5).max())
    return float(np.clip(28 / max(1., r), .25, 1))


def measure_glow(crop, core, opt, hgt):
    """글자 바깥 빛번짐(obs = bg*(1-a) + C*a)의 색 C와 거리별 세기 a(d)를 잰다. 없으면 None."""
    max_d = int(opt.get("max_d", np.clip(hgt * .35, 16, 60)))
    im = crop.astype(np.float32)
    dist = cv2.distanceTransform(1 - core.astype(np.uint8), cv2.DIST_L2, 5)
    far = (dist > max_d) & (dist < max_d + 25)
    if far.sum() < 200:
        return None
    Lc = lab(crop); same = np.sqrt(((Lc - np.median(Lc[far], 0)) ** 2).sum(-1)) < 14   # 칸 테두리·그림 선이 기준 밝기에 섞이면 없는 빛번짐을 잡는다
    if (same & far).sum() < .6 * far.sum():
        return None                                            # 글자 뒤가 여러 면이면 거리별 세기를 믿을 수 없다
    far &= same
    sig = max_d * .8; w_ = cv2.GaussianBlur(far.astype(np.float32), (0, 0), sig)[..., None]
    loc = cv2.GaussianBlur(im * far[..., None], (0, 0), sig) / np.maximum(w_, 1e-3)
    loc = np.where(w_ > 1e-3, loc, np.median(im[far], 0))
    bright = (im - loc).sum(-1) > -60                          # 바탕보다 뚜렷이 어두운 선은 표본에서 뺀다
    near = (dist > 0) & (dist <= max(4, max_d * .25)) & bright
    if "color" in opt:
        C = np.array(opt["color"], np.float32)
    else:
        rise = np.median((im - loc)[near], 0)                  # 번진 색 방향을 최대 채널이 255가 되도록 연장한다
        if rise.max() < 6:
            return None
        ref = np.median(loc[near], 0)
        C = np.clip(ref + rise * ((255 - ref[int(np.argmax(rise))]) / max(1., rise.max())), 0, 255)
    v = C - loc; rel = ((im - loc) * v).sum(-1) / np.maximum((v * v).sum(-1), 400.)
    prof = np.zeros(max_d + 1)
    for d in range(max_d + 1):
        s_ = (dist >= d) & (dist < d + 1) & bright
        prof[d] = max(0., float(np.median(rel[s_]))) if s_.sum() > 30 else 0.
    prof[0] = prof[1]
    peak = int(np.argmax(prof)); prof[:peak] = prof[peak]; prof[peak:] = np.minimum.accumulate(prof[peak:])
    if prof.max() < .1 or np.median(prof[int(max_d * .7):]) > .3 * prof.max():
        return None                                            # 멀어져도 줄지 않으면 빛번짐이 아니라 기준 밝기 오차다
    prof *= np.clip((max_d - np.arange(len(prof))) / max(4., max_d * .3), 0, 1) * float(opt.get("strength", 1.))
    if not (prof > .05).any() or int(np.nonzero(prof > .05)[0].max()) < 8:
        return None                                            # 몇 px뿐이면 글자 가장자리 번짐이고 grow_clean이 맡는다
    return dict(color=C, prof=prof, max_d=max_d)


def remove_glow(canvas, crop, core, glow, keep):
    """재어 둔 빛번짐을 역산으로 걷어낸다. 앞 단계에서 이미 바뀐 자리(다른 글자)는 건드리지 않는다."""
    dist = cv2.distanceTransform(1 - core.astype(np.uint8), cv2.DIST_L2, 5)
    A = np.interp(dist, np.arange(len(glow["prof"])), glow["prof"], right=0.).astype(np.float32)
    C = glow["color"]; im = canvas.astype(np.float32)
    A = np.minimum(A, .95 * (im / np.maximum(C, 1.)).min(-1))   # 어두운 면에서 음수가 되어 검게 뚫리지 않게
    A[core | keep | (np.abs(im - crop.astype(np.float32)).max(-1) > 8)] = 0
    A = np.clip(A, 0, .9)[..., None]
    return np.where(A > .003, (im - C * A) / (1 - A), im).clip(0, 255).astype(np.uint8)


def ek(r):
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def lab(rgb):
    return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)


def auto_select(crop):
    """테두리 배경과 다른 픽셀에서 글자 채움색을 고른다."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(np.int32)
    H, Sa, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    L = lab(crop); b = np.concatenate([L[0], L[-1], L[:, 0], L[:, -1]])
    dist = np.sqrt(((L - np.median(b, axis=0)) ** 2).sum(-1))
    m = dist > 28
    if m.sum() < 30:
        return np.zeros(H.shape, bool)
    bgv = np.median(np.concatenate([V[0], V[-1], V[:, 0], V[:, -1]]))
    if np.median(Sa[m]) < 62 or (Sa[m] >= 70).mean() < .35:   # 무채색 글자
        hi = np.percentile(V[m], 85); lo = np.percentile(V[m], 12)
        if hi - bgv >= bgv - lo:                               # 배경보다 밝음
            return m & (V >= (bgv + hi) / 2) & (Sa <= 85)
        return m & (V <= (bgv + lo) / 2)
    cand = m & (Sa >= 70)
    hist = np.bincount(H[cand], minlength=180).astype(np.float32)
    k = cv2.GaussianBlur(np.concatenate([hist, hist, hist])[None], (31, 1), 0)[0][180:360]
    hc = int(np.argmax(k))
    dh = np.abs(((H - hc + 90) % 180) - 90)
    q = cand & (dh <= 13)
    smin = max(55, np.percentile(Sa[q], 12)); vmin = max(45, np.percentile(V[q], 8) - 12)
    return m & (dh <= 15) & (Sa >= smin) & (V >= vmin)


def explicit_select(crop, s):
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(np.int32)
    H, Sa, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = np.ones(H.shape, bool)
    if "hue" in s:
        rs = s["hue"]; rs = rs if isinstance(rs[0], (list, tuple)) else [rs]
        hm = np.zeros(H.shape, bool)
        for a, b in rs:
            hm |= (H >= a) & (H <= b)
        m &= hm
    for k, op in (("smin", Sa.__ge__), ("smax", Sa.__le__), ("vmin", V.__ge__), ("vmax", V.__le__)):
        if k in s:
            m &= op(s[k])
    return m


def char_ink(ch, path, size):
    path = LT.split_font(ch, path)[0][1]                       # 글꼴에 없는 글자는 대체 글꼴로(빈칸 방지)
    f = LT.load(path, size)
    l, t, r, b = f.getbbox(ch)
    im = Image.new("L", (max(1, r - l) + 2, max(1, b - t) + 2), 0)
    ImageDraw.Draw(im).text((1 - l, 1 - t), ch, font=f, fill=255)
    a = np.array(im); ys, xs = np.nonzero(a > 20)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32) / 255


def estimate_shear(us, vs):
    best = (-1, 0.0)
    span = max(8, int(us.max() - us.min()) + 1)
    for s in np.arange(-.44, .45, .04):
        x = us - s * vs
        h = np.bincount((x - x.min()).astype(np.int32), minlength=span)
        score = float((h.astype(np.float64) ** 2).sum()) * (1 - .35 * abs(float(s)))
        if score > best[0]:
            best = (score, float(s))
    return 0.0 if abs(best[1]) < .05 else best[1]


def partition(widths, targets):
    """덩어리들을 순서대로 len(targets)칸으로 묶는다(폭 비율이 글자 폭 비율에 가깝게)."""
    n, m = len(widths), len(targets)
    pre = np.r_[0, np.cumsum(widths)]; tot = pre[-1]; t = np.array(targets, float) / sum(targets)
    INF = 1e18; dp = np.full((m + 1, n + 1), INF); dp[0, 0] = 0; prv = np.zeros((m + 1, n + 1), int)
    for j in range(1, m + 1):
        for i in range(j, n + 1):
            for k in range(j - 1, i):
                c = dp[j - 1, k] + ((pre[i] - pre[k]) / tot - t[j - 1]) ** 2
                if c < dp[j, i]:
                    dp[j, i] = c; prv[j, i] = k
    out = []; i = n
    for j in range(m, 0, -1):
        k = prv[j, i]; out.append((k, i)); i = k
    return out[::-1]


def smooth1d(a, sigma):
    return cv2.GaussianBlur(a.astype(np.float32)[None], (0, 0), sigmaX=max(.5, sigma))[0]


def analyse(mask, spec):
    ys, xs = np.nonzero(mask)
    cx, cy = xs.mean(), ys.mean()
    vert = bool(spec.get("vertical"))
    if "angle" in spec:
        th = np.deg2rad(spec["angle"])
    else:
        C = np.cov(np.vstack([xs - cx, ys - cy])); ev, V = np.linalg.eigh(C); d = V[:, np.argmax(ev)]
        if vert:                                               # 세로쓰기: 글줄 방향은 항상 아래쪽. 수직에서 30도 넘게 벗어나면 측정 실패로 보고 수직으로
            d = -d if d[1] < 0 else d
            th = np.arctan2(d[1], d[0])
            if abs(np.rad2deg(th) - 90) > 30 or ev.max() < 1.6 * ev.min():
                th = np.pi / 2
        else:
            if d[0] < 0:
                d = -d
            th = np.arctan2(d[1], d[0])
            if ev.max() < 1.6 * ev.min():
                th = 0.0                                          # 정사각형에 가까우면 기울기 없음으로
    c, s = np.cos(th), np.sin(th)
    u = (xs - cx) * c + (ys - cy) * s; v = -(xs - cx) * s + (ys - cy) * c
    if "angle" not in spec and not vert:                       # 이탤릭에 끌리지 않게 글자 위·아래선으로 기울기를 다시 잰다
        lo_ = int(u.min()); n_ = int(u.max()) - lo_ + 2; b_ = (u - lo_).astype(np.int32)
        t_ = np.full(n_, np.inf); e_ = np.full(n_, -np.inf); np.minimum.at(t_, b_, v); np.maximum.at(e_, b_, v)
        ok = np.isfinite(t_); xx = np.arange(n_)[ok]
        if len(xx) >= 8:
            win = max(3, int(np.median(e_[ok] - t_[ok]) * .5))
            tt = cv2.erode(np.interp(np.arange(n_), xx, t_[ok]).astype(np.float32)[None], np.ones((1, win)))[0]
            ee = cv2.dilate(np.interp(np.arange(n_), xx, e_[ok]).astype(np.float32)[None], np.ones((1, win)))[0]
            slope = (np.polyfit(np.arange(n_), tt, 1)[0] + np.polyfit(np.arange(n_), ee, 1)[0]) / 2
            th += float(np.arctan(slope)); c, s = np.cos(th), np.sin(th)
            u = (xs - cx) * c + (ys - cy) * s; v = -(xs - cx) * s + (ys - cy) * c
    vc = v.mean()
    sh = float(spec["shear"]) if "shear" in spec else 0.0 if vert else estimate_shear(u, v - vc)
    up = u - sh * (v - vc)
    return dict(cx=cx, cy=cy, c=c, s=s, shear=sh, vc=vc, u=up, v=v, xs=xs, ys=ys, angle=float(np.rad2deg(th)))


def transform_grid(g, h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xx - g["cx"]) * g["c"] + (yy - g["cy"]) * g["s"]; v = -(xx - g["cx"]) * g["s"] + (yy - g["cy"]) * g["c"]
    return u - g["shear"] * (v - g["vc"]), v


def slots_and_groups(mask, g, chars, adv, colors_differ=False):
    """글자 덩어리를 찾아 한글 글자 수만큼 칸으로 묶는다."""
    num, lb = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    lbl = lb[g["ys"], g["xs"]]; comps = []
    for i in range(1, num):
        idx = lbl == i
        if idx.sum() < max(30, .004 * len(lbl)):
            continue
        comps.append([float(np.percentile(g["u"][idx], 1)), float(np.percentile(g["u"][idx], 99)), [i]])
    comps.sort(key=lambda c: c[0])
    merged = []
    for c0 in comps:                                           # 느낌표의 점처럼 위아래로 겹친 조각 합치기
        if merged and min(c0[1], merged[-1][1]) - max(c0[0], merged[-1][0]) > .5 * min(c0[1] - c0[0], merged[-1][1] - merged[-1][0]):
            merged[-1] = [min(c0[0], merged[-1][0]), max(c0[1], merged[-1][1]), merged[-1][2] + c0[2]]
        else:
            merged.append(c0)
    lo, hi = float(g["u"].min()), float(g["u"].max())
    if colors_differ and len(merged) >= len(chars):              # 글자마다 색이 다른 효과음(무지개)만 원문 덩어리에 칸을 맞춘다
        parts = partition([c[1] - c[0] for c in merged], adv)
        slots = [(merged[a][0], merged[b - 1][1], sum((m[2] for m in merged[a:b]), [])) for a, b in parts]
        return slots, lb
    pos = lo; tot = sum(adv); slots = []                       # 글자가 붙어 있으면 폭 비율대로 나눈다
    for a in adv:
        nxt = pos + (hi - lo) * a / tot; slots.append((pos, nxt, None)); pos = nxt
    return slots, lb


def envelopes(g, flat):
    lo = int(np.floor(g["u"].min())); n = int(np.ceil(g["u"].max())) - lo + 3
    b = (g["u"] - lo).astype(np.int32)
    t = np.full(n, np.inf); e = np.full(n, -np.inf)
    np.minimum.at(t, b, g["v"]); np.maximum.at(e, b, g["v"])
    ok = np.isfinite(t); x = np.arange(n)
    t = np.interp(x, x[ok], t[ok]); e = np.interp(x, x[ok], e[ok])
    hgt = float(np.median(e - t))
    if flat:
        t[:] = np.percentile(t, 15); e[:] = np.percentile(e, 85)
    else:                                                       # 글자 하나하나의 들쭉날쭉함은 버리고 부드러운 곡선만 남긴다
        win = max(3, int(hgt * .6))
        t = cv2.erode(t.astype(np.float32)[None], np.ones((1, win)))[0]
        e = cv2.dilate(e.astype(np.float32)[None], np.ones((1, win)))[0]
        deg = 2 if n >= 12 else 1
        q = (x - x.mean()) / max(1., x.std())
        t = np.polyval(np.polyfit(q, t, deg), q); e = np.polyval(np.polyfit(q, e, deg), q)
    return lo, t.astype(np.float32), e.astype(np.float32), hgt


def measure_outline(crop, bg, fillm, K):
    """글자 밖으로 d 픽셀씩 나가며 배경과 다른 띠를 재서 외곽선 겹을 구한다(안쪽부터 [(rgb,폭)])."""
    d = cv2.distanceTransform(1 - fillm.astype(np.uint8), cv2.DIST_L2, 5)
    Lc, Lb = lab(crop), lab(bg); diff = np.sqrt(((Lc - Lb) ** 2).sum(-1))
    bands = []
    for r in range(1, K + 1):
        m = (d > r - 1) & (d <= r)
        if m.sum() < 20:
            break
        frac = float((diff[m] > 20).mean())
        if frac < .55:
            break
        bands.append(np.median(crop[m & (diff > 20)], axis=0))
    if len(bands) < 2:
        return []
    layers = [[bands[0], 1]]
    for b_ in bands[1:]:
        if np.linalg.norm(lab(np.array([[b_]]))[0, 0] - lab(np.array([[layers[-1][0]]]))[0, 0]) > 32 and layers[-1][1] >= 2:
            layers.append([b_, 1])
        else:
            layers[-1][1] += 1
    return [(tuple(int(x) for x in l[0]), l[1]) for l in layers[:3]]


def choose_font(mask, hgt, spec):
    f = spec.get("font")
    if f:
        return f if os.path.exists(str(f)) else os.path.join(ASSETS, "fonts", FONTS.get(f, f))
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    ridge = dt[(dt > 0) & (dt >= cv2.dilate(dt, np.ones((3, 3))))]
    r = 2 * float(np.median(ridge)) / max(1, hgt) if ridge.size else .15
    return os.path.join(ASSETS, "fonts", FONTS["black" if r >= .15 else "round" if r >= .085 else "hand"])


FIT_FONTS = ["BlackHanSans-Regular.ttf", "DoHyeon-Regular.ttf", "NanumGothic-ExtraBold.ttf"]   # 굵기만 재면 속이 막히는 GasoekOne, 각진 글자에 안 맞는 둥근 글꼴을 골랐다. 그런 글꼴·붓글씨는 눈으로 보고 직접 지정한다
_fm = {}


def font_metrics(path, ch):
    """글자 하나의 본래 (폭/높이, 획 굵기/높이). 캐시한다."""
    if (path, ch) not in _fm:
        a = char_ink(ch, path, 240); b = (a > .5).astype(np.uint8); dt = cv2.distanceTransform(b, cv2.DIST_L2, 3)
        ridge = dt[(dt > 0) & (dt >= cv2.dilate(dt, np.ones((3, 3))))]
        _fm[path, ch] = (a.shape[1] / max(1, a.shape[0]), 2 * float(np.median(ridge)) / max(1, a.shape[0]) if ridge.size else .15)
    return _fm[path, ch]


def fit_font(mask, hgt, spec, chars, span, vert, tag=""):
    """font를 지정하지 않았을 때: 글자를 늘리지 않아도 원문 폭을 채우고 획 굵기가 가까운 글꼴을 고른다."""
    if spec.get("font"):
        return choose_font(mask, hgt, spec)
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    ridge = dt[(dt > 0) & (dt >= cv2.dilate(dt, np.ones((3, 3))))]
    r0 = max(.03, 2 * float(np.median(ridge)) / max(1, hgt) if ridge.size else .15)
    rows = []
    for name in FIT_FONTS:
        p = os.path.join(ASSETS, "fonts", name)
        if not os.path.exists(p) or any(LT.split_font(c, p)[0][1] != p for c in chars):
            continue                                           # 글자가 빠진 글꼴은 대체 글꼴이 섞여 제외한다
        ms = [font_metrics(p, c) for c in chars]
        adv = sum((1 / w if vert else w) for w, _ in ms) * hgt + (.16 if vert else .05) * hgt * (len(chars) - 1)
        rf = float(np.median([s for (_, s), c in zip(ms, chars) if c not in "!?.,~"] or [.15]))
        score = abs(np.log(adv * 1.15 / max(1., span))) + .6 * abs(np.log(rf / r0))
        rows.append((score, name, adv / max(1., span), rf))
    if not rows:
        return choose_font(mask, hgt, spec)
    rows.sort()
    print(f"  {tag} 글꼴 자동: 원문 획 {r0:.2f} / " + ", ".join(f"{n.split('-')[0]}(폭 {w:.2f}, 획 {r:.2f})" for _, n, w, r in rows[:3]), flush=True)
    if rows[0][2] < .7:                                        # 한글 글꼴은 폭이 거의 같아 글꼴로는 메울 수 없다
        warn(tag, f"한글이 원문 폭의 {rows[0][2]:.0%}뿐이다. 글자 수를 늘려라(예: 콰앙! -> 콰아아앙!)")
    return os.path.join(ASSETS, "fonts", rows[0][1])


def horizontal_instead(canvas, up4, spec, ink_box, n_ch, tag, crop=None, mask=None):
    """세로 원문 효과음을 가로로: 원문은 scene_text의 지우기(erase_only)로 지우고, 원문 덩어리 가운데에 가로 글줄을 직접 그린다.
    글자 높이는 원문 글줄의 폭(= 원문 글자 크기)을 따르되, 가로 길이가 원문의 세로 길이나 쪽 폭을 넘으면 줄인다.
    색·외곽선·그림자는 원문에서 잰다(render.py의 풍선 밖 글자와 같은 측정). 좌표는 출력 좌표."""
    import scene_text as S
    ix, iy, iw, ih = [float(v) for v in ink_box]
    PH, PW = up4.shape[:2]
    pr = LT.probe(crop, mask > 0) if crop is not None else {}
    fx = {**(LT.fx_from_probe(pr) or {}), **(spec.get("fx") or {})}
    color = tuple(spec.get("color") or pr.get("fill") or (0, 0, 0))
    er = {k: spec[k] for k in ("sel", "keep", "bg", "dil", "rois", "max_h") if k in spec}
    er.update(roi=spec["roi"], erase_only=True)
    er.setdefault("dil", max(10, int(iw * .13)))                     # 새 글자가 원문 자리를 덮지 않으므로 흰 테두리·번짐까지 넉넉히 지운다
    canvas, info = S.render_item(canvas, up4, er, tag, None)
    text = "".join(spec["text"].split())
    font = LT.find_font(spec.get("font") or "BlackHanSans-Regular.ttf")
    hgt = float(spec.get("h_size", 0)) * 2 or iw                     # h_size는 작업 좌표
    f = LT.load(font, max(8, int(hgt)))
    bb = f.getbbox(text); lim = min(ih * 1.15, PW - 16)                # 가로 길이 상한: 원문의 세로 길이, 쪽 폭
    if bb[2] - bb[0] > lim:
        f = LT.load(font, max(8, int(hgt * lim / (bb[2] - bb[0])))); bb = f.getbbox(text)
    pad = int(f.size * .5)
    im = Image.new("L", (bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad), 0)
    ImageDraw.Draw(im).text((pad - bb[0], pad - bb[1]), text, font=f, fill=255)
    cx, cy = ix + iw / 2 + spec.get("dx", 0) * 2, iy + ih / 2 + spec.get("dy", 0) * 2
    ox = int(np.clip(cx - im.width / 2, 0, max(0, PW - im.width))); oy = int(np.clip(cy - im.height / 2, 0, max(0, PH - im.height)))
    LT.composite(canvas, np.asarray(im), ox, oy, color, fx or None)
    print(f"  {tag} '{spec['text']}' 세로 원문 -> 가로로 넣음: 글자 {f.size}px, 자리 [{ox // 2},{oy // 2},{im.width // 2},{im.height // 2}](작업 좌표), 색 {list(color)}, fx {fx or None}. "
          f"위치·크기는 dx·dy·h_size, 세로 그대로는 vertical: true", flush=True)
    for w_ in info.get("warn", []):
        warn(tag, w_)
    return canvas

def render_item(canvas, up4, spec, tag=""):
    x, y, w, h = [int(v * 2) for v in spec["roi"]]; pad = 70; IH, IW = up4.shape[:2]
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(IW, x + w + pad), min(IH, y + h + pad)
    crop = up4[y0:y1, x0:x1]; CH, CW = crop.shape[:2]
    region = np.zeros((CH, CW), bool)
    for rx, ry, rw, rh in [spec["roi"]] + spec.get("rois", []):
        region[max(0, ry * 2 - y0):ry * 2 + rh * 2 - y0, max(0, rx * 2 - x0):rx * 2 + rw * 2 - x0] = True
    rx0, ry0 = x - x0, y - y0
    if "sel" in spec:
        sel = explicit_select(crop, spec["sel"])
    else:
        sel = np.zeros((CH, CW), bool); sel[ry0:ry0 + h, rx0:rx0 + w] = auto_select(crop[ry0:ry0 + h, rx0:rx0 + w])
    m = (sel & region).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    num, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if num <= 1:
        raise ValueError("글자 픽셀 없음")
    keep = [i for i in range(1, num) if st[i, 4] >= max(25, .006 * m.sum())]
    m = np.isin(lb, keep).astype(np.uint8)
    # 세로로 쓰인 효과음은 가로로 넣는다(사용자 기준 2026-11-10: 역식은 가로쓰기가 원칙). 원문 자리는 지우고 가운데에 가로 글줄을 놓는다.
    # 세로 그대로 두려면 "vertical": true(극도로 좁아 가로로 못 넣는 곳만).
    ys_m, xs_m = np.nonzero(m); mh_, mw_ = float(np.ptp(ys_m) + 1), float(np.ptp(xs_m) + 1)
    n_ch = len([c for c in spec["text"] if c.strip()])
    if not spec.get("vertical") and "angle" not in spec and "box" not in spec and n_ch >= 2 and mh_ > 1.6 * mw_:
        return horizontal_instead(canvas, up4, spec, (xs_m.min() + x0, ys_m.min() + y0, mw_, mh_), n_ch, tag, crop, m)
    g = analyse(m, spec)
    vert = bool(spec.get("vertical"))                          # 세로쓰기: u=글줄(아래) 방향, v=글자 폭 방향(왼쪽이 +). hgt는 글줄의 폭이 된다
    lo, top, bot, hgt = envelopes(g, spec.get("flat_h", vert))
    chars = [c for c in spec["text"] if c.strip()]
    font = fit_font(m, hgt, spec, chars, float(g["u"].max() - g["u"].min()), vert, tag)
    size = max(120, int(hgt * 3))
    inks = [char_ink(c, font, size) for c in chars]
    adv = [(ink.shape[0] / max(1, ink.shape[1]) if vert else ink.shape[1] / max(1, ink.shape[0])) if c not in "!?.,~" else (.55 if vert else .35) for c, ink in zip(chars, inks)]
    # 글자 덩어리별 색 차이: 큰 차이가 있을 때만 칸을 덩어리에 고정한다. 아니면 글자 폭 비율대로 고르게 나눠 획이 찌그러지지 않게 한다.
    n_c, lc_ = cv2.connectedComponents(m, connectivity=8)
    cols_ = [np.median(lab(crop)[lc_ == i], 0) for i in range(1, n_c) if (lc_ == i).sum() >= max(30, .02 * m.sum())]
    multi = len(cols_) >= 2 and max(np.linalg.norm(a_ - b_) for a_ in cols_ for b_ in cols_) > 34
    slots, lb2 = slots_and_groups(m, g, chars, adv, multi)
    if not vert and not multi and len(slots) > 1:              # 늘림 한계에 걸린 글자를 칸마다 가운데 두면 글자 사이가 벌어진다 -> 원문 중심으로 모아 붙인다
        cap0_ = float(spec.get("max_stretch", 1.3)); ws_ = []
        for ink, (a, b, _) in zip(inks, slots):
            bm = int(np.clip((a + b) / 2 - lo, 0, len(top) - 1))
            ws_.append(min(b - a, float(bot[bm] - top[bm]) * ink.shape[1] / max(1, ink.shape[0]) * cap0_))
        gap0_ = .05 * hgt; tot_ = sum(ws_) + gap0_ * (len(ws_) - 1)
        if tot_ < slots[-1][1] - slots[0][0]:
            pos_ = (slots[0][0] + slots[-1][1] - tot_) / 2; packed_ = []
            for w_ in ws_:
                packed_.append((pos_, pos_ + w_, None)); pos_ += w_ + gap0_
            slots = packed_
    U, Vg = transform_grid(g, CH, CW)
    bi = np.clip((U - lo).astype(np.int32), 0, len(top) - 1)
    Vt, Vb = top[bi], bot[bi]
    alpha = np.zeros((CH, CW), np.float32); owner = np.full((CH, CW), -1, np.int32)
    hand_ = float(spec.get("hand", 0)); rng_ = np.random.default_rng(int(spec.get("seed", 11)))
    inked = spec.get("material") == "inked"
    for i, (ink, (a, b, _)) in enumerate(zip(inks, slots)):
        bm = int(np.clip((a + b) / 2 - lo, 0, len(top) - 1)); ratio = (b - a) / max(1., float(bot[bm] - top[bm]))
        natural = ink.shape[1] / max(1, ink.shape[0])
        cap_ = float(spec.get("max_stretch", 1.2 if vert else 1.3))   # 많이 늘리면 글자가 일그러져 보인다. 폭이 안 맞으면 글꼴을 바꾼다
        lo_ratio = natural / 1.3; Vt_, Vb_ = Vt, Vb
        if vert:                                               # 세로쓰기는 칸(a,b)이 글자 높이, 윤곽(Vt,Vb)이 글자 폭이다
            gap_ = (b - a) * float(spec.get("vgap", .08)); a, b = a + gap_, b - gap_   # 위아래 글자가 붙으면 받침과 다음 글자가 합쳐 읽힌다
            wr_ = float(bot[bm] - top[bm]) / max(1., b - a)    # 글자 폭/높이
            if wr_ > natural * cap_:
                s_ = natural * cap_ / wr_; mid_ = (Vt + Vb) / 2; Vt_ = mid_ - (mid_ - Vt) * s_; Vb_ = mid_ + (Vb - mid_) * s_
            elif wr_ < lo_ratio:
                mid = (a + b) / 2; hw = (b - a) / 2 * wr_ / lo_ratio; a, b = mid - hw, mid + hw
        else:
            if ratio > natural * cap_:                         # 지나치게 옆으로 늘어나지 않게 칸 가운데에 모은다
                mid = (a + b) / 2; hw = (b - a) / 2 * natural * cap_ / ratio; a, b = mid - hw, mid + hw
            # 세로로 지나치게 늘어나지 않게: 칸이 좁으면 글자 높이를 줄여 칸 가운데에 둔다(획 굵기 보존)
            if ratio < lo_ratio:
                s_ = ratio / lo_ratio; mid_ = (Vt + Vb) / 2; Vt_ = mid_ - (mid_ - Vt) * s_; Vb_ = mid_ + (Vb - mid_) * s_
        Ur, Vr, du_, dv_ = U, Vg, 0.0, 0.0
        if hand_:                                              # 글자마다 기울기·위치를 조금씩 다르게
            th_ = float(rng_.uniform(-1, 1)) * hand_ * np.deg2rad(4.5); c_, s_ = np.cos(th_), np.sin(th_)
            cu_, cv_ = (a + b) / 2, float(top[bm] + bot[bm]) / 2
            Ur = cu_ + (U - cu_) * c_ + (Vg - cv_) * s_; Vr = cv_ - (U - cu_) * s_ + (Vg - cv_) * c_
            du_ = float(rng_.uniform(-1, 1)) * hand_ * (b - a) * .05; dv_ = float(rng_.uniform(-1, 1)) * hand_ * float(bot[bm] - top[bm]) * .05
        if vert:
            nx = (Vb_ - (Vr + dv_)) / np.maximum(1., Vb_ - Vt_); ny = (Ur + du_ - a) / max(1., b - a)
        else:
            nx = (Ur + du_ - a) / max(1., b - a); ny = (Vr + dv_ - Vt_) / np.maximum(1., Vb_ - Vt_)
        inside = (nx >= -.02) & (nx <= 1.02) & (ny >= -.02) & (ny <= 1.02)
        size_ = (max(4, int(float(bot[bm] - top[bm]))), max(4, int(b - a))) if vert else (max(4, int(b - a)), max(4, int(float(bot[bm] - top[bm]))))
        sized = cv2.resize(ink, size_, interpolation=cv2.INTER_AREA)   # 먼저 칸 크기로 줄여 흐림 방지
        mx = np.clip(nx, 0, 1) * (sized.shape[1] - 1); my = np.clip(ny, 0, 1) * (sized.shape[0] - 1)
        layer = cv2.remap(sized, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC) * inside
        layer = np.clip((layer - .5) * 1.8 + .5, 0, 1)
        owner[layer > alpha] = i; alpha = np.maximum(alpha, layer)
    # 색: 원문 글자 픽셀 색을 칸 전체로 번지게(음영·비치는 무늬 유지)
    tex = np.zeros((CH, CW, 3), np.float32); solid = spec.get("color")
    if solid is None and inked:                                # 먹선 그림은 칠이 고르므로 음영을 옮기지 않는다
        solid = [float(v) for v in np.median(crop[m > 0], 0)]
    if inked or spec.get("wobble") or spec.get("crisp"):
        alpha = LT.hand_alpha(alpha, spec.get("wobble", 1.2 if inked else 0), spec.get("crisp", 2.2 if inked else 0), int(spec.get("seed", 11)))
    keep_m = np.zeros((CH, CW), bool)
    for kx, ky, kw, kh in spec.get("keep", []):
        keep_m[max(0, ky * 2 - y0):ky * 2 + kh * 2 - y0, max(0, kx * 2 - x0):kx * 2 + kw * 2 - x0] = True
    alpha = alpha * (~keep_m)
    surf = spec.get("bg") == "surface"
    if solid is not None:
        tex[...] = np.array(solid, np.float32)
    else:
        for i, (a, b, ids) in enumerate(slots):
            src = np.isin(lb2, ids).astype(np.uint8) if ids else m.copy()
            er = cv2.erode(src, ek(2))
            if er.sum() >= 30:
                src = er
            ys_, xs_ = np.nonzero(src)
            _, lab_i = cv2.distanceTransformWithLabels(1 - src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            idx = np.zeros(lab_i.max() + 1, np.int64); idx[lab_i[ys_, xs_]] = np.arange(len(ys_))
            k = idx[lab_i]; col = cv2.GaussianBlur(crop[ys_[k], xs_[k]].astype(np.float32), (0, 0), 3)
            sel_i = (owner == i) | ((owner == -1) & (np.abs(U - (a + b) / 2) <= (b - a) / 2 + hgt))
            tex[sel_i] = col[sel_i]
    # 외곽선: 넉넉히 복원한 배경과 비교해 측정한 뒤, 필요한 만큼만 다시 지운다
    K = min(26, int(hgt * .16) + 4)
    M = np.zeros(canvas.shape[:2], np.uint8)
    M[y0:y1, x0:x1] = cv2.dilate(m, ek(K)) * 255
    if surf:
        Mp = M[y0:y1, x0:x1] > 0
        probe = canvas[y0:y1, x0:x1].copy(); probe[Mp] = LT.surface_fill(canvas[y0:y1, x0:x1], Mp, region)[Mp]
    else:
        probe = lama(canvas, M, pick_scale(spec, M))[y0:y1, x0:x1]
    if spec.get("outline") == "none" or inked:
        layers = []
    elif isinstance(spec.get("outline"), list):
        layers = [(tuple(o[:3]), o[3]) for o in spec["outline"]]
    else:
        layers = measure_outline(crop, probe, m, K)
    total = sum(l[1] for l in layers)
    glow = None; crop_ = crop
    if spec.get("deglow"):                                     # 빛번짐을 먼저 걷어내면 흐린 복원 면적을 넓히지 않아도 된다
        core_ = cv2.dilate(m, ek(total + 2)) > 0
        glow = measure_glow(crop, core_, spec["deglow"] if isinstance(spec["deglow"], dict) else {}, hgt)
        if glow is not None:
            canvas = canvas.copy()
            canvas[y0:y1, x0:x1] = remove_glow(canvas[y0:y1, x0:x1], crop, core_, glow, keep_m)
            crop_ = remove_glow(crop, crop, core_, glow, keep_m)
            if not surf:
                probe = lama(canvas, M, pick_scale(spec, M))[y0:y1, x0:x1]
            print(f"  {tag} 빛번짐: 색 {[int(v) for v in glow['color']]} 최대 a={glow['prof'].max():.2f} 범위 {int(np.nonzero(glow['prof'] > .05)[0].max())}px", flush=True)
    # 지우는 범위: 글자 가장자리 번짐이 바탕과 같아질 때까지 넓힌다(주변 얼룩의 주원인)
    if surf:                                                 # 면 색으로 메우기: LaMa의 흐릿한 자국이 남지 않는다
        grow = spec.get("dil", 3)
        M[y0:y1, x0:x1] = cv2.dilate(LT.attach_dark(crop, m, region, spec.get("max_h")), ek(grow)) * (~keep_m) * 255
        Mc = M[y0:y1, x0:x1] > 0
        fill_ = LT.surface_fill(canvas[y0:y1, x0:x1], Mc, region, float(spec.get("bg_sigma", 10)))
        a_ = np.maximum(Mc.astype(np.float32), cv2.GaussianBlur(Mc.astype(np.float32), (0, 0), 2))[..., None]
        out = canvas.copy(); o_ = out[y0:y1, x0:x1]; o_[:] = (o_ * (1 - a_) + fill_ * a_).astype(np.uint8)
        snapped = False
    else:
        # 지우는 범위: 글자 가장자리 번짐이 바탕과 같아질 때까지 넓힌다(주변 얼룩의 주원인)
        grow = LT.grow_clean(crop_, probe, m, start=total + spec.get("dil", 3)) if "dil" not in spec else total + spec["dil"]
        M[y0:y1, x0:x1] = cv2.dilate(m, ek(grow)) * (~keep_m) * 255
        out = lama(canvas, M, pick_scale(spec, M))
        snapped = spec.get("flat", True) and LT.snap_flat(out[y0:y1, x0:x1], M[y0:y1, x0:x1] > 0, canvas[y0:y1, x0:x1])
    out = out.astype(np.float32)
    roi = out[y0:y1, x0:x1]
    gm = (alpha >= .5).astype(np.uint8)
    dist = cv2.distanceTransform(1 - gm, cv2.DIST_L2, 5)
    if glow is not None and not (isinstance(spec["deglow"], dict) and spec["deglow"].get("redraw") is False):
        g_ = np.interp(dist - total - 2, np.arange(len(glow["prof"])), glow["prof"], left=float(glow["prof"][0]), right=0.).astype(np.float32)[..., None]
        roi[:] = roi * (1 - g_) + glow["color"] * g_
    acc = 0; stack = []
    for col, wd in layers:
        acc += wd; stack.append((col, acc))
    for col, ext in reversed(stack):
        al = np.clip(ext + .5 - dist, 0, 1)[..., None]
        roi[:] = roi * (1 - al) + np.array(col, np.float32) * al
    if inked or spec.get("ink"):
        ink_ = {"width": max(2, hgt * .03), "color": (20, 16, 16), **(spec.get("ink") or {})}
        LT.ink_line(roi, dist, ink_["width"], ink_["color"], int(spec.get("seed", 11)))
    glyph_ = alpha >= .5
    if glyph_.sum() > 60:                                      # 글자가 바탕 면을 벗어났는가
        Lb_ = lab(np.clip(roi, 0, 255)); med_ = np.median(Lb_[glyph_], 0)
        off_ = float((np.sqrt(((Lb_ - med_) ** 2).sum(-1))[glyph_] > 34).mean())
        if surf and off_ > .12:
            warn(tag, f"새 글자가 바탕 면을 벗어남({off_:.0%})")
    a3 = alpha[..., None]
    roi[:] = roi * (1 - a3) + tex * a3
    print(f"  {tag} '{spec['text']}' 각도 {g['angle']:.0f} 전단 {g['shear']:.2f} 칸 {len(slots)} 높이 {hgt:.0f} 외곽선 {layers} 글꼴 {os.path.basename(font)} 지움+{grow}px 단색정리 {bool(snapped)}", flush=True)
    return np.clip(out, 0, 255).astype(np.uint8)


def save_webp(img, path):
    im = Image.fromarray(img); s = min(1, 2400 / min(max(im.size), 2 * min(im.size)))
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    im.save(path, "WEBP", quality=88, method=6)


def make_sheet(work, tiles, folder="sfx_art_check"):
    if not tiles:
        return
    D = os.path.join(work, folder); os.makedirs(D, exist_ok=True)
    Wd = 1750; x = y = rh = k = 0; sh = Image.new("RGB", (Wd, 1900), (200, 200, 200))
    for t in tiles:
        if x + t.width > Wd:
            x = 0; y += rh + 6; rh = 0
        if y + t.height > 1900:
            sh.crop((0, 0, Wd, max(1, y))).save(os.path.join(D, f"sheet{k:02d}.png")); k += 1
            sh = Image.new("RGB", (Wd, 1900), (200, 200, 200)); x = y = rh = 0
        sh.paste(t, (x, y)); x += t.width + 6; rh = max(rh, t.height)
    sh.crop((0, 0, Wd, y + rh + 2)).save(os.path.join(D, f"sheet{k:02d}.png"))
    print(f"비교 시트 {k + 1}장 -> {D}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run"]); ap.add_argument("work"); ap.add_argument("out")
    ap.add_argument("--pages"); ap.add_argument("--no-webp", action="store_true")
    ap.add_argument("--input", choices=["auto", "current", "restore"], default="auto", help="입력 PNG: auto=다시 돌리면 보관한 입력에서 시작 / current=지금 PNG 그대로 / restore=보관본으로 되돌림")
    a = ap.parse_args()
    only = set(a.pages.split(",")) if a.pages else None
    tiles = []; stopped = []
    for tf in sorted(glob.glob(os.path.join(a.work, "*.trans.json"))):
        if tf.endswith(".base.trans.json"):
            continue
        p = os.path.basename(tf)[:-11]
        t = json.load(open(tf, encoding="utf-8"))
        if only and p not in only:
            continue
        rec_f = os.path.join(a.work, p + ".sfx_art.json")
        if not t.get("sfx_art"):
            if stage.skip(a.out, p, "art"):       # 항목을 뺀 쪽: 예전에 덧그린 효과음을 걷어낸다
                print(f"  {p}: sfx_art 항목이 없어 이전 결과를 걷어냄(장면 글자가 있으면 scene_text를 다시 돌린다)", flush=True)
                if not a.no_webp:
                    stage.save_webp(os.path.join(a.out, p + ".png"), os.path.join(a.out, p + ".webp"))
            if os.path.exists(rec_f):
                os.remove(rec_f)
            continue
        try:
            print(f"  {p}: {stage.begin(a.out, p, 'art', a.input)}", flush=True)
        except stage.Changed as e:
            print(e, flush=True); stopped.append(p); continue
        canvas = np.array(Image.open(os.path.join(a.out, p + ".png")).convert("RGB"))
        up4 = np.array(Image.open(os.path.join(a.work, p + "_up4.png")).convert("RGB"))
        recs = []
        for i, sp in enumerate(t["sfx_art"]):
            n0 = len(WARN)
            try:
                canvas = render_item(canvas, up4, sp, f"{p}#{i}")
            except Exception as e:
                print(f"  {p}#{i} 실패: {type(e).__name__} {e}", flush=True)
                recs.append(dict(index=i, text=sp.get("text", ""), roi=sp.get("roi"), warn=[f"실패, 원문 그대로 남음({type(e).__name__}: {e})"])); continue
            recs.append(dict(index=i, text=sp.get("text", ""), roi=sp.get("roi"), warn=WARN[n0:]))
            x, y, w, h = [int(v * 2) for v in sp["roi"]]; q = 50
            xa, ya, xb, yb = max(0, x - q), max(0, y - q), x + w + q, y + h + q
            ca, cb = Image.fromarray(up4[ya:yb, xa:xb]), Image.fromarray(canvas[ya:yb, xa:xb])
            s = min(1, 400 / ca.width, 300 / ca.height); ca = ca.resize((max(1, int(ca.width * s)), max(1, int(ca.height * s)))); cb = cb.resize(ca.size)
            tile = Image.new("RGB", (ca.width * 2 + 4, ca.height + 14), "white"); tile.paste(ca, (0, 14)); tile.paste(cb, (ca.width + 4, 14))
            ImageDraw.Draw(tile).text((1, 1), f"{p}#{i}", fill="red"); tiles.append(tile)
        Image.fromarray(canvas).save(os.path.join(a.out, p + ".png"))
        stage.end(a.out, p, "art")
        json.dump(recs, open(rec_f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        if not a.no_webp:
            save_webp(canvas, os.path.join(a.out, p + ".webp"))
    make_sheet(a.work, tiles)
    if stopped:
        sys.exit(3)


if __name__ == "__main__":
    main()
