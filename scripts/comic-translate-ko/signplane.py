"""간판·벽·문에 '처음부터 그려진' 글씨처럼 다시 그리는 도구: 평면 원근(호모그래피) + 면의 명암·결 입히기.

왜 만들었나(트랜스메트로폴리탄 008 벽 글씨 "All Students / Must Enter Here", 2026-11-17 사용자 지적):
  글줄을 통째로 회전해 얹으면 세로획까지 같이 기울어 '돌려 붙인 스티커'처럼 보인다. 벽에 쓰인 글씨는
  ① 세로획이 벽의 세로 방향(대개 화면 세로)을 따르고 가로 글줄만 기운다(회전이 아니라 전단)
  ② 먼 쪽이 작아진다(원근, 글줄들이 한 소실점으로 모인다)
  ③ 벽의 명암·결·덧그린 먹선(빗금)이 글자 위로도 지나간다   ④ 가장자리가 원작만큼 무르다.
  그래서 원문 글자에서 그 면(quad)을 재고, 평평한 '간판 좌표'에 한글을 배치해 그린 뒤 호모그래피로 면에 붙이고,
  면의 명암비를 곱해 칠한다. handdraw.draw(persp=True)는 한 줄·세로변 고정만 됐다. 이것은 여러 줄, 기운 세로획,
  소실점, 원문 줄 배치(가운데·왼쪽 정렬, 줄 높이) 재현, 면 질감 입히기까지 한다.

  hand_<p>.py 안에서 (좌표는 출력 좌표):
    import signplane as sp
    cur, pl = sp.sign(o, cur, (725, 630, 860, 735), ["학생 전원", "이곳으로 입장"], "NanumHumanBold.ttf",
                      ink=(214, 84, 92), chk=CHK + "0")          # 마스크·재기·지우기·그리기·확인 시트 한 번에
  나눠 쓰기:
    m = sp.ink_mask(o, box, ink)            원문 글자 마스크(글자색에 가깝고 면 색보다 글자색에 더 가까운 픽셀)
    pl = sp.fit(o, m)                       글줄 기울기·세로획 기울기·소실점 -> pl["quad"], 글줄별 띠, 글자색·무른 정도·획 굵기
    sp.preview(o, pl, path)                 원본 위에 간판 격자를 겹친 3배 시트. 세로선=원문 세로획, 가로선=글줄 윗선·밑선과 나란해야 한다
    cur = sp.erase(cur, o, m, box)          면 색 곡면으로 지우기(빗금·먹선은 남긴다). 그림 위면 method="lama"
    cur = sp.paint(cur, pl, lines, font)    간판 좌표에 그려 면에 붙이고 명암·결을 입힌다

  CLI(손작업 스크립트를 쓰기 전에 판정·시험만, OUT은 건드리지 않는다):
    python -I signplane.py fit WORK 쪽 x0 y0 x1 y1 --ink 214,84,92            -> 수치 + WORK/review/crops/<쪽>_plane_<x0>_<y0>.png
    python -I signplane.py try WORK 쪽 x0 y0 x1 y1 --ink 214,84,92 --text "학생 전원|이곳으로 입장" --font NanumHumanBold.ttf
                                                                             -> ..._plane_try_<x0>_<y0>.png (원본|결과 확대)
한계: 가로 글줄만 잰다(세로쓰기 간판은 vtext로). 곡면(휘어진 현수막·원통)은 안 된다. 세로선끼리도 모이는(카메라를 위아래로 기울인)
화면은 세로 방향 하나로 근사한다.
"""
import argparse, os, sys
import numpy as np, cv2
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import lettering as L
import handdraw as hd

try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass


# ------------------------------------------------------------------ 공통
def _lab(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def _lum(a):
    a = a.astype(np.float32); return .299 * a[..., 0] + .587 * a[..., 1] + .114 * a[..., 2]


def _font(name, size):
    return L.load(L.find_font(name), int(max(4, round(size))))


def _H(H, pts):
    p = np.asarray(pts, np.float64).reshape(-1, 2); q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:3]


def _surface_color(c):
    return np.median(c.reshape(-1, 3), 0)


# ------------------------------------------------------------------ 1. 글자 마스크
def ink_mask(o, box, ink=None, tol=48, minarea=4, cond=None, surface=None):
    """box(x0,y0,x1,y1) 안 원문 글자 -> 전체 크기 bool. ink=(r,g,b) 원본에서 잰 글자색.
    글자색과의 Lab 거리 < tol 이고 면 색(box 중앙값)보다 글자색에 더 가까운 픽셀만 고른다 -> 빗금·먹선은 빠진다.
    cond=lambda R,G,B: ... 를 주면 그것을 쓴다. ink=None이면 면 색에서 먼 픽셀 중 가장 많은 색을 고른다(출력해 준다)."""
    x0, y0, x1, y1 = box; c = o[y0:y1, x0:x1]
    if cond is not None:
        m = cond(*(c[..., i].astype(int) for i in range(3)))
    else:
        Lc = _lab(c); sf = _lab(np.uint8([[surface if surface is not None else _surface_color(c)]]))[0, 0]
        ds = np.linalg.norm(Lc - sf, axis=2)
        if ink is None:
            cand = Lc[ds > 25]
            if len(cand) < 20: raise SystemExit("[signplane] 면과 다른 색 픽셀이 없다: ink를 직접 준다")
            _, lab, cen = cv2.kmeans(cand.astype(np.float32), 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, .5), 3, cv2.KMEANS_PP_CENTERS)
            best = cen[int(np.bincount(lab.ravel()).argmax())]
            rgb = (cv2.cvtColor(best[None, None].astype(np.float32), cv2.COLOR_LAB2RGB)[0, 0] * 255).round().astype(int)
            ink = tuple(int(v) for v in rgb); print(f"[signplane] 글자색 추정 {ink} (틀리면 ink=를 준다)")
        il = _lab(np.uint8([[ink]]))[0, 0]
        di = np.linalg.norm(Lc - il, axis=2)
        m = (di < tol) & (di < ds)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    keep = np.zeros(n, bool); keep[1:] = st[1:, 4] >= minarea
    full = np.zeros(o.shape[:2], bool); full[y0:y1, x0:x1] = keep[lab]
    return full


# ------------------------------------------------------------------ 2. 면 재기
def _sharp(v, sig=1.0):
    v = v - v.min(); h = np.bincount(np.round(v).astype(int)).astype(np.float64)
    if sig: h = gaussian_filter1d(h, sig)
    return float((h * h).sum())


def _search(fun, lo, hi, step, fine=.1):
    g = np.arange(lo, hi + 1e-9, step); s = np.array([fun(a) for a in g]); a0 = g[int(s.argmax())]
    g2 = np.arange(a0 - step, a0 + step + 1e-9, fine); s2 = np.array([fun(a) for a in g2])
    return float(g2[int(s2.argmax())]), float(s2.max()), s


def _runs(on):
    d = np.diff(np.r_[0, on.astype(np.int8), 0]); return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def _env(xb, yb):
    o = np.lexsort((yb, xb)); xs, ys = xb[o], yb[o]
    uc, idx = np.unique(xs, return_index=True)
    return uc.astype(np.float64), ys[idx].astype(np.float64), np.maximum.reduceat(ys, idx).astype(np.float64)


def _fit_trim(c, v):
    k = np.polyfit(c, v, 1); sel = np.ones(len(c), bool)
    for _ in range(5):
        r = v - np.polyval(k, c); med = np.median(r[sel]); mad = np.median(np.abs(r[sel] - med)) + .6
        s = np.abs(r - med) <= 2.2 * mad
        if s.sum() < 4 or np.ptp(c[s]) < .3 * np.ptp(c): break
        sel = s; k = np.polyfit(c[sel], v[sel], 1)
    return k, sel


def fit(o, mask, lean="auto", vp="auto", slope=None, merge=.4):
    """원문 글자 마스크에서 글씨가 놓인 면을 잰다. 돌려주는 dict(pl):
      quad  [TL,TR,BR,BL] 첫 줄 윗선·마지막 줄 밑선·세로획 방향의 양쪽 끝선으로 둘러싼 사각형(이미지 px)
      W, Hs 간판 좌표의 폭·높이(px),  H 간판 좌표 -> 이미지 호모그래피
      bands 글줄별 {v0, v1(윗선·밑선 높이), u0, u1(좌우 끝), uc} — 간판 좌표
      slope 글줄 기울기(도, +는 오른쪽이 아래), lean 세로획 기울기(도, +는 위가 오른쪽), vp 소실점 또는 None
      ink, ink_bot, sigma(가장자리 무른 정도), stroke(획 굵기 px), mottle(칠 얼룩 정도)
    lean: "auto" | 도(0이면 화면 세로 그대로).  vp: "auto" | None(평행) | (x, y).  slope: None이면 잰다, 도로 주면 고정."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 30: raise SystemExit("[signplane] 글자 마스크가 너무 작다(ink·tol·box를 본다)")
    xs = xs.astype(np.float64); ys = ys.astype(np.float64); xc, yc = xs.mean(), ys.mean()
    # 글줄 기울기: 기울기를 바꿔 가며 (y - t x) 분포가 가장 뾰족한 각도
    if slope is None:
        ang, _, _ = _search(lambda a: _sharp(ys - np.tan(np.radians(a)) * (xs - xc), 1.0), -60, 60, 1.0)
    else:
        ang = float(slope)
    t = np.tan(np.radians(ang)); s = ys - t * (xs - xc); s0 = s.min()
    h = gaussian_filter1d(np.bincount(np.round(s - s0).astype(int)).astype(np.float64), 1.2)
    runs = [list(r) for r in _runs(h > .10 * h.max())]
    while len(runs) > 1:                                       # 얇은 띠(아래로 처진 획·점)는 가까운 줄에 붙인다
        hts = np.array([b - a for a, b in runs]); i = int(hts.argmin())
        if hts[i] >= merge * np.median(hts): break
        if i == 0: j = 1
        elif i == len(runs) - 1: j = i - 1
        else: j = i - 1 if runs[i][0] - runs[i - 1][1] <= runs[i + 1][0] - runs[i][1] else i + 1
        a, b = sorted([i, j]); runs[a] = [runs[a][0], runs[b][1]]; del runs[b]
    sv = np.round(s - s0)
    cen = np.array([(a + b) / 2 for a, b in runs]); lab = np.abs(sv[:, None] - cen[None]).argmin(1)
    for i, (a, b) in enumerate(runs):
        lab[(sv >= a) & (sv < b)] = i
    # 줄마다: 밑선 = 열별 맨 아래의 다수(꼬리·가로획 빼고), 윗선 = 열별 맨 위의 상위 12%(대문자·올림획 높이).
    # 윗선 기울기를 따로 맞추면 대소문자 섞인 글(All Students)에서 왼쪽 대문자와 오른쪽 소문자 키를 잇는 선이 나왔다 -> 밑선 기울기에 묶는다
    bands = []
    for i in range(len(runs)):
        sel = lab == i
        if sel.sum() < 10: continue
        c, top, bot = _env(xs[sel].astype(int), ys[sel].astype(int))
        kb, sb = _fit_trim(c, bot)
        if abs(kb[0] - t) > .15: kb[0] = t; kb[1] = float(np.median(bot - t * c))     # 짧은 줄의 기울기가 튀면 전체 기울기로
        rt = top - kb[0] * c; cap = np.percentile(rt, 12); xh = np.percentile(rt, 60); bl = np.median((bot - kb[0] * c)[sb])
        xh_ratio = float((bl - xh) / max(1.0, bl - cap))              # 1에 가까우면 대문자·한글처럼 높이가 고른 글
        kt = np.array([kb[0], cap])
        bands.append(dict(px=(xs[sel], ys[sel]), top=kt, base=np.array(kb, float), cols=(c, top, bot), bsel=sb, xh=xh_ratio))
    caps = all(b["xh"] > .85 for b in bands)
    # 소실점: 가장 멀리 떨어진 두 믿을 만한 선(여러 줄이면 첫 줄과 마지막 줄의 밑선, 한 줄짜리 대문자 글이면 그 줄의 윗선·밑선)의 교점.
    # 글자 덩어리 폭의 6배보다 멀거나 글자 범위 안이면 평행으로 본다
    width = np.ptp(xs) + 1
    VP = None
    if vp == "auto":
        pair = None
        if len(bands) >= 2: pair = (bands[0]["base"], bands[-1]["base"])
        elif caps:
            c, top, _ = bands[0]["cols"]; best = None
            for da in np.arange(-.12, .1201, .004):               # 윗선 기울기: 12% 분위 회귀(핀볼 손실)를 기울기 격자로
                a_ = bands[0]["base"][0] + da; r = top - a_ * c; q = np.percentile(r, 12); e = r - q
                loss = float(np.where(e >= 0, .12 * e, -.88 * e).sum())
                if best is None or loss < best[0]: best = (loss, a_, q)
            pair = (np.array([best[1], best[2]]), bands[0]["base"])
        if pair is not None and abs(pair[0][0] - pair[1][0]) > 1e-4:
            (a1, b1), (a2, b2) = pair; X = (b2 - b1) / (a1 - a2); Y = a1 * X + b1
            if abs(X - xc) < 6 * width and not (xs.min() - .1 * width < X < xs.max() + .1 * width): VP = (float(X), float(Y))
    elif vp not in (None, "auto", "none"):
        VP = tuple(map(float, vp))
    if VP is None:
        if slope is None:
            wts = np.array([b["bsel"].sum() for b in bands], float); a = float(np.average([b["base"][0] for b in bands], weights=wts))
        else:
            a = t
        for b in bands:
            c, top, bot = b["cols"]; sb = b["bsel"]
            b["base"] = np.array([a, float(np.median((bot - a * c)[sb]))]); b["top"] = np.array([a, float(np.percentile(top - a * c, 12))])
    else:
        X, Y = VP; right = X > xc                                   # 소실점이 오른쪽이면 왼쪽 점들(x-X<0)
        for b in bands:
            c, top, bot = b["cols"]; sb = b["bsel"]; dx = c - X
            ab = float(np.median((bot[sb] - Y) / dx[sb])); b["base"] = np.array([ab, Y - ab * X])
            ai = (top - Y) / dx; at = float(np.percentile(ai, 88 if right else 12)); b["top"] = np.array([at, Y - at * X])
    def yat(k, x): return k[0] * x + k[1]
    # 세로획 기울기: 줄마다 x + k*(y - 줄가운데) 분포가 가장 뾰족한 k
    def lscore(a):
        kk = np.tan(np.radians(a)); tot = 0.0
        for b in bands:
            bx, by = b["px"]; ym = (yat(b["top"], bx) + yat(b["base"], bx)) / 2
            tot += _sharp(bx + kk * (by - ym), .7)
        return tot
    lean_gain = 0.0
    if lean == "auto":
        la, best, _ = _search(lscore, -35, 35, 1.0)
        s0_ = lscore(0.0); lean_gain = best / max(1e-9, s0_) - 1
        if os.environ.get("SIGNPLANE_DEBUG"): print("[debug] lean", la, best, s0_, [round(lscore(v) / s0_, 3) for v in range(-20, 21, 4)])
        if abs(la) < 1.5 or lean_gain < .01: la = 0.0
    else:
        la = float(lean)
    k = np.tan(np.radians(la))
    up = xs + k * (ys - yc); cL, cR = np.percentile(up, .3), np.percentile(up, 99.7)
    def corner(line, c):
        x = (c - k * (line[1] - yc)) / (1 + k * line[0]); return [x, yat(line, x)]
    T, B = bands[0]["top"], bands[-1]["base"]
    quad = np.array([corner(T, cL), corner(T, cR), corner(B, cR), corner(B, cL)], np.float64)
    W = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2
    Hs = (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2
    Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [W, 0], [W, Hs], [0, Hs]]), quad.astype(np.float32)).astype(np.float64)
    Hi = np.linalg.inv(Hm)
    out_b = []
    for b in bands:
        bx, by = b["px"]; xq = np.linspace(bx.min(), bx.max(), 5)
        vt = _H(Hi, np.c_[xq, yat(b["top"], xq)])[:, 1].mean(); vb = _H(Hi, np.c_[xq, yat(b["base"], xq)])[:, 1].mean()
        u = _H(Hi, np.c_[bx, by])[:, 0]; u0, u1 = np.percentile(u, .5), np.percentile(u, 99.5)
        out_b.append(dict(v0=float(vt), v1=float(vb), u0=float(u0), u1=float(u1), uc=float((u0 + u1) / 2), xh=b["xh"]))
    # 글자색·무른 정도·획 굵기·얼룩
    x0, y0 = int(max(0, xs.min() - 6)), int(max(0, ys.min() - 6)); x1, y1 = int(xs.max() + 7), int(ys.max() + 7)
    crop, mc = o[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    me = hd.measure(crop, mc)
    # 글자색: 마스크에는 면 색과 섞인 가장자리가 들어 있어 옅게 나온다(008: 230,113,105 vs 속 219,93,88) ->
    # 면 색에서 가장 먼 40%(칠이 온전히 덮인 속)의 중앙값. 가장자리는 그릴 때 안티에일리어스·흐림이 다시 만든다
    sf = _lab(np.uint8([[_surface_color(crop[~mc]) if (~mc).any() else _surface_color(crop)]]))[0, 0]
    dsf = np.linalg.norm(_lab(crop) - sf, axis=2); dm = dsf[mc]
    deep = mc & (dsf >= np.percentile(dm, 60)) if mc.sum() > 30 else mc
    px_ = crop[deep].astype(np.float64); yy_ = np.nonzero(deep)[0]
    ink_top = np.median(px_[yy_ <= np.median(yy_)], 0) if len(px_) > 10 else np.median(px_, 0)
    ink_bot = np.median(px_[yy_ > np.median(yy_)], 0) if len(px_) > 10 else ink_top
    if np.abs(ink_top - ink_bot).max() < 12: ink_top = ink_bot = np.median(px_, 0)      # 차이가 작으면 한 색
    # 획 굵기: 칠이 반 이상 덮인 픽셀(면 색과 글자색의 중간보다 글자색 쪽)만으로 잰다. 마스크 전체로 재면 번진 가장자리까지 들어가 두껍게 나온다
    half = mc & (dsf >= .5 * np.linalg.norm(_lab(np.uint8([[ink_top]]))[0, 0] - sf))
    dt = cv2.distanceTransform(half.astype(np.uint8), cv2.DIST_L2, 5)
    stroke = float(2 * np.percentile(dt[half], 90) + .5) if half.sum() > 10 else 2.0
    mott = 0.0
    if deep.sum() > 40:                                        # 칠 얼룩: 속 픽셀끼리의 낮은 주파수 밝기 차이만
        lu = _lum(crop); sg = max(1.0, stroke / 2)
        num = cv2.GaussianBlur(lu * deep, (0, 0), sg); den = cv2.GaussianBlur(deep.astype(np.float32), (0, 0), sg) + 1e-6
        lb = (num / den)[deep]; mott = float(min(.06, lb.std() / max(1.0, lb.mean())))
    hl = [b["v1"] - b["v0"] for b in out_b]; hl_img = []
    for b in bands:
        bx, _ = b["px"]; xm = (bx.min() + bx.max()) / 2; hl_img.append(yat(b["base"], xm) - yat(b["top"], xm))
    lrat = None
    if len(bands):
        xa, xb_ = quad[0][0], quad[1][0]
        hL = yat(B, xa) - yat(T, xa); hR = yat(B, xb_) - yat(T, xb_); lrat = float(hR / max(1e-6, hL))
    sl = float(np.degrees(np.arctan(np.mean([b["base"][0] for b in bands]))))
    # 원문이 먹선(빗금)·면 경계와 띄운 거리: paint의 충돌 피하기가 적어도 이만큼(×.8)은 띄운다.
    # 고정 여유 2.7px로는 008 "이"가 빗금에 아슬아슬하게 붙었다(원문 M은 더 떨어져 있었다)
    lh = float(np.mean(hl_img)) if hl_img else float(Hs); mg = int(2 * lh)
    gx0, gy0 = max(0, int(xs.min()) - mg), max(0, int(ys.min()) - mg)
    gx1, gy1 = min(o.shape[1], int(xs.max()) + mg + 1), min(o.shape[0], int(ys.max()) + mg + 1)
    reg = o[gy0:gy1, gx0:gx1].astype(np.float32); mk = mask[gy0:gy1, gx0:gx1]
    ob = _obstacles(reg, exclude=cv2.dilate(mk.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)   # 원문 글자와 번진 가장자리는 뺀다
    gap = float(np.percentile(cv2.distanceTransform((~ob).astype(np.uint8), cv2.DIST_L2, 5)[mk], 2)) if ob.any() and mk.any() else None
    pl = dict(quad=quad, W=float(W), Hs=float(Hs), H=Hm, bands=out_b, slope=sl, lean=float(la), lean_gain=float(lean_gain), vp=VP, caps=bool(caps),
              ink=tuple(int(v) for v in ink_top), ink_bot=tuple(int(v) for v in ink_bot),
              sigma=float(me["sigma"]), grain=float(me["grain"]), stroke=stroke, mottle=mott,
              line_h=lh, height_ratio=lrat, gap=gap)
    return pl


def describe(pl):
    q = np.round(pl["quad"]).astype(int).tolist()
    vp = "평행(소실점 멂)" if pl["vp"] is None else f"({pl['vp'][0]:.0f}, {pl['vp'][1]:.0f})"
    s = [f"[plane] 글줄 기울기 {pl['slope']:+.1f}°, 세로획 기울기 {pl['lean']:+.1f}°(+는 위가 오른쪽, 뾰족함 +{pl['lean_gain']*100:.0f}%), 소실점 {vp}, "
         f"오른쪽/왼쪽 높이비 {pl['height_ratio']:.2f}, {'대문자·고른 높이' if pl['caps'] else '소문자 섞임'}",
         f"[plane] quad {q}  간판 좌표 {pl['W']:.0f}x{pl['Hs']:.0f}",
         f"[plane] 글줄 {len(pl['bands'])}개: " + ", ".join(f"높이 {b['v1']-b['v0']:.0f} 가운데 {b['uc']:.0f} (왼 {b['u0']:.0f}~오른 {b['u1']:.0f})" for b in pl["bands"]),
         f"[plane] 글자색 {pl['ink']} (아래 {pl['ink_bot']}), 무른 정도 sigma {pl['sigma']:.2f}, 획 굵기 {pl['stroke']:.1f}px "
         f"(글줄 높이의 {pl['stroke']/max(1,pl['line_h']):.2f}), 칠 얼룩 {pl['mottle']:.3f}, "
         f"원문과 먹선·면 경계 사이 {'(가까이 없음)' if pl.get('gap') is None else f'{pl[chr(103)+chr(97)+chr(112)]:.1f}px'}"]
    return "\n".join(s)


def preview(o, pl, path, scale=3, pad=24, cur=None):
    """원본(또는 cur) 위에 간판 격자를 겹친 확대 시트. 초록=quad, 하늘=세로 방향(원문 세로획과 나란해야), 노랑=글줄 윗선, 자주=밑선."""
    img = o if cur is None else cur
    q = pl["quad"]; H = pl["H"]; Hh, Ww = img.shape[:2]
    x0, y0 = int(max(0, q[:, 0].min() - pad)), int(max(0, q[:, 1].min() - pad))
    x1, y1 = int(min(Ww, q[:, 0].max() + pad)), int(min(Hh, q[:, 1].max() + pad))
    big = Image.fromarray(img[y0:y1, x0:x1]).resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.LANCZOS)
    d = ImageDraw.Draw(big)
    def P(pts): return [((x - x0) * scale, (y - y0) * scale) for x, y in pts]
    for u in np.linspace(0, pl["W"], 9):
        d.line(P(_H(H, [[u, -pl["Hs"] * .15], [u, pl["Hs"] * 1.15]])), fill=(0, 200, 255), width=1)
    for b in pl["bands"]:
        d.line(P(_H(H, [[-pl["W"] * .05, b["v0"]], [pl["W"] * 1.05, b["v0"]]])), fill=(255, 220, 0), width=1)
        d.line(P(_H(H, [[-pl["W"] * .05, b["v1"]], [pl["W"] * 1.05, b["v1"]]])), fill=(230, 0, 230), width=1)
    d.line(P(list(q) + [q[0]]), fill=(0, 220, 0), width=2)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); big.save(path)
    return path


# ------------------------------------------------------------------ 3. 지우기
def _fill_surface(cur, box, hole, surf, seed=0):
    """고른 면 채우기: 3차 곡면 + 둘레와의 차이(낮은 주파수)를 안쪽으로 이어 붙임 + 둘레만큼의 고운 결.
    hd.erase_surface는 흰 잡음을 넣어, 업스케일로 매끈한 벽에서 지운 자리가 원문 모양의 점무늬로 보였다(008, 2026-11-17)."""
    x0, y0, x1, y1 = box; c = cur[y0:y1, x0:x1].astype(np.float64); h, w = hole.shape
    if surf.sum() < 30:
        full = np.zeros(cur.shape[:2], np.uint8); full[y0:y1, x0:x1] = hole * 255
        return cv2.inpaint(cur, full, 4, cv2.INPAINT_TELEA)
    def feats(y, x):
        y = y / h; x = x / w
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, x ** 3, y ** 3, x * x * y, x * y * y], 1)
    gy, gx = np.mgrid[0:h, 0:w]; Fg = feats(gy.ravel().astype(float), gx.ravel().astype(float))
    def fitF(sm):
        ys, xs = np.nonzero(sm); Fs = feats(ys.astype(float), xs.astype(float))
        return np.stack([(Fg @ np.linalg.lstsq(Fs, c[ys, xs, ch], rcond=None)[0]).reshape(h, w) for ch in range(3)], 2)
    F = fitF(surf)
    # 표본 다듬기: 곡면과 색차 10 넘게 다른 픽셀(흐린 빗금 가장자리 등)을 빼고 다시 맞춘다. 중앙값 색과 색차 22 기준만으로는
    # 흐린 빗금(밝기가 면의 75~90%)이 면으로 잡혀, 그 어두운 값이 지운 자리 안으로 번져 회색 얼룩이 됐다(008 M 왼발)
    s2 = surf & (np.linalg.norm(_lab(np.clip(c, 0, 255).astype(np.uint8)) - _lab(np.clip(F, 0, 255).astype(np.uint8)), axis=2) < 10)
    if s2.sum() >= 30: surf = s2; F = fitF(surf)
    sw = (cv2.erode(surf.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0).astype(np.float32)[..., None]   # 면 픽셀만으로(먹선 둘레 1px도 뺀다)
    R = cv2.GaussianBlur(((c - F) * sw).astype(np.float32), (0, 0), 1.2) / (cv2.GaussianBlur(sw[..., 0], (0, 0), 1.2)[..., None] + 1e-3)
    unk = (hole | ~surf).astype(np.uint8) * 255                 # 지울 자리 + 먹선(면이 아닌 것)은 잇지 않는다
    Ri = np.stack([cv2.inpaint(np.clip(R[..., ch] + 128, 0, 255).astype(np.uint8), unk, 5, cv2.INPAINT_TELEA).astype(np.float32) - 128
                   for ch in range(3)], 2)
    # 둘레의 고운 결: 면 안쪽(먹선·글자에서 2px 이상 떨어진 곳)의 고주파를 MAD로 잰다. 그냥 표준편차는 경계가 섞여 10쯤(실제 0.5) 나와
    # 지운 자리가 얼룩덜룩했다
    hf = c - cv2.GaussianBlur(c.astype(np.float32), (0, 0), 1.5)
    core = cv2.erode(surf.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    v = hf[core] if core.sum() > 50 else hf[surf]
    sd = 1.4826 * np.median(np.abs(v - np.median(v, 0)), 0)
    rng = np.random.default_rng(seed); n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), .8)
    n = n / (n.std() + 1e-6)
    fill = F + Ri + n[..., None] * sd[None, None]
    out = cur.copy(); sub = out[y0:y1, x0:x1]; sub[hole] = np.clip(fill[hole], 0, 255).astype(np.uint8)
    return out


def erase(cur, o, mask, box, method="surface", grow=None, protect_dark=True):
    """원문 글자 자리를 지운다. method: surface(고른 면: 3차 곡면 + 둘레 차이 이어 붙이기 + 둘레만큼의 결) | lama(그림 위) | telea.
    protect_dark: 면보다 훨씬 어두운 먹선·빗금은 지울 자리에서 빼서 남긴다(벽 빗금이 글자 옆을 지나갈 때)."""
    x0, y0, x1, y1 = box; mc = mask[y0:y1, x0:x1]
    if grow is None:
        dt = cv2.distanceTransform(mc.astype(np.uint8), cv2.DIST_L2, 5)
        sw = 2 * np.percentile(dt[mc], 90) if mc.any() else 2
        grow = int(max(3, round(.8 * sw + 1)))
    hole = cv2.dilate(mc.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))) > 0
    c = o[y0:y1, x0:x1]; sf = _surface_color(c)
    if protect_dark:
        # 남길 것: 글자색과 면 색의 섞임(글자 가장자리)으로 설명되지 않고 면보다 어두운 픽셀 = 빗금·먹선.
        # 전에는 '면 밝기 60% 미만'만 남겨, 가늘고 흐린 빗금(면의 60~90%)이 글자 옆에서 지워졌다(008). 그러면 충돌 피하기도
        # 그 빗금을 못 보고 새 글자를 그 자리에 놓았다
        Lc = _lab(c); sl = _lab(np.uint8([[sf]]))[0, 0]
        dsf = np.linalg.norm(Lc - sl, axis=2)
        il = np.median(Lc[mc & (dsf >= np.percentile(dsf[mc], 60))], 0) if mc.sum() > 10 else sl
        d = il - sl; t = np.clip(((Lc - sl) @ d) / max(1e-6, float(d @ d)), 0, 1)
        res = np.linalg.norm(Lc - (sl + t[..., None] * d), axis=2)
        core = cv2.dilate(mc.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        keep = (((res > 12) & (_lum(c) < .92 * _lum(sf[None, None])[0, 0])) | (_lum(c) < .6 * _lum(sf[None, None])[0, 0])) & ~core
        # 지울 자리 밖의 먹선과 이어진 덩어리만 남긴다. 지울 자리 안에 고립된 덩어리는 글자색과 빗금이 섞인 가장자리라
        # 남기면 회색 얼룩이 됐다(008 M 왼발)
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8))
        kp = np.zeros(n_, bool); kp[np.unique(lab_[keep & ~hole])] = True; kp[0] = False
        kp &= np.r_[False, st_[1:, 4] >= 3]
        hole &= ~kp[lab_]
    if method == "surface":
        near = np.linalg.norm(_lab(c) - _lab(np.uint8([[sf]]))[0, 0], axis=2) < 22
        return _fill_surface(cur, box, hole, near & ~hole)
    full = np.zeros(cur.shape[:2], np.uint8); full[y0:y1, x0:x1] = hole * 255
    if method == "lama":
        from sfx_art import lama
        return lama(cur, full)
    return cv2.inpaint(cur, full, 3, cv2.INPAINT_TELEA)


# ------------------------------------------------------------------ 4. 그리기
def _noise(shape, wl, rng):
    h, w = shape; s = max(2, int(wl))
    n = rng.normal(0, 1, (h // s + 3, w // s + 3)).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC); return n / (n.std() + 1e-6)


def _ink_box(f, text):
    """글줄 잉크 상자(한글이 있으면 한글만 기준)와 획 굵기 비율."""
    ref = "".join(ch for ch in text if "가" <= ch <= "힣") or text.replace(" ", "")
    S = f.size; Lm = Image.new("L", (int(S * (len(ref) + 2)), S * 3), 0)
    ImageDraw.Draw(Lm).text((S, S * 2), ref, font=f, fill=255, anchor="ls")
    a = np.array(Lm); ys, xs = np.nonzero(a > 127)
    if not len(ys): return S * .8, S * .8, .1
    hgt = ys.max() - ys.min() + 1; top_off = (S * 2) - ys.min(); bot_off = ys.max() - S * 2   # 기준선 위/아래
    dt = cv2.distanceTransform((a > 127).astype(np.uint8), cv2.DIST_L2, 5)
    sw = 2 * np.percentile(dt[a > 127], 90) + .5
    return float(top_off), float(bot_off), float(sw / hgt)


def _render_line(text, f, ss_scale, hand, squash, track, rng):
    """글자마다 그려 붙인 한 줄(알파 0~255 float). 기준선은 y=base. 돌려준다: arr, base, 잉크 x0, x1."""
    S = f.size; pad = int(S * .6)
    adv = [f.getlength(ch) * squash for ch in text]
    Wl = int(sum(adv) + track * S * max(0, len(text) - 1) + 2 * pad + S); Hl = int(S * 2 + 2 * pad); base = pad + int(S * 1.25)
    out = np.zeros((Hl, Wl), np.float32); x = float(pad)
    for ch, a in zip(text, adv):
        if ch.strip():
            g = Image.new("L", (int(S * 2.2), Hl), 0); ImageDraw.Draw(g).text((S * .4, base), ch, font=f, fill=255, anchor="ls")
            g = np.array(g, np.float32); gw = g.shape[1]
            js = 1 + hand * rng.uniform(-.05, .05); rot = hand * rng.uniform(-3.0, 3.0); dy = hand * rng.uniform(-.035, .035) * S
            cx, cy = S * .4 + f.getlength(ch) / 2, base - S * .4
            R3 = np.vstack([cv2.getRotationMatrix2D((cx, cy), rot, js), [0, 0, 1]])
            Q3 = np.array([[squash, 0, cx * (1 - squash)], [0, 1, 0], [0, 0, 1]])      # 글자 가운데를 두고 가로로만 납작하게
            A = (Q3 @ R3)[:2]; A[1, 2] += dy
            g = cv2.warpAffine(g, A, (gw, Hl), flags=cv2.INTER_LINEAR)
            ox = int(round(x - (cx + (S * .4 - cx) * squash))); xa, xb = max(0, ox), min(Wl, ox + gw)
            if xb > xa: out[:, xa:xb] = np.maximum(out[:, xa:xb], g[:, xa - ox:xb - ox])
        x += a + track * S
    cols = np.nonzero(out.max(0) > 127)[0]
    return out, base, (int(cols[0]), int(cols[-1])) if len(cols) else (0, 1)


def _surface_fit(bg, seed=0):
    """영역의 매끈한 면 색(중앙값 색에 가까운 픽셀에 2차 곡면). 면이 25% 미만이면 중앙값 한 색."""
    Lb = _lab(np.clip(bg, 0, 255).astype(np.uint8)); med = np.median(Lb.reshape(-1, 3), 0); near = np.linalg.norm(Lb - med, axis=2) < 20
    hh, ww = near.shape
    if near.sum() <= .25 * near.size:
        return np.broadcast_to(np.median(bg.reshape(-1, 3), 0), bg.shape).astype(np.float32)
    rng = np.random.default_rng(seed)
    yy, xx = np.nonzero(near); sel = rng.choice(len(yy), min(len(yy), 6000), replace=False); yy, xx = yy[sel], xx[sel]
    def feats(y, x):
        y = y / max(1, hh); x = x / max(1, ww); return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    gy, gx = np.mgrid[0:hh, 0:ww]; Fg = feats(gy.ravel().astype(np.float64), gx.ravel().astype(np.float64))
    Fs_ = feats(yy.astype(np.float64), xx.astype(np.float64))
    return np.stack([(Fg @ np.linalg.lstsq(Fs_, bg[yy, xx, ch], rcond=None)[0]).reshape(hh, ww) for ch in range(3)], 2).astype(np.float32)


def _obstacles(reg, exclude=None):
    """면이 아닌 것(먹선·빗금·면 경계·다른 그림): 매끈한 면 색과 색차 15 초과이거나 밝기 85% 미만. 3px 미만 잡티는 뺀다.
    008 빗금은 가늘고 흐려 밝기가 면의 60~90%였다 -> 60% 기준으로는 조각만 잡혀 '이'가 빗금에 붙었다."""
    S_ = _surface_fit(reg)
    ob = (np.linalg.norm(_lab(np.clip(reg, 0, 255).astype(np.uint8)) - _lab(np.clip(S_, 0, 255).astype(np.uint8)), axis=2) > 15) | (_lum(reg) < .85 * _lum(S_))
    if exclude is not None: ob &= ~exclude
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(ob.astype(np.uint8)); kp = np.zeros(n_, bool); kp[1:] = st_[1:, 4] >= 3
    return kp[lab_]


def paint(cur, pl, lines, font, size="auto", color=None, align="auto", hand=.12, round_=0.0, soft=None,
          inherit=1.0, mottle=None, grain=0.0, occlude=None, clip=None, squash=1.0, track=0.0,
          outline=None, ow=0.0, wear=0.0, seed=0, ss=4, slots=None, fill=1.25, avoid=True, shift=.3, clear=None, info=False):
    """pl(fit 결과)의 면에 lines(줄 목록)를 그린다. cur: HxWx3 uint8(지운 뒤). 돌려주는 값: 새 배열 (info=True면 (배열, 정보)).
      size     원문 글줄 높이(대문자·올림획 윗선~밑선) 대비 한글 잉크 높이. 1.0 = 같게. auto: 대문자·한글처럼 고른 글이면 1.0,
               소문자가 섞인 글이면 0.55+0.5×(소문자 키/대문자 키)(보통 .88) — 한글 덩어리는 빽빽해 대문자 키에 맞추면 커 보인다.
               줄이 폭을 넘으면 모든 줄을 같이 줄인다
      color    글자색 하나 또는 (위색, 아래색). None이면 원문에서 잰 색
      align    auto(원문 줄들이 가운데/왼쪽/오른쪽 중 어디에 맞춰졌는지 재서 따른다) | c | l | r
      hand     글자별 크기·기울기·높이 흔들림 + 윤곽 흔들림(0~1, 손글씨 간판 .15~.3, 인쇄 0)
      round_   모서리 굴림(간판 좌표 px)  soft  가장자리 흐림(기본 원문 sigma×0.8)
      inherit  면의 명암·결·먹선을 글자에 곱하는 정도(0 = 단색으로 얹기, 1 = 벽에 칠한 것처럼). 기본 1
      mottle   칠 얼룩(기본 원문에서 잰 값×0.5)  grain  화면 입자(기본 0: 면의 결은 inherit가 가져온다)
      fill     가장 긴 줄이 원문 글자 덩어리 폭의 몇 배까지 나가도 되나(기본 1.25). 넘으면 모든 줄을 같이 줄인다.
               원문 여백을 꼭 지켜야 하면(간판 테두리 안) .95
      avoid    충돌 피하기(기본 켬): 새 글자가 먹선(빗금)·면 경계·clip 밖에 닿으면 크기를 줄이기 전에 글줄 방향으로
               빈 면 쪽으로 가장 적게 옮긴다(최대 shift×원문 폭, 기본 .3). 그래도 닿으면 5%씩 줄인다(80%까지).
               clear  먹선과 띄울 여유 px(기본: 원문이 띄운 거리×.8, 획 굵기×.6~×2 사이). 면에 선·무늬가 8% 넘게 많으면(벽돌 등) 건너뛴다
      occlude  bool 마스크(전체 크기): 글자보다 앞에 있는 것(인물·기둥) — 그 뒤로 그린다
      clip     [(x,y),...] 다각형: 간판 면 밖으로 글자가 나가지 않게 자른다
      squash   간판이 아주 비스듬해 원문 글자가 납작하게 줄어든 만큼(1 = 그대로). 응축된 글씨체 흉내에는 쓰지 말고 글꼴로 맞춘다
      outline/ow  외곽선 색·굵기(간판 좌표 px, 면을 따라 먼 쪽이 가늘어진다)   wear  낡은 칠 벗겨짐 0~1
      slots    [(v0, v1), ...] 줄 자리(간판 좌표)를 직접 줄 때. 기본: 줄 수가 원문과 같으면 원문 줄 자리, 다르면 전체 높이를 나눈다"""
    rng = np.random.default_rng(seed)
    if isinstance(lines, str): lines = lines.split("\n")
    W, Hs, Hm, bands = pl["W"], pl["Hs"], pl["H"], pl["bands"]
    N = len(lines)
    # 줄 자리
    if slots is None:
        if N == len(bands):
            slots = [(b["v0"], b["v1"]) for b in bands]
        else:
            V0, V1 = bands[0]["v0"], bands[-1]["v1"]
            if len(bands) >= 2:
                hh = np.mean([b["v1"] - b["v0"] for b in bands]); lead = (bands[1]["v0"] - bands[0]["v0"]) / max(1, hh)
            else:
                lead = 1.35
            hb = float(np.mean([b["v1"] - b["v0"] for b in bands]))
            h = min(hb, (V1 - V0) / (N + (N - 1) * (lead - 1)))           # 줄이 줄면 원문 줄 높이를 넘지 않고 가운데로
            tot = N * h + (N - 1) * (lead - 1) * h; top0 = (V0 + V1) / 2 - tot / 2
            slots = [(top0 + i * lead * h, top0 + i * lead * h + h) for i in range(N)]
    if align == "auto":
        if len(bands) >= 2:
            sp_ = {k: np.ptp([b[key] for b in bands]) for k, key in (("c", "uc"), ("l", "u0"), ("r", "u1"))}
            align = min(sp_, key=sp_.get)
        else:
            align = "c"
    if N == len(bands):
        refs = [{"c": b["uc"], "l": b["u0"], "r": b["u1"]}[align] for b in bands]
    else:
        u0 = min(b["u0"] for b in bands); u1 = max(b["u1"] for b in bands)
        refs = [{"c": (u0 + u1) / 2, "l": u0, "r": u1}[align]] * N
    # 글자 크기: 한글 잉크 높이 = 줄 자리 높이 × size (자리 높이가 비슷하면 같은 크기로)
    fpath = L.find_font(font); f200 = _font(fpath, 200)
    tops, bots, swr = zip(*[_ink_box(f200, t) for t in lines])
    hts = [s[1] - s[0] for s in slots]
    if size == "auto":
        xr = float(np.mean([b.get("xh", 1.0) for b in bands])); size = 1.0 if xr > .85 else float(min(1.0, .55 + .5 * xr))
    Fs = [h * size * 200 / max(1.0, tp + bt) for h, tp, bt in zip(hts, tops, bots)]
    if np.ptp(hts) < .15 * np.mean(hts): Fs = [float(np.mean(Fs))] * N
    # 폭 맞추기
    def widths(scale):
        out = []
        for t, F in zip(lines, Fs):
            f = _font(fpath, F * scale * ss)
            out.append((sum(f.getlength(ch) for ch in t) * squash + track * f.size * max(0, len(t) - 1)) / ss)
        return out
    wl = widths(1.0); k = min(1.0, W * fill / max(wl))
    if k < .999: print(f"[signplane] 가장 긴 줄이 원문 폭×{fill:g}보다 길어 모든 줄을 {k:.2f}배로 줄였다(번역을 줄이면 원문 크기를 지킨다)")
    if k < .6: print("[signplane][warn] 0.6배 미만: 글자가 원문보다 많이 작다. 번역을 줄이거나 줄을 나눈다")
    # 획 굵기 비교
    # 획 굵기 비교: 한글은 한 글자 안에 획이 많아 같은 굵기 느낌이 '획/높이' 기준으로 라틴·가나의 약 0.65배다
    #   (008: 원문 라틴 0.205, NanumHumanRegular 0.089는 가늘어 보였고 Bold 0.107이 맞았다)
    orig_r = pl["stroke"] / max(1.0, pl["line_h"]) * (1.0 if pl.get("hangul") else .65); new_r = float(np.mean(swr))
    if abs(new_r / max(1e-3, orig_r) - 1) > .3:
        print(f"[signplane][weight] 원문 굵기에 맞는 한글 획/높이 ≈{orig_r:.3f}, 이 글꼴 {new_r:.3f} — {'더 가는' if new_r > orig_r else '더 굵은'} 글꼴을 고려한다(늘리거나 굵게 하지 않는다)")
    # 간판 좌표 캔버스(ss배). 크기를 바꿔 다시 그릴 수 있게 함수로
    # 충돌 피하기 여유: 원문이 먹선과 띄운 거리×.8(최소 획×.6·2px, 최대 획×2)
    lo_ = max(2.0, .6 * pl["stroke"])
    c_ = (float(np.clip(.8 * pl["gap"], lo_, 2 * pl["stroke"])) if pl.get("gap") is not None else lo_) if clear is None else float(clear)
    # 캔버스 여백: 세로 Pv, 가로 Pu = 기본 + 폭을 넓힌 만큼(fill) + 여유. 전에는 가로도 P뿐이라 fill로 넓힌 줄과 여유 띠가
    # 캔버스 가장자리에서 잘려, 충돌 검사가 그 부분을 못 보고 '이'를 빗금 2px 옆에 놓았다(008)
    Pv = float(max(12, .6 * max(hts))); Pu = Pv + max(0.0, fill - 1) * W / 2 + c_ + 4
    Wc1, Hc1 = int(np.ceil(W + 2 * Pu)), int(np.ceil(Hs + 2 * Pv)); Wc, Hc = Wc1 * ss, Hc1 * ss
    def build(kk):
        rng = np.random.default_rng(seed)
        A = np.zeros((Hc, Wc), np.float32); vfield = np.zeros((Hc, Wc), np.float32)
        for i, (t, F) in enumerate(zip(lines, Fs)):
            f = _font(fpath, F * kk * ss); arr, base, (ix0, ix1) = _render_line(t, f, ss, hand, squash, track, rng)
            tp, bt, _ = _ink_box(f, t)
            v0, v1 = slots[i]; vc = (v0 + v1) / 2 + Pv
            oy = int(round(vc * ss - (base - (tp - bt) / 2)))              # 한글 잉크 상자의 가운데를 자리 가운데에
            u = refs[i] + Pu; inkw = ix1 - ix0
            ox = int(round({"c": u * ss - inkw / 2, "l": u * ss, "r": u * ss - inkw}[align] - ix0))
            h_, w_ = arr.shape; ya, yb, xa, xb = max(0, oy), min(Hc, oy + h_), max(0, ox), min(Wc, ox + w_)
            if ya < yb and xa < xb:
                A[ya:yb, xa:xb] = np.maximum(A[ya:yb, xa:xb], arr[ya - oy:yb - oy, xa - ox:xb - ox])
            yy = np.arange(Hc, dtype=np.float32)[:, None] / ss - Pv
            rows = (yy >= v0 - (v1 - v0) * .3) & (yy <= v1 + (v1 - v0) * .3)
            vfield = np.where(rows, np.clip((yy - v0) / max(1, v1 - v0), 0, 1), vfield)
        A /= 255.0
        sw_flat = max(1.0, float(np.mean(swr)) * np.mean(hts) * kk * size) * ss     # 그린 획 굵기(캔버스 px)
        if round_ > 0:
            A = cv2.GaussianBlur(A, (0, 0), round_ * ss); A = np.clip((A - .5) * 3 / max(1, round_ * ss) * 1.5 + .5, 0, 1)
        if hand > 0:
            amp = float(hand * max(.5, .22 * sw_flat / ss) * ss); yy, xx = np.mgrid[0:Hc, 0:Wc].astype(np.float32)
            A = cv2.remap(A, (xx + amp * _noise(A.shape, 5 * sw_flat, rng)).astype(np.float32),
                          (yy + amp * _noise(A.shape, 5 * sw_flat, rng)).astype(np.float32), cv2.INTER_LINEAR)
        if wear > 0:
            A *= np.clip(1 - wear * np.maximum(0, _noise(A.shape, 3 * sw_flat, rng)), 0, 1)
        mot = (pl["mottle"] * .5 if mottle is None else mottle) * _noise(A.shape, 1.5 * sw_flat, rng)
        Ao = np.zeros_like(A)
        if outline is not None and ow > 0:
            dt = cv2.distanceTransform((A < .5).astype(np.uint8), cv2.DIST_L2, 5); Ao = np.clip(ow * ss - dt + .5, 0, 1); Ao[A >= .5] = 0
        return A, Ao, vfield, mot
    A, Ao, vfield, mot = build(k)
    # 충돌 피하기(사용자 기준, 2026-11-17): 새 글자가 먹선(빗금)·면 경계·간판 밖에 닿으면 크기를 줄이기 전에
    # 글줄 방향으로 빈 면 쪽으로 가장 적게 옮긴다. 옮겨도 안 되면 그때 5%씩 줄인다(원래 크기의 80%까지)
    du = 0; Hh, Ww = cur.shape[:2]; searched = False
    if avoid:
        E = int(max(4, shift * W)); We = Wc1 + 2 * E
        Me = Hm @ np.array([[1, 0, -Pu - E], [0, 1, -Pv], [0, 0, 1]], np.float64)          # 넓힌 캔버스(1배) -> 이미지
        ce = _H(Me, [[0, 0], [We, 0], [We, Hc1], [0, Hc1]])
        rx0, ry0 = int(max(0, ce[:, 0].min() - 3)), int(max(0, ce[:, 1].min() - 3))
        rx1, ry1 = int(min(Ww, ce[:, 0].max() + 4)), int(min(Hh, ce[:, 1].max() + 4))
        reg = cur[ry0:ry1, rx0:rx1].astype(np.float32)
        obst = _obstacles(reg)
        if occlude is not None: obst &= ~occlude[ry0:ry1, rx0:rx1]                               # 앞을 가린 것은 그 뒤로 그리므로 피하지 않는다
        Mr = np.array([[1, 0, -rx0], [0, 1, -ry0], [0, 0, 1]], np.float64) @ Me
        def to_sign(mk, border):
            return cv2.warpPerspective(mk.astype(np.uint8), Mr, (We, Hc1), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=border) > 0
        O = to_sign(obst, 0)
        dens = O[int(Pv):int(Pv + Hs), E + int(Pu):E + int(Pu + W)].mean()           # 면 무늬 밀도는 그림의 선만으로(clip·화면 밖 제외)
        O |= to_sign(np.zeros(obst.shape, bool), 1)                                    # 화면 밖은 못 그린다
        if clip is not None:
            cmk = np.zeros(obst.shape, np.uint8); cv2.fillPoly(cmk, [np.round(np.asarray(clip, np.float64) - [rx0, ry0]).astype(np.int32)], 1)
            O |= to_sign(cmk == 0, 1)
        if os.environ.get("SIGNPLANE_DEBUG"):
            Image.fromarray((O * 255).astype(np.uint8)).save("debug_O.png"); Image.fromarray((obst * 255).astype(np.uint8)).save("debug_obst.png")
        if dens > .08:
            print(f"[signplane] 면에 선·무늬가 많아({dens:.0%}) 충돌 피하기를 건너뛴다(벽돌·나뭇결 등). 자리는 원문 그대로")
        else:
            searched = True
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(c_)) + 1, 2 * int(round(c_)) + 1))
            def foot(A_, Ao_):
                f_ = cv2.resize(np.maximum(A_, Ao_), (Wc1, Hc1), interpolation=cv2.INTER_AREA) > .12
                return cv2.dilate(f_.astype(np.uint8), ker) > 0
            order = [0] + [s_ * d for d in range(1, E + 1) for s_ in (1, -1)]
            best = None; k0 = k; first = (A, Ao, vfield, mot)
            ovl0 = int((foot(A, Ao) & O[:, E:E + Wc1]).sum())
            for kk in [k0 * f_ for f_ in (1.0, .95, .9, .85, .8)]:
                cand = first if kk == k0 else build(kk)
                Fp = foot(cand[0], cand[1])
                for d in order:
                    if int((Fp & O[:, E + d:E + d + Wc1]).sum()) == 0: best = (0, kk, d, cand); break
                if best: break
            if best is None:                          # 피할 자리가 없으면 원래 자리·크기 그대로(겹침이 조금 줄어드는 먼 자리로 끌고 가지 않는다)
                best = (ovl0, k0, 0, first)
            ovl, kk, du, (A, Ao, vfield, mot) = best
            if os.environ.get("SIGNPLANE_DEBUG"):
                Fp = foot(A, Ao); dbg = np.dstack([O * 255, np.zeros_like(O, np.uint8), np.zeros_like(O, np.uint8)]).astype(np.uint8)
                dbg[:, E + du:E + du + Wc1, 1] = Fp * 255; Image.fromarray(dbg).resize((We * 4, Hc1 * 4), Image.NEAREST).save("debug_fit.png")
            if kk != k0:
                print(f"[signplane] 옮기기만으로는 먹선·면 경계를 못 피해 {kk / k0:.2f}배로 더 줄였다")
            k = kk
            if du:
                print(f"[signplane] 먹선·면 경계에 닿지 않게 글줄 방향으로 {'오른쪽' if du > 0 else '왼쪽'} {abs(du)}px 옮겼다(여유 {c_:.1f}px)")
            if ovl:
                print(f"[signplane][warn] ±{E}px 옮기고 0.80배까지 줄여도 먹선·면 경계를 못 피해 원래 자리에 두었다({ovl}px 닿음) — "
                      f"번역을 줄이거나 줄을 나누거나 shift·clip을 고친다")
    # 면에 붙이기: 캔버스 px -> 간판 좌표(옮긴 만큼 du) -> 이미지
    ys_, xs_ = np.nonzero((A > .02) | (Ao > .02))
    if not len(ys_): return (cur, {}) if info else cur
    Tf = np.array([[1 / ss, 0, -Pu + du], [0, 1 / ss, -Pv], [0, 0, 1]], np.float64); Hf = Hm @ Tf
    cb = _H(Hf, [[xs_.min(), ys_.min()], [xs_.max(), ys_.min()], [xs_.max(), ys_.max()], [xs_.min(), ys_.max()]])
    bx0, by0 = int(max(0, np.floor(cb[:, 0].min()) - 4)), int(max(0, np.floor(cb[:, 1].min()) - 4))
    bx1, by1 = int(min(Ww, np.ceil(cb[:, 0].max()) + 5)), int(min(Hh, np.ceil(cb[:, 1].max()) + 5))
    if bx1 <= bx0 or by1 <= by0: return (cur, {}) if info else cur
    M = np.array([[ss, 0, -bx0 * ss], [0, ss, -by0 * ss], [0, 0, 1]], np.float64) @ Hf
    osz = ((bx1 - bx0) * ss, (by1 - by0) * ss)
    def warp(F_, interp=cv2.INTER_LINEAR):
        return cv2.resize(cv2.warpPerspective(F_.astype(np.float32), M, osz, flags=interp), (bx1 - bx0, by1 - by0), interpolation=cv2.INTER_AREA)
    a = warp(A); ao = warp(Ao); m_ = warp(mot); vf = warp(vfield)
    sg = pl["sigma"] * .8 if soft is None else soft
    if sg > 0:
        a = cv2.GaussianBlur(a, (0, 0), sg); ao = cv2.GaussianBlur(ao, (0, 0), sg)
    if occlude is not None:
        oc = occlude[by0:by1, bx0:bx1].astype(np.float32); oc = cv2.GaussianBlur(oc, (0, 0), .7) if oc.any() else oc
        a *= 1 - oc; ao *= 1 - oc
    if clip is not None:
        cm = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
        cv2.fillPoly(cm, [np.round(np.asarray(clip, np.float64) - [bx0, by0]).astype(np.int32)], 1)
        cm = cv2.GaussianBlur(cm.astype(np.float32), (0, 0), .6); a *= cm; ao *= cm
    # 면의 명암·결: 지금 바탕 / 매끈한 면 색 (곱하기)
    bg = cur[by0:by1, bx0:bx1].astype(np.float32)
    lb_ = _lum(bg); dark = lb_ < .6 * np.median(lb_)
    ov = int(((a > .08) & dark).sum())
    if ov > 8 and not searched:                # 충돌 피하기를 안 돌렸을 때만(돌렸으면 거기서 이미 알렸다)
        print(f"[signplane][warn] 새 글자가 먹선(빗금·테두리·인물) {ov}px와 겹친다 — avoid를 켜거나 번역을 줄인다. 앞을 가린 것이면 occlude")
    S = _surface_fit(bg)
    r = np.clip((_lum(bg) + 4) / (_lum(S) + 4), .1, 1.35) ** inherit
    if color is None:
        ca, cb_ = np.array(pl["ink"], np.float32), np.array(pl["ink_bot"], np.float32)
    elif isinstance(color[0], (int, float, np.integer, np.floating)):
        ca = cb_ = np.array(color, np.float32)
    else:
        ca, cb_ = np.array(color[0], np.float32), np.array(color[1], np.float32)
    tv = np.clip((vf - .15) / .7, 0, 1)[..., None]
    col = (ca * (1 - tv) + cb_ * tv) * (1 + m_[..., None]) * r[..., None]
    out = bg
    if outline is not None and ow > 0:
        oa = ao[..., None]; out = out * (1 - oa) + np.array(outline, np.float32) * r[..., None] * oa
    aa = a[..., None]; out = out * (1 - aa) + col * aa
    if grain > 0:
        out += rng.normal(0, grain, out.shape[:2]).astype(np.float32)[..., None] * aa
    res = cur.copy(); res[by0:by1, bx0:bx1] = np.clip(out, 0, 255).astype(np.uint8)
    if info:
        return res, dict(box=(bx0, by0, bx1, by1), font_px=[F * k for F in Fs], shrink=k, align=align, slots=slots)
    return res


# ------------------------------------------------------------------ 5. 한 번에
def compare(o, cur, box, path, scale=2, pad=30):
    """원본(위)|결과(아래) 확대 시트."""
    x0, y0, x1, y1 = box; Hh, Ww = o.shape[:2]
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(Ww, x1 + pad), min(Hh, y1 + pad)
    a = Image.fromarray(o[y0:y1, x0:x1]); b = Image.fromarray(cur[y0:y1, x0:x1])
    s = Image.new("RGB", (a.width, a.height * 2 + 4), (255, 0, 0)); s.paste(a, (0, 0)); s.paste(b, (0, a.height + 4))
    s = s.resize((s.width * scale, s.height * scale), Image.LANCZOS)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); s.save(path); return path


def sign(o, cur, box, lines, font, ink=None, tol=48, cond=None, fit_kw=None, method="surface", grow=None, chk=None, quiet=False, **paint_kw):
    """마스크 -> 재기 -> 지우기 -> 그리기 한 번에. 돌려주는 값: (새 cur, pl). chk를 주면 chk+'_plane.png'(격자)와 chk+'.png'(원본|결과)."""
    m = ink_mask(o, box, ink, tol, cond=cond)
    pl = fit(o, m, **(fit_kw or {}))
    if not quiet: print(describe(pl))
    cur = erase(cur, o, m, box, method=method, grow=grow)
    cur, inf = paint(cur, pl, lines, font, info=True, **paint_kw)
    if not quiet and inf: print(f"[signplane] 글자 {', '.join(f'{v:.1f}' for v in inf['font_px'])}px, 정렬 {inf['align']}")
    if chk:
        preview(o, pl, chk + "_plane.png"); compare(o, cur, box, chk + ".png")
    pl["mask"] = m
    return cur, pl


# ------------------------------------------------------------------ CLI
def _main():
    ap = argparse.ArgumentParser(description="간판 면 재기·시험(출력 좌표)")
    ap.add_argument("cmd", choices=["fit", "try"]); ap.add_argument("work"); ap.add_argument("p")
    ap.add_argument("box", nargs=4, type=int)
    ap.add_argument("--ink", help="r,g,b (원본에서 잰 글자색). 없으면 추정"); ap.add_argument("--tol", type=float, default=48)
    ap.add_argument("--lean", default="auto"); ap.add_argument("--vp", default="auto", help="auto | none | x,y")
    ap.add_argument("--slope", type=float, default=None)
    ap.add_argument("--text", help="줄은 | 로 나눈다"); ap.add_argument("--font", default="NanumHumanBold.ttf")
    ap.add_argument("--size", default="auto", help="auto | 원문 줄 높이 대비 배수"); ap.add_argument("--align", default="auto")
    ap.add_argument("--fill", type=float, default=1.25); ap.add_argument("--no-avoid", action="store_true", help="충돌 피하기 끄기")
    ap.add_argument("--hand", type=float, default=.12); ap.add_argument("--inherit", type=float, default=1.0)
    ap.add_argument("--method", default="surface"); ap.add_argument("--src", default="orig", help="orig | out (시험할 바탕)")
    a = ap.parse_args()
    o = np.array(Image.open(os.path.join(a.work, a.p + "_up4.png")).convert("RGB"))
    base = o if a.src == "orig" else np.array(Image.open(os.path.join(a.work, "out", a.p + ".png")).convert("RGB"))
    ink = tuple(int(v) for v in a.ink.split(",")) if a.ink else None
    vp = None if a.vp == "none" else ("auto" if a.vp == "auto" else tuple(float(v) for v in a.vp.split(",")))
    lean = a.lean if a.lean == "auto" else float(a.lean)
    od = os.path.join(a.work, "review", "crops"); x0, y0 = a.box[0], a.box[1]
    if a.cmd == "fit":
        m = ink_mask(o, tuple(a.box), ink, a.tol)
        pl = fit(o, m, lean=lean, vp=vp, slope=a.slope); print(describe(pl))
        print("격자 시트:", preview(o, pl, os.path.join(od, f"{a.p}_plane_{x0}_{y0}.png")))
        mm = Image.fromarray((m[a.box[1]:a.box[3], a.box[0]:a.box[2]] * 255).astype(np.uint8))
        mm.resize((mm.width * 3, mm.height * 3), Image.NEAREST).save(os.path.join(od, f"{a.p}_plane_mask_{x0}_{y0}.png"))
        print("마스크:", os.path.join(od, f"{a.p}_plane_mask_{x0}_{y0}.png"))
    else:
        if not a.text: raise SystemExit("--text 가 필요하다")
        cur, pl = sign(o, base.copy(), tuple(a.box), a.text.split("|"), a.font, ink=ink, tol=a.tol,
                       fit_kw=dict(lean=lean, vp=vp, slope=a.slope), method=a.method,
                       chk=os.path.join(od, f"{a.p}_plane_try_{x0}_{y0}"), size=a.size if a.size == "auto" else float(a.size),
                       align=a.align, hand=a.hand, inherit=a.inherit, fill=a.fill, avoid=not a.no_avoid)
        print("시트:", os.path.join(od, f"{a.p}_plane_try_{x0}_{y0}.png"), "/", os.path.join(od, f"{a.p}_plane_try_{x0}_{y0}_plane.png"))


if __name__ == "__main__":
    _main()
