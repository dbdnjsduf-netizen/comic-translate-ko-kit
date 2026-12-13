"""효과음 정밀 역식(시험판).

렌더 결과(4배 PNG) 위에서 효과음 하나하나를
  글자 모양 마스크(씨앗 색 / 다각형) → LaMa 복원 → 원문 글자 배치(곡선·크기 변화)를 따라 한글 식자
한다. 기존 render.py가 못 잡거나 사각형으로 뭉개는 효과음용.

usage: python sfx_lab.py SPEC.json WORK_DIR IN_DIR OUT_DIR [--debug DIR]
  SPEC: {"oots1019": [ {item}, ... ], ...}
  IN_DIR/<page>.png = render.py 결과(4배), WORK_DIR/<page>_up.png(2배)·_up4.png(4배 원본)

item (좌표는 2배 기준):
  "roi": [x,y,w,h]                 효과음 영역
  "fill": [r,g,b]                  글자 채움색(대략. roi 안에서 다시 잰다)
  "outline": [r,g,b] | null        외곽선색(없으면 null)
  "tol": 18                        Lab 색차 허용치(채움). "otol": 외곽선 허용치(기본 tol)
  "poly": [[[x,y],...], ...]       씨앗 색 대신(또는 추가로) 지울 다각형
  "grow": 3                        마스크 확장(2배 px) — 바깥 짙은 테두리까지 덮도록
  "min_area": 40                   글자 조각 최소 넓이(2배 px)
  "text": "퐁!"                    음절마다 원문 글자 자리를 따라 배치("!"·"~"도 한 글자)
  "font": "BlackHanSans-Regular.ttf"
  "draw_fill" / "draw_outline": [r,g,b] (기본: 잰 색), "outline_w": 4배 px(기본: 잰 두께),
  "outer": [r,g,b] | null, "outer_w": 4배 px  — 외곽선 바깥 짙은 테두리
  "skew": 0                        이탤릭 기울임(도, +면 위가 오른쪽)
  "scale": 1.0                     글자 크기 배율, "track": 1.0 글자 간격 배율
  "angle": "path" | 숫자           배치 축·글자 회전: 경로 접선(기본) 또는 고정 각도(시계방향 +)
  "words": [[x0,y0,x1,y1], ...]    단어마다 따로 배치(원문 단어 기준선 시작→끝). text는 공백으로 나눈 같은 개수
  "rot": 숫자                      경로(곡선)는 따라가되 글자 회전만 고정(원문이 곡선 위 이탤릭일 때)
  "curve": 1|2                     경로 곡선 차수(기본: 조각 4개 이상이면 2). 직선 효과음은 1
  "track": 0.12                    글자 사이 간격(높이 대비), "min_frac": 배치 계산에서 뺄 작은 조각 비율
  "order": "x" | "y"               원문 글자 순서(기본 x)
"""
import json, os, sys, argparse
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import lettering as _ban  # noqa: F401  싫어하는 글꼴(Jua)을 PIL에서도 대체 글꼴로 바꾼다

ap = argparse.ArgumentParser()
ap.add_argument("spec"); ap.add_argument("work"); ap.add_argument("indir"); ap.add_argument("outdir")
ap.add_argument("--debug"); ap.add_argument("--fonts", default=os.path.expanduser("~/.cache/comic-translate-ko/fonts"))
ap.add_argument("--lama", default=os.path.expanduser("~/.cache/comic-translate-ko/models/big-lama.pt"))
A = ap.parse_args()
os.makedirs(A.outdir, exist_ok=True)
if A.debug: os.makedirs(A.debug, exist_ok=True)

def imread(p, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(p, np.uint8), flag)
def imwrite(p, im):
    cv2.imencode(os.path.splitext(p)[1], im)[1].tofile(p)

_model = None
def lama(img, mask):
    global _model
    import torch
    from spandrel import ModelLoader
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if _model is None:
        _model = ModelLoader().load_from_file(A.lama).eval().to(dev)
    ys, xs = np.nonzero(mask)
    p = 96; IH, IW = img.shape[:2]
    x0, y0 = max(0, xs.min() - p), max(0, ys.min() - p); x1, y1 = min(IW, xs.max() + p), min(IH, ys.max() + p)
    crop = img[y0:y1, x0:x1]; mk = mask[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]; ph, pw = (8 - ch % 8) % 8, (8 - cw % 8) % 8
    cp = cv2.copyMakeBorder(crop, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    mp = cv2.copyMakeBorder(mk, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
    ti = torch.from_numpy(cv2.cvtColor(cp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255).permute(2, 0, 1)[None]
    tm = torch.from_numpy((mp > 0).astype(np.float32))[None, None]
    with torch.inference_mode():
        r = _model(ti.to(dev), tm.to(dev))[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    r = cv2.cvtColor((r * 255 + .5).astype(np.uint8), cv2.COLOR_RGB2BGR)[:ch, :cw]
    out = img.copy(); sel = mk > 0
    out[y0:y1, x0:x1][sel] = r[sel]
    return out

def lab_of(rgb):
    return cv2.cvtColor(np.uint8([[rgb[::-1]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)

def color_mask(lab, rgb, tol):
    return np.sqrt(((lab - lab_of(rgb)) ** 2).sum(-1)) < tol

def measure(it, up2):
    """2배 원본에서 채움·외곽선 마스크와 색, 글자 조각을 잰다."""
    x, y, w, h = it["roi"]
    roi = up2[y:y + h, x:x + w]
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    tol = it.get("tol", 18)
    fill = color_mask(lab, it["fill"], tol)
    if fill.sum() > 50:   # 실제 채움색으로 다시
        fc = np.median(roi[fill], 0)[::-1]
        fill = color_mask(lab, fc, tol)
    else:
        fc = np.array(it["fill"])
    fill = cv2.morphologyEx(fill.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, labm, st, cen = cv2.connectedComponentsWithStats(fill)
    keep = [i for i in range(1, n) if st[i, 4] >= it.get("min_area", 40)]
    fill = np.isin(labm, keep).astype(np.uint8)
    outl = np.zeros_like(fill); oc = None; ow = 0
    if it.get("outline"):
        ot = it.get("otol", tol)
        om = color_mask(lab, it["outline"], ot) & cv2.dilate(fill, np.ones((9, 9), np.uint8)).astype(bool)
        if om.sum() > 30:
            oc = np.median(roi[om], 0)[::-1]
            om = color_mask(lab, oc, ot) & cv2.dilate(fill, np.ones((9, 9), np.uint8)).astype(bool)
        else:
            oc = np.array(it["outline"])
        outl = om.astype(np.uint8)
        # 두께: 외곽선 픽셀이 채움에서 떨어진 거리(바깥쪽 90%)
        dfill = cv2.distanceTransform((fill == 0).astype(np.uint8), cv2.DIST_L2, 5)
        ow = float(np.percentile(dfill[outl > 0], 90)) if outl.any() else 0
    mask = (fill | outl)
    for poly in it.get("poly", []):
        cv2.fillPoly(mask, [np.int32(poly) - [x, y]], 1)
    g = it.get("grow", 3)
    mask = cv2.dilate(mask, np.ones((2 * g + 1, 2 * g + 1), np.uint8))
    comps = []
    n, labm, st, cen = cv2.connectedComponentsWithStats(fill if fill.any() else mask)
    for i in range(1, n):
        if st[i, 4] < it.get("min_area", 40): continue
        ys, xs = np.nonzero(labm == i)
        comps.append(dict(cx=cen[i][0] + x, cy=cen[i][1] + y, pts=np.stack([xs + x, ys + y], 1), area=st[i, 4]))
    return dict(mask=mask, fill_rgb=[int(v) for v in fc], outline_rgb=None if oc is None else [int(v) for v in oc],
                outline_w=ow, comps=comps)

def glyph(ch, size, font, fill, outline, ow, outer, uw, skew):
    f = ImageFont.truetype(font, size)
    pad = int(ow + uw + size * 0.6)
    bb = f.getbbox(ch)
    W, H = bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    org = (pad - bb[0], pad - bb[1])
    # 외곽선은 PIL stroke 대신 글자 모양을 원형으로 팽창시켜 만든다
    # (블랙한산스는 stroke가 ㅏ·ㅑ 같은 획에서 빠지는 문제가 있음)
    m = Image.new("L", (W, H), 0); ImageDraw.Draw(m).text(org, ch, font=f, fill=255)
    ma = np.array(m).astype(np.float32) / 255
    def grow(r):
        if r <= 0: return ma
        # 거리 변환으로 반경 r까지 부드럽게 넓힌다(경계 1px 안티에일리어싱)
        dist = cv2.distanceTransform((ma < 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        return np.maximum(ma, np.clip(r + 0.5 - dist, 0, 1))
    layers = []
    if outer and uw > 0: layers.append((grow(ow + uw), outer))
    if outline and ow > 0: layers.append((grow(ow), outline))
    layers.append((ma, fill))
    acc = np.zeros((H, W, 4), np.float32)
    for a_, c_ in layers:   # 아래층부터 덮어 그린다
        acc[..., :3] = acc[..., :3] * (1 - a_[..., None]) + np.array(c_, np.float32) * a_[..., None]
        acc[..., 3] = np.maximum(acc[..., 3], a_)
    im = Image.fromarray(np.clip(acc * [1, 1, 1, 255], 0, 255).astype(np.uint8), "RGBA")
    if skew:
        k = np.tan(np.radians(skew))
        W2 = int(W + abs(k) * H)
        im = im.transform((W2, H), Image.AFFINE, (1, k, -k * H if k > 0 else 0, 0, 1, 0), Image.BICUBIC)
    # 잉크 상자에 맞춰 자르고 정사각 여백을 둬서 이미지 중심 = 잉크 중심(회전 중심)
    a = np.array(im)[..., 3]; ys, xs = np.nonzero(a > 0)
    im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    S = int(np.hypot(*im.size)) + 4
    sq = Image.new("RGBA", (S, S), (0, 0, 0, 0)); sq.paste(im, ((S - im.width) // 2, (S - im.height) // 2))
    return sq, (S / 2, S / 2), im.height, im.width

def ink_ratio(ch, font):
    """글자 잉크 폭/높이 비(한글 기준 높이로 정규화)."""
    f = ImageFont.truetype(font, 200)
    bb = f.getbbox(ch); ref = f.getbbox("가")
    return (bb[2] - bb[0]) / max(ref[3] - ref[1], 1), (bb[3] - bb[1]) / max(ref[3] - ref[1], 1)

def layout(it, m, font):
    """원문 글자 조각에 곡선을 맞추고, 그 곡선을 따라 한글을 원문 길이만큼 채워 놓는다(2배 좌표로 계산, 4배로 반환)."""
    comps = m["comps"]
    med = np.median([c["area"] for c in comps])
    comps = [c for c in comps if c["area"] >= it.get("min_frac", 0.12) * med]   # 점·잔조각은 배치 계산에서 뺀다
    C = np.array([[c["cx"], c["cy"]] for c in comps]); wts = np.array([c["area"] for c in comps], float)
    allp = np.concatenate([c["pts"] for c in comps]).astype(float)
    mu = (C * wts[:, None]).sum(0) / wts.sum()
    if isinstance(it.get("angle"), (int, float)):
        a0 = np.radians(it["angle"]); u = np.array([np.cos(a0), np.sin(a0)])
    else:
        cov = np.cov((allp - mu).T); ev, evec = np.linalg.eigh(cov); u = evec[:, 1]
        if u[0] < 0: u = -u
    nrm = np.array([-u[1], u[0]])
    t = (C - mu) @ u; v = (C - mu) @ nrm
    deg = it.get("curve", 2 if len(C) >= 4 else 1)
    pv = np.polyfit(t, v, deg, w=np.sqrt(wts)) if len(C) > deg else np.zeros(deg + 1)
    # 조각별 높이(곡선 법선 방향 폭) → 위치에 따른 높이 직선
    hs = []
    for c, tc in zip(comps, t):
        d = np.polyval(np.polyder(pv), tc); tg = u + d * nrm; tg /= np.linalg.norm(tg); nn = np.array([-tg[1], tg[0]])
        if "rot" in it:   # 글자가 회전하지 않는 효과음: 글자 세로 방향 높이
            r_ = np.radians(it["rot"]); nn = np.array([-np.sin(r_), np.cos(r_)])
        pr = (c["pts"] - [c["cx"], c["cy"]]) @ nn; hs.append(np.percentile(pr, 98) - np.percentile(pr, 2))
    hs = np.array(hs)
    ph = np.polyfit(t, hs, 1, w=wts) if len(C) >= 2 and np.ptp(t) > 0 else np.array([0, hs.mean()])
    tp = (allp - mu) @ u; t0, t1 = tp.min(), tp.max()
    T = np.linspace(t0, t1, 400)
    XY = mu + np.outer(T, u) + np.outer(np.polyval(pv, T), nrm)
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(XY, axis=0), axis=1))]; L = S[-1]
    def at(sv):
        sv = np.clip(sv, 0, L); j = min(np.searchsorted(S, sv, side="right") - 1, len(S) - 2)
        uu = (sv - S[j]) / max(S[j + 1] - S[j], 1e-9)
        xy = XY[j] + uu * (XY[j + 1] - XY[j]); tt = T[j] + uu * (T[j + 1] - T[j])
        tg = XY[j + 1] - XY[j]
        return xy, np.degrees(np.arctan2(tg[1], tg[0])), max(np.polyval(ph, tt), 4)
    chars = [ch for ch in it["text"] if ch.strip()]
    R = [ink_ratio(ch, font) for ch in chars]
    sp = it.get("track", 0.12)            # 글자 사이 간격(높이 대비)
    kmax = it.get("scale", 1.0)           # 원문 글자 높이 대비 최대 크기
    k = kmax
    for _ in range(8):
        sv = 0; used = []
        for (rw, rh) in R:
            _, _, hh = at(sv); h = hh * k
            used.append((sv, rw * h, h)); sv += rw * h + sp * h
        total = sv - sp * used[-1][2]
        k = min(kmax, k * L / max(total, 1e-6))
    off = max(0, (L - total) / 2)
    out = []
    for ch, (rw, rh), (sv, w, h) in zip(chars, R, used):
        xy, ang, _ = at(off + sv + w / 2)
        if isinstance(it.get("angle"), (int, float)): ang = float(it["angle"])
        if "rot" in it: ang = float(it["rot"])   # 경로는 따라가되 글자는 고정 각도(이탤릭 효과음)
        out.append(dict(ch=ch, x=xy[0] * 2, y=xy[1] * 2, ang=ang, h=h * rh * 2))
    return out, None

def _font(it):
    f = it.get("font", "BlackHanSans-Regular.ttf")
    return f if os.path.isabs(f) else os.path.join(A.fonts, f)

SCORES = []
_o4 = {}
def orig4_cache(page):
    if page not in _o4:
        _o4.clear(); _o4[page] = imread(os.path.join(A.work, page + "_up4.png"))
    return _o4[page]
spec = json.load(open(A.spec, encoding="utf-8"))
for page, items in spec.items():
    up2 = imread(os.path.join(A.work, page + "_up.png"))
    src = os.path.join(A.indir, page + ".png")
    canvas = imread(src)
    H4, W4 = canvas.shape[:2]
    big_mask = np.zeros((H4, W4), np.uint8)
    plans = []
    for it in items:
        x, y, w, h = it["roi"]
        x, y = max(0, x), max(0, y); w = min(w, up2.shape[1] - x); h = min(h, up2.shape[0] - y); it["roi"] = [x, y, w, h]
        m = measure(it, up2)
        if not m["comps"]:
            print(page, "SKIP(글자 조각 없음)", it["text"], it["roi"]); continue
        mk4 = cv2.resize(m["mask"], (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
        big_mask[y * 2:(y + h) * 2, x * 2:(x + w) * 2] |= mk4
        if "words" in it:   # 단어마다 따로 배치: 원문 단어 기준선 [x0,y0,x1,y1] 목록, text는 공백으로 나눈 같은 개수
            segs = np.array(it["words"], float); texts = it["text"].split()
            assert len(texts) == len(segs), "words 개수와 text 단어 수가 다름"
            def sdist(p, s):
                a, b = s[:2], s[2:]; t_ = np.clip(np.dot(p - a, b - a) / max(np.dot(b - a, b - a), 1e-9), 0, 1)
                return np.linalg.norm(p - (a + t_ * (b - a)))
            owner = [int(np.argmin([sdist(np.array([c["cx"], c["cy"]]), s) for s in segs])) for c in m["comps"]]
            glyphs = []
            for k, (s, tx) in enumerate(zip(segs, texts)):
                sub = [c for c, o in zip(m["comps"], owner) if o == k]
                ang = float(np.degrees(np.arctan2(s[3] - s[1], s[2] - s[0])))
                it2 = dict(it, text=tx, curve=1); it2.pop("words")
                it2.setdefault("angle", ang)   # 단어 기준선 방향
                glyphs += layout(it2, dict(m, comps=sub), _font(it))[0]
            gap = None
        else:
            try:
                glyphs, gap = layout(it, m, _font(it))
            except Exception as ex:
                print(page, "SKIP(배치 실패)", it["text"], ex); continue
        plans.append((it, m, glyphs, gap))
        print(page, it["text"], "fill", m["fill_rgb"], "outline", m["outline_rgb"], "ow(2x)=%.1f" % m["outline_w"],
              "comps", len(m["comps"]))
    before = canvas.copy()
    canvas = lama(canvas, big_mask)
    erased = canvas.copy()
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).convert("RGBA")
    for it, m, glyphs, gap in plans:
        font = _font(it)
        fill = it.get("draw_fill", m["fill_rgb"])
        outl = it.get("draw_outline", m["outline_rgb"])
        ow = it.get("outline_w", m["outline_w"] * 2)
        outer = it.get("outer"); uw = it.get("outer_w", 0)
        for g in glyphs:
            # 글자 잉크 높이가 원문 높이에 맞도록 폰트 크기를 잡는다(한 번 재서 보정)
            target = g["h"]
            sz = max(10, int(target))
            im, c, ih, iw = glyph(g["ch"], sz, font, fill, outl, ow, outer, uw, it.get("skew", 0))
            ink = ih - 2 * (ow + uw)
            if ink > 0:
                sz = max(10, int(sz * target / ink))
                im, c, ih, iw = glyph(g["ch"], sz, font, fill, outl, ow, outer, uw, it.get("skew", 0))
            rot = im.rotate(-g["ang"], resample=Image.BICUBIC)
            pil.alpha_composite(rot, (int(g["x"] - c[0]), int(g["y"] - c[1])))
    final = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    imwrite(os.path.join(A.outdir, page + ".png"), final)
    lab_e = cv2.cvtColor(erased, cv2.COLOR_BGR2LAB).astype(np.float32)
    for k, (it, m, glyphs, _) in enumerate(plans):
        x, y, w, h = it["roi"]; sl = (slice(y * 2, (y + h) * 2), slice(x * 2, (x + w) * 2))
        orig_ink = cv2.resize(m["mask"], (w * 2, h * 2), interpolation=cv2.INTER_NEAREST) > 0
        # 잔여: roi 전체에서 원본에도 지운 결과에도 채움색인 픽셀(마스크가 놓친 조각까지) / 원본 채움색 픽셀
        tl = it.get("tol", 18)
        lab_o = cv2.cvtColor(orig4_cache(page)[sl], cv2.COLOR_BGR2LAB).astype(np.float32)
        o_fill = color_mask(lab_o, m["fill_rgb"], tl)
        left = color_mask(lab_e[sl], m["fill_rgb"], tl) & o_fill
        residue = left.sum() / max(o_fill.sum(), 1)
        # 번짐: 원본 글자 자리 밖인데 지우면서 크게 바뀐 픽셀(LaMa가 바탕을 뭉갠 정도)
        chg = np.abs(erased[sl].astype(np.int16) - orig4_cache(page)[sl].astype(np.int16)).max(-1) > 60
        smear = (chg & ~cv2.dilate(orig_ink.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)).sum() / max(orig_ink.sum(), 1)
        a0 = final[sl].astype(np.int16) - erased[sl].astype(np.int16)
        new_ink = np.abs(a0).max(-1) > 40
        size = new_ink.sum() / max(orig_ink.sum(), 1)
        bad = [s_ for s_, c_ in (("잔여", residue > 0.04), ("번짐", smear > 0.15), ("작음", size < 0.15), ("큼", size > 2.2)) if c_]
        SCORES.append(dict(page=page, k=k, text=it["text"], residue=round(float(residue), 3), smear=round(float(smear), 3),
                           size=round(float(size), 2), bad=bad))
        print("score", page, k, it["text"], "잔여 %.1f%%" % (residue * 100), "크기비 %.2f" % size, "→ 확인 필요: " + ",".join(bad) if bad else "OK")
    if A.debug:
        orig4 = imread(os.path.join(A.work, page + "_up4.png"))
        for k, (it, m, _, _) in enumerate(plans):
            x, y, w, h = it["roi"]; p = 20
            sl = (slice(max(0, (y - p) * 2), (y + h + p) * 2), slice(max(0, (x - p) * 2), (x + w + p) * 2))
            mk = cv2.cvtColor(big_mask[sl] * 255, cv2.COLOR_GRAY2BGR)
            row = np.concatenate([orig4[sl], mk, erased[sl], final[sl]], 1)
            sc = min(1.0, 1800 / row.shape[1])
            row = cv2.resize(row, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            imwrite(os.path.join(A.debug, "%s_%d.png" % (page, k)), row)
if A.debug:
    json.dump(SCORES, open(os.path.join(A.debug, "scores.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
