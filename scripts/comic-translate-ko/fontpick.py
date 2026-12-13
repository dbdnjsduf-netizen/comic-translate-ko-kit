"""글꼴 고르기. **먼저 quick**(글씨 종류별 기본 글꼴, 비교 없음). pick은 표의 어느 종류에도 안 맞을 때만.

  python -I fontpick.py quick                       글씨 종류별 기본 글꼴 표(font_presets.json)
  python -I fontpick.py quick 얇은손글씨            그 종류의 글꼴·굵은판·두 번째 후보·크기 배율·쓰는 곳
      trans.json "style"·draw "font"·hk.font·signplane에 종류 이름("얇은손글씨", "thin_hand", "굵은손글씨:alt")을 그대로 써도 된다.

원문 글씨를 재서 가장 비슷한 한글 글꼴을 고른다(글꼴 추천). 마지막 판단은 시트를 눈으로 보고 한다.

  python -I fontpick.py pick WORK 쪽 x y w h --text "다카시" [--src-text たかし] [--ink auto|dark|light|R,G,B]
                         [--kind any|gothic|round|hand|messy|brush|serif|display] [--top 9] [--out] [--lines 1] [--close 7] [--also Gaegu-Bold.ttf,GamjaFlower-Regular.ttf]
      x y w h: 작업 좌표(trans.json과 같다). --out 이면 출력 좌표(_up4.png px).
      원문 **한 줄(세로쓰기면 한 열)** 만 잡는다. 여러 줄이면 --lines N.
      결과: 순위표 + WORK/review/crops/<쪽>_fontpick_<x>_<y>.png (원본 | 후보를 원본 자리에 그려 본 미리보기)
  python -I fontpick.py feats CROP.png [--ink ...] [--src-text ...]   원문 크롭 하나의 특징값
  python -I fontpick.py catalog [--text 다람쥐]                       설치 글꼴 전체 특징값·분류표(calibration용)

재는 것(글자 높이 em으로 나눠 크기와 무관):
  weight   획 굵기 / em                       굵은 고딕·마커 ↑, 가는 펜 ↓
  contrast 획 굵기 대비(상위 85% / 하위 15%)  명조·붓 ↑, 고딕·마커 ↓
  taper    중앙값의 55%보다 가는 획 비율      붓(끝이 가늘어짐) ↑
  corner   모서리 각짐(원형 열기로 깎인 양)   고딕·명조 ↑, 둥근 글씨·마커 ↓
  axis     윤곽이 수평·수직에 맞는 비율       반듯한 활자 ↑, 손글씨 ↓
  rough    윤곽이 매끈한 선에서 벗어난 정도   거친 붓·손글씨 ↑
원문이 일본어처럼 다른 문자이면 두 문자를 다 가진 기준 글꼴로 '문자 차이'를 재서 빼고 비교한다(가나는 원래 곡선이 많아
axis가 낮게 나와 손글씨 쪽으로 치우친다). 후보 글꼴에 원문 글자가 다 있으면 원문 글자로 직접 비교한다(가장 정확).

배경: 02 명찰 たかし를 Jua → YeonSung → NanumPenScript로 세 번 바꿨다(2026-11-17). 후보를 감으로 골라 늘어놓기만 해서
"정갈하지 않은 마커 손글씨"라는 원문 성격을 처음부터 못 맞췄다. 이 도구는 후보를 수치로 좁히고, 원본 자리에 그려 비교하게 한다.
"""
import argparse, functools, json, os, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import lettering as L

EM = 192                                  # 비교 해상도(글자 높이 px). 128이면 획 굵기가 계단식으로 끊겼다
FEATS = ["weight", "contrast", "taper", "corner", "axis", "rough"]
WEIGHTS = {"weight": 2.0, "contrast": 2.0, "taper": 1.0, "corner": 1.5, "axis": 3.0, "rough": 1.0}   # 글씨 성격(axis)이 굵기보다 먼저
KO_DEFAULT = "다람쥐 헌 쳇바퀴에 타고파"
SKIP = ("Jua", "ARIAL_UNICODE_MS", "NOTOCJKMURA", "DungGeunMo", "neodgm", "DeltaDotum", "malgunsl", "_acL", "_acR", "OTF_0", "Square_0", "SquareOTF")


# ------------------------------------------------------------------ 특징값
def features(mask):
    """mask: bool(글자=True), 글자 높이 ≈ EM. -> dict"""
    m = mask.astype(np.uint8)
    if m.sum() < 50:
        return None
    from skimage.morphology import skeletonize
    dt = cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    sk = skeletonize(m > 0)
    w = 2 * dt[sk & (dt >= 1.0)]
    if len(w) < 20:
        return None
    wmed = float(m.sum()) / max(1, sk.sum())          # 평균 획 굵기 = 면적 / 골격선 길이(연속값)
    k = max(3, int(round(wmed * 0.6)) | 1)          # 0.9면 굵은 글꼴의 획 모양까지 깎아 둥근 Jua가 각지게 나왔다
    op = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    A = float(m.sum())
    g = cv2.GaussianBlur(m.astype(np.float32) * 255, (0, 0), 1.5)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy); e = mag > mag.max() * .25
    ang = (np.degrees(np.arctan2(gy[e], gx[e])) % 90)
    axis = float(np.mean((ang < 8) | (ang > 82)))
    cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    num = den = 0.0; sg = max(2.0, wmed * .6)
    kern = np.exp(-0.5 * (np.arange(-int(3 * sg), int(3 * sg) + 1) / sg) ** 2); kern /= kern.sum()
    for c in cs:
        c = c[:, 0, :].astype(np.float32)
        if len(c) < 3 * len(kern):
            continue
        pad = len(kern) // 2
        ext = np.concatenate([c[-pad:], c, c[:pad]])
        sm = np.stack([np.convolve(ext[:, i], kern, "valid") for i in range(2)], 1)
        num += np.linalg.norm(c - sm, axis=1).sum(); den += len(c)
    return {"weight": wmed / EM, "contrast": float(np.percentile(w, 85) / max(1.0, np.percentile(w, 15))),
            "taper": float(np.mean(w < .55 * wmed)), "corner": float((A - op.sum()) / A),
            "axis": axis, "rough": float(num / max(1.0, den) / wmed)}


def kind_of(f):
    """특징값으로 대략 분류(표시·--kind 걸러내기용). 경계값은 catalog로 맞췄다(2026-11-17)."""
    # 기준 글꼴(EM 192, "다람쥐 헌 쳇바퀴에 타고파"): 맑은고딕 axis .83 corner .009 / Jua corner .006 / 바탕 contrast 2.03 corner .10
    # 개구쟁이 axis .52 / 감자꽃 .57 / 나눔손글씨 펜 .39 · 다행체 .35 / 나눔손글씨 붓 contrast 2.36 axis .39 / 검은고딕 weight .24
    if f["weight"] > .17:
        return "display"
    if f["contrast"] >= 1.85:
        return "serif" if f["axis"] >= .5 else "brush"
    if f["axis"] < .42:
        return "messy"
    if f["axis"] < .62:
        return "hand"
    if f["corner"] < .0065:
        return "round"
    return "gothic"


# ------------------------------------------------------------------ 글꼴 그리기
def render_mask(path, text, em=EM):
    """text를 한 줄로 그려 글자 마스크(잉크 높이≈em)를 돌려준다."""
    f = L.load(path, em)
    w = int(f.getlength(text)) + em
    im = Image.new("L", (w, em * 2), 0)
    ImageDraw.Draw(im).text((em // 2, em // 2), text, font=f, fill=255)
    a = np.array(im) > 128
    ys, xs = np.nonzero(a)
    if not len(ys):
        return None
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = em / a.shape[0]
    return cv2.resize(a.astype(np.uint8), (max(1, int(a.shape[1] * s)), em), interpolation=cv2.INTER_NEAREST) > 0


def covers(path, text):
    return all(L._has(c, path) for c in text if not c.isspace())


@functools.lru_cache(maxsize=None)
def font_feats(path, text):
    try:
        m = render_mask(path, text)
    except OSError:                      # 힌팅이 깨진 글꼴(FreeType "too many function definitions")
        return None
    return features(m) if m is not None else None


@functools.lru_cache(maxsize=None)
def display_name(path):
    from fontTools.ttLib import TTFont, TTCollection
    base = path.partition("@")[0]
    try:
        ft = TTCollection(base, lazy=True).fonts[0] if base.lower().endswith(".ttc") else TTFont(base, lazy=True)
        nm = ft["name"]
        for rec in nm.names:
            if rec.nameID == 1 and rec.langID == 0x412:
                return rec.toUnicode()
        return nm.getDebugName(1) or os.path.basename(base)
    except Exception:
        return os.path.basename(base)


def candidates():
    out, seen = [], set()
    for p in L.font_list():
        b = os.path.basename(p); stem = os.path.splitext(b)[0].lower()
        if any(s.lower() in b.lower() for s in SKIP) or stem in seen:
            continue
        seen.add(stem); out.append(p)
    return out


# ------------------------------------------------------------------ 원문 잉크 뽑기
def lab(rgb):
    return cv2.cvtColor(rgb.astype(np.uint8)[None], cv2.COLOR_RGB2LAB)[0].astype(np.float32) if rgb.ndim == 2 else \
        cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)


def extract_ink(crop, mode="auto"):
    """crop: RGB. -> (ink bool, outline bool|None, ink색, outline색|None, 바탕색)"""
    H, W = crop.shape[:2]
    border = np.concatenate([crop[:3].reshape(-1, 3), crop[-3:].reshape(-1, 3), crop[:, :3].reshape(-1, 3), crop[:, -3:].reshape(-1, 3)])
    bg = np.median(border, 0)
    if mode == "dark":
        ink = crop.astype(int).sum(2) < 300; outl = None
    elif mode == "light":
        ink = crop.astype(int).sum(2) > 690; outl = None
    elif mode not in ("auto", None):
        c = np.array([float(v) for v in mode.split(",")])
        ink = np.linalg.norm(lab(crop) - lab(c[None].repeat(1, 0).reshape(1, 3)).reshape(1, 1, 3), axis=2) < 30; outl = None
    else:
        Lc = lab(crop); d = np.linalg.norm(Lc - lab(bg.reshape(1, 3)).reshape(1, 1, 3), axis=2)
        t, _ = cv2.threshold(np.clip(d * 2, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fg = d * 2 > max(t, 30)
        ink, outl = fg, None
        px = Lc[fg]
        if len(px) > 200:
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, .5)
            _, lab_, cen = cv2.kmeans(px, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
            lab_ = lab_.ravel(); share = np.bincount(lab_, minlength=2) / len(lab_)
            if np.linalg.norm(cen[0] - cen[1]) > 45 and share.min() > .2:
                cl = np.full((H, W), -1); cl[fg] = lab_
                bgm = cv2.dilate((~fg).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                touch = [float(((cl == k) & bgm).sum()) / max(1, (cl == k).sum()) for k in (0, 1)]
                bgl = lab(bg.reshape(1, 3))[0]
                ki = int(np.argmax([np.linalg.norm(cen[k] - bgl) for k in (0, 1)]))   # 바탕과 대비가 큰 쪽이 글자
                # (안쪽=글자로 고르면 04 검은 글자+흰 번짐에서 흰색을 글자로 잡았다, 2026-11-17)
                if touch[1 - ki] > touch[ki] * 1.3:          # 다른 쪽이 바탕에 더 많이 닿는다 = 외곽선
                    ink, outl = cl == ki, cl == 1 - ki
                else:                                       # 외곽선이 아니면(안티에일리어스 등) 버린다
                    ink = cl == ki
    # 크롭 가장자리에 닿는 덩어리(풍선 테두리·칸 선)는 뺀다. 다 빠지면 그대로 둔다
    n, l, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    keep = np.zeros_like(ink)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a >= max(8, H * W * 2e-4) and x > 0 and y > 0 and x + w < W and y + h < H:
            keep |= l == i
    if keep.sum() > ink.sum() * .4:
        ink = keep
    icol = np.median(crop[ink], 0) if ink.any() else np.zeros(3)
    ocol = np.median(crop[outl], 0) if outl is not None and outl.any() else None
    return ink, outl, icol, ocol, bg


def norm_mask(ink, lines=1):
    """잉크 상자의 짧은 변 / 줄 수 = 글자 높이(em)로 보고 EM에 맞춘다. -> (마스크, 원래 em px, 세로쓰기 여부)"""
    ys, xs = np.nonzero(ink)
    a = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape; vertical = h > w * 1.25
    em = (w if vertical else h) / max(1, lines) / (1.12 if lines > 1 else 1.0)
    s = EM / max(1.0, em)
    return cv2.resize(a.astype(np.uint8), (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC) > 0, em, vertical


# ------------------------------------------------------------------ 순위
def rank(src_f, src_text, ko_text, kind="any", also=()):
    cands = candidates()
    # 문자 차이(원문 문자 - 한글)는 두 문자를 다 가진 글꼴 전체의 중앙값으로 잰다. 기준 글꼴 하나(나눔명조)로 재면
    # 명조 가나의 곡선이 그대로 들어가 axis 보정이 -0.30으로 과해졌고, 명찰 손글씨에 Jua·고딕이 1위로 나왔다(2026-11-17)
    delta = {k: 0.0 for k in FEATS}; ref = None
    if src_text and src_text != ko_text:
        ds = []
        for p in cands:
            if covers(p, src_text):
                a_, b_ = font_feats(p, src_text), font_feats(p, ko_text)
                if a_ and b_:
                    ds.append([a_[k] - b_[k] for k in FEATS])
        if len(ds) >= 3:
            delta = dict(zip(FEATS, np.median(np.array(ds), 0).tolist())); ref = f"글꼴 {len(ds)}종 중앙값"
    rows = []
    for p in cands:
        same = bool(src_text) and covers(p, src_text)
        f = font_feats(p, src_text) if same else font_feats(p, ko_text)
        if not f:
            continue
        tgt = src_f if same else {k: src_f[k] - delta[k] for k in FEATS}
        rows.append((p, f, tgt, same))
    if not rows:
        return [], delta, ref
    spread = {k: max(1e-6, float(np.std([r[1][k] for r in rows]))) for k in FEATS}
    out = []
    cross = any(not ("가" <= c <= "힣") and c.isalpha() for c in src_text)
    for p, f, tgt, same in rows:
        W = dict(WEIGHTS)
        if cross and not same:      # 다른 문자끼리는 정렬·거칠기가 문자 탓으로 크게 달라진다(가나 axis가 한글보다 0.3 낮다) -> 굵기·대비·모서리로 비교
            W["axis"], W["rough"] = .5, .5
        dist = float(np.sqrt(sum(W[k] * ((f[k] - tgt[k]) / spread[k]) ** 2 for k in FEATS)))
        kd = kind_of(font_feats(p, ko_text) or f)
        if kind != "any" and kd != kind and not (kind == "hand" and kd == "messy") and os.path.basename(p) not in also:
            continue
        out.append({"font": p, "name": display_name(p), "dist": dist, "kind": kd, "same_script": same, "f": f})
    out.sort(key=lambda r: r["dist"])
    seen, uniq = set(), []                  # 같은 글꼴의 사본(사용자 설치본·새로 받은 것)은 하나만
    for r in out:
        if r["name"] not in seen:
            seen.add(r["name"]); uniq.append(r)
    return uniq, delta, ref


# ------------------------------------------------------------------ 미리보기
def preview(page, box, ink_full, outl_full, icol, ocol, em, rows, text, out_png, owidth):
    x0, y0, x1, y1 = box
    side = int(max(x1 - x0, y1 - y0) * 1.15) + 40
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    X0, Y0 = max(0, cx - side // 2), max(0, cy - side // 2)
    X1, Y1 = min(page.shape[1], X0 + side), min(page.shape[0], Y0 + side)
    tile0 = page[Y0:Y1, X0:X1].copy()
    hole = ink_full[Y0:Y1, X0:X1] | (outl_full[Y0:Y1, X0:X1] if outl_full is not None else False)
    hole = cv2.dilate(hole.astype(np.uint8), np.ones((7, 7), np.uint8))
    clean = cv2.cvtColor(cv2.inpaint(cv2.cvtColor(tile0, cv2.COLOR_RGB2BGR), hole * 255, 9, cv2.INPAINT_TELEA), cv2.COLOR_BGR2RGB)
    tiles = [(Image.fromarray(tile0), "원문")]
    tw, th = (x1 - x0), (y1 - y0)
    for r in rows:
        im = Image.fromarray(clean.copy()); d = ImageDraw.Draw(im)
        size = int(em * 1.05)
        for _ in range(30):
            f = L.load(r["font"], size); bb = d.textbbox((0, 0), text, font=f, stroke_width=owidth)
            if bb[2] - bb[0] <= max(tw, th) * 1.05 or size < 10:
                break
            size = int(size * .93)
        pc = (cx - X0, cy - Y0)
        if ocol is not None:
            d.text(pc, text, font=f, anchor="mm", fill=tuple(int(v) for v in icol), stroke_width=owidth, stroke_fill=tuple(int(v) for v in ocol))
        d.text(pc, text, font=f, anchor="mm", fill=tuple(int(v) for v in icol))
        tiles.append((im, f"{r['name'][:16]} {r['dist']:.2f} {r['kind']}"))
    T = 300; cols = 3; rows_n = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (T + 8), rows_n * (T + 30)), "white"); d = ImageDraw.Draw(sheet)
    lf = ImageFont.truetype(L.find_font("malgun.ttf"), 15)
    for i, (t, lab_) in enumerate(tiles):
        t = t.resize((T, int(T * t.height / t.width)) if t.width >= t.height else (int(T * t.width / t.height), T), Image.LANCZOS)
        x, y = (i % cols) * (T + 8), (i // cols) * (T + 30)
        sheet.paste(t, (x, y + 24)); d.text((x + 2, y + 3), f"{i}. {lab_}", font=lf, fill=(160, 0, 0) if i == 0 else (0, 0, 150))
    sheet.save(out_png)


def fmt(f):
    return " ".join(f"{k}={f[k]:.3f}" for k in FEATS)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["quick", "pick", "feats", "catalog"])
    ap.add_argument("args", nargs="*"); ap.add_argument("--text", default=""); ap.add_argument("--src-text", default="")
    ap.add_argument("--ink", default="auto"); ap.add_argument("--kind", default="any"); ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--out", action="store_true"); ap.add_argument("--lines", type=int, default=1)
    ap.add_argument("--also", default="")   # 종류와 상관없이 비교에 넣을 글꼴 파일 이름(쉼표). 시트에도 반드시 그린다
    ap.add_argument("--close", type=int, default=0)   # 원문 획의 결(크레용·연필·업스케일 빗금)을 메울 닫기 크기(출력 px). 0=끔
    a = ap.parse_args()
    ko = a.text or KO_DEFAULT
    if a.cmd == "quick":
        P = L.font_presets()
        if a.args:
            pr = L.preset(a.args[0])
            if not pr:
                print(f"'{a.args[0]}'은 없는 종류다. 종류 목록: " + ", ".join(v["ko"] for v in P.values()))
                sys.exit(1)
            k, v, _ = pr
            print(f"{v['ko']} ({k})")
            print(f"  글꼴     {v['font']}")
            print(f"  굵게     {v['font_bold']}")
            print(f"  다음 후보 {v['alt']}")
            print(f"  크기     원문 글자 높이 × {v['size']} (em)")
            print(f"  쓰는 곳  {v['use']}")
            print(f"  쓰는 법 style \"{v['ko']}\" / draw font \"{v['ko']}\" / hk.font(\"{v['ko']}\", 크기)  (다음 후보는 \"{v['ko']}:alt\")")
            return
        print(f"{'종류':10s} {'키':13s} {'글꼴':30s} {'다음 후보':28s} 크기  쓰는 곳")
        for k, v in P.items():
            print(f"{v['ko']:10s} {k:13s} {v['font']:30s} {v['alt']:28s} ×{v['size']:<4} {v['use']}")
        return
    if a.cmd == "catalog":
        rows = []
        for p in candidates():
            f = font_feats(p, ko)
            if f:
                rows.append((kind_of(f), display_name(p), os.path.basename(p), f))
        for kd, nm, b, f in sorted(rows):
            print(f"{kd:8s} {nm[:18]:18s} {b[:34]:34s} {fmt(f)}")
        print(len(rows), "fonts"); return
    if a.cmd == "feats":
        crop = np.array(Image.open(a.args[0]).convert("RGB"))
        ink, outl, icol, ocol, bg = extract_ink(crop, a.ink)
        m, em, vert = norm_mask(ink, a.lines)
        f = features(m); print(f"em={em:.1f}px vertical={vert} ink={icol.astype(int).tolist()} outline={None if ocol is None else ocol.astype(int).tolist()}")
        print(fmt(f), "->", kind_of(f)); return
    work, p = a.args[0], a.args[1]; x, y, w, h = [int(v) for v in a.args[2:6]]
    page = np.array(Image.open(os.path.join(work, p + "_up4.png")).convert("RGB"))
    K = 1 if a.out else page.shape[1] / Image.open(os.path.join(work, p + "_up.png")).width
    pad = int(min(w, h) * K * .15) + 4     # 상자를 딱 붙여 잡으면 글자가 가장자리에 닿아 '테두리'로 빠졌다(02 た, 2026-11-17)
    box = (max(0, int(x * K) - pad), max(0, int(y * K) - pad), min(page.shape[1], int((x + w) * K) + pad), min(page.shape[0], int((y + h) * K) + pad))
    crop = page[box[1]:box[3], box[0]:box[2]]
    ink, outl, icol, ocol, bg = extract_ink(crop, a.ink)
    if ink.sum() < 30:
        raise SystemExit("글자를 못 찾았다: --ink dark|light|R,G,B 로 지정하라")
    # 결 있는 획: 크레용·연필 결이나 ESRGAN이 만든 빗금 때문에 획 속에 구멍이 많으면 굵기가 낮게 재져 가는 글꼴이 위로 온다.
    # 08 분홍 크레용 외침에서 굵기 137%라던 1위가 실제로는 원문보다 훨씬 가늘었고, 16 파란 볼펜 메모는 굵기 409%로 나왔다(2026-11-18).
    ck = a.close or 7
    closed = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))) > 0
    fillr = ink.sum() / max(1, closed.sum())
    if a.close:
        ink = closed
        print(f"[결] --close {a.close}: 획 속 구멍을 메우고 쟀다(메우기 전 채움 {fillr:.0%})")
    elif fillr < .82:
        print(f"[결] 원문 획 채움이 {fillr:.0%}다(결·빗금). 굵기가 낮게 재지니 --close 7(또는 9)로 다시 돌려 비교하라")
    m, em, vert = norm_mask(ink, a.lines)
    src_f = features(m)
    owidth = 0
    if outl is not None:
        dt = cv2.distanceTransform((ink | outl).astype(np.uint8), cv2.DIST_L2, 5)
        owidth = int(max(1, np.median(dt[ink & (cv2.dilate(outl.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)])))
    print(f"원문: em {em:.0f}px({'세로' if vert else '가로'}), 글자색 {icol.astype(int).tolist()}"
          + (f", 외곽선 {ocol.astype(int).tolist()} {owidth}px" if ocol is not None else "") + f", 바탕 {bg.astype(int).tolist()}")
    print(f"원문 특징: {fmt(src_f)} -> {kind_of(src_f)}")
    also = tuple(L.find_font(f).rpartition(os.sep)[2] for f in a.also.split(",") if f.strip())
    rows, delta, ref = rank(src_f, a.src_text, ko, a.kind, also)
    shown = rows[:a.top] + [r for r in rows[a.top:] if os.path.basename(r["font"]) in also]
    miss = [f for f in also if f not in {os.path.basename(r["font"]) for r in rows}]
    if miss:
        print("[also] 못 찾았거나 비교할 수 없는 글꼴:", ", ".join(miss))
    if ref and any(abs(v) > 1e-6 for v in delta.values()):
        print(f"문자 차이 보정({ref}, 원문→한글): " + " ".join(f"{k}{delta[k]:+.3f}" for k in FEATS))
    print(f"\n순위(--kind {a.kind}, 후보 {len(rows)}개):")
    for i, r in enumerate(shown):
        wr = r['f']['weight'] / max(1e-6, src_f['weight'] - (0 if r['same_script'] else delta['weight']))
        print(f" {i+1:2d}. {r['dist']:.2f} {r['kind']:7s} {r['name'][:20]:20s} 굵기 {wr:4.0%}  {os.path.basename(r['font'])}{' [원문 글자로 비교]' if r['same_script'] else ''}{' [also]' if os.path.basename(r['font']) in also else ''}")
    full_ink = np.zeros(page.shape[:2], bool); full_ink[box[1]:box[3], box[0]:box[2]] = ink
    full_out = None
    if outl is not None:
        full_out = np.zeros(page.shape[:2], bool); full_out[box[1]:box[3], box[0]:box[2]] = outl
    od = os.path.join(work, "review", "crops"); os.makedirs(od, exist_ok=True)
    out_png = os.path.join(od, f"{p}_fontpick_{x}_{y}.png")
    preview(page, box, full_ink, full_out, icol, ocol, em, shown, a.text or "가나다", out_png, owidth)
    print("\n시트:", out_png, "  <- 반드시 열어 보고 고른다(수치는 후보를 좁히는 데까지)")
    print("styles.json/draw에 쓸 파일 이름:", os.path.basename(rows[0]["font"]) if rows else "-")


if __name__ == "__main__":
    main()
