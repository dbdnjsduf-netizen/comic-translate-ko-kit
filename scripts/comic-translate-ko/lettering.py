"""식자 공용 모듈: 폰트 찾기·글리프 대체, 한국어 줄바꿈 벌점, 원문 스타일 측정, 특수효과 합성, 지운 자리 정리.

render.py / scene_text.py / sfx_art.py 가 함께 쓴다. 단독 실행:
  python lettering.py sheet OUT.png                       # 설치된 한글 폰트 견본(글리프 누락 표시)
  python lettering.py try CROP.png OUT.png "문구" A.ttf B.ttf ...   # 원문 크롭 옆에 후보 글꼴을 늘어놓는다
"""
import functools, os, re, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HOME = os.path.expanduser("~")
FONT_DIRS = [os.path.join(HOME, ".cache", "comic-translate-ko", "fonts"), r"C:\Windows\Fonts",
             os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts"),
             os.path.join(HOME, ".cache", "comic-translate-ko", "fonts", "nanum-hand")]   # 나눔손글씨 109종(2026-11-17, hangeul.naver.com)
FALLBACK = ["NanumGothic-Bold.ttf", "malgunbd.ttf", "NotoSansKR-VF.ttf@700", "ARIAL_UNICODE_MS.ttf"]


# ---------------------------------------------------------------- 폰트
# 사용자가 싫어하는 글꼴: 가능한 한 쓰지 않는다(2026-11-18 "빙그르" Jua: 극도로 마음에 안 듦).
# 기술적 금지가 아니라 선호다(사용자 기준): 멈추지 않고 비슷한 글꼴로 바꿔 넣고 [warn]만 남긴다.
# 처음엔 SystemExit로 막았는데, render 기본 프리셋이 Jua라 01쪽 render가 통째로 멈췄다.
# 사용자가 그 작업에서 직접 원하면 환경변수 CTK_ALLOW_FONTS=jua 로 허용한다.
DISLIKED = {"jua": "NanumSquareRoundEB.ttf", "dohyeon": "BlackHanSans-Regular.ttf"}   # 도현: ㅏ 세로획이 아래로 안 나오는 모양(12-01 사용 금지)
BANNED = tuple(DISLIKED)   # 예전 이름(fontpick 등에서 참조)
_warned = set()


def avoid_disliked(name):
    """싫어하는 글꼴이면 대체 글꼴 경로(또는 이름)를 돌려준다. 아니면 그대로."""
    if not isinstance(name, (str, bytes, os.PathLike)):
        return name
    s = os.fsdecode(name); base = os.path.basename(s.partition("@")[0]).lower()
    allow = os.environ.get("CTK_ALLOW_FONTS", "").lower()
    for k, sub in DISLIKED.items():
        if k in base and k not in allow:
            p = find_font(sub)
            if s not in _warned:
                _warned.add(s)
                print(f"[warn] {os.path.basename(s)}: 사용자가 싫어하는 글꼴이라 {sub}로 바꿨다(원하면 CTK_ALLOW_FONTS={k}). 기본 글꼴 표(fontpick.py quick)에서 맞는 종류를 고른다")
            return p
    return name


# PIL 글꼴 열기에도 건다: handkit.font·handdraw·sfx_lab·손작업 스크립트의 PIL 직접 호출은 find_font를 거치지 않는다.
if not getattr(ImageFont.truetype, "_disliked_guard", False):
    _pil_truetype = ImageFont.truetype
    def _guarded_truetype(font=None, *a, **k):
        return _pil_truetype(avoid_disliked(font), *a, **k)
    _guarded_truetype._disliked_guard = True
    ImageFont.truetype = _guarded_truetype


# 글씨 종류별 기본 글꼴(font_presets.json, 2026-11-22). 사용자: 매번 후보를 비교하지 말고 종류만 보고 바로 고르게.
# 영문 키(thin_hand)나 한국어 이름(얇은손글씨)을 글꼴 이름 자리에 쓰면 그 글꼴로 푼다. ':bold'·':alt'를 붙이면 굵은판·두 번째 후보.
@functools.lru_cache(None)
def font_presets():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "font_presets.json")
    try:
        import json
        return json.load(open(p, encoding="utf-8")).get("presets", {})
    except (OSError, ValueError):
        return {}


def preset(name):
    """'thin_hand' / '얇은손글씨' / '얇은손글씨:alt' -> (키, 프리셋 dict, 고른 글꼴 이름). 프리셋이 아니면 None."""
    key, _, var = str(name).strip().partition(":")
    for k, v in font_presets().items():
        if key in (k, v.get("ko")):
            return k, v, v.get({"bold": "font_bold", "alt": "alt"}.get(var, "font"), v["font"])
    return None


def find_font(name):
    pr = preset(name) if isinstance(name, str) and not os.path.splitext(name.partition("@")[0])[1] else None
    if pr:
        name = pr[2]
    name = avoid_disliked(str(name))
    """파일 이름(폰트 폴더·Windows 글꼴 폴더에서 찾음) 또는 절대경로. 'X-VF.ttf@600'처럼 가변 굵기를 붙일 수 있다.
    글씨 종류 이름(font_presets.json의 키·한국어 이름, ':bold'·':alt')도 받는다."""
    base, _, w = str(name).partition("@")
    if os.path.isabs(base) and os.path.exists(base):
        return str(name)
    for d in FONT_DIRS:
        p = os.path.join(d, os.path.basename(base))
        if os.path.exists(p):
            return p + ("@" + w if w else "")
    return str(name)


@functools.lru_cache(maxsize=None)
def load(path, size):
    base, _, w = str(path).partition("@")
    f = ImageFont.truetype(base, size)
    if w:
        f.set_variation_by_axes([int(w)])
    return f


@functools.lru_cache(maxsize=None)
def cmap(path):
    from fontTools.ttLib import TTFont, TTCollection
    base = str(path).partition("@")[0]
    try:
        ft = TTCollection(base, lazy=True).fonts[0] if base.lower().endswith(".ttc") else TTFont(base, lazy=True)
        return frozenset(ft.getBestCmap() or {})
    except Exception:
        return frozenset()


def _has(ch, path):
    return ch.isspace() or ord(ch) in cmap(path)


def normalize(text, paths):
    """글꼴에 없는 문장부호를 같은 글꼴의 비슷한 글자로 바꾼다(… → ... / ― → — → ㅡ). 줄표·말줄임은 글꼴 안에서 해결해야 어색하지 않다."""
    paths = paths if isinstance(paths, (list, tuple)) else [paths]
    text = text.replace("...", "…").replace("――", "—").replace("―", "—")
    if not all(_has("…", p) for p in paths) and all(_has(".", p) for p in paths):
        text = text.replace("…", "...")
    if not all(_has("—", p) for p in paths) and all(_has("ㅡ", p) for p in paths):
        text = text.replace("—", "ㅡ")
    return text


@functools.lru_cache(maxsize=None)
def split_font(s, path):
    """문자열을 (조각, 글꼴)로 나눈다. 글꼴에 없는 글자만 대체 글꼴로 그린다(네모·빈칸 방지)."""
    out = []
    for ch in s:
        q = path
        if not _has(ch, path):
            q = next((p for p in (find_font(f) for f in FALLBACK) if _has(ch, p)), path)
        if out and out[-1][1] == q:
            out[-1][0] += ch
        else:
            out.append([ch, q])
    return tuple((a, b) for a, b in out)


def missing(text, path):
    """대체 글꼴로도 그릴 수 없거나 대체가 필요한 글자 목록(보고용)."""
    return sorted({c for c in text if not _has(c, path)})


# ---------------------------------------------------------------- 한국어 줄바꿈
_MOD1 = set("안 못 더 덜 꽤 잘 다 또 좀 꼭 왜 참 그 이 저 각 매 한 두 세 네 몇 첫 내 제 새 헌 온 딱 막 곧 늘 쭉 꽉".split())
_MOD2 = set("그런 이런 저런 무슨 어떤 모든 우리 너희 그냥 아주 너무 정말 진짜 제일 가장 아직 이미 다시 함께 같이 절대 혹시 그저 바로".split())
_DEP = re.compile(r"^(것|거|게|건|걸|겁|수|줄|데|바|뿐|때문|만큼|대로|듯|채|척|체|리|터|따름|나름|김|탓|겸|지경|모양|적)")
_AUX = re.compile(r"^(있|없|않|못|싶|버리|버렸|버린|놓|둬|두었|줘|주|봐|보|말|왔|갔|오|가|내|했|돼|된|되)")
_TIGHT_BOND = re.compile(r"^(같|처럼|만큼|보다|밖에)")


def _hangul(c):
    return bool(c) and "가" <= c <= "힣"


def _jong(c):
    return (ord(c) - 0xAC00) % 28


def break_penalty(a, b):
    """토큰 a 뒤에서 줄을 바꿀 때의 벌점(클수록 나쁨, 음수는 끊기 좋은 자리)."""
    a_s = re.sub(r"[\"'”’)\]』」*=~]+$", "", a)
    last = a_s[-1:]
    if last in (".", "!", "?", "…"):
        return -6.0
    if last in (",", ";", ":"):
        return -4.0
    if last in ("—", "ㅡ", "-"):
        return -3.0
    bare = re.sub(r"[,.!?…~]+$", "", a_s)
    head = b.lstrip("\"'“‘([『「*=~")
    p = 0.0
    if bare in _MOD1:
        p += 7
    elif bare in _MOD2:
        p += 3.5
    if bare and bare[-1].isdigit():
        p += 8
    if _hangul(last):
        j = _jong(last)
        adnom = j in (4, 8) or last in "은는을던"       # 관형형 또는 은/는/을(조사와 구분되지 않음)
        if adnom and _DEP.match(head):
            p += 9
        elif j in (4, 8) and last not in "은는을":
            p += 2
        if last in "아어여해고지게서와워줘봐" and _AUX.match(head):
            p += 6
        if _TIGHT_BOND.match(head):
            p += 3
        if last in "를가에도만로과랑며면니데요죠까다":
            p -= 1
    return p


def shape_profile(n, roundness):
    """n줄의 상대 폭 목표. roundness 1 = 타원 풍선(가운데 줄이 가장 김), 0 = 사각 상자(모두 같음)."""
    if n == 1:
        return [1.0]
    out = []
    for i in range(n):
        t = (i - (n - 1) / 2) / (n / 2 + .15)
        out.append((1 - abs(t) ** 2.2) ** (.5 * roundness))
    return out


def best_wrap(words, widths, space, n, roundness=1.0, lam=.02):
    """토큰을 n줄로 나눈다: 풍선 모양 벌점 + 줄 끊는 자리 벌점 + 외톨이 줄 벌점의 합을 최소화(DP). 반환: 자른 위치 목록, 비용"""
    N = len(words)
    if n > N:
        return None, float("inf")
    prof = shape_profile(n, roundness)
    total = sum(widths) + space * (N - n)
    Lw = total / max(sum(prof), 1e-6)
    INF = float("inf")
    best = [[INF] * (N + 1) for _ in range(n + 1)]
    cut = [[0] * (N + 1) for _ in range(n + 1)]
    best[0][0] = 0
    for k in range(1, n + 1):
        for e in range(k, N + 1):
            w = -space
            for s in range(e - 1, k - 2, -1):
                w += widths[s] + space
                if best[k - 1][s] == INF:
                    continue
                c = ((w - Lw * prof[k - 1]) / max(Lw, 1)) ** 2
                if e < N:                              # 이 줄 끝에서 끊는 벌점
                    c += lam * (5.0 if words[e].startswith("⁠") else break_penalty(words[e - 1].lstrip("⁠"), words[e]))   # 낱말 안에서 끊는 것은 마지막 수단
                if k == n and n >= 2 and e - s == 1 and len(re.sub(r"[^가-힣a-zA-Z0-9]", "", words[e - 1])) <= 2:
                    c += lam * 6                       # 마지막 줄 외톨이("건…", "어.")
                v = best[k - 1][s] + c
                if v < best[k][e]:
                    best[k][e], cut[k][e] = v, s
    if best[n][N] == INF:
        return None, INF
    cuts, e = [], N
    for k in range(n, 0, -1):
        s = cut[k][e]
        cuts.append((s, e))
        e = s
    return cuts[::-1], best[n][N]


# ---------------------------------------------------------------- 원문 스타일 측정
def lab(rgb):
    return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)


def _de(a, b):
    return np.sqrt(((a - b) ** 2).sum(-1))


def probe(crop, m):
    """글자 주변을 재서 스타일을 돌려준다. crop: RGB uint8, m: 글자 bool(채움, 외곽선 포함 가능).
    반환: bg, fill, gradient, outline(rgb,폭), glow(rgb,반경,세기), shadow(dx,dy,rgb), shear, soft, stroke"""
    out = {}
    if m.sum() < 60:
        return out
    Lc = lab(crop)
    M8 = m.astype(np.uint8)
    d_out = cv2.distanceTransform(1 - M8, cv2.DIST_L2, 5)
    d_in = cv2.distanceTransform(M8, cv2.DIST_L2, 5)
    far = (d_out > 28) & (d_out <= 48)
    if far.sum() < 60:
        far = d_out > 14
    if far.sum() < 30:
        return out
    bg_L = np.median(Lc[far], 0)
    out["bg"] = [int(v) for v in np.median(crop[far], 0)]
    ridge = d_in[(d_in > 0) & (d_in >= cv2.dilate(d_in, np.ones((3, 3))))]
    half = float(np.median(ridge)) if ridge.size else 1.0
    out["stroke"] = round(2 * half, 1)
    core = (d_in >= max(1.0, half * .7)) & m
    if core.sum() < 20:
        core = m
    fill = np.median(crop[core], 0)
    out["fill"] = [int(v) for v in fill]
    # 세로 그라데이션: 채움 픽셀 밝기와 y의 상관
    ys = np.nonzero(core)[0].astype(np.float32)
    if len(ys) > 200:
        lv = Lc[core][:, 0]
        q = np.corrcoef(ys, lv)[0, 1]
        lo, hi = np.percentile(ys, 12), np.percentile(ys, 88)
        if abs(q) > .72 and np.ptp(np.percentile(lv, [8, 92])) > 28:
            top = np.median(crop[core][ys <= lo], 0); bot = np.median(crop[core][ys >= hi], 0)
            out["gradient"] = [[int(v) for v in top], [int(v) for v in bot]]
    # 안쪽 외곽선(글자 마스크에 함께 잡힌 경우): 가장자리 띠의 색이 속과 다르면 외곽선
    bands = []
    for r in range(1, min(int(half) + 1, 16)):
        b_ = (d_in > r - 1) & (d_in <= r)
        if b_.sum() < 30:
            break
        bands.append(np.median(Lc[b_], 0))
    fL = np.median(Lc[core], 0)
    if len(bands) >= 3 and _de(bands[0], fL) > 28:
        w = next((i for i, b_ in enumerate(bands) if _de(b_, fL) < 16), len(bands))
        if 2 <= w < len(bands):
            rim = (d_in > 0) & (d_in <= w)
            out["outline"] = [[int(v) for v in np.median(crop[rim], 0)], int(w)]
            out["fill_inner_only"] = True
    # 바깥 띠: 또렷한 외곽선 / 천천히 사그라드는 빛번짐
    profile = []
    for r in range(1, 27):
        b_ = (d_out > r - 1) & (d_out <= r)
        if b_.sum() < 30:
            break
        profile.append((float(np.median(_de(Lc[b_], bg_L))), np.median(crop[b_], 0)))
    if len(profile) >= 8:
        de = np.array([p[0] for p in profile])
        hard = next((i for i, v in enumerate(de) if v < 14), len(de))
        if "outline" not in out and 2 <= hard <= 14 and de[:hard].min() > 22 and (hard >= len(de) or de[min(hard + 3, len(de) - 1)] < 10):
            out["outline"] = [[int(v) for v in np.median([p[1] for p in profile[:hard]], 0)], int(hard)]
        elif de[1] > 10 and de[5] > 7 and de[1] > de[min(15, len(de) - 1)] + 5:
            R = next((i for i, v in enumerate(de) if v < de[1] * .35), len(de))
            if R >= 6:
                out["glow"] = [[int(v) for v in np.median([p[1] for p in profile[:max(3, R // 3)]], 0)], int(R), round(float(de[1]), 1)]
    # 그림자: 글자를 밀었을 때 한쪽으로만 어두운 띠가 생기는가
    best, Lchk = (0, 0, 0), _de(Lc, bg_L)
    H_, W_ = m.shape
    for dx in range(-14, 15, 2):
        for dy in range(-14, 15, 2):
            if dx == 0 and dy == 0:
                continue
            A = cv2.warpAffine(M8, np.float32([[1, 0, dx], [0, 1, dy]]), (W_, H_), flags=cv2.INTER_NEAREST).astype(bool) & (d_out > 1)
            B = cv2.warpAffine(M8, np.float32([[1, 0, -dx], [0, 1, -dy]]), (W_, H_), flags=cv2.INTER_NEAREST).astype(bool) & (d_out > 1)
            if A.sum() < 80 or B.sum() < 80:
                continue
            s = float(np.median(Lchk[A]) - np.median(Lchk[B]))
            if s > best[0]:
                best = (s, dx, dy)
    if best[0] > 24:
        dx, dy = best[1:]
        A = cv2.warpAffine(M8, np.float32([[1, 0, dx], [0, 1, dy]]), (W_, H_), flags=cv2.INTER_NEAREST).astype(bool) & (d_out > 1)
        out["shadow"] = [int(dx), int(dy), [int(v) for v in np.median(crop[A], 0)]]
        out.pop("glow", None)
    # 이탤릭 기울기
    ysm, xsm = np.nonzero(m)
    best_s = (-1.0, 0.0)
    for s in np.arange(-.44, .45, .04):
        x = xsm - s * (ysm - ysm.mean())
        h = np.bincount((x - x.min()).astype(np.int32))
        sc = float((h.astype(np.float64) ** 2).sum()) * (1 - .35 * abs(float(s)))
        if sc > best_s[0]:
            best_s = (sc, float(s))
    out["shear"] = 0.0 if abs(best_s[1]) < .1 else round(best_s[1], 2)
    # 가장자리 흐림 정도: 밝기 차 / 최대 기울기 ≈ 경계 폭
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8)
    edge = cv2.dilate(M8, np.ones((5, 5), np.uint8)).astype(bool) & ~cv2.erode(M8, np.ones((5, 5), np.uint8)).astype(bool)
    if edge.sum() > 30:
        contrast = abs(float(np.percentile(g[core], 50)) - float(np.percentile(g[far], 50)))
        p = float(np.percentile(grad[edge], 92))
        if p > 1 and contrast > 20:
            out["soft"] = round(max(0.0, min(4.0, (contrast / p - 1.6) / 2.3)), 2)
    return out


def fx_from_probe(pr, outline=True, glow=True, shadow=True):
    """측정값을 합성 설정으로 옮긴다."""
    fx = {}
    if pr.get("gradient"):
        fx["gradient"] = pr["gradient"]
    if outline and pr.get("outline"):
        fx["stroke"] = [[*pr["outline"][0], pr["outline"][1]]]
    if glow and pr.get("glow"):
        fx["glow"] = {"color": pr["glow"][0], "radius": pr["glow"][1]}
    if shadow and pr.get("shadow"):
        fx["shadow"] = {"dx": pr["shadow"][0], "dy": pr["shadow"][1], "color": pr["shadow"][2]}
    if pr.get("soft", 0) >= .4:
        fx["soft"] = pr["soft"]
    return fx


# ---------------------------------------------------------------- 특수효과 합성
def _noise(H, W, scale, rng):
    n = rng.random((max(2, H // scale + 2), max(2, W // scale + 2))).astype(np.float32)
    return cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC)


def fx_pad(fx):
    if not fx:
        return 6
    p = 6
    p += sum(int(s[3]) for s in fx.get("stroke", []))
    if fx.get("ink"):
        p += int(float(fx["ink"].get("width", 3)) * 1.6) + 2
    if fx.get("glow"):
        p = max(p, int(fx["glow"].get("radius", 12) * 2.2) + 8)
    if fx.get("shadow"):
        p = max(p, abs(int(fx["shadow"].get("dx", 0))) + abs(int(fx["shadow"].get("dy", 0))) + int(fx["shadow"].get("blur", 0)) * 2 + 8)
    if fx.get("drip"):
        p = max(p, int(fx["drip"].get("length", 60)) + 12)
    return p


def _drips(a, spec, rng):
    H, W = a.shape
    gm = a > .5
    cols = np.flatnonzero(gm.any(0))
    if not len(cols):
        return a
    n, length, width = spec.get("n", 8), spec.get("length", 60), spec.get("width", 7)
    canvas = np.zeros((H, W), np.uint8)
    for x in rng.choice(cols, min(n, len(cols)), replace=False):
        y = H - 1 - int(np.argmax(gm[::-1, x]))
        L_ = int(length * rng.uniform(.25, 1)); w = max(1, int(width * rng.uniform(.55, 1.15)))
        cv2.line(canvas, (int(x), max(0, y - 3)), (int(x), min(H - 1, y + L_)), 255, w)
        cv2.circle(canvas, (int(x), min(H - 1, y + L_)), max(1, int(w * .75)), 255, -1)
    return np.maximum(a, cv2.GaussianBlur(canvas.astype(np.float32) / 255, (0, 0), .7))


def apply_fx(region, a, color, fx=None, seed=7):
    """region: RGB float32(글자 주변을 포함한 지역 이미지, 제자리 수정). a: 0~1 글자 알파.
    fx: gradient [[위],[아래]] / stroke [[r,g,b,폭],...](안쪽부터) / shadow {dx,dy,blur,color,opacity}
        glow {color,radius,strength} / paint 0~1(바탕 결이 글자에 비침) / opacity / soft(가장자리 흐림 px)
        ink {width,color}(붓으로 그은 먹선) / wobble(손으로 그린 흔들림 px) / crisp(가장자리 선명도 배수) /
        rough(가장자리 울퉁불퉁 px) / wear 0~1(칠이 벗겨진 얼룩) / drip {n,length,width} / grain(입자 세기)"""
    fx = fx or {}
    rng = np.random.default_rng(seed)
    H, W = a.shape
    a = a.astype(np.float32)
    if fx.get("drip"):
        a = _drips(a, fx["drip"], rng)
    if fx.get("rough"):
        amp = float(fx["rough"])
        scale = max(3, int(amp * 2.2))
        dx, dy = (_noise(H, W, scale, rng) - .5) * 2 * amp, (_noise(H, W, scale, rng) - .5) * 2 * amp
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        a = cv2.remap(a, xx + dx, yy + dy, cv2.INTER_LINEAR)
    if fx.get("wobble"):           # 손으로 그린 듯한 완만한 흔들림(rough보다 파장이 길다)
        amp = float(fx["wobble"])
        scale = max(8, int(amp * 9))
        dx, dy = (_noise(H, W, scale, rng) - .5) * 2 * amp, (_noise(H, W, scale, rng) - .5) * 2 * amp
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        a = cv2.remap(a, xx + dx, yy + dy, cv2.INTER_LINEAR)
    if fx.get("crisp"):            # 먹선처럼 가장자리를 또렷하게
        a = np.clip((a - .5) * float(fx["crisp"]) + .5, 0, 1)
    if fx.get("wear"):
        w = float(fx["wear"])
        n_ = _noise(H, W, 5, rng) * .55 + _noise(H, W, 26, rng) * .45
        a = a * np.clip((n_ - (w * .62 - .1)) / .08, 0, 1)
    if fx.get("soft"):
        a = cv2.GaussianBlur(a, (0, 0), float(fx["soft"]))
    gm = (a >= .5).astype(np.uint8)
    dist = cv2.distanceTransform(1 - gm, cv2.DIST_L2, 5)
    total = sum(int(s[3]) for s in fx.get("stroke", []))
    silhouette = np.maximum(a, np.clip(total + .5 - dist, 0, 1)) if total else a
    if fx.get("shadow"):
        s = fx["shadow"]
        M = np.float32([[1, 0, s.get("dx", 4)], [0, 1, s.get("dy", 4)]])
        sh = cv2.warpAffine(silhouette, M, (W, H))
        if s.get("blur"):
            sh = cv2.GaussianBlur(sh, (0, 0), float(s["blur"]))
        sh = (sh * s.get("opacity", .95))[..., None]
        region[:] = region * (1 - sh) + np.array(s.get("color", (0, 0, 0)), np.float32) * sh
    if fx.get("glow"):
        g = fx["glow"]
        R = float(g.get("radius", 12)); col = np.array(g.get("color", color), np.float32); gain = float(g.get("strength", 1.0))
        for sigma, k in ((R * .9, .7), (R * .4, .8)):
            bl = np.clip(cv2.GaussianBlur(silhouette, (0, 0), sigma) * 1.6 * k * gain, 0, 1)[..., None]
            region[:] = 255 - (255 - region) * (1 - bl * col / 255)     # 스크린 합성: 빛은 어두운 바탕에서만 살아난다
    acc = 0; stack = []
    for s in fx.get("stroke", []):
        acc += int(s[3]); stack.append((s[:3], acc))
    for col, ext in reversed(stack):
        al = np.clip(ext + .5 - dist, 0, 1)[..., None]
        region[:] = region * (1 - al) + np.array(col, np.float32) * al
    if fx.get("ink"):              # 먹선 외곽선: 굵기가 일정하지 않게 붓으로 그은 선
        w_ = float(fx["ink"].get("width", 3))
        ww = w_ * (.7 + .6 * _noise(H, W, max(4, int(w_ * 5)), rng))
        al = np.clip(ww + .5 - dist, 0, 1)[..., None]
        region[:] = region * (1 - al) + np.array(fx["ink"].get("color", (20, 16, 16)), np.float32) * al
    fill = np.broadcast_to(np.array(color, np.float32), region.shape).copy()
    if fx.get("gradient"):
        ys = np.nonzero(a > .5)[0]
        if len(ys):
            t = np.clip((np.arange(H, dtype=np.float32) - ys.min()) / max(1, np.ptp(ys)), 0, 1)[:, None, None]
            fill = (np.array(fx["gradient"][0], np.float32) * (1 - t) + np.array(fx["gradient"][1], np.float32) * t) * np.ones_like(region)
    if fx.get("paint"):
        lum = region.mean(2, keepdims=True)
        tex = (lum / np.maximum(cv2.GaussianBlur(lum, (0, 0), 24)[..., None], 1)) ** float(fx["paint"])
        fill = fill * np.clip(tex, .5, 1.5)
    if fx.get("grain"):
        fill = fill + rng.normal(0, float(fx["grain"]), (H, W, 1)).astype(np.float32)
    al = (a * float(fx.get("opacity", 1.0)))[..., None]
    region[:] = region * (1 - al) + fill * al
    return region


def composite(canvas, alpha, x0, y0, color, fx=None):
    """canvas: RGB uint8 전체 이미지(제자리 수정). alpha: uint8/float 지역 알파, (x0,y0): 페이지 위치."""
    a = alpha.astype(np.float32) / (255 if alpha.dtype == np.uint8 else 1)
    p = fx_pad(fx) if fx else 0
    if p:
        a = cv2.copyMakeBorder(a, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
        x0, y0 = x0 - p, y0 - p
    CH, CW = canvas.shape[:2]
    H, W = a.shape
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(CW, x0 + W), min(CH, y0 + H)
    if xa >= xb or ya >= yb:
        return canvas
    a = a[ya - y0:yb - y0, xa - x0:xb - x0]
    region = canvas[ya:yb, xa:xb].astype(np.float32)
    if fx:
        apply_fx(region, a, color, fx)
    else:
        al = a[..., None]
        region = region * (1 - al) + np.array(color, np.float32) * al
    canvas[ya:yb, xa:xb] = np.clip(region + .5, 0, 255).astype(np.uint8)
    return canvas


# ---------------------------------------------------------------- 지운 자리 정리
def ek(r):
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def grow_clean(crop, restored, m, start=3, max_grow=16, thr=9.0):
    """글자 가장자리 번짐(안티앨리어싱·업스케일 헤일로)까지 지우도록 마스크를 넓힌다.
    바깥 띠의 픽셀이 복원된 바탕과 충분히 같아질 때까지 한 겹씩 키운다. 반환: 넓힐 px"""
    L1, L2 = lab(crop), lab(restored)
    de = _de(L1, L2)
    d = cv2.distanceTransform(1 - m.astype(np.uint8), cv2.DIST_L2, 5)
    g = start
    for r in range(start, start + max_grow):
        b = (d > r) & (d <= r + 1)
        if b.sum() < 20 or float(np.percentile(de[b], 75)) < thr:
            break
        g = r + 1
    return g


def snap_flat(out, mask, context, kmax=6, flat_thr=4.0):
    """단색 칠(셀 채색) 그림에서 LaMa가 남긴 흐릿한 얼룩을 주변 팔레트로 정리한다. 주변이 단색이 아니면 그대로 둔다.
    out: 복원 결과 RGB, mask: 복원한 자리(bool), context: 복원 전 이미지. 반환: 적용 여부"""
    M8 = mask.astype(np.uint8)
    ring = cv2.dilate(M8, ek(14)).astype(bool) & ~cv2.dilate(M8, ek(3)).astype(bool)
    if ring.sum() < 200 or mask.sum() < 50:
        return False
    px = lab(context)[ring]
    if len(px) > 4000:
        px = px[np.random.default_rng(1).choice(len(px), 4000, replace=False)]
    best = None
    for k in range(1, kmax + 1):
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, lbl, cen = cv2.kmeans(px.astype(np.float32), k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        err = float(np.mean(_de(px, cen[lbl.ravel()])))
        best = (k, cen, err, lbl.ravel())
        if err < flat_thr:
            break
    if best[2] >= flat_thr:
        return False
    k, cen, _, lbl = best
    keep = [i for i in range(k) if (lbl == i).mean() > .03]
    cen = cen[keep]
    Lo = lab(out)
    idx = np.argmin(np.stack([_de(Lo, c) for c in cen], 0), 0).astype(np.uint8)
    # 라벨을 다듬어(가장 많은 이웃 라벨) 경계의 얼룩을 없앤다
    best_map = np.zeros(idx.shape + (len(cen),), np.float32)
    for i in range(len(cen)):
        best_map[..., i] = cv2.GaussianBlur((idx == i).astype(np.float32), (0, 0), 2.2)
    idx = np.argmax(best_map, -1)
    pal = cv2.cvtColor(np.clip(cen, 0, 255).astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0].astype(np.float32)
    # 팔레트 색도 실제 주변 픽셀의 중앙값으로 교정
    a = np.clip(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.2) * 1.5, 0, 1)[..., None]
    a = a * mask[..., None] + (a * ~mask[..., None]) * .0
    res = out.astype(np.float32) * (1 - a) + pal[idx] * a
    out[:] = np.clip(res, 0, 255).astype(np.uint8)
    return True


def surface_fill(crop, mask, region, sigma=10.0):
    """고른 면(간판·종이·차양)의 실제 바탕색으로 메운다. 둘레에서 가장 많은 색을 면의 색으로 보고, 그 색에 가까운 픽셀만 표본으로 번지게 한다.
    글자 테두리·번진 색은 표본에서 빠지므로 유령 자국이 남지 않고, 완만한 그라데이션도 이어진다."""
    M8 = mask.astype(np.uint8)
    ring = cv2.dilate(M8, ek(16)).astype(bool) & ~cv2.dilate(M8, ek(3)).astype(bool) & (region > 0)   # 표본은 지정 영역 안에서만(간판 밖 색이 섞이면 얼룩이 된다)
    if ring.sum() < 30:
        ring = cv2.dilate(M8, ek(16)).astype(bool) & ~M8.astype(bool)
    Lc = lab(crop)
    px = Lc[ring].astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, lb_, cen = cv2.kmeans(px, min(3, len(px)), None, crit, 3, cv2.KMEANS_PP_CENTERS)
    dom = cen[int(np.argmax(np.bincount(lb_.ravel())))]
    valid = (~cv2.dilate(M8, ek(2)).astype(bool)) & (np.sqrt(((Lc - dom) ** 2).sum(-1)) < 22)
    v = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
    f = cv2.GaussianBlur(crop.astype(np.float32) * valid[..., None], (0, 0), sigma) / np.maximum(v, 1e-3)[..., None]
    domc = cv2.cvtColor(np.clip(dom, 0, 255).astype(np.uint8)[None, None], cv2.COLOR_LAB2RGB)[0, 0].astype(np.float32)
    f[v < .02] = domc
    # 메운 자리 전체를 바로 바깥 실제 색에 맞춘다(네모 자국 방지). 항목 전체에 값 하나만 쓴다: 픽셀·덩어리별로 맞추면 윤곽선과 얼룩이 생겼다
    band = cv2.dilate(M8, ek(4)).astype(bool) & ~cv2.dilate(M8, ek(1)).astype(bool) & valid
    if band.sum() >= 20:
        f[M8 > 0] += np.median((crop.astype(np.float32) - f)[band], 0)
    return np.clip(f + .5, 0, 255).astype(np.uint8)


def attach_dark(crop, m, region, max_h=None):
    """글자에 붙은 먹선 테두리까지 지울 마스크에 넣는다. 긴 선(패널 테두리, 문짝 선)은 글자 테두리가 아니므로 뺀다."""
    dark = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)[..., 2] < 95
    n, lb, st, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), 8)
    lim = (max_h or 60) * 2
    long_ = np.isin(lb, [i for i in range(1, n) if st[i, 3] > lim or st[i, 2] > lim * 1.5])
    return ((m > 0) | (dark & ~long_ & (cv2.dilate(m.astype(np.uint8), ek(4)) > 0) & (region > 0))).astype(np.uint8)


def hand_alpha(a, wobble=0.0, crisp=0.0, seed=7):
    """글자 알파를 손으로 그린 듯 흔들고(wobble px) 가장자리를 먹선처럼 또렷하게(crisp 배수) 만든다."""
    a = a.astype(np.float32)
    if wobble:
        rng = np.random.default_rng(seed); H, W = a.shape
        scale = max(8, int(wobble * 9))
        dx, dy = (_noise(H, W, scale, rng) - .5) * 2 * wobble, (_noise(H, W, scale, rng) - .5) * 2 * wobble
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        a = cv2.remap(a, xx + dx, yy + dy, cv2.INTER_LINEAR)
    if crisp:
        a = np.clip((a - .5) * float(crisp) + .5, 0, 1)
    return a


def ink_line(region, dist, width, color=(20, 16, 16), seed=7):
    """붓으로 그은 듯 굵기가 고르지 않은 먹선. region: RGB float32(제자리 수정), dist: 글자 바깥 거리."""
    H, W = dist.shape
    ww = float(width) * (.7 + .6 * _noise(H, W, max(4, int(float(width) * 5)), np.random.default_rng(seed)))
    al = np.clip(ww + .5 - dist, 0, 1)[..., None]
    region[:] = region * (1 - al) + np.array(color, np.float32) * al


# ---------------------------------------------------------------- 그림 선 찾기(preclean 보호, qa 검사)
def hatch_lines(a, dark=330, max_half=2.6, min_len=16, min_elong=4.5, min_count=6):
    """가늘고(반폭 ≤ max_half px) 곧고 길쭉한 어두운 선이 min_count개 넘게 모인 것 = 집중선·빗금·그림 선. -> (마스크, 개수)
    반투명 풍선은 검출 마스크가 흐린 가장자리 바깥 집중선까지 덮어, 집중선이 경계를 '가로지르지' 않고 통째로 풍선 안에 들어갔다
    (03 왼쪽 아래 타원 풍선, 2026-11-17). 굵은 글자 획(반폭 4~6px)은 걸리지 않는다."""
    dk = (a.astype(int).sum(2) < dark).astype(np.uint8)
    dt = cv2.distanceTransform(dk, cv2.DIST_L2, 5)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dk)
    ids = []
    for i in range(1, n):
        x, y, w, h, ar = st[i]
        if ar < 10 or ar > 4000:
            continue
        sub = lab[y:y + h, x:x + w] == i
        if dt[y:y + h, x:x + w][sub].max() > max_half:
            continue
        ys, xs = np.nonzero(sub)
        ev = np.sort(np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(float))))[::-1]
        L = 4 * np.sqrt(max(ev[0], 1e-6))
        if L >= min_len and L / max(ar / max(L, 1), .5) >= min_elong:
            ids.append(i)
    if len(ids) < min_count:
        return None, 0
    return cv2.dilate(np.isin(lab, ids).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, len(ids)



# ---------------------------------------------------------------- 견본
def font_list():
    seen, out = set(), []
    for d in FONT_DIRS:
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".ttf", ".otf", ".ttc")) and f not in seen:
                p = os.path.join(d, f)
                if sum(1 for c in (0xAC00, 0xB098, 0xD55C, 0xAE00) if c in cmap(p)) == 4:
                    seen.add(f); out.append(p)
    return out


def sheet(out_png, sample="이 꿈틀대는 두꺼비 같으니! 이걸로 끝일 줄 알아?…"):
    fonts = font_list()
    lab_f = ImageFont.truetype(find_font("malgun.ttf"), 15)
    RH = 58
    im = Image.new("RGB", (1500, RH * len(fonts) + 8), "white")
    d = ImageDraw.Draw(im)
    for i, p in enumerate(fonts):
        y = i * RH + 4
        miss = "".join(c for c in "…—~!?※♥♪『』" if not _has(c, p))
        d.text((6, y + 4), os.path.basename(p)[:32], font=lab_f, fill=(150, 0, 0))
        d.text((6, y + 24), "없음: " + miss if miss else "", font=lab_f, fill=(120, 120, 120))
        d.text((300, y + 6), sample, font=load(p, 36), fill="black")
    im.save(out_png)
    print(len(fonts), "fonts ->", out_png)


def try_fonts(crop_png, out_png, text, fonts):
    src = Image.open(crop_png).convert("RGB")
    Hh = max(120, min(260, src.height))
    src = src.resize((int(src.width * Hh / src.height), Hh))
    lab_f = ImageFont.truetype(find_font("malgun.ttf"), 15)
    tiles = []
    for fn in fonts:
        p = find_font(fn)
        tile = Image.new("RGB", (max(src.width, 700), Hh // 2 + 40), "white")
        f = load(p, max(26, Hh // 3))
        d = ImageDraw.Draw(tile)
        d.text((10, 26), text, font=f, fill="black")
        d.text((6, 2), os.path.basename(fn), font=lab_f, fill=(150, 0, 0))
        tiles.append(tile)
    W = max(max(t.width for t in tiles), src.width)
    im = Image.new("RGB", (W, Hh + sum(t.height + 4 for t in tiles)), (200, 200, 200))
    im.paste(src, (0, 0))
    y = Hh + 4
    for t in tiles:
        im.paste(t, (0, y)); y += t.height + 4
    im.save(out_png)
    print(out_png)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) >= 3 and sys.argv[1] == "sheet":
        sheet(sys.argv[2])
    elif len(sys.argv) >= 6 and sys.argv[1] == "try":
        try_fonts(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    else:
        print(__doc__)
