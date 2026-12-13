"""세로 제목 식자: 글자색(위→아래 그라데이션) + 흰 테두리 + 검은 바깥 테두리 + 흰 하이라이트 점.

사용: python -I title.py cfg.json
cfg 예시는 WORK/cfg.json. 키:
  base      지운 배경 이미지(inpaint.py 결과)
  out       출력 PNG(옆에 _s.png 절반 미리보기도 저장)
  webp      (선택) 최종 WebP 경로
  font      기본 폰트(파일명이면 ~/.cache/comic-translate-ko/fonts 기준). 기본 Jua-Regular.ttf
  outline   {"white": [r,g,b], "black": [r,g,b]}  (선택)
  glow      (선택) {"radius": px, "alpha": 0~1, "color": [r,g,b]} 테두리 바깥 흰 빛 번짐(원본에 있을 때만)
  styles    {"이름": {"light": [r,g,b], "dark": [r,g,b]}}  글자 채움색(위 밝음 → 아래 어두움)
  cols      [{"cx": 중심x, "top": 시작y, "gap": 글자간격, "items": [[문자열, 글자높이px, 스타일, {옵션}], ...]}]
            옵션: w(글자 폭 목표, 좁은 한글을 최대 maxst배까지 가로로 늘림), pre(앞 여백), dx,
                  row(true면 한 줄 가로쓰기, 예: "1주일"), track(가로쓰기 자간 비율),
                  bold/white/black(px, 기본은 글자높이 비례), dots(하이라이트 점 on/off), font
글자 높이 150px 초과면 '큰 글자'(점 찍음, 굵게 0.02h), 이하면 '작은 글자'(점 없음, 굵게 0.035h).
"""
import json, os, sys
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")
FONTDIR = os.path.expanduser("~/.cache/comic-translate-ko/fonts")
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
base = np.array(Image.open(cfg["base"]).convert("RGB")).astype(np.float32)
H, W = base.shape[:2]
STY = {k: (tuple(v["light"]), tuple(v["dark"])) for k, v in cfg["styles"].items()}
OL = cfg.get("outline", {})
WHITE, BLACK = OL.get("white", (255, 255, 255)), OL.get("black", (12, 8, 8))
GLOW = cfg.get("glow")  # {"radius": 28, "alpha": 0.45, "color": [255,250,248]} 원본 글자 바깥 흰 빛 번짐


def fontpath(f):
    return f if os.path.isabs(f) else os.path.join(FONTDIR, f)


def ink(ch, h, font):
    """잉크 높이가 h가 되도록 글자 하나를 그린 0~255 배열."""
    s = int(h * 1.3)
    for _ in range(3):
        bb = ImageFont.truetype(font, s).getbbox(ch)
        s = max(4, int(s * h / max(1, bb[3] - bb[1])))
    f = ImageFont.truetype(font, s); bb = f.getbbox(ch)
    im = Image.new("L", (bb[2] - bb[0] + 4, bb[3] - bb[1] + 4))
    ImageDraw.Draw(im).text((2 - bb[0], 2 - bb[1]), ch, font=f, fill=255)
    return np.array(im)


def fit(ch, h, font, w=None, maxst=1.35):
    a = ink(ch, h, font)
    if w:
        xs = np.nonzero(a > 127)[1]
        if len(xs):
            k = min(w / (xs.max() - xs.min() + 1), maxst)
            if k > 1:
                a = cv2.resize(a, (int(a.shape[1] * k), a.shape[0]), interpolation=cv2.INTER_CUBIC)
    return a > 127


def text_row(txt, h, font, track):
    ms = [np.zeros((1, int(h * 0.3)), bool) if c == " " else fit(c, h, font) for c in txt]
    hh = max(m.shape[0] for m in ms)
    ww = sum(m.shape[1] for m in ms) + int(track * h) * (len(ms) - 1)
    out = np.zeros((hh, ww), bool); x = 0
    for m in ms:
        y = (hh - m.shape[0]) // 2 if m.shape[0] >= hh * 0.8 else hh - m.shape[0]
        out[y:y + m.shape[0], x:x + m.shape[1]] |= m; x += m.shape[1] + int(track * h)
    return out


def K(r):
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


layers = []


def place(m, cx, top, **kw):
    p = int(kw["bold"] + kw["white"] + kw["black"] + 4 + (GLOW["radius"] * 2 if GLOW else 0))
    mm = np.pad(m, p).astype(np.uint8)
    layers.append(dict(x0=int(cx - mm.shape[1] / 2), y0=int(top) - p, m=mm, **kw))
    return top + m.shape[0]


for col in cfg["cols"]:
    y = col["top"]
    for it in col["items"]:
        txt, h, sty = it[:3]; o = it[3] if len(it) > 3 else {}
        big = h > 150
        font = fontpath(o.get("font", cfg.get("font", "Jua-Regular.ttf")))
        kw = dict(sty=sty, bold=o.get("bold", h * (0.02 if big else 0.035)),
                  white=o.get("white", max(6, h * 0.04)), black=o.get("black", max(5, h * 0.03)),
                  dots=o.get("dots", big))
        cx = col["cx"] + o.get("dx", 0)
        if o.get("row"):
            y = place(text_row(txt, h, font, o.get("track", 0.02)), cx, y + o.get("pre", 0), **kw) + col["gap"]
        else:
            for i, ch in enumerate(txt):
                y = place(fit(ch, h, font, o.get("w", h)), cx, y + (o.get("pre", 0) if i == 0 else 0), **kw) + col["gap"]
    print(f"col cx={col['cx']} end_y={y - col['gap']} (이미지 높이 {H})")

out = base.copy()
# 글자 층(투명 PNG): 회색 가림판 위에 걸친 글자·글로우를 재합성 때 원본 그림 위에 다시 얹기 위한 것
ov_c = np.zeros_like(base); ov_a = np.zeros((H, W, 1), np.float32)


def paste(a, x0, y0, color, alpha=1.0):
    """a: 0~1 float 마스크(로컬 좌표), color: (r,g,b) 또는 a와 같은 크기의 색 배열."""
    global out
    hh, ww = a.shape
    ys, xs, ye, xe = max(0, y0), max(0, x0), min(H, y0 + hh), min(W, x0 + ww)
    if ye <= ys or xe <= xs:
        return
    sl = (slice(ys - y0, ye - y0), slice(xs - x0, xe - x0))
    al = a[sl][..., None] * alpha
    c = color[sl] if isinstance(color, np.ndarray) else np.array(color, np.float32)
    out[ys:ye, xs:xe] = out[ys:ye, xs:xe] * (1 - al) + c * al
    ov_c[ys:ye, xs:xe] = ov_c[ys:ye, xs:xe] * (1 - al) + c * al   # premultiplied
    ov_a[ys:ye, xs:xe] = ov_a[ys:ye, xs:xe] * (1 - al) + al


aa = lambda a: cv2.GaussianBlur(a.astype(np.float32), (3, 3), 0.7)
for L in layers:
    x0, y0 = L["x0"], L["y0"]
    f = cv2.dilate(L["m"], K(L["bold"])); wv = cv2.dilate(f, K(L["white"])); bl = cv2.dilate(wv, K(L["black"]))
    if GLOW:
        r = GLOW["radius"]
        g = cv2.GaussianBlur(cv2.dilate(bl, K(r * 0.4)).astype(np.float32), (0, 0), r * 0.5)
        paste(g, x0, y0, tuple(GLOW.get("color", (255, 250, 248))), GLOW.get("alpha", 0.45))
    paste(aa(bl), x0, y0, BLACK); paste(aa(wv), x0, y0, WHITE)
    lt, dk = STY[L["sty"]]
    hh, ww = f.shape; yy, xx = np.mgrid[0:hh, 0:ww]
    t = np.clip(((xx / ww) * 0.6 + (yy / hh) * 0.9 - 0.55) * 2.2, 0, 1)[..., None]
    paste(aa(f), x0, y0, np.array(lt, np.float32) * (1 - t) + np.array(dk, np.float32) * t)
    if L["dots"]:
        r = max(5, int(hh * 0.027))
        er = cv2.erode(f, K(r * 1.6))
        n, lab, st, _ = cv2.connectedComponentsWithStats(er)
        for i in range(1, n):
            if st[i, 4] < r * r * 25:
                continue
            ys_, xs_ = np.nonzero(lab == i)
            k = np.argmin(xs_ + ys_ * 1.3)   # 획의 왼쪽 위 끝
            d = np.zeros((hh, ww), np.uint8)
            cv2.ellipse(d, (int(xs_[k] + r * 0.3), int(ys_[k] + r * 0.3)), (int(r * 1.15), int(r * 0.85)), 35, 0, 360, 1, -1)
            paste(cv2.GaussianBlur(d.astype(np.float32), (3, 3), 0.8), x0, y0, (255, 252, 250), 0.95)

res = Image.fromarray(out.clip(0, 255).astype(np.uint8))
res.save(cfg["out"])
layer = np.concatenate([(ov_c / np.maximum(ov_a, 1e-4)).clip(0, 255), ov_a * 255], 2).round().astype(np.uint8)
layer_path = os.path.splitext(cfg["out"])[0] + "_글자.png"
Image.fromarray(layer, "RGBA").save(layer_path)
print("글자 층:", layer_path)
res.resize((W // 2, H // 2), Image.LANCZOS).save(os.path.splitext(cfg["out"])[0] + "_s.png")
if cfg.get("webp"):
    os.makedirs(os.path.dirname(cfg["webp"]), exist_ok=True)
    res.save(cfg["webp"], "WEBP", quality=92, method=6)
    lp = os.path.splitext(cfg["webp"])[0] + "_글자.png"
    Image.fromarray(layer, "RGBA").save(lp)
    print("webp:", cfg["webp"], "+", lp)
