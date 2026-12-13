"""말풍선 원문 지우기 + 한국어 식자 + 색상 효과음 교체.

usage: python render.py IMG.png DET_PREFIX TRANS.json OUT.png [--debug]

TRANS.json
{
  "font": "fonts/NanumGothic-Bold.ttf",        # 본문
  "font_bold": "fonts/NanumGothic-ExtraBold.ttf", # **강조** 구간
  "max_size": 48, "min_size": 12, "line_spacing": 1.18, "margin": 3,
  "blocks": {                         # detect.py 의 block id -> 번역
    "0": "그냥 문자열",                  # 자동 줄바꿈/크기
    "1": {"text": "강제\n줄바꿈", "size": 20, "dx": 0, "dy": 0}
  },
  "sfx": [ {"hue": [92,112], "min_sat": 70, "min_val": 150, "join": 9, "min_area": 200,
            "text": "벅벅!", "font": "...", "scale": 1.0} ]
}
목록에 없는 block(오검출, "..." 등)은 건드리지 않는다.
"""
import argparse, json, math, os, re
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")   # Windows 콘솔(cp949)에서도 한글 경고가 깨지지 않게
except Exception:
    pass
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python -I 로 실행해도 같은 폴더 모듈을 찾도록
sys.dont_write_bytecode = True
import lettering as L
import stage

def imread(p):  # cv2.imread 는 Windows 한글 경로를 못 연다
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
def imwrite(p, im):
    cv2.imencode(os.path.splitext(p)[1] or ".png", im)[1].tofile(p)

ap = argparse.ArgumentParser()
ap.add_argument("img"); ap.add_argument("det"); ap.add_argument("trans"); ap.add_argument("out")
ap.add_argument("--hires", help="같은 그림의 더 큰 버전(예: ESRGAN 4x). 검출·배치는 IMG 기준으로 하고 지우기·식자는 이 해상도로 출력")
ap.add_argument("--debug", action="store_true")
ap.add_argument("--measure", action="store_true", help="페이지 기본 글자 크기만 재서 JSON으로 출력하고 끝낸다(작품 전체 크기 통일용)")
ap.add_argument("--base", type=int, default=0, help="작품 전체 기본 글자 크기(작업 좌표 px). 페이지별 값을 이 값의 ±10%% 안으로 맞춘다")
a = ap.parse_args()

T = json.load(open(a.trans, encoding="utf-8"))
det = json.load(open(a.det + ".det.json", encoding="utf-8"))
npz = np.load(a.det + ".det.npz")
bubble_map, block_map = npz["bubble"], npz["block"]
img = imread(a.img)
H, W = img.shape[:2]
hr = imread(a.hires) if a.hires else img.copy()  # 출력 캔버스
K = hr.shape[1] / W                                  # 출력 배율(작업 좌표 -> 출력 좌표)

def up(mask):
    return cv2.resize(mask.astype(np.uint8), (hr.shape[1], hr.shape[0]), interpolation=cv2.INTER_NEAREST)
blocks = {b["id"]: b for b in det["blocks"]}

FONT, FONT_B = L.find_font(T["font"]), L.find_font(T.get("font_bold", T["font"]))
MAXS, MINS = T.get("max_size", max(48, int(H * .05))), T.get("min_size", 11)   # 상한은 사실상 풍선 크기가 정한다
LS0, MARGIN = T.get("line_spacing", 1.18), T.get("margin", 3)  # 테두리와 최소 간격(px@작업 좌표)
LS, TRACK = LS0, float(T.get("tracking", 0))    # 행간(글자 크기 배수)·자간(글자 크기 배수). 블록·스타일별로 바뀐다
BOLD_RATIO = T.get("bold_ratio", 1.33)   # 이 배율 이상 굵을 때만 강조 힌트(미묘한 차이는 무시)
FILL_PAD = T.get("pad_ratio", 0.15)   # 풍선 내접 반지름 대비 여백 비율(0이면 테두리 직전까지 최대화)
# 가운데 배치(2026-11-17, 사용자 "가능한 중앙쪽으로, 칸을 넘지 않는 한 적당히 크게"):
CENTER_W = T.get("center_weight", 2.0)      # 줄 나눔 고를 때 원문 가운데에서 벗어난 정도의 무게
CENTER_SIZE = T.get("center_size", 1.5)     # 크기 vs 가운데: 비용 = 줄어든 비율 + CENTER_SIZE × 벗어난 정도(최대 12%까지만 줄인다)
# 글씨 종류(스타일): 기본 < 작업 폴더 styles.json(작품 전체) < trans.json "styles"(이 페이지만).
# 값: 다른 스타일 이름 / ttf 이름 / {font, font_bold, tracking, leading, italic, align, color, fx}
PRESETS = {"hand": {"font": "Gaegu-Bold.ttf"}, "title": {"font": "BlackHanSans-Regular.ttf"}, "round": {"font": "NanumSquareRoundEB.ttf"},
           "plain": {"font": "NanumGothic-Regular.ttf", "font_bold": "NanumGothic-Bold.ttf"},
           "narration": {"font": "RIDIBatang.otf", "font_bold": "NotoSerifKR-VF.ttf@700", "tracking": .03, "leading": 1.32},
           "serif": {"font": "NotoSerifKR-VF.ttf@500", "font_bold": "NotoSerifKR-VF.ttf@800"},
           # 일본 만화 명조(明朝) 캡션: 획 대비가 큰 바탕체. RIDIBatang·Noto Serif KR은 한글 획 대비가 약해
           # 출력 30~40px 캡션에서 고딕처럼 보였다(겐지로 01·02·16·18쪽, 2026-11-16)
           "mincho": {"font": "batang.ttc", "font_bold": "batang.ttc", "tracking": .02, "leading": 1.3},
           "sign": {"font": "DoHyeon-Regular.ttf"}, "pop": {"font": "Jalnan2TTF.ttf"}, "brush": {"font": "Dokdo-Regular.ttf"},
           "pen": {"font": "나눔손글씨 다행체.ttf"}, "pixel": {"font": "DungGeunMo.ttf"}, "whisper": {"font": "NanumSquareL.ttf", "font_bold": "NanumSquareR.ttf"}}
# 글씨 종류별 기본 글꼴(font_presets.json): 영문 키·한국어 이름 둘 다 스타일 이름으로 쓴다. 위 기존 이름은 그대로 둔다(예전 작품 모양 유지).
for _k, _v in L.font_presets().items():
    _st = {kk: _v[kk] for kk in ("font", "font_bold", "tracking", "leading") if kk in _v}
    PRESETS.setdefault(_k, _st); PRESETS.setdefault(_v.get("ko", _k), _st)
def _norm_style(d):
    d = dict(d); d["font"] = L.find_font(d["font"]); d["font_bold"] = L.find_font(d.get("font_bold", d["font"]))
    return d
STYLES = {k: _norm_style(v) for k, v in PRESETS.items()}
STYLES["normal"] = {"font": FONT, "font_bold": FONT_B}
_sj = os.path.join(os.path.dirname(os.path.abspath(a.trans)), "styles.json")
for src_ in ([json.load(open(_sj, encoding="utf-8"))] if os.path.exists(_sj) else []) + [T.get("styles", {})]:
    for k, v in src_.items():
        if isinstance(v, str):
            v = dict(STYLES[v]) if v in STYLES else {"font": v}
        elif isinstance(v, (list, tuple)):
            v = {"font": v[0], "font_bold": v[-1]}
        STYLES[k] = _norm_style({**(STYLES.get(v["base"], {}) if "base" in v else {}), **v})
def get_style(v):
    """스타일 이름 또는 ttf 경로 -> 스타일 사전"""
    return STYLES[v] if v in STYLES else _norm_style({"font": v})
FONT0 = (FONT, FONT_B)

def inpaint(img, mask):
    """LaMa(있으면) 또는 OpenCV TELEA. 마스크 주변만 잘라서 처리."""
    if not mask.any() or a.measure:
        return img
    lama = T.get("lama")
    if not lama:
        return cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
    import torch
    import lama_manga
    manga = lama_manga.enabled()          # 기본: 만화용 LaMa(2026-11-18). CTK_LAMA=big 이면 trans.json "lama"(big-lama)
    if not manga:
        from spandrel import ModelLoader
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = ModelLoader().load_from_file(lama).eval().to(dev)
    IH, IW = img.shape[:2]
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask, np.ones((41, 41), np.uint8)))
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        p = 48
        x0, y0, x1, y1 = max(0, x - p), max(0, y - p), min(IW, x + w + p), min(IH, y + h + p)
        x1 = x0 + ((x1 - x0 + 7) // 8) * 8; y1 = y0 + ((y1 - y0 + 7) // 8) * 8
        x1, y1 = min(x1, IW), min(y1, IH)
        crop = img[y0:y1, x0:x1]; mk = mask[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        if manga:
            r = cv2.cvtColor(lama_manga.lama(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), ((mk > 0) * 255).astype(np.uint8)), cv2.COLOR_RGB2BGR)   # 1536px 넘으면 줄여서
            sel = mk > 0
            crop[sel] = r[sel]
            continue
        ph, pw = (8 - ch % 8) % 8, (8 - cw % 8) % 8
        cp = cv2.copyMakeBorder(crop, 0, ph, 0, pw, cv2.BORDER_REFLECT)
        mp = cv2.copyMakeBorder(mk, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
        ti = torch.from_numpy(cv2.cvtColor(cp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255).permute(2, 0, 1)[None]
        tm = torch.from_numpy((mp > 0).astype(np.float32))[None, None]
        with torch.inference_mode():
            r = model(ti.to(dev), tm.to(dev))[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        r = cv2.cvtColor((r * 255 + .5).astype(np.uint8), cv2.COLOR_RGB2BGR)[:ch, :cw]
        sel = mk > 0
        crop[sel] = r[sel]
    return img

# ---------- 효과음(색 글자) : 검출 → 인페인트 → 회전 식자 ----------
sfx_draws = []; flat_jobs = []
# 효과음 탐색에서 뺄 영역: 진짜 말풍선만(모델 모드의 "풍선 밖 글자" 상자는 효과음일 수 있으니 제외하지 않음)
in_bubble = np.isin(bubble_map, [b["id"] + 1 for b in det["bubbles"] if not b.get("free")])
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
inpaint_mask = np.zeros((H, W), np.uint8); inpaint_mask_b = np.zeros((H, W), np.uint8)
for sp in T.get("sfx", []):
    h0, h1 = sp["hue"]
    hue_ok = (hsv[..., 0] >= h0) & (hsv[..., 0] <= h1) & (hsv[..., 2] >= sp.get("min_val", 150))
    if not sp.get("in_bubble"):   # "in_bubble": true = 풍선(전단지·간판으로 잡힌 영역) 안도 지운다(roi와 같이 쓸 것)
        hue_ok &= ~in_bubble
    if "max_val" in sp:   # 어두운 글씨(전단지 인쇄 글자 등): "hue": [0,180], "min_sat": 0, "loose_sat": 0, "min_val": 0, "max_val": 90
        hue_ok &= hsv[..., 2] <= sp["max_val"]
    if "max_sat" in sp:   # 흰 효과음: "hue": [0,180], "min_sat": 0, "max_sat": 40, "min_val": 225
        hue_ok &= hsv[..., 1] <= sp["max_sat"]
    if "roi" in sp:   # 같은 색 효과음이 여러 개일 때 영역을 나눠 각각 다른 번역을 준다: [x,y,w,h](2배 좌표)
        rx_, ry_, rw_, rh_ = sp["roi"]; roi_ = np.zeros((H, W), bool); roi_[ry_:ry_ + rh_, rx_:rx_ + rw_] = True
        hue_ok &= roi_
    # 1단계: 진한 픽셀로 단어 단위 분리 / 2단계: 근처의 옅은 픽셀(글자 끝, 느낌표)까지 포함해 영역 확정
    m = (hue_ok & (hsv[..., 1] >= sp.get("min_sat", 70))).astype(np.uint8)
    loose = hue_ok & (hsv[..., 1] >= sp.get("loose_sat", 30))
    j = max(sp["roi"][2:]) * 2 + 1 if "roi" in sp and sp.get("merge", True) else sp.get("join", 9)   # roi = 효과음 하나(조각을 묶음). 같은 말이 여러 개면 "merge": false
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((j, j), np.uint8)))
    for i in range(1, n):
        if st[i, 4] < sp.get("min_area", 200):
            continue
        near = cv2.dilate((lab == i).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        core = ((lab == i) & (m > 0)) | (near & loose)
        ys, xs = np.nonzero(core)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        if rw < rh:
            rw, rh, ang = rh, rw, ang + 90
        if ang > 90: ang -= 180
        if ang < -90: ang += 180
        if "angle" in sp:   # 글자 모양이 정사각형에 가까워 각도를 잘못 잴 때 직접 지정(도, 시계방향 +)
            ang = sp["angle"]
            if rw < rh: rw, rh = rh, rw
        color = tuple(sp["color"]) if "color" in sp else tuple(int(c) for c in np.median(img[(lab == i) & (m > 0)], 0)[::-1])   # "color": [r,g,b] 직접 지정
        # 옅은 글자 끝(sc, ! 등)까지 덮도록 회전 사각형을 넓혀 마스크로 사용
        g = sp.get("grow", 6)
        box = cv2.boxPoints(((cx, cy), (rw + 2 * g, rh + 2 * g), ang)).astype(np.int32)
        if sp.get("flat"):   # "flat": true = LaMa 대신 글자 픽셀만 주변 바탕색으로 칠한다(글씨 빽빽한 전단지는 LaMa가 글자 무늬를 다시 그려 냄)
            fm = cv2.dilate(core.astype(np.uint8), np.ones((5, 5), np.uint8))
            rx_, ry_, rw_, rh_ = sp.get("roi", (0, 0, W, H)); rr_ = np.zeros((H, W), bool); rr_[ry_:ry_ + rh_, rx_:rx_ + rw_] = True
            bgc = np.median(img[rr_ & (fm == 0)], 0); flat_jobs.append((fm, bgc))
        else:
            cv2.fillPoly(inpaint_mask_b if sp.get("in_bubble") else inpaint_mask, [box], 1)
        sfx_draws.append(dict(cx=cx, cy=cy, w=rw, h=rh, ang=ang, color=color, text=sp["text"],
                              font=sp.get("font", FONT_B), scale=sp.get("scale", 1.0), size=sp.get("size")))
inpaint_mask &= (~in_bubble).astype(np.uint8); inpaint_mask |= inpaint_mask_b
hr = inpaint(hr, up(inpaint_mask))
for fm, bgc in flat_jobs:
    hr[up(fm) > 0] = bgc.astype(hr.dtype)

# ---------- 말풍선 원문 지우기 ----------
hr0 = hr.copy()   # 지우기 전 캔버스(restore용)
# preclean.py가 미리 지운 판: 렌더러의 지우기(LaMa·바탕색 채우기)를 건너뛰고 이 판에 식자한다.
# 글자색·외곽선 측정은 그대로 원본(img·hr0)에서 한다. 반투명 말풍선·흰 테두리 글자에서 렌더러 지우기가 얼룩을 남겨 만들었다(2026-11-15).
CLEAN = None
if T.get("cleaned"):
    cf_ = T["cleaned"] if os.path.isabs(T["cleaned"]) else os.path.join(os.path.dirname(os.path.abspath(a.trans)), T["cleaned"])
    if os.path.exists(cf_):
        CLEAN = imread(cf_)
        if CLEAN.shape[:2] != hr.shape[:2]:
            CLEAN = cv2.resize(CLEAN, (hr.shape[1], hr.shape[0]), interpolation=cv2.INTER_AREA)
    else:
        print(f"[warn] cleaned 판이 없다: {cf_} -> 렌더러가 직접 지운다(preclean.py를 다시 돌릴 것)")
todo = {int(k): (v if isinstance(v, dict) else {"text": v}) for k, v in T["blocks"].items()
        if (v.get("text", "") if isinstance(v, dict) else v).strip()}   # "" = 오검출/그대로 둠
# "~" = 같은 풍선의 조각난 덩어리: 지우기만 하고, 자리는 가장 가까운 번역 덩어리에 합친다
merge = {bid for bid, s in todo.items() if s["text"].strip() == "~"}
for bid, s_ in todo.items():   # "아~~~"처럼 물결을 겹쳐 쓰면 ~~ 가 취소선 마크업이 된다(겐지로 2편 4쪽, 2026-11-16)
    if "~~~" in s_["text"] or s_["text"].count("~~") % 2:
        print(f"[warn] block {bid}: '~~'가 취소선 마크업으로 읽힌다({s_['text']!r}) -> 물결은 하나만(아아아~) 또는 ～(전각)")
groups = {}   # 번역 덩어리 id -> 자신 + 합쳐진 조각 id
for bid in todo:
    if bid not in merge:
        groups[bid] = {bid}
def _ctr(b):
    x, y, w, h = blocks[b]["bbox"]; return x + w / 2, y + h / 2
for m_ in merge:
    cands = [g for g in groups if blocks[g]["bubble"] == blocks[m_]["bubble"]]
    if cands:
        mx, my = _ctr(m_)
        groups[min(cands, key=lambda g: (_ctr(g)[0] - mx) ** 2 + (_ctr(g)[1] - my) ** 2)].add(m_)
owner = {m: g for g, ms in groups.items() for m in ms}
def gbbox(bid):
    bs = [blocks[m]["bbox"] for m in groups.get(bid, {bid})]
    x0 = min(b[0] for b in bs); y0 = min(b[1] for b in bs)
    x1 = max(b[0] + b[2] for b in bs); y1 = max(b[1] + b[3] for b in bs)
    return [x0, y0, x1 - x0, y1 - y0]
touched = {blocks[bid]["bubble"] for bid in todo}
erase = np.zeros((H, W), bool)
fills = []   # (지울 마스크, 채울 색 BGR)
hfills = []  # (출력 해상도 마스크, 채울 색 BGR): 글자 획 덩어리 지우기
PAPER_SEEN = set()
def bg_color(pix):
    """지운 자리를 채울 풍선 바탕색. 250 이상일 때만 순백.
    예전에는 235 이상이면 순백으로 칠해서, 종이가 244 회색인 흑백 만화에서 지운 글자가 흰 글자 모양 유령으로,
    통째 칠한 풍선이 흰 타원 덩어리로 남았다(에바 TS 팬만화, 2026-11-23)."""
    c = np.median(pix, 0) if len(pix) else np.array([255, 255, 255])
    if c.min() >= 250:
        return (255, 255, 255)
    if c.min() >= 200 and int(c.min()) not in PAPER_SEEN:
        PAPER_SEEN.add(int(c.min()))
        print(f"[paper] 풍선 바탕 {tuple(int(v) for v in c[::-1])}(순백 아님) -> 이 색으로 채운다")
    return tuple(int(v) for v in c)


def balloon_region(bub, ink):
    """BallonsTranslator utils/textblock_mask.py extract_ballon_mask의 생각: 풍선 창 안에서 Canny 윤곽 중
    번역 글자(ink)를 모두 감싸는 가장 작은 닫힌 윤곽을 풍선 안쪽으로 본다. 검출기 풍선 마스크는 둥근 덩어리라
    가시 풍선·하트 풍선·쪽 가장자리에서 열린 풍선에서 테두리 밖 종이·망점까지 덮었다(2026-11-23).
    돌려주는 것: (작업 좌표 bool 마스크 또는 None, 윤곽 안 글자 아닌 자리의 최대 채널 표준편차)."""
    ys, xs = np.nonzero(bub | ink)
    if not len(ys):
        return None, 99.0
    p = 12
    X0, Y0, X1, Y1 = max(0, xs.min() - p), max(0, ys.min() - p), min(W, xs.max() + p + 1), min(H, ys.max() + p + 1)
    crop = cv2.GaussianBlur(img[Y0:Y1, X0:X1], (3, 3), 0)
    tm = (cv2.dilate(ink[Y0:Y1, X0:X1].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    if not tm.any():
        return None, 99.0
    ed = cv2.dilate(cv2.Canny(crop, 70, 140, L2gradient=True), np.ones((3, 3), np.uint8))
    h_, w_ = ed.shape
    cv2.rectangle(ed, (0, 0), (w_ - 1, h_ - 1), 255, 1)
    ed[tm] = 0
    cons, _ = cv2.findContours(ed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    tsum = int(tm.sum()); best = None; best_a = float(w_ * h_)
    tx, ty, tw, th = cv2.boundingRect(tm.astype(np.uint8))
    for c in cons:
        bx, by, bw, bh = cv2.boundingRect(c)
        if bx > tx or by > ty or bx + bw < tx + tw or by + bh < ty + th:
            continue
        ar = cv2.contourArea(c)
        if ar >= best_a:
            continue
        f = np.zeros((h_, w_), np.uint8); cv2.drawContours(f, [c], -1, 1, -1)
        if int((f.astype(bool) & tm).sum()) >= tsum * .995:
            best, best_a = f, ar
    if best is None:
        return None, 99.0
    reg = cv2.erode(best, np.ones((3, 3), np.uint8)) > 0          # 테두리 안쪽 번짐 1px은 남긴다
    nt = reg & ~(cv2.dilate(tm.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    px = crop[nt].astype(np.float32)
    sd = float(np.std(px - np.median(px, 0), 0).max()) if len(px) > 50 else 99.0
    out = np.zeros((H, W), bool); out[Y0:Y1, X0:X1] = reg
    return out, sd


def glyph_mask_hr(bid, bg):
    """단색 바탕 블록의 지울 자리를 출력 해상도에서 '글자 획 덩어리'로 고른다(에바 TS 팬만화에서 손으로 성공한 방법, 2026-11-23).
    검출기 글자 마스크는 글씨 근처의 풍선 테두리와 바깥 망점까지 글자로 잡았다. 같은 마스크로 FLUX를 돌려도 흰 글자 유령이
    남고 한 쪽 88초였다. 순서: 블록 상자+12px 창 -> 바탕과 25 넘게 다른 어두운 덩어리 -> CTD 글자 확률과 겹치는 것만 ->
    창 변에 닿는 덩어리(테두리·칸 선)와 이 블록 글자 높이 중앙값의 1.7배 넘는 덩어리(꼬리·그림)는 뺀다 -> 9px 넓히되
    고르지 않은 어두운 픽셀은 보호. 돌려주는 것: 출력 해상도 bool 마스크(창 밖은 False) 또는 None."""
    pr = ctd_prob()
    if pr is None:
        return None
    x, y, w, h = gbbox(bid); e_ = 12
    X0, Y0, X1, Y1 = max(0, x - e_), max(0, y - e_), min(W, x + w + e_), min(H, y + h + e_)
    HH_, WW_ = hr0.shape[:2]          # 캔버스가 작업 좌표의 정확히 2배가 아닐 수 있다(1273 대 636, ossan 01)
    hx0, hy0, hx1, hy1 = int(X0 * K), int(Y0 * K), min(WW_, int(round(X1 * K))), min(HH_, int(round(Y1 * K)))
    sub = hr0[hy0:hy1, hx0:hx1].astype(np.int16)
    dev = np.abs(sub - np.asarray(bg, np.int16)).max(2)
    dark = (dev >= 25).astype(np.uint8)
    prob = cv2.resize(pr[Y0:Y1, X0:X1].astype(np.float32), (sub.shape[1], sub.shape[0]), interpolation=cv2.INTER_LINEAR) > .3
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if n_ < 2:
        return None
    hit = np.zeros(n_, bool)
    hit[np.unique(lab_[(cv2.dilate((prob & (dark > 0)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (dark > 0)])] = True
    hit[0] = False
    hh, ww = dark.shape
    touch = (st_[:, 0] == 0) | (st_[:, 1] == 0) | (st_[:, 0] + st_[:, 2] >= ww) | (st_[:, 1] + st_[:, 3] >= hh)
    keep = hit & ~touch
    hs = st_[keep, 3]; hs = hs[hs > 6 * K]
    if not len(hs):
        return None
    mh = float(np.median(hs))
    # 넓은 덩어리는 글자 확률이 절반 이상이면 글자로 본다: 저해상도에서는 낱자가 붙어 'CONTRACT' 한 줄이 한 덩어리가 됐다(2026-11-23)
    pf = np.bincount(lab_.ravel(), weights=prob.ravel().astype(np.float64), minlength=n_) / np.maximum(st_[:, 4], 1)
    # 창 변에 닿아도 글자 크기이고 글자 확률이 높으면 글자(상자 가장자리에 걸친 글자). 테두리·칸 선은 길어서 여기 안 걸린다.
    # 이걸 빼먹어 transmet 013에서 상자 밖으로 걸친 'os'와 세로 획이 남았다(회귀, 2026-11-23).
    keep |= hit & touch & (st_[:, 3] <= 1.7 * mh) & (st_[:, 2] <= 4 * mh) & (pf >= .5)
    keep &= ~((st_[:, 3] > 1.7 * mh) | ((st_[:, 2] > 4 * mh) & (pf < .5)))
    km = keep[lab_]
    if not km.any():
        return None
    k9 = max(3, int(round(4.5 * K / 2)) * 2 + 1)                 # 출력 2배 좌표에서 9px
    m = cv2.dilate(km.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k9, k9))) > 0
    prot = (dev >= 55) & ~(cv2.dilate(km.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    m &= ~(cv2.dilate(prot.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    out = np.zeros(hr0.shape[:2], bool); out[hy0:hy1, hx0:hx1] = m
    # 안전장치: 검출기 글자 마스크 중 '확실한 글자'(어둡고 글자 확률 높은 픽셀)를 거의 다 덮어야 쓴다.
    # 흰 테두리 두른 세로 글줄이 한 덩어리로 붙어 '너무 길다'로 빠지자 원문이 통째로 남았다(rokunensei 142 회귀, 2026-11-23).
    bm_ = cv2.resize((block_map[Y0:Y1, X0:X1] == bid + 1).astype(np.uint8), (sub.shape[1], sub.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    sure_ = bm_ & (dev >= 90) & prob
    cov_ = float((m & sure_).sum()) / max(1, int(sure_.sum()))
    if a.debug:
        print(f"[glyph] block {bid}: 확실한 글자 {int(sure_.sum())}px 중 {cov_:.0%} 덮음")
    if sure_.sum() > 50 and cov_ < .9:
        print(f"[glyph] block {bid}: 글자 덩어리가 검출 글자의 {cov_:.0%}만 덮어 예전 방식(검출기 마스크)으로 지움")
        return None
    skipped = int((hit & ~keep).sum())
    if a.debug and skipped:
        print(f"[glyph] block {bid}: 글자 덩어리 {int(keep.sum())}개, 테두리·그림으로 보고 뺀 것 {skipped}개")
    return out


def outline_clip(bid, e, bg):
    """지울 자리(e)를 풍선 테두리 안쪽으로 자른다. 검출기 글자 마스크는 풍선 밖 망점·그라데이션까지 글자로 잡아,
    좁아지는 하트·가시 풍선 아래에서 테두리와 바깥 망점을 사각형으로 지웠다(에바 TS 팬만화, 2026-11-23).
    블록 창(상자+25%)에서 창 변에 닿는 긴 어두운 덩어리(풍선 테두리·칸 선)를 벽으로 보고, 벽으로 나뉜 영역 중
    이 블록 글자가 가장 많은 영역(+1px)만 남긴다. 벽이 없으면(테두리 없는 글자) 그대로. 끄기: "outline_clip": false."""
    x, y, w, h = gbbox(bid)
    p = max(10, int(.25 * max(w, h)))
    X0, Y0, X1, Y1 = max(0, x - p), max(0, y - p), min(W, x + w + p), min(H, y + h + p)
    sub = img[Y0:Y1, X0:X1].astype(np.int16)
    dark = (np.abs(sub - np.asarray(bg, np.int16)).max(2) >= 90).astype(np.uint8)
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    hh, ww = dark.shape
    touch = (st_[:, 0] == 0) | (st_[:, 1] == 0) | (st_[:, 0] + st_[:, 2] >= ww) | (st_[:, 1] + st_[:, 3] >= hh)
    long_ = np.maximum(st_[:, 2], st_[:, 3]) >= max(20, .3 * min(w, h))
    bar = touch & long_; bar[0] = False
    if not bar.any():
        return e
    wall = cv2.dilate(bar[lab_].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    n2, lab2 = cv2.connectedComponents((~wall).astype(np.uint8), connectivity=4)
    core = (block_map[Y0:Y1, X0:X1] == bid + 1) & (dark > 0) & ~wall
    for m_ in groups.get(bid, {bid}):
        core |= (block_map[Y0:Y1, X0:X1] == m_ + 1) & (dark > 0) & ~wall
    cnt = np.bincount(lab2[core], minlength=n2); cnt[0] = 0
    if cnt.max() == 0:
        return e
    reg = cv2.dilate((lab2 == cnt.argmax()).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # 글자 확률이 높은 자리는 자르지 않는다: 글자가 머리카락 같은 그림에 붙으면 벽으로 묶여 'JU'가 남았다(transmet 013 회귀, 2026-11-23)
    pr_ = ctd_prob()
    if pr_ is not None:
        reg |= cv2.dilate((pr_[Y0:Y1, X0:X1] > .5).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    es = e[Y0:Y1, X0:X1]
    cut = int((es & ~reg).sum())
    if cut <= 0:
        return e
    if cut > .5 * es.sum():   # 절반 넘게 잘리면 벽 판정이 틀렸다고 보고 그대로 둔다
        print(f"[clip] block {bid}: 테두리 밖으로 보이는 자리가 너무 많아({cut}px) 자르지 않음")
        return e
    out = e.copy(); out[Y0:Y1, X0:X1] = es & reg
    print(f"[clip] block {bid}: 풍선 테두리 밖 {cut}px(망점·그림)은 지우지 않음")
    return out
MODEL = det.get("mode") == "model"
_CTD = None
def ctd_prob():
    """글자 확률 지도(작업 좌표, 0~1). 쪽마다 한 번만 돌린다. 모델이 없으면 None."""
    global _CTD
    if _CTD is None:
        try:
            import ctd_mask
            _CTD = ctd_mask.text_prob(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        except Exception as ex_:
            print(f"[warn] 글자 확률 지도(ctd_mask) 실패: {ex_} -> 획 덩어리 보강은 지운 자리 겹침만 본다")
            _CTD = False
    return _CTD if _CTD is not False else None

def stroke_complete(bid, e, bg, bub):
    """지울 자리(e)를 획 덩어리 단위로 채운다(BallonsTranslator ctd/textmask.py refine_mask의 생각).
    글자 상자 둘레에서 풍선 바탕과 다른 픽셀을 덩어리로 묶고, 덩어리의 절반 이상이 이미 지울 자리이거나
    글자 확률 평균이 0.5를 넘으면 덩어리 전체를 지울 자리에 넣는다. 픽셀만 고르면 굵은 마커·붓 획의
    흐린 가장자리와 떨어진 점이 부스러기로 남았다(2026-11-23). 상자 밖으로 크게 뻗는 덩어리(그림 선)는 뺀다."""
    x, y, w, h = gbbox(bid)
    p = max(8, int(min(w, h) * .15))
    X0, Y0, X1, Y1 = max(0, x - p), max(0, y - p), min(W, x + w + p), min(H, y + h + p)
    sub = img[Y0:Y1, X0:X1].astype(np.int16)
    ink = (np.abs(sub - np.asarray(bg, np.int16)).max(2) >= 50).astype(np.uint8)
    win_bub = cv2.dilate(bub[Y0:Y1, X0:X1].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ink &= win_bub.astype(np.uint8)
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n_ < 2:
        return np.zeros_like(e)
    es = e[Y0:Y1, X0:X1]
    area = st_[:, 4].astype(np.float64)
    ov = np.bincount(lab_[es], minlength=n_) / np.maximum(area, 1)
    pr = ctd_prob()
    pm = (np.bincount(lab_.ravel(), weights=pr[Y0:Y1, X0:X1].ravel(), minlength=n_) / np.maximum(area, 1)) if pr is not None else np.zeros(n_)
    ok = (ov >= .5) | (pm > .5)
    ok[0] = False
    # 상자 밖으로 p 넘게 뻗거나 창 변에 닿는 덩어리는 그림 선으로 본다
    bx, by, bw_, bh_ = st_[:, 0], st_[:, 1], st_[:, 2], st_[:, 3]
    out_ = np.maximum(0, (x - X0) - bx) + np.maximum(0, bx + bw_ - (x + w - X0)) + np.maximum(0, (y - Y0) - by) + np.maximum(0, by + bh_ - (y + h - Y0))
    edge_ = (bx == 0) | (by == 0) | (bx + bw_ >= X1 - X0) | (by + bh_ >= Y1 - Y0)
    ok &= ~((out_ > p * .6) | (edge_ & (out_ > 0)))
    add = ok[lab_].astype(np.uint8)
    add = cv2.dilate(add, np.ones((3, 3), np.uint8)) > 0
    m = np.zeros_like(e)
    m[Y0:Y1, X0:X1] = add & win_bub
    new_ = int((m & ~e).sum())
    if new_ > 0 and a.debug:
        print(f"[stroke] block {bid}: 획 덩어리 보강 {new_}px")
    return m
if MODEL:
    # 모델 검출: 풍선 전체를 칠하지 않고 글자 픽셀(조금 넓힘)만 지운다.
    # 바탕이 고르면 바탕색으로 채우고, 무늬·형광펜·그라데이션이 있으면 LaMa로 복원한다.
    touched = set()
    lama_mask = np.zeros((H, W), np.uint8)
    keep_all = cv2.dilate((np.isin(block_map, [o["id"] + 1 for o in blocks.values() if o["id"] not in todo])
                           ).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    for bid in todo:
        b = blocks[bid]
        bub = bubble_map == b["bubble"] + 1
        e = cv2.dilate((block_map == bid + 1).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (bubble_map > 0)
        e &= ~keep_all   # 번역 안 하는 글자(제목·작가명 등)는 보호
        # 글자에 이어진 형광펜 띠(노랑~연두)는 상자 밖으로 삐져나와도 같이 지운다 -> 식자 때 ==...== 로 다시 칠함
        if e.any():
            hsvh = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            hlm = ((hsvh[..., 0] >= 18) & (hsvh[..., 0] <= 45) & (hsvh[..., 1] > 90) & (hsvh[..., 2] > 160)).astype(np.uint8)
            if hlm[e].any():
                n_h, lab_h = cv2.connectedComponents(cv2.dilate(hlm, np.ones((3, 3), np.uint8)))
                ids_h = np.unique(lab_h[e & (hlm > 0)]); ids_h = ids_h[ids_h > 0]
                # 풍선 밖의 노란 그림(경고 줄무늬 등)까지 번지지 않게 해당 풍선 안으로만 넓힌다
                e |= cv2.dilate(np.isin(lab_h, ids_h).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & cv2.dilate(bub.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~keep_all
        allink = cv2.dilate(((block_map > 0) & bub).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        rest = img[bub & ~allink]
        if T.get("stroke_refine", True) and len(rest) > 30 and e.any():
            e |= stroke_complete(bid, e, np.median(rest, 0), bub) & ~keep_all
        if T.get("outline_clip", True) and len(rest) > 30 and e.any() and b.get("kind", "bubble") == "bubble":
            e = outline_clip(bid, e, np.median(rest, 0))
        dev_ =np.abs(rest.astype(np.int16) - np.median(rest, 0)).max(1) if len(rest) else None
        mode_ = todo[bid].get("clean", "auto")     # 블록별 지우기 방식: auto / flat(단색 바탕 강제) / inpaint(LaMa 강제)
        _is_flat_auto = dev_ is not None and (dev_.mean() < 6 or (
            b.get("kind", "bubble") == "bubble" and (dev_ <= 10).mean() >= 0.72 and float(np.percentile(dev_, 70)) <= 6
        ))
        flat_ = len(rest) > 30 and (_is_flat_auto if mode_ == "auto" else mode_ == "flat")
        if flat_:
            bgm_ = np.median(rest, 0)
            gm_ = glyph_mask_hr(bid, bgm_) if T.get("glyph_erase", True) else None
            if gm_ is not None:
                # 출력 해상도에서 글자 획 덩어리만 바탕색으로(풍선 테두리·바깥 망점은 남는다)
                hfills.append((gm_ & ~up(keep_all).astype(bool), bg_color(rest)))
                e = cv2.resize(gm_.astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA) > 0
            else:
                # 글자 덩어리를 못 고르면 예전 방식: 검출기 마스크 + 흐린 번짐(바탕과 차이 90 미만) 2px
                near_ = cv2.dilate(e.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & cv2.dilate(bub.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                soft_ = np.abs(img.astype(np.int16) - bgm_.astype(np.int16)).max(2) < 90
                e = e | (near_ & soft_ & ~keep_all)
                fills.append((e, bg_color(rest)))
            # 글자 아닌 자리에 그림 선이 거의 없는 단색 풍선이면 풍선 안쪽 전체를 바탕색으로 칠한다(아래 touched 처리).
            # 글자 픽셀만 칠하면 굵은 마커·붓 글씨의 흐린 가장자리가 부스러기로 남았다(마도카 팬 만화 146곳, 2026-11-23).
            # BallonsTranslator inpaint/base.py의 extract_ballon_mask + 표준편차 검사와 같은 생각. 끄기: "bubble_fill": false
            # 그림 판정은 풍선 가장자리(테두리 번짐)와 글자 상자 둘레(덜 잡힌 획)를 뺀 안쪽에서만 한다.
            if T.get("bubble_fill", True):
                gx_, gy_, gw_, gh_ = gbbox(bid); p_ = 12
                core_ = cv2.erode(bub.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool) & ~allink
                core_[max(0, gy_ - p_):gy_ + gh_ + p_, max(0, gx_ - p_):gx_ + gw_ + p_] = False
                if core_.sum() >= 200:
                    dk_ = np.abs(img[core_].astype(np.int16) - np.median(rest, 0)).max(1) > 60
                    if dk_.mean() < 0.002:
                        touched.add(b["bubble"])
        else:
            lama_mask |= e.astype(np.uint8)
        erase |= e
    if lama_mask.any() and CLEAN is None:
        hr = inpaint(hr, up(lama_mask))
_BUB_INFO = {b["id"]: b for b in det.get("bubbles", [])}

def _tight_bubble_mask(bid, bub):
    """MODEL 모드에서 RT-DETR 풍선 마스크가 실제 단색 말풍선 경계 밖으로 부풀어 오른 경우,
    실제 바탕색 윤곽선(단일·연결 말풍선 모두 지원) 안쪽으로 안전하게 조인다."""
    b = blocks[bid]
    if not MODEL or not T.get("bubble_tight_mask", True):
        return bub
    if b.get("kind", "bubble") != "bubble" or _BUB_INFO.get(b["bubble"], {}).get("free"):
        return bub
    bmask = bub > 0
    allink = cv2.dilate(((block_map > 0) & bmask).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    rest = img[bmask & ~allink]
    if len(rest) < 40:
        return bub
    bgm = np.median(rest, 0)
    if (np.abs(rest.astype(np.int16) - bgm.astype(np.int16)).max(1) <= 22).mean() < 0.55:
        return bub
    ys_, xs_ = np.nonzero(bmask)
    if not len(xs_):
        return bub
    x0, y0, x1, y1 = max(0, int(xs_.min()) - 4), max(0, int(ys_.min()) - 4), min(W, int(xs_.max()) + 5), min(H, int(ys_.max()) + 5)
    sub = img[y0:y1, x0:x1].astype(np.int16)
    sim = (np.abs(sub - bgm.astype(np.int16)).max(2) <= 22).astype(np.uint8)
    sim &= bmask[y0:y1, x0:x1].astype(np.uint8)
    cnts, _ = cv2.findContours(sim, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return bub
    gx, gy, gw, gh = gbbox(bid)
    cx_, cy_ = gx + gw / 2.0 - x0, gy + gh / 2.0 - y0
    best_c = None
    best_area = 0.0
    for c in cnts:
        if cv2.pointPolygonTest(c, (cx_, cy_), False) >= 0:
            ar = cv2.contourArea(c)
            if ar > best_area:
                best_area, best_c = ar, c
    if best_c is None:
        return bub
    filled = np.zeros_like(sim)
    cv2.drawContours(filled, [best_c], -1, 1, thickness=-1)
    bx0, by0 = max(0, gx - x0), max(0, gy - y0)
    bx1, by1 = min(x1 - x0, gx + gw - x0), min(y1 - y0, gy + gh - y0)
    if bx1 <= bx0 or by1 <= by0 or filled[by0:by1, bx0:bx1].mean() < 0.70:
        return bub
    out = np.zeros_like(bub)
    out[y0:y1, x0:x1] = filled
    return (out & bub).astype(np.uint8)

for bb in touched:
    # 번역 안 하는 덩어리("..." 등)만 남기고 풍선 안을 순백으로: 덩어리에서 빠진 따옴표·점 잔여물, 업스케일 얼룩 제거
    bub = bubble_map == bb + 1
    keep = np.zeros((H, W), np.uint8)
    for o in blocks.values():
        if o["bubble"] == bb and o["id"] not in todo:
            keep |= (block_map == o["id"] + 1).astype(np.uint8)
    keep = cv2.dilate(keep, np.ones((7, 7), np.uint8)).astype(bool)
    # 테두리에 닿은 글자(따옴표 등)는 '구멍'이 아니라 테두리 홈으로 잡힌다:
    # 닫힘 연산으로 메운 홈 중 번역 글자 근처인 부분만 추가로 지운다(꼬리 이음새 보호).
    closed = cv2.morphologyEx(bub.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8)).astype(bool)
    ink = np.isin(block_map, [o["id"] + 1 for o in blocks.values() if o["bubble"] == bb and o["id"] in todo])
    near = cv2.dilate(ink.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    e = (bub | (closed & near)) & ~keep
    allink = cv2.dilate((bub & (block_map > 0)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if MODEL and T.get("balloon_clip", True):
        # 모델 검출 풍선은 둥근 덩어리라 테두리를 넘는다: 글자를 감싸는 가장 작은 닫힌 윤곽 안으로 자르고,
        # 그 안이 고르지 않으면(BallonsTranslator 기준 표준편차 10) 통째 칠하기를 그만두고 글자만 지운 결과를 둔다.
        reg_, sd_ = balloon_region(bub, ink)
        if reg_ is None:
            # 테두리 없는 단색 말풍선(수채·컬러 배경 위 흰 풍선 등): 실제 바탕색 외곽 윤곽선(_tight_bubble_mask)으로
            # 내부 잔상(회색 점·따옴표 조각)까지 안전하게 비운다. 모든 지우기가 식자 전 실행되므로 인접 한글 침범 0.
            _bids = [o["id"] for o in blocks.values() if o["bubble"] == bb and o["id"] in todo]
            if _bids:
                _tb = _tight_bubble_mask(_bids[0], bub.astype(np.uint8))
                if _tb.any() and _tb.sum() < bub.sum() * 0.995:
                    _er = cv2.erode(_tb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
                    if _er.any():
                        _rest_er = img[_er & ~allink]
                        if len(_rest_er) >= 30 and float(np.std(_rest_er.astype(np.float32), axis=0).mean()) < 8.0:
                            reg_, sd_ = _er, float(np.std(_rest_er.astype(np.float32), axis=0).mean())
        if reg_ is None or sd_ >= 10:
            why_ = "닫힌 윤곽 없음(열린·가시 풍선)" if reg_ is None else f"윤곽 안 바탕이 고르지 않음(표준편차 {sd_:.1f})"
            print(f"[fill] 풍선 {bb}: {why_} -> 통째 칠하지 않고 글자만 지움")
            continue
        out_ = int((e & ~reg_).sum())
        if out_ > 50:
            print(f"[fill] 풍선 {bb}: 검출 풍선이 윤곽 밖으로 {out_}px 넘쳐 윤곽 안으로 자름")
        e = reg_ & ~keep
    fills.append((e, bg_color(img[bub & ~allink])))
    erase |= e
for e, c in (fills if CLEAN is None else []):
    hr[up(e) > 0] = c
for m_, c in (hfills if CLEAN is None else []):
    hr[m_] = c
if a.debug:   # 지운 자리 확인용: 빨강 = 바탕색 채움(풍선 통째·검출기 마스크), 노랑 = 글자 획 덩어리, 파랑 = LaMa
    dbg_ = img.copy()
    for e, c in fills:
        dbg_[e] = (dbg_[e] * .4 + np.array([0, 0, 255]) * .6).astype(np.uint8)
    for m_, c in hfills:
        e = cv2.resize(m_.astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA) > 0
        dbg_[e] = (dbg_[e] * .4 + np.array([0, 220, 255]) * .6).astype(np.uint8)
    if MODEL:
        lm_ = lama_mask > 0
        dbg_[lm_] = (dbg_[lm_] * .4 + np.array([255, 0, 0]) * .6).astype(np.uint8)
    cv2.imwrite(os.path.splitext(a.out)[0] + "_erase_dbg.png", dbg_)
if CLEAN is not None:
    hr = CLEAN.copy()

# 남은 원문 조각 직접 지우기: "erase": [[x,y,w,h], ...](2배 좌표) -> 사각형 안 밝은 절반의 색으로 칠한다
for ex_, ey_, ew_, eh_ in T.get("erase", []):
    px_ = img[ey_:ey_ + eh_, ex_:ex_ + ew_].reshape(-1, 3)
    hr[int(ey_ * K):int((ey_ + eh_) * K), int(ex_ * K):int((ex_ + ew_) * K)] = bg_color(px_[px_.sum(1) >= np.median(px_.sum(1))])

# 잘못 지워진 곳 되살리기: "restore": [[x,y,w,h], ...](2배 좌표) -> 원본 픽셀을 다시 붙인다(제목 글자 등)
for rx_, ry_, rw_, rh_ in T.get("restore", []):
    s_ = (slice(int(ry_ * K), int((ry_ + rh_) * K)), slice(int(rx_ * K), int((rx_ + rw_) * K)))
    hr[s_] = hr0[s_]

# 검출에서 빠진 글자: "extra": [{"bbox": [x,y,w,h](2배 좌표), "text": "...", "bg": [r,g,b](생략 시 자동)}]
extras = []
for k, ex in enumerate(T.get("extra", [])):
    x, y, w, h = [int(v) for v in ex["bbox"]]
    x, y = max(0, x), max(0, y); w, h = min(w, W - x), min(h, H - y)
    crop = img[y:y + h, x:x + w].reshape(-1, 3)
    bright = crop[crop.sum(1) >= np.median(crop.sum(1))]   # 밝은 절반 = 바탕
    c = tuple(int(v) for v in ex["bg"][::-1]) if "bg" in ex else bg_color(bright)
    # 사각형 안에서 바탕색(c, BGR)과 비슷한 가장 큰 연결 영역 + 그 안에 갇힌 글자만 지운다(테두리·바깥 배경 보호)
    sub = img[y:y + h, x:x + w].astype(np.int16)
    near = (np.abs(sub - np.array(c, np.int16)).max(2) < 40).astype(np.uint8)
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(near, connectivity=4)
    m = np.zeros((H, W), bool)
    if n_ > 1:
        big_ = 1 + int(np.argmax(st_[1:, 4]))
        cnts, _ = cv2.findContours((lab_ == big_).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        fl = np.zeros((h, w), np.uint8); cv2.drawContours(fl, cnts, -1, 1, -1)
        m[y:y + h, x:x + w] = fl > 0
    if m.sum() < 0.3 * w * h:          # 영역을 못 찾으면 사각형 전체
        m[:] = False; m[y:y + h, x:x + w] = True
    hr[up(m) > 0] = c
    reg = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    extras.append((f"x{k}", reg, [x, y, w, h], ex))

# ---------- 배치 영역(풍선 안쪽, 연결 풍선은 덩어리별 보로노이 분할) ----------
_BUB_INFO = {b["id"]: b for b in det.get("bubbles", [])}

def _tight_bubble_mask(bid, bub):
    """MODEL 모드에서 RT-DETR 풍선 마스크가 실제 단색 말풍선 경계 밖으로 부풀어 오른 경우,
    실제 바탕색 윤곽선(단일·연결 말풍선 모두 지원) 안쪽으로 안전하게 조인다."""
    b = blocks[bid]
    if not MODEL or not T.get("bubble_tight_mask", True):
        return bub
    if b.get("kind", "bubble") != "bubble" or _BUB_INFO.get(b["bubble"], {}).get("free"):
        return bub
    bmask = bub > 0
    allink = cv2.dilate(((block_map > 0) & bmask).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    rest = img[bmask & ~allink]
    if len(rest) < 40:
        return bub
    bgm = np.median(rest, 0)
    if (np.abs(rest.astype(np.int16) - bgm.astype(np.int16)).max(1) <= 22).mean() < 0.55:
        return bub
    ys_, xs_ = np.nonzero(bmask)
    if not len(xs_):
        return bub
    x0, y0, x1, y1 = max(0, int(xs_.min()) - 4), max(0, int(ys_.min()) - 4), min(W, int(xs_.max()) + 5), min(H, int(ys_.max()) + 5)
    sub = img[y0:y1, x0:x1].astype(np.int16)
    sim = (np.abs(sub - bgm.astype(np.int16)).max(2) <= 22).astype(np.uint8)
    sim &= bmask[y0:y1, x0:x1].astype(np.uint8)
    cnts, _ = cv2.findContours(sim, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return bub
    gx, gy, gw, gh = gbbox(bid)
    cx_, cy_ = gx + gw / 2.0 - x0, gy + gh / 2.0 - y0
    # 글자 중심을 포함하는(또는 가장 많이 겹치는) 윤곽선 선택 -> 내부 글자 구멍까지 채움
    best_c = None
    best_area = 0.0
    for c in cnts:
        if cv2.pointPolygonTest(c, (cx_, cy_), False) >= 0:
            ar = cv2.contourArea(c)
            if ar > best_area:
                best_area, best_c = ar, c
    if best_c is None:
        return bub
    filled = np.zeros_like(sim)
    cv2.drawContours(filled, [best_c], -1, 1, thickness=-1)
    # 글자 박스의 70% 이상을 덮고, 원래 풍선보다 작거나 같을 때만 적용(과도한 축소 방지)
    bx0, by0 = max(0, gx - x0), max(0, gy - y0)
    bx1, by1 = min(x1 - x0, gx + gw - x0), min(y1 - y0, gy + gh - y0)
    if bx1 <= bx0 or by1 <= by0 or filled[by0:by1, bx0:bx1].mean() < 0.70:
        return bub
    out = np.zeros_like(bub)
    out[y0:y1, x0:x1] = filled
    return (out & bub).astype(np.uint8)

def region_for(bid, pad=None):
    b = blocks[bid]
    bub = (bubble_map == b["bubble"] + 1).astype(np.uint8)
    bub = _tight_bubble_mask(bid, bub)
    bub[0, :] = bub[-1, :] = bub[:, 0] = bub[:, -1] = 0   # 페이지 가장자리도 테두리로 취급(잘린 풍선)
    dist = cv2.distanceTransform(bub, cv2.DIST_L2, 5)
    # 작은 풍선은 여백을 줄인다: 글자 덩어리 위치에서의 풍선 내접 반지름 기준
    x, y, w, h = gbbox(bid)
    R = float(dist[y:y + h, x:x + w].max())
    # 여백: 최소 MARGIN, 그리고 풍선 내접 반지름의 FILL_PAD 비율(큰 풍선일수록 테두리와 넉넉히 띄움)
    margin = max(min(MARGIN, max(2.0, 0.25 * R)), (FILL_PAD if pad is None else pad) * R)
    reg = dist >= margin
    # 경쟁 덩어리 = 같은 풍선의 다른 번역 덩어리(조각 포함) + 번역 안 하는 덩어리. 내 조각은 내 편.
    mine = [m + 1 for m in groups.get(bid, {bid})]
    rivals = {}
    for o in blocks.values():
        if o["bubble"] != b["bubble"] or o["id"] + 1 in mine:
            continue
        rivals.setdefault(owner.get(o["id"], o["id"]), []).append(o["id"] + 1)
    if rivals:
        d_self = cv2.distanceTransform((~np.isin(block_map, mine)).astype(np.uint8), cv2.DIST_L2, 5)
        for ids in rivals.values():
            d_o = cv2.distanceTransform((~np.isin(block_map, ids)).astype(np.uint8), cv2.DIST_L2, 5)
            reg &= d_self <= d_o - margin
    return reg

def parse_runs(text):
    """마크업 -> [(문자열, (bold, highlight, strike, italic))]. **굵게** ==형광펜== ~~취소선~~ __기울임__ (중첩 가능)"""
    marks = ("**", "==", "~~", "__")
    out, st = [], [False] * 4
    for part in re.split(r"(\*\*|==|~~|__)", text):
        if part in marks:
            k = marks.index(part); st[k] = not st[k]
        elif part:
            out.append((part, tuple(st)))
    return out

def tokens(text):
    """띄어쓰기 단위 토큰. 각 토큰은 [(문자열,속성)] 런 목록."""
    toks, cur = [], []
    for s, at in parse_runs(text):
        for k, piece in enumerate(s.split(" ")):
            if k > 0:
                toks.append(cur); cur = []
            if piece:
                cur.append((piece, at))
    toks.append(cur)
    return [t for t in toks if t]

def str_w(s, path, size):
    return sum(L.load(q, size).getlength(t) for t, q in L.split_font(s, path)) + TRACK * size * len(s)

def tok_w(tok, size):
    return sum(str_w(s, FONT_B if at[0] else FONT, size) for s, at in tok)

GLUE = "⁠"   # 낱말 안에서 나눈 조각의 표시: 앞 조각과 띄어 쓰지 않는다

def unglue(tok):
    return [(s.lstrip(GLUE), at) for s, at in tok]

def split_words(toks, piece=2):
    """좁고 긴 풍선용: 4자 이상인 한글 낱말을 2자 조각으로 나눠 낱말 안에서도 줄을 바꿀 수 있게 한다(한국어판 만화의 관행)."""
    out = []
    for t in toks:
        s = t[0][0] if len(t) == 1 else ""
        core = s.rstrip("!?.,…~—ㅡ\"'”’)")
        if len(core) < 4 or not all("가" <= c <= "힣" for c in core):
            out.append(t); continue
        cuts = list(range(0, len(core) - 1, piece))          # 마지막 조각은 2~3자
        if len(core) - cuts[-1] < 2:
            cuts.pop()
        parts = [core[a_:b_] for a_, b_ in zip(cuts, cuts[1:] + [len(core)])]
        parts[-1] += s[len(core):]
        out += [[((GLUE if k else "") + q, t[0][1])] for k, q in enumerate(parts)]
    return out

def wrap_cands(toks, size, roundness):
    """줄 수별 최선의 줄바꿈 후보: [(비용, [토큰 목록들])]. 한국어 끊는 자리·풍선 모양·외톨이 줄을 함께 본다."""
    words = ["".join(s for s, _ in t) for t in toks]
    ws = [tok_w(unglue(t), size) for t in toks]
    sp = str_w(" ", FONT, size)
    out = []
    for n in range(1, min(len(toks), 12) + 1):
        cuts, cost = L.best_wrap(words, ws, sp, n, roundness)
        if cuts:
            out.append((cost, [toks[s:e] for s, e in cuts]))
    return out

def line_runs(line):
    runs = []
    for k, tok in enumerate(line):
        if k and not tok[0][0].startswith(GLUE):   # 띄어쓰기는 앞뒤가 모두 형광펜/취소선일 때만 이어서 칠한다
            a_, b_ = runs[-1][1], tok[0][1]
            runs.append((" ", (b_[0], a_[1] and b_[1], a_[2] and b_[2], a_[3] and b_[3])))
        runs.extend(unglue(tok))
    return runs

def runs_w(runs, size):
    return sum(str_w(s, FONT_B if at[0] else FONT, size) for s, at in runs)

def layout(lines_runs, size):
    bb = L.load(FONT, size).getbbox("한Ag")
    top, bot = bb[1], bb[3]
    lh = size * LS
    ws = [runs_w(r, size) for r in lines_runs]
    h = lh * (len(ws) - 1) + (bot - top)
    return ws, lh, top, bot, h

def place(bid, spec, reg=None, bbox=None):
    """풍선 안(여백 제외)에 들어가는 가장 큰 글자 크기를 찾는다(이분 탐색).
    크기마다 줄 나눔 후보를 (원문 가로세로비 + 줄바꿈 품질) 순으로 보고, 풍선 안 모든 중심 좌표를
    적분 영상으로 한꺼번에 검사해 원문 중심에서 가장 가까운 자리를 고른다."""
    std_reg = reg is None and isinstance(bid, int)
    if reg is None:
        reg = region_for(bid)
    H, W = reg.shape            # 회전 글자는 작은 로컬 영역에서 배치한다
    x, y, w, h = bbox or gbbox(bid)
    ax, ay = x + w / 2 + spec.get("dx", 0), y + h / 2 + spec.get("dy", 0)
    tgt_aspect = w / max(h, 1)
    ys, xs = np.nonzero(reg)
    # 말풍선 시각적 정중앙 보정(거리변환 기반): 연결 말풍선은 보로노이 분할된 자기 칸 성분만 사용,
    # 배경 위 자유 글자(free / kind != bubble)는 원문 중심 유지. 끄기: "bubble_center": false
    if std_reg and len(xs) and T.get("bubble_center", True):
        _b = blocks[bid]
        if _b.get("kind", "bubble") == "bubble" and not _BUB_INFO.get(_b["bubble"], {}).get("free"):
            n_c, lab_c = cv2.connectedComponents(reg.astype(np.uint8), connectivity=4)
            cx0_, cy0_ = int(np.clip(round(x + w / 2), 0, W - 1)), int(np.clip(round(y + h / 2), 0, H - 1))
            lbl_ = int(lab_c[cy0_, cx0_])
            if lbl_ == 0 and n_c > 1:
                sub_l = lab_c[max(0, y):min(H, y + h), max(0, x):min(W, x + w)]
                nz = sub_l[sub_l > 0]
                if len(nz):
                    lbl_ = int(np.bincount(nz).argmax())
            if lbl_ > 0:
                comp_ = (lab_c == lbl_).astype(np.uint8)
                dt_c = cv2.distanceTransform(comp_, cv2.DIST_L2, 5)
                dmax_ = float(dt_c.max())
                if dmax_ >= 4.0:
                    cy_i, cx_i = np.nonzero(dt_c >= dmax_ * 0.78)
                    vx, vy = float(cx_i.mean()), float(cy_i.mean())
                    # 거대한 L자·특이 형태 풍선에서 엉뚱한 끝으로 튀지 않도록 이동 거리 상한
                    if math.hypot(vx - (x + w / 2), vy - (y + h / 2)) <= max(w, h, dmax_ * 2.0) * 0.85:
                        ax = vx + spec.get("dx", 0)
                        ay = vy + spec.get("dy", 0)
    SPAN = float(max(1, np.ptp(ys))) if len(ys) else 1.0
    text = spec["text"]
    align = spec.get("_align", "center")
    S = np.zeros((H + 1, W + 1), np.int64)
    S[1:, 1:] = (~reg).astype(np.int64).cumsum(0).cumsum(1)
    roundness = spec.get("roundness")
    if len(xs):
        CX, CY = np.meshgrid(np.arange(xs.min(), xs.max() + 1), np.arange(ys.min(), ys.max() + 1))
        CX, CY = CX.ravel().astype(np.float64), CY.ravel().astype(np.float64)
        dist = (CX - ax) ** 2 + 1.5 * (CY - ay) ** 2
        if roundness is None:   # 타원 풍선(면적비 0.785) ~ 사각 상자(1.0)
            fill_ = reg.sum() / max(1, np.ptp(xs + 0) * np.ptp(ys + 0))
            roundness = float(np.clip((1.0 - fill_) / .215, 0, 1))

    brk = [False]

    def try_size(size):
        if not len(xs):
            return None
        if "\n" in text:
            cands = [(0.0, [line_runs(tokens(t)) for t in text.split("\n")])]
        else:
            cands = [(c, [line_runs(l) for l in ls]) for c, ls in wrap_cands(split_words(tokens(text)) if brk[0] else tokens(text), size, roundness)]
        scored = []
        for cost, lr in cands:
            ws, lh, top, bot, hh = layout(lr, size)
            scored.append((.55 * abs(math.log(max(max(ws), 1.0) / hh / tgt_aspect)) + cost, lr, ws, lh, top, bot, hh))
        scored.sort(key=lambda s: s[0])
        found = []
        for sc, lr, ws, lh, top, bot, hh in scored:
            ok = np.ones(len(CX), bool)
            mw = max(ws)
            for i, lw in enumerate(ws):
                off = -lw / 2 if align == "center" else -mw / 2 if align == "left" else mw / 2 - lw
                ly0 = np.floor(CY - hh / 2 + i * lh).astype(np.int64); ly1 = np.ceil(CY - hh / 2 + i * lh + (bot - top)).astype(np.int64)
                lx0 = np.floor(CX + off).astype(np.int64); lx1 = np.ceil(CX + off + lw).astype(np.int64)
                ok &= (ly0 >= 0) & (lx0 >= 0) & (ly1 <= H) & (lx1 <= W)
                y0c, y1c, x0c, x1c = ly0.clip(0, H), ly1.clip(0, H), lx0.clip(0, W), lx1.clip(0, W)
                ok &= (S[y1c, x1c] - S[y0c, x1c] - S[y1c, x0c] + S[y0c, x0c]) == 0
            if ok.any():
                k = np.flatnonzero(ok)[np.argmin(dist[ok])]
                off_ = float(np.sqrt(dist[k])) / SPAN          # 원문 가운데에서 벗어난 정도(배치 영역 높이 대비)
                found.append((sc + CENTER_W * off_, dict(size=size, lines=lr, ws=ws, lh=lh, top=top, h=hh, cx=CX[k], cy=CY[k], align=align, off=off_, sc=sc)))
                if off_ < .2 or len(found) >= 4:               # 가운데에서 20% 안이면(적당히. 기계적으로 맞추지 않는다) 줄바꿈 품질이 가장 좋은 첫 후보를 그대로 쓴다
                    break
        # 들어가는 줄 나눔 중 (줄바꿈 품질 + 가운데에서 벗어난 정도)가 가장 나은 것. 예전엔 첫 번째로 들어가는 것을 썼다:
        # 03 거유 언니 대사가 아래로 갈수록 긴 줄 모양이라 넓은 곳에 맞추느라 원문 가운데보다 90px 위로 밀렸다(2026-11-17)
        if not found:
            return None
        sc0 = found[0][1]["sc"]                         # 줄바꿈 품질이 가장 좋은 후보보다 눈에 띄게 나쁜 줄바꿈은 고르지 않는다(transmet 013 '너를!' 한 줄 강조)
        return min((f for f in found if f[1]["sc"] <= sc0 + .12), key=lambda f: f[0])[1]

    if "size" in spec:
        p = try_size(spec["size"])
        if p: return p
        if spec.get("_probe"): return None
        # 지정 크기가 안 들어가면 최소 크기(9px)로 떨어뜨리지 말고 들어가는 가장 큰 크기로 줄인다.
        # 예전엔 바로 최소 크기 강제 배치로 가서 \n 줄바꿈까지 버렸다(크레페 ss 6블록이 전부 9px, 2026-11-17)
        # 최소 크기까지 내려가야 하면 예전처럼 원위치 강제 배치(transmet 008 간판 size 10 → 9px 원위치가 보관된 결과)
        for sz in range(int(spec["size"]) - 1, MINS, -1):
            p = try_size(sz)
            if p:
                print(f"[size] block {bid}: 지정 {spec['size']}px는 자리에 안 들어가 {sz}px로 줄였다")
                return p
    else:
        cap = spec.get("_cap", spec.get("max_size", MAXS))
        cap = max(MINS, min(cap, spec.get("max_size", MAXS)))

        def search():
            lo, hi = MINS, cap
            best = try_size(lo)
            while best and lo < hi:
                mid = (lo + hi + 1) // 2
                p = try_size(mid)
                if p: lo, best = mid, p
                else: hi = mid - 1
            return best
        best = search()
        # 수동 줄바꿈(\n) 때문에 글자가 과도하게 작아지면 \n을 푼 자동 줄바꿈과 비교해
        # 2px 이상 크게 들어가면 자동 줄바꿈으로 폴백한다(강제 유지: "keep_breaks": true).
        if "\n" in text and not spec.get("keep_breaks", False) and T.get("auto_rewrap_tight", True) \
                and (best is None or best["size"] < cap * .80):
            _orig_text = text
            text = re.sub(r"\s*\n\s*", " ", text).strip()
            alt_wrap = search()
            if alt_wrap and (best is None or alt_wrap["size"] >= best["size"] + 2):
                print(f"[rewrap] block {bid}: 수동 줄바꿈 {best['size'] if best else 0}px -> 자동 줄바꿈 {alt_wrap['size']}px")
                best = alt_wrap
            else:
                text = _orig_text
        # 세로로 긴 좁은 풍선: 띄어쓰기에서만 끊으면 긴 낱말 하나 때문에 글자가 작아진다 -> 낱말 안에서도 끊어 본다
        narrow = h > 1.3 * w or (len(xs) and np.ptp(ys) > 1.3 * np.ptp(xs))
        if "\n" not in text and spec.get("break_words", T.get("break_words", "auto")) is not False and (narrow or spec.get("break_words") is True) \
                and (best is None or best["size"] < cap * .75):
            brk[0] = True
            alt = search()
            if alt and (best is None or alt["size"] >= best["size"] * 1.12):
                alt["broke"] = True; best = alt
            brk[0] = False
        # 최대 크기에서 가운데로부터 많이 벗어났으면 조금(최대 12%) 줄여 가운데로 오는 크기와 견준다.
        # 비용 = 줄어든 비율 + CENTER_SIZE × 벗어난 정도. 크기 위계를 깨지 않도록 줄이는 폭은 작게 둔다.
        if best and best.get("off", 0) > .2 and not best.get("broke"):
            s0 = best["size"]; cost0 = CENTER_SIZE * best["off"]; pick = best
            for sz in range(s0 - 1, max(MINS, int(s0 * .88)) - 1, -1):
                p_ = try_size(sz)
                if p_ is None:
                    continue
                c_ = (s0 - sz) / s0 + CENTER_SIZE * p_["off"]
                if c_ < cost0:
                    cost0, pick = c_, p_
                if p_["off"] < .03:
                    break
            if pick["size"] < s0 and std_reg:
                # 줄이기 전에: 테두리 여백을 절반까지 좁히면 원래 크기로 가운데에 들어가는가("칸을 넘지 않는 한 적당히 크게")
                for sz in range(s0, pick["size"], -1):
                    q = place(bid, dict(spec, size=sz, _probe=True), region_for(bid, FILL_PAD * .5), bbox)
                    if q and q["off"] <= .2:
                        q["relaxed"] = True; pick = q; break
            if pick is not best:
                print(f"[place] block {bid}: {s0}px는 가운데에서 {best['off']:.0%} 벗어남 -> {pick['size']}px"
                      + (" (테두리 여백을 절반으로)" if pick.get("relaxed") else "") + " 가운데 배치")
            best = pick
        if best: return best
    # 최후수단: 최소 크기로 원위치에 강제 배치
    toks = tokens(text.replace("\n", " "))
    n = max(1, round(math.sqrt(len(toks))))
    cuts, _ = L.best_wrap(["".join(s for s, _a in t) for t in toks], [tok_w(t, MINS) for t in toks], str_w(" ", FONT, MINS), n)
    lr = [line_runs(toks[s_:e_]) for s_, e_ in cuts]
    ws, lh, top, bot, hh = layout(lr, MINS)
    print(f"[warn] block {bid}: 들어갈 자리 없음 -> 최소 크기 강제 배치")
    return dict(size=MINS, lines=lr, ws=ws, lh=lh, top=top, h=hh, cx=ax, cy=ay, align=align, forced=True)

# ---------- 세로쓰기("vertical": true): 글자를 세워 위에서 아래로, 줄은 오른쪽에서 왼쪽으로 ----------
V_ROT = set("…⋯—―ー-~〜()（）[]「」『』<>《》〈〉:;=→ㅡ")   # 90도 돌려 세우는 부호
V_DOT = set(",.、。")

def _lat(c):
    return c.isascii() and c.isalpha()

def v_cells(s):
    """세로 한 줄을 칸으로 나눈다: [(글자, 종류 up|rot|dot|dotc|sp, 굵게, 칸 높이 배수)]"""
    chars = [(ch, at[0]) for t, at in parse_runs(s) for ch in t]
    cells = []; i = 0
    while i < len(chars):
        ch, b = chars[i]; nx = chars[i + 1][0] if i + 1 < len(chars) else ""
        if ch == " ":
            cells.append((" ", "sp", b, .35)); i += 1
        elif nx and ((ch in "!?" and nx in "!?") or (ch.isascii() and ch.isdigit() and nx.isascii() and nx.isdigit()
                                                      and not (i + 2 < len(chars) and chars[i + 2][0].isdigit()) and not (i and chars[i - 1][0].isdigit()))
                     or (_lat(ch) and _lat(nx) and not (i + 2 < len(chars) and _lat(chars[i + 2][0])) and not (i and _lat(chars[i - 1][0])))):
            cells.append((ch + nx, "up", b, 1.0)); i += 2            # !? 와 두 자리 수, 영문 두 글자(TS)는 한 칸에 가로로
        elif ch in V_DOT:
            run = (i and chars[i - 1][0] == ch) or nx == ch            # ... 은 가운데, 문장 끝 점·쉼표는 오른쪽 위
            cells.append((ch, "dotc" if run else "dot", b, .42)); i += 1
        elif ch in "'\"‘’“”":                                          # 따옴표는 작은 칸에 오른쪽으로 붙인다
            cells.append((ch, "dot", b, .38)); i += 1
        else:
            cells.append((ch, "rot" if ch in V_ROT else "up", b, 1.0)); i += 1
    return cells

def v_columns(text, n, roundness):
    """띄어쓰기 단위로 n줄(세로)로 나눈다. 반환: (비용, [줄 문자열])"""
    words = text.split(" ")
    hs = [sum(c[3] for c in v_cells(w_)) for w_ in words]
    cuts, cost = L.best_wrap([re.sub(r"\*\*|==|~~|__", "", w_) for w_ in words], hs, .35, n, roundness)
    if not cuts:
        return None
    cols, open_b = [], False
    for s_, e_ in cuts:                                   # **굵게**가 줄을 넘어가면 다음 줄에서 이어 준다
        c_ = ("**" if open_b else "") + " ".join(words[s_:e_])
        open_b = c_.count("**") % 2 == 1
        cols.append(c_ + ("**" if open_b else ""))
    return cost, cols

def place_v(bid, spec, reg=None, bbox=None):
    """세로쓰기 배치: 줄 수 후보마다 풍선 안에 들어가는 가장 큰 크기를 찾는다(줄은 위를 맞춘다)."""
    if reg is None:
        reg = region_for(bid)
    H_, W_ = reg.shape
    x, y, w, h = bbox or gbbox(bid)
    ax, ay = x + w / 2 + spec.get("dx", 0), y + h / 2 + spec.get("dy", 0)
    ys, xs = np.nonzero(reg)
    text = spec["text"]
    S = np.zeros((H_ + 1, W_ + 1), np.int64); S[1:, 1:] = (~reg).astype(np.int64).cumsum(0).cumsum(1)
    if not len(xs):
        return dict(size=MINS, vertical=True, cols=[v_cells(c) for c in text.split("\n")], colw=MINS * 1.25, adv=MINS, h=MINS, cx=ax, cy=ay, forced=True, lines=text.split("\n"))
    CX, CY = np.meshgrid(np.arange(xs.min(), xs.max() + 1), np.arange(ys.min(), ys.max() + 1))
    CX, CY = CX.ravel().astype(np.float64), CY.ravel().astype(np.float64)
    dist = 1.5 * (CX - ax) ** 2 + (CY - ay) ** 2
    fill_ = reg.sum() / max(1, np.ptp(xs) * np.ptp(ys))
    roundness = spec.get("roundness", float(np.clip((1.0 - fill_) / .215, 0, 1)))
    if "\n" in text:
        cands = [(0.0, text.split("\n"))]
    else:
        cands = [c for c in (v_columns(text, n, roundness) for n in range(1, min(len(text.split(" ")), 8) + 1)) if c]
    cands = [(cost, cols, [v_cells(c) for c in cols]) for cost, cols in cands]
    colk = max(float(spec.get("leading", LS)), 1.0) * 1.06       # 줄 간격(글자 크기 배수)

    def try_size(size):
        adv = size * (1 + TRACK)
        scored = []
        for cost, cols, cells in cands:
            hs = [sum(c[3] for c in cl) * adv for cl in cells]
            Wt = size * colk * (len(cols) - 1) + size
            scored.append((.55 * abs(math.log(Wt / max(hs) / (w / max(h, 1)))) + cost, cols, cells, hs, Wt))
        scored.sort(key=lambda s: s[0])
        for _, cols, cells, hs, Wt in scored:
            ok = np.ones(len(CX), bool); Hm = max(hs)
            for i, hh in enumerate(hs):
                x1 = CX + Wt / 2 - i * size * colk; x0 = x1 - size
                y0 = CY - Hm / 2; y1 = y0 + hh
                lx0, lx1, ly0, ly1 = np.floor(x0).astype(np.int64), np.ceil(x1).astype(np.int64), np.floor(y0).astype(np.int64), np.ceil(y1).astype(np.int64)
                ok &= (ly0 >= 0) & (lx0 >= 0) & (ly1 <= H_) & (lx1 <= W_)
                a0, a1, b0, b1 = ly0.clip(0, H_), ly1.clip(0, H_), lx0.clip(0, W_), lx1.clip(0, W_)
                ok &= (S[a1, b1] - S[a0, b1] - S[a1, b0] + S[a0, b0]) == 0
            if ok.any():
                k = np.flatnonzero(ok)[np.argmin(dist[ok])]
                return dict(size=size, vertical=True, cols=cells, colw=size * colk, adv=adv, w=Wt, h=Hm, cx=CX[k], cy=CY[k], lines=cols)
        return None

    if "size" in spec:
        p = try_size(spec["size"])
        if p: return p
        if spec.get("_probe"): return None
    lo, hi = MINS, max(MINS, min(spec.get("_cap", spec.get("max_size", MAXS)), spec.get("max_size", MAXS)))
    best = try_size(lo)
    while best and lo < hi:
        mid = (lo + hi + 1) // 2
        p = try_size(mid)
        if p: lo, best = mid, p
        else: hi = mid - 1
    if best: return best
    print(f"[warn] block {bid}: 들어갈 자리 없음(세로쓰기) -> 최소 크기 강제 배치")
    _, cols, cells = min(cands, key=lambda c: abs(len(c[1]) - max(1, round(w / max(MINS * colk, 1)))))
    hs = [sum(c[3] for c in cl) * MINS for cl in cells]
    return dict(size=MINS, vertical=True, cols=cells, colw=MINS * colk, adv=MINS, w=MINS * colk * (len(cols) - 1) + MINS, h=max(hs), cx=ax, cy=ay, forced=True, lines=cols)

def text_mask_v(p, sty):
    """세로쓰기 배치를 글자 알파로 그린다. 반환은 text_mask와 같다."""
    fs = max(1, round(p["size"] * K)); adv = p["adv"] * K; colw = p["colw"] * K
    Wt = colw * (len(p["cols"]) - 1) + fs; mg = int(fs * .9)
    im = Image.new("L", (int(Wt) + 2 * mg, int(p["h"] * K) + 2 * mg + fs), 0); dr = ImageDraw.Draw(im)
    for i, cells in enumerate(p["cols"]):
        xc = mg + Wt - fs / 2 - i * colw; yy = mg
        for s, kind, bold, hk in cells:
            ch_h = hk * adv; yc = yy + ch_h / 2; yy += ch_h
            if kind == "sp":
                continue
            path = L.split_font(s[0], FONT_B if bold else FONT)[0][1]
            f = L.load(path, fs)
            if kind == "up":
                if len(s) == 2 and f.getlength(s) > fs * 1.05:      # 두 글자가 한 칸보다 넓으면 줄여서 넣는다
                    f = L.load(path, max(1, int(fs * fs * 1.05 / f.getlength(s))))
                dr.text((xc, yc), s, font=f, fill=255, anchor="mm")
            elif kind == "rot":
                t_ = Image.new("L", (fs * 2, fs * 2), 0)
                ImageDraw.Draw(t_).text((fs, fs), s, font=f, fill=255, anchor="mm")
                t_ = t_.rotate(-90, resample=Image.BICUBIC)
                im.paste(255, (int(xc - fs), int(yc - fs)), t_)
            else:                                                  # 점·쉼표: 잉크 중심을 맞춘다
                bb = f.getbbox(s, anchor="ls")
                tx, ty = (xc + fs * .3, yc - ch_h * .1) if kind == "dot" else (xc, yc)
                dr.text((tx - (bb[0] + bb[2]) / 2, ty - (bb[1] + bb[3]) / 2), s, font=f, fill=255, anchor="ls")
    return im, None, p["cx"] * K - Wt / 2 - mg, p["cy"] * K - p["h"] * K / 2 - mg

def place_any(bid, spec, reg=None, bbox=None):
    return place_v(bid, spec, reg, bbox) if spec.get("vertical") else place(bid, spec, reg, bbox)

# 배치는 작업 좌표(px@IMG)로 계산했고, 그리기는 출력 해상도에서 폰트 크기·좌표를 K배 해서 새로 그린다
pil = Image.fromarray(cv2.cvtColor(hr, cv2.COLOR_BGR2RGB))
report = []
jobs = [(bid, spec, None, None) for bid, spec in sorted(todo.items()) if bid not in merge]
jobs += [(name, ex, reg, bb) for name, reg, bb, ex in extras]

def draw_str(dr, x, baseline, s, path, fs, fill):
    for t, q in L.split_font(s, path):
        f = L.load(q, fs)
        if TRACK:
            for ch in t:
                dr.text((x, baseline), ch, font=f, fill=fill, anchor="ls"); x += f.getlength(ch) + TRACK * fs
        else:
            dr.text((x, baseline), t, font=f, fill=fill, anchor="ls"); x += f.getlength(t)
    return x

def draw_slanted(im, x, baseline, s, path, fs, shear):
    """글자 한 덩어리를 기울여(전단) 그린다. PIL에는 기울임 글꼴이 없어 레이어를 밀어서 만든다."""
    pad = int(fs * .4); w = int(str_w(s, path, fs)) + 2 * pad + fs; h = int(fs * 2); by = int(fs * 1.4)
    t = Image.new("L", (w, h), 0)
    draw_str(ImageDraw.Draw(t), pad, by, s, path, fs, 255)
    t = t.transform((w, h), Image.AFFINE, (1, shear, -shear * by, 0, 1, 0), Image.BICUBIC)
    im.paste(255, (int(x - pad), int(baseline - by)), t)

def text_mask(p, sty):
    """배치 결과를 글자 알파·형광펜 알파로 그린다. 반환: (글자 L, 형광펜 L 또는 None, 페이지 x, 페이지 y)"""
    fs = max(1, round(p["size"] * K))
    prim = L.load(FONT, fs)
    tb = prim.getbbox("한Ag"); asc = prim.getmetrics()[0]
    mw = max(runs_w(r, fs) for r in p["lines"])
    mg = int(fs * .9)
    Wl, Hl = int(mw) + 2 * mg, int(p["h"] * K) + 2 * mg + fs
    im = Image.new("L", (Wl, Hl), 0); dr = ImageDraw.Draw(im)
    hl_im = None
    y0 = mg - tb[1]
    italic = float(sty.get("italic") or 0)
    for i, runs in enumerate(p["lines"]):
        ly = y0 + i * p["lh"] * K; base = ly + asc
        w_ = runs_w(runs, fs)
        xx = mg + {"center": (mw - w_) / 2, "left": 0, "right": mw - w_}[p.get("align", "center")]
        for s, at in runs:
            path = FONT_B if at[0] else FONT
            wd = str_w(s, path, fs)
            if at[1]:
                if hl_im is None:
                    hl_im = Image.new("L", (Wl, Hl), 0)
                pad = fs * .12
                ImageDraw.Draw(hl_im).rectangle([xx - (pad if s != " " else 0), ly + tb[1] - pad, xx + wd + (pad if s != " " else 0), ly + tb[3] + pad], fill=255)
            sl = .2 if at[3] and not italic else italic
            if sl and s.strip():
                draw_slanted(im, xx, base, s, path, fs, sl)
            else:
                draw_str(dr, xx, base, s, path, fs, 255)
            if at[2]:
                ym = ly + (tb[1] + tb[3]) / 2
                dr.line([xx, ym, xx + wd, ym], fill=255, width=max(1, round(fs * .08)))
            xx += wd
    ox = p["cx"] * K - mw / 2 - mg
    oy = p["cy"] * K - p["h"] * K / 2 - mg
    return im, hl_im, ox, oy

def ink_color(bid):
    """원문 글자의 색: 덩어리 글자 픽셀 중 바탕과 가장 대비가 큰 1/4의 중앙값(절반이면 흰 테두리 글자에서 연한 색이 나왔다, 2026-11-15). 거의 검정이면 순검정, 거의 흰색이면 순백."""
    ids = [m + 1 for m in groups.get(bid, {bid})]
    m = np.isin(block_map, ids)
    if m.sum() < 20:
        return (0, 0, 0)
    px = img[m].astype(np.int16)
    bub = bubble_map == blocks[bid]["bubble"] + 1
    rest = img[bub & ~cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)]
    bg = np.median(rest, 0) if len(rest) > 20 else np.array([255, 255, 255])
    con = np.abs(px - bg).max(1)
    c = np.median(px[con >= np.percentile(con, T.get("ink_pct", 75))], 0)[::-1]
    return (0, 0, 0) if c.max() < 90 else (255, 255, 255) if c.min() >= 232 else tuple(int(v) for v in c)

def bold_words(bid):
    """원문 덩어리에서 다른 단어보다 획이 굵은 단어(강조)의 상자 목록(작업 좌표).
    출력 해상도(지우기 전 캔버스)에서 단어별 획 굵기 ≈ 2×면적/둘레 를 재고, 덩어리 중앙값보다 BOLD_RATIO(기본 1.33)배 이상 굵으면 강조로 본다."""
    ids = [m + 1 for m in groups.get(bid, {bid})]
    x, y, w, h = gbbox(bid)
    m2 = cv2.dilate(np.isin(block_map[y:y + h, x:x + w], ids).astype(np.uint8), np.ones((3, 3), np.uint8))
    X0, Y0, X1, Y1 = int(x * K), int(y * K), int((x + w) * K), int((y + h) * K)
    g = cv2.cvtColor(hr0[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY)
    m4 = cv2.resize(m2, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
    ink = ((g < 160) & (m4 > 0)).astype(np.uint8)
    n_, _, st_, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    big = st_[1:, 4] > 20 * K * K / 4
    if n_ < 6 or not big.any():
        return []
    lh = float(np.median(st_[1:, 3][big]))
    wl = cv2.dilate(ink, np.ones((1, max(3, int(lh * 0.5))), np.uint8))   # 가로로만 이어 단어 단위로
    m_, lab_, sw_, _ = cv2.connectedComponentsWithStats(wl, connectivity=8)
    edge = ink & (1 - cv2.erode(ink, np.ones((3, 3), np.uint8)))
    words = []
    for j_ in range(1, m_):
        sel = lab_ == j_
        area, per = int(ink[sel].sum()), int(edge[sel].sum())
        if per == 0 or area < 40 * K * K / 4:
            continue
        words.append((2.0 * area / per, sw_[j_, :4]))
    if len(words) < 4:
        return []
    med = float(np.median([s for s, _ in words]))
    return [[int(x + bx / K), int(y + by / K), int(bw / K), int(bh / K)]
            for s, (bx, by, bw, bh) in words
            if med * BOLD_RATIO < s < med * 2 and bw > lh * 1.3 and lh * 0.7 < bh < lh * 1.8]   # 짧은 단어("I","in")·꼬리 삼각형(속이 꽉 참) 제외

def hl_color(bid):
    """덩어리 상자 안에 형광펜(진한 노랑·연두·분홍)이 있으면 그 색, 없으면 None"""
    x, y, w, h = gbbox(bid)
    hsv_ = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2HSV).reshape(-1, 3)
    sel = (hsv_[:, 0] >= 18) & (hsv_[:, 0] <= 45) & (hsv_[:, 1] > 110) & (hsv_[:, 2] > 170)   # 노랑~연두 형광펜
    if sel.mean() < 0.05:
        return None
    return tuple(int(v) for v in np.median(img[y:y + h, x:x + w].reshape(-1, 3)[sel], 0)[::-1])

def _hand_fonts():
    """기본 글꼴 표에서 손글씨 종류(이름에 '손글씨'가 든 것)의 글꼴 파일 이름(소문자). 획 굵기 보정은 이 글꼴에만 한다."""
    try:
        pr_ = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "font_presets.json"), encoding="utf-8"))["presets"]
    except Exception:
        return set()
    return {os.path.basename(v[k]).lower() for v in pr_.values() if "손글씨" in v.get("ko", "")
            for k in ("font", "font_bold", "alt") if v.get(k)}
HAND_FONTS = _hand_fonts()

def orig_letter_size(bid):
    """원문 글자 크기(작업 좌표 px)를 잰다: 글자 조각 높이의 90% 값(소문자가 많아도 대문자·올림 높이를 기준으로). 줄이 맞닿아도 조각 단위라 영향이 적다. 세로쓰기면 조각 폭으로 본다."""
    ids = [m + 1 for m in groups.get(bid, {bid})]
    x, y, w, h = gbbox(bid)
    m = np.isin(block_map[y:y + h, x:x + w], ids).astype(np.uint8)
    if m.sum() < 30:
        return None
    n_, _, st_, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n_ < 3:
        return None
    ok = st_[1:, 4] >= max(6, .002 * m.sum())
    hs = st_[1:, 3][ok].astype(np.float32); ws_ = st_[1:, 2][ok].astype(np.float32)
    if len(hs) < 2:
        return None
    comp = float(np.percentile(np.maximum(hs, ws_ * .9) if h > 2.4 * w else hs, 90))
    # 세로쓰기는 글줄(열) 폭으로도 잰다(BallonsTranslator가 글줄 상자 폭을 글자 크기로 쓰는 것과 같은 생각).
    # 손글씨·굵은 마커 글씨는 획이 끊겨 조각이 글자보다 훨씬 작다: 마도카 팬 만화에서 조각 45px, 열 폭 80px, 맞는 크기 72px(2026-11-23).
    mc = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))
    col = mc.sum(0) > max(2, .02 * h)
    runs_, s_ = [], None
    for i_, v_ in enumerate(list(col) + [False]):
        if v_ and s_ is None: s_ = i_
        if not v_ and s_ is not None:
            if i_ - s_ >= 4: runs_.append(i_ - s_)
            s_ = None
    # 손글씨 글꼴을 고른 블록만(원문도 손글씨): 인쇄 한자도 조각(糸·宿)으로 갈려 1.35배를 넘었다(ossan-01 회귀, 2026-11-23)
    if (runs_ and (h > 2.4 * w or (len(runs_) >= 2 and h > 1.2 * w)) and T.get("column_size", True)
            and os.path.basename(FONT).lower() in HAND_FONTS):
        big_ = [r_ for r_ in runs_ if r_ >= .4 * max(runs_)]
        est = float(np.median(big_)) * .95
        # 인쇄 글씨는 열 폭≈조각 크기(1.0~1.2배)라 조각 값을 그대로 둔다. 큰 강조 글자 열이 섞이면 커져서 풍선을 꽉 채웠다(ossan-03 회귀, 2026-11-23)
        if 1.35 * comp <= est <= 2.5 * comp:
            return est
    return comp

def detect_align(bid):
    """원문 글줄이 왼쪽/가운데 어디에 맞춰져 있는가. 줄별 왼쪽 끝과 중심의 흩어짐을 비교한다."""
    ids = [m + 1 for m in groups.get(bid, {bid})]
    x, y, w, h = gbbox(bid)
    m = np.isin(block_map[y:y + h, x:x + w], ids)
    rows = m.any(1); segs = []; s_ = None
    for i, v in enumerate(list(rows) + [False]):
        if v and s_ is None: s_ = i
        if not v and s_ is not None:
            if i - s_ >= 4: segs.append((s_, i))
            s_ = None
    if len(segs) < 3:
        return "center"
    ls, cs = [], []
    for a_, b_ in segs:
        c_ = np.flatnonzero(m[a_:b_].any(0)); ls.append(c_.min()); cs.append((c_.min() + c_.max()) / 2)
    return "left" if np.std(ls) < .45 * np.std(cs) and np.std(cs) > 3 else "center"

def use_style(spec):
    """블록의 글씨 종류를 적용(전역 FONT·자간·행간)하고 번역문의 문장부호를 그 글꼴에 맞춘다. 반환: 스타일 사전"""
    global FONT, FONT_B, TRACK, LS
    sty = get_style(spec.get("style") or spec.get("font") or spec.get("role") or "normal")
    FONT, FONT_B = sty["font"], sty.get("font_bold", sty["font"])
    TRACK = float(spec.get("tracking", sty.get("tracking", T.get("tracking", 0))))
    LS = float(spec.get("leading", sty.get("leading", LS0)))
    spec["text"] = L.normalize(spec["text"], [FONT, FONT_B])
    return sty

if not a.base and not a.measure:      # 작품 전체 기준(pipeline.py render가 만든다). sfx_auto 렌더에도 그대로 적용된다
    _bb = os.path.join(os.path.dirname(os.path.abspath(a.trans)), "book_base.json")
    if os.path.exists(_bb):
        a.base = int(json.load(open(_bb, encoding="utf-8")).get("base") or 0)

# ---------- 크기 조화: 프로는 풍선마다 글자 크기를 바꾸지 않는다 ----------
# 1차로 풍선별 최대 크기(fit)를 재고, 원문 글자 크기(orig)와 합쳐 페이지 기본 크기(base)를 정한 뒤 일반 대사를 그 크기로 맞춘다.
HARMONY = T.get("harmony", True)
ORIG_SCALE = float(T.get("orig_scale", 1.2))   # 라틴 대문자 높이 -> 한글 글자 크기(일본어·한자 원문은 1.0)
fit_sz, orig_sz = {}, {}
BASE = None
if HARMONY:
    DISPLAY = set(T.get("display_styles", ["title", "sign", "brush", "pop"]))
    for bid, spec, reg, bb in jobs:
        if not isinstance(bid, int) or "size" in spec or blocks[bid].get("kind") == "free" or (spec.get("style") or spec.get("role")) in DISPLAY:
            continue
        sty_ = use_style(spec)
        spec["_align"] = spec.get("align", sty_.get("align", "center"))
        if spec["_align"] == "auto":
            spec["_align"] = detect_align(bid)
        fit_sz[bid] = place_any(bid, spec, reg, bb)["size"]
        o_ = orig_letter_size(bid)
        if o_:
            orig_sz[bid] = o_ * ORIG_SCALE
    vals = [min(fit_sz[b], orig_sz[b]) for b in fit_sz if b in orig_sz]
    if T.get("base_size"):
        BASE = int(T["base_size"])
    elif len(vals) >= 3:
        BASE = int(round(float(np.median(vals))))
    elif a.base:
        BASE = a.base
    if a.base and BASE and not T.get("base_size"):     # 작품 전체 기준에서 ±10% 안으로(페이지 base_size를 직접 주면 그대로 쓴다)
        own = BASE
        BASE = int(np.clip(BASE, a.base * .9, a.base * 1.1))
        if len(vals) >= 3 and abs(own / a.base - 1) > .25:   # 서로 다른 작품을 한 묶음에 넣었을 때(2026-11-17 단편 5장)
            print(f"[size] 이 쪽 원문 기준 {own}px가 작품 기준 {a.base}px와 크게 다르다 -> 다른 작품이면 trans.json \"base_size\": {own}")
    if a.measure:
        print(json.dumps({"base": BASE, "n": len(vals)}))
        sys.exit(0)
    print(f"[size] 페이지 기본 글자 크기 {BASE}px(작업 좌표), 일반 대사 {len(fit_sz)}개")
    if BASE:
        for bid, spec, reg, bb in jobs:
            if bid not in fit_sz:
                continue
            # 원문에서 더 크게 쓴 대사는 그 크기까지 허용한다(크기 위계는 원작의 연출이다). 나머지는 기본 크기로 맞춘다
            spec["_cap"] = int(round(max(BASE * 1.08, orig_sz.get(bid, 0))))

def stroke_px(ink):
    """획 굵기(px): 거리 변환 95% 값의 2배. 가운데 능선 중앙값은 끝이 가늘어지는 손글씨에서 너무 작게 나왔다(2026-11-23)."""
    dt = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
    return 2 * float(np.percentile(dt[dt > 0], 95)) if (dt > 0).sum() > 50 else 0.0


_font_ratio = {}
_page_so = None
def weight_stroke(bid, size):
    """쪽 전체 원문 획 굵기 중앙값으로 판단한다(블록마다 재면 2~5px로 들쭉날쭉해 한 쪽 안에서 굵기가 달라 보였다)."""
    global _page_so
    if _page_so is None:
        vals_ = [v for v in (block_stroke(b) for b in fit_sz) if v > 0]
        _page_so = float(np.median(vals_)) if len(vals_) >= 3 else 0.0
    # 판단·굵기도 쪽 기본 크기로 한 번만: 블록 크기마다 따로 하면 문턱 근처에서 어떤 풍선은 더하고 어떤 풍선은 안 더했다
    return weight_for(_page_so, BASE or size)

def block_stroke(bid):
    """원문 획(출력 좌표)이 이 글꼴을 size로 그렸을 때보다 1.3배 넘게 굵으면 더할 같은 색 외곽선 굵기(출력 px), 아니면 0.
    마도카 팬 만화: 원문 마커 16px, Gaegu-Bold 59px≈11px -> 3px를 손으로 더해 맞췄다(2026-11-22~23)."""
    ids = [m + 1 for m in groups.get(bid, {bid})]
    x, y, w, h = gbbox(bid)
    X0, Y0, X1, Y1 = int(x * K), int(y * K), int((x + w) * K), int((y + h) * K)
    mk = cv2.dilate(up(np.isin(block_map, ids))[Y0:Y1, X0:X1], np.ones((7, 7), np.uint8)) > 0
    g = cv2.cvtColor(hr0[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY)
    bgv = np.median(g[~mk]) if (~mk).sum() > 50 else 255
    ink = (np.abs(g.astype(np.int16) - bgv) > 100) & mk
    return stroke_px(ink)

def weight_for(so, size):
    if FONT not in _font_ratio:
        fs_ = 160; im_ = Image.new("L", (fs_ * 8, fs_ * 2), 0)
        ImageDraw.Draw(im_).text((10, 10), "마도카계약해", font=L.load(FONT, fs_), fill=255)
        _font_ratio[FONT] = stroke_px(np.array(im_) > 128) / fs_
    sf = _font_ratio[FONT] * size * K
    if so <= 0 or sf <= 0 or so < 1.3 * sf:
        return 0
    return int(round(min((so - sf) / 2, .06 * size * K)))

canvas = np.array(pil)
fx_notes = []
for bid, spec, reg, bb in jobs:
    blk = blocks.get(bid) if isinstance(bid, int) else None
    sty = use_style(spec)
    align_ = spec.get("align", sty.get("align", "center"))
    if align_ == "auto":
        align_ = detect_align(bid) if blk is not None else "center"
    spec["_align"] = align_
    if "color" in spec:
        col = tuple(spec["color"])
    elif "color" in sty:
        col = tuple(sty["color"])
    elif blk is not None and T.get("auto_color", True):
        col = ink_color(bid)          # 원문 글자색(빨간 손글씨, 회색 속삭임, 흰 글씨 등)을 그대로
    else:
        col = (0, 0, 0)
    # 특수효과: 풍선 밖 글자는 원문을 재서 외곽선·그림자·빛번짐을 자동으로 옮기고, spec "fx"로 덮어쓴다
    fx = dict(sty.get("fx") or {})
    pr = {}
    if blk is not None and spec.get("fx") is not False and T.get("auto_fx", True) and spec["text"].strip("\u200b ") and (blk.get("kind") == "free" or spec.get("probe")):
        x_, y_, w_, h_ = gbbox(bid); ex_ = 16
        X0, Y0, X1, Y1 = int(max(0, x_ - ex_) * K), int(max(0, y_ - ex_) * K), int(min(W, x_ + w_ + ex_) * K), int(min(H, y_ + h_ + ex_) * K)
        mk_ = up(np.isin(block_map, [m + 1 for m in groups.get(bid, {bid})]))[Y0:Y1, X0:X1] > 0
        pr = L.probe(cv2.cvtColor(hr0[Y0:Y1, X0:X1], cv2.COLOR_BGR2RGB), mk_)
        auto = L.fx_from_probe(pr)
        if auto:
            fx = {**auto, **fx}
            fx_notes.append((bid, {k: v for k, v in auto.items() if k != "soft"}))
            if "color" not in spec and pr.get("fill"):
                col = tuple(pr["fill"])
    if isinstance(spec.get("fx"), dict):
        fx = {**fx, **spec["fx"]}
    # 손글씨 계열 글꼴만: 한국어판 대사 고딕(아리따)은 원문 레터링보다 가늘어도 그대로가 관례다(트랜스메트로폴리탄 회귀에서 대사가 전부 굵어졌다, 2026-11-23)
    if (bid in fit_sz and "stroke" not in fx and spec.get("fx") is not False and T.get("auto_weight", False)
            and os.path.basename(FONT).lower() in HAND_FONTS):
        w_add = weight_stroke(bid, min(fit_sz[bid], spec.get("_cap", fit_sz[bid])))
        if w_add:
            fx["stroke"] = [[*col, w_add]]
            print(f"[weight] block {bid}: 원문 획이 글꼴보다 굵어 같은 색 외곽선 {w_add}px(출력 좌표)를 더함 -> 싫으면 \"auto_weight\": false 또는 굵은 글꼴")
    hl =tuple(spec.get("hl_color") or (blk is not None and hl_color(bid)) or (255, 236, 60))
    if blk is not None and "==" not in spec["text"] and hl_color(bid):
        print(f"[hint] block {bid}: 원문에 형광펜 있음 -> 번역문 해당 부분을 ==...== 로 감싸면 다시 칠함")
    if blk is not None and "**" not in spec["text"]:
        bw_ = bold_words(bid)
        if bw_:
            print(f"[hint] block {bid}: 원문에 굵은 글씨(강조) {len(bw_)}곳 {bw_[:3]} -> 번역문 해당 말을 **...** 로")
    # 세로로 긴 상자에서 탐색 범위 끝(±30도)으로 잰 기울기는 세로쓰기 원문을 잘못 잰 것이라 따르지 않는다("angle": true 로 강제)
    bad_ang = bool(blk) and blk.get("angle") is not None and abs(blk["angle"]) >= 29.5 and blk["bbox"][3] > 2.2 * blk["bbox"][2] and spec.get("angle") is not True
    # 세로 원문(세로로 긴 상자) 자리에 가로 글을 20도 넘게 기울이지 않는다(사용자 기준, 2026-11-17: "기울어진 가로쓰기 말고 세로쓰기나 바로 선 가로쓰기")
    if (not bad_ang and blk and blk.get("angle") is not None and abs(blk["angle"]) > 20 and blk["bbox"][3] > 1.6 * blk["bbox"][2]
            and spec.get("angle") is not True and not spec.get("vertical")):
        print(f"[warn] block {bid}: 세로 원문 자리라 {blk['angle']:.0f}도 기울이지 않고 바로 세움(세로쓰기가 맞으면 \"vertical\": true)")
        bad_ang = True
    if blk and blk.get("angle") is not None and spec.get("angle", True) is not False and not spec.get("vertical") and not bad_ang:
        # 기울어진 글(쪽지·간판): 기울기를 없앤 직사각형 안에 배치 -> 레이어에 그려 회전해서 붙인다
        cx_, cy_, rw_, rh_ = blk["rect"]
        lreg = np.zeros((int(rh_) + 4, int(rw_) + 4), bool); lreg[2:-2, 2:-2] = True
        p = place(bid, spec, lreg, [2, 2, int(rw_), int(rh_)])
        tm, hm, ox, oy = text_mask(p, sty)
        Wc, Hc = int(lreg.shape[1] * K), int(lreg.shape[0] * K)
        for im_, c_ in ((hm, hl), (tm, col)):
            if im_ is None:
                continue
            lay = Image.new("L", (Wc, Hc), 0); lay.paste(im_, (int(ox), int(oy)))
            lay = lay.rotate(-blk["angle"], resample=Image.BICUBIC, expand=True)
            L.composite(canvas, np.asarray(lay), int(cx_ * K - lay.width / 2), int(cy_ * K - lay.height / 2), c_, fx if im_ is tm and fx else None)
    else:
        p = place_any(bid, spec, reg, bb)
        tm, hm, ox, oy = text_mask_v(p, sty) if p.get("vertical") else text_mask(p, sty)
        if hm is not None:
            L.composite(canvas, np.asarray(hm), int(ox), int(oy), hl)
        L.composite(canvas, np.asarray(tm), int(ox), int(oy), col, fx or None)
    report.append(dict(id=bid, size=int(p["size"]), lines=len(p["lines"]), fit=fit_sz.get(bid), orig=round(orig_sz[bid], 1) if bid in orig_sz else None,
                       font=os.path.basename(FONT), kind=blk.get("kind") if blk else "extra", color=list(col), fx=fx or None, probe=pr or None,
                       text=" / ".join(r if isinstance(r, str) else "".join(s for s, _ in r) for r in p["lines"]), forced=bool(p.get("forced")),
                       broke=bool(p.get("broke")), vertical=bool(p.get("vertical")),
                       tight=bool(BASE and bid in fit_sz and p["size"] < BASE * .72),
                       bbox=[int(v) for v in (gbbox(bid) if blk else bb)] if (blk or bb) else None,
                       fallback=sorted({c for c in spec["text"] if c.isprintable() and not (c.isspace() or c in "*=~_") and ord(c) not in L.cmap(FONT)})))
    if p.get("vertical"):     # 가로쓰기가 원칙이다. 세로로 넣은 곳은 매번 드러내 다시 판단하게 한다
        print(f"[vertical] block {bid}: 세로쓰기로 넣었다 -> 한 줄짜리 세로 간판이나 가로로 도저히 못 넣는 좁은 곳이 아니면 'vertical'을 뺀다")
    if p.get("broke"):
        print(f"[wrap] block {bid}: 좁은 풍선이라 낱말 안에서 줄을 나눴다 -> 어색하면 \\n 으로 직접 끊거나 'break_words': false")
    if BASE and bid in fit_sz and p["size"] < BASE * .72:
        print(f"[tight] block {bid}: {p['size']}px < 기본 {BASE}px의 72% -> 번역을 줄이거나 \\n 으로 조정")
for bid_, n_ in fx_notes:
    print(f"[fx] block {bid_}: {n_}")
FONT, FONT_B, TRACK, LS = FONT0[0], FONT0[1], float(T.get("tracking", 0)), LS0
pil = Image.fromarray(canvas)

for s in sfx_draws:
    sw, sh = s["w"] * K, s["h"] * K
    s["text"] = L.normalize(s["text"], s["font"])
    size = max(8, int(sh * 1.15 * s["scale"])) if not s.get("size") else int(s["size"] * K)   # "size": 글자 크기 고정(2배 좌표 px)
    f = L.load(L.find_font(s["font"]), size)
    tw = f.getlength(s["text"])
    if tw > sw * 1.15 and not s.get("size"):
        size = max(8, int(size * sw * 1.15 / tw)); f = L.load(L.find_font(s["font"]), size); tw = f.getlength(s["text"])
    pad = 8
    bb = f.getbbox(s["text"])
    layer = Image.new("RGBA", (int(tw) + 2 * pad, bb[3] - bb[1] + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((pad, pad - bb[1]), s["text"], font=f, fill=s["color"] + (255,))
    layer = layer.rotate(-s["ang"], resample=Image.BICUBIC, expand=True)
    pil.paste(layer, (int(s["cx"] * K - layer.width / 2), int(s["cy"] * K - layer.height / 2)), layer)

# ---------- 잔여물 검사: 지운 자리 주변에 원문 글자 획이 그대로 남았는지 ----------
# 결과를 작업 해상도로 줄여 원본과 비교 -> 바뀌지 않았고(새 글자 아님) 바탕보다 진한 픽셀 덩어리 = 남은 원문
res_all = []
if T.get("residue_check", True) and erase.any():
    fin = cv2.resize(cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR), (W, H), interpolation=cv2.INTER_AREA)
    unchanged = np.abs(fin.astype(np.int16) - img.astype(np.int16)).max(2) < 25
    near_e = cv2.dilate(erase.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool) & ~erase
    keepm = np.isin(block_map, [o["id"] + 1 for o in blocks.values() if o["id"] not in todo])
    free_ids = {b_["id"] for b_ in det["bubbles"] if b_.get("free")}
    hrn = np.asarray(pil).copy(); cleaned = 0
    for bb in sorted({blocks[b]["bubble"] for b in todo if isinstance(b, int)}):
        bub = bubble_map == bb + 1
        # 테두리에 닿은 글자는 풍선 영역의 '홈'이라 영역 밖이다 -> 닫힘으로 홈을 메운 풍선을 기준으로 본다
        closed_b = cv2.morphologyEx(bub.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        inner = cv2.erode(closed_b, np.ones((5, 5), np.uint8)).astype(bool)
        rest = img[bub & ~erase & ~cv2.dilate((block_map > 0).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)]
        bgc = np.median(rest, 0) if len(rest) > 30 else np.array([255, 255, 255])
        dark = np.abs(img.astype(np.int16) - bgc.astype(np.int16)).max(2) >= 70
        # 원문 글줄 범위(번역 덩어리 상자를 가로로 조금 넓힌 곳) 안만 본다: 연결 풍선의 목·꼬리 테두리 오검출 방지
        tbox = np.zeros((H, W), bool)
        for b_ in todo:
            if isinstance(b_, int) and blocks[b_]["bubble"] == bb:
                x_, y_, w_, h_ = gbbox(b_); ex_ = 14
                tbox[max(0, y_ - 2):y_ + h_ + 2, max(0, x_ - ex_):x_ + w_ + ex_] = True
        cand = (dark & unchanged & near_e & inner & tbox & ~keepm).astype(np.uint8)
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        for j in range(1, n_):
            x_, y_, w_, h_, ar_ = st_[j]
            if ar_ < 6 or ar_ > 1500 or max(w_, h_) > 60 or x_ <= 2 or y_ <= 2 or x_ + w_ >= W - 2 or y_ + h_ >= H - 2:
                continue
            if min(w_, h_) <= 3 and ar_ < 12:   # 업스케일 점 잡음
                continue
            # 테두리와 두 군데 이상 닿으면 풍선을 가로지르는 선(연결 풍선의 목 등)이지 글자가 아니다
            comp_ = (lab_ == j).astype(np.uint8)
            touch = cv2.dilate(comp_, np.ones((5, 5), np.uint8)).astype(bool) & ~inner & dark
            if cv2.connectedComponents(touch.astype(np.uint8))[0] - 1 >= 2:
                continue
            # 글자 획은 거의 검정이고 풍선 안쪽으로 들어와 있다. 회색 점선·바탕, 테두리를 따라 붙은 얇은 조각은 버린다
            sel_ = comp_ > 0
            if np.median(img[sel_].max(1)) > 100:
                continue
            nearb = cv2.distanceTransform(inner.astype(np.uint8), cv2.DIST_L2, 3)[sel_]
            if (nearb <= 3).mean() > 0.5 or nearb.max() < 4:
                continue
            if cv2.distanceTransform(comp_, cv2.DIST_L2, 3).max() > 3:   # 글자 획보다 두꺼우면(검은 띠·그림자) 그림
                continue
            res_all.append([int(x_), int(y_), int(w_), int(h_)])
            if bb not in free_ids and T.get("auto_clean", not MODEL):   # 진짜 풍선 안이면 바탕색으로 지운다(모델 모드는 오검출이 많아 경고만)
                mk = up(cv2.dilate((lab_ == j).astype(np.uint8), np.ones((3, 3), np.uint8)))
                hrn[mk > 0] = bg_color(rest if len(rest) > 30 else np.array([[255, 255, 255]]))[::-1]
                cleaned += 1
    if res_all:
        pil = Image.fromarray(hrn)
        print(f"[residue] 남은 원문 조각 {len(res_all)}곳(자동 정리 {cleaned}곳): {res_all[:6]}")
        if T.get("residue_debug"):
            dbg = img.copy()
            for x_, y_, w_, h_ in res_all:
                cv2.rectangle(dbg, (x_ - 4, y_ - 4), (x_ + w_ + 4, y_ + h_ + 4), (255, 0, 255), 2)
            imwrite(os.path.splitext(a.out)[0] + ".residue.png", dbg)
pil.save(a.out)
stage.mark_base(os.path.dirname(os.path.abspath(a.out)), os.path.splitext(os.path.basename(a.out))[0])   # 새 기본 렌더: 후처리 단계 기록을 지운다
json.dump(dict(base=BASE, blocks=report, residue=res_all), open(a.det + ".style.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print("sizes:", " ".join(f"{r['id']}:{r['size']}px/{r['lines']}l" for r in report))
print("sfx:", len(sfx_draws))
