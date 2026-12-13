"""post 마지막 단계: 렌더러·sfx_art로 안 되는 글자를 직접 지우고 그린다(trans.json "draw").

  python -I draw_text.py run WORK OUT [--pages 01] [--input auto|current|restore]   (pipeline.py post 가 scene_text 다음에 부른다)

쓰는 곳(おっさんの俺がTSした, 2026-11-15):
  - 좁은 세로 풍선 안의 큰 글자: render.py는 블록마다 영역을 나눠 배치해 "size"를 줘도 자리가 없으면 작게 줄인다.
  - 흰 테두리가 있는 작은 색 효과음(에헤헷, 오독오독, 탱글♥): sfx_art가 색을 흰 테두리로 잘못 재고 크게 키웠다.
  - 풍선 여러 칸(구름 풍선)에 한 대사를 나눠 넣을 때, 렌더러가 풍선 밖 글자 자리에 흰 사각형을 칠할 때.

"draw": [   좌표·크기는 작업 좌표, 외곽선 굵기는 출력 좌표 px
  {"erase": [x,y,w,h], "sel": "color"},   사각형 안의 원문을 지운다(LaMa). sel: color(채도 높은 글자, 기본) | dark(검은 글자) | all(사각형 통째)
                                          | glyphs(사각형 가장자리에 닿지 않는 어두운 덩어리만 = 글자. 명찰·라벨의 테두리와 장식은 남는다)
                                          | rgb("rgb": [r,g,b], "tol": 45 — 채도 낮은 파스텔 글자. color는 채도 90 미만을 못 잡는다, 2026-11-21)
                                          "halo": true(기본)면 글자 둘레 흰 테두리도 같이 지운다("halo_k": 흰 테두리 두께 출력 px, 기본 13)
                                          "fill": "flat" 이면 LaMa 대신 둘레 바탕색 중앙값으로 칠한다(단색 명찰·라벨·상자)
                                          "keep": [[x,y,w,h], ...] 이 사각형 안은 지우지 않는다(상자 안에 통째로 들어간 장식.
                                          glyphs는 가장자리에 닿지 않는 덩어리를 모두 글자로 보므로 명찰 아래 작은 하트도 지웠다)
     명찰·라벨(단색 바탕 + 테두리 + 작은 장식): {"sel": "glyphs", "fill": "flat"}. sel all은 테두리 밖 장식까지 LaMa로 뭉갰고,
     sel dark는 LaMa가 글자 윤곽을 옅게 남겼다(02 たかし 명찰, 2026-11-17).
  {"text": "에헤헷", "at": [465,159], "size": 28, "font": "NanumSquareRoundEB.ttf", "color": [243,50,131],
   "rot": -62, "stroke": [[255,255,255,5]], "leading": 1.15, "align": "center"}
                                          at = 글 덩어리 가운데, rot = 반시계 방향 도(음수면 시계 방향), \\n 으로 줄바꿈
                                          "vertical": true 면 글자를 바로 세워 위→아래로 쌓는다(\\n은 다음 열, 오른쪽→왼쪽)
                                          rot는 ±20도까지만(사용자 기준). 가로쓰기에 그 이상을 주면 55도 이상은 세로쓰기로,
                                          그 사이는 바로 선 가로쓰기로 바꿔 그리고 [warn]을 낸다(세로 원문 자리의 "에헤헷"을 -62도로 눕혔다)
                                          글자는 실제 잉크 상자의 가운데를 at에 맞춘다(글꼴마다 ascent가 달라 NanumPenScript가
                                          위로 20px 치우쳤다, 2026-11-17). 글꼴에 없는 글자(…, ♡ 등)는 lettering.normalize·split_font로 대체한다
]
지우기 항목을 먼저 모두 처리하고 글자를 그린다. 지우기는 원본(_up4.png)에서 글자를 골라 지금 PNG에 적용한다.
"""
import argparse, glob, json, os, sys
import numpy as np, cv2
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import stage
import lettering as L
from sfx_art import lama


def sel_mask(orig, roi, sel, halo, rgb=None, tol=45, halo_k=13):
    x0, y0, x1, y1 = roi
    a = orig[y0:y1, x0:x1].astype(int)
    if sel == "all":
        m = np.ones(a.shape[:2], bool)
    elif sel == "rgb":      # 채도 낮은 글자색(rgb) 둘레 tol 안의 픽셀만
        ink = np.sqrt(((a - np.array(rgb)) ** 2).sum(2)) < tol
        m = ink.copy()
        if halo:
            near = cv2.dilate(ink.astype(np.uint8), np.ones((halo_k, halo_k), np.uint8)) > 0
            m |= (a.min(2) > 225) & near
    elif sel == "glyphs":
        ink = (a.sum(2) < 300).astype(np.uint8)
        n, l, st, _ = cv2.connectedComponentsWithStats(ink)
        m = np.zeros(a.shape[:2], bool); H, W = ink.shape
        for i in range(1, n):
            bx, by, bw, bh, ar = st[i]
            if ar >= 20 and bx > 0 and by > 0 and bx + bw < W and by + bh < H:
                m |= l == i
        m = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    else:
        ink = ((a.max(2) - a.min(2)) > 90) & (a.max(2) > 150) if sel == "color" else a.sum(2) < 300
        m = ink.copy()
        if halo:
            near = cv2.dilate(ink.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
            m |= (a.min(2) > 225) & near
    m = cv2.dilate(m.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    full = np.zeros(orig.shape[:2], np.uint8); full[y0:y1, x0:x1] = m
    return full


def flat_fill(canvas, m):
    """마스크 둘레(글자·어두운 선 제외)의 바탕색 중앙값으로 칠한다. 단색 명찰·라벨용."""
    ring = (cv2.dilate(m, np.ones((25, 25), np.uint8)) > 0) & ~(m > 0) & (canvas.astype(int).sum(2) > 300)
    if ring.sum() < 20:
        return lama(canvas, m)
    out = canvas.copy(); out[m > 0] = np.median(canvas[ring], 0).astype(np.uint8)
    return out


ROT_MAX = 20      # 가로쓰기를 기울일 수 있는 한도(도). 사용자 기준(2026-11-17)
VROT = set("…‥~～ー—―ㅡ-()（）「」『』[]")   # 세로쓰기에서 90도 돌려 세우는 글자


def vertical_layer(it, text, fpath, fs):
    """세로쓰기: 글자를 바로 세워 위에서 아래로 쌓고, \\n이면 오른쪽에서 왼쪽으로 다음 열. !! ?! !? 는 한 칸에 가로로."""
    cols = []
    for line in text.split("\n"):
        cells, i = [], 0
        while i < len(line):
            two = line[i:i + 2]
            if two in ("!!", "!?", "?!", "??"):
                cells.append(two); i += 2
            else:
                cells.append(line[i]); i += 1
        cols.append([c for c in cells if c != " "] if len(cells) > 1 else cells)
    step = fs * it.get("vstep", 1.02); cw = fs * it.get("leading", 1.15)
    sw = max((s[3] for s in it.get("stroke", [])), default=0); pad = 2 * sw + fs
    n = max(len(c) for c in cols)
    lay = Image.new("RGBA", (int(cw * len(cols) + 2 * pad), int(step * n + 2 * pad)), (0, 0, 0, 0))
    col = tuple(it.get("color", [0, 0, 0])) + (255,)
    for ci, cells in enumerate(cols):
        cx = lay.width - pad - cw * (ci + .5)
        for k, ch in enumerate(cells):
            cy = pad + step * (k + .5)
            p = next((q for s, q in L.split_font(ch, fpath)), fpath); f = L.load(p, int(fs * (.8 if len(ch) == 2 else 1)))
            g = Image.new("RGBA", (fs * 3, fs * 3), (0, 0, 0, 0)); dg = ImageDraw.Draw(g)
            for r_, g_, b_, w_ in sorted(it.get("stroke", []), key=lambda s: -s[3]):
                dg.text((fs * 1.5, fs * 1.5), ch, font=f, anchor="mm", fill=(r_, g_, b_, 255), stroke_width=int(w_), stroke_fill=(r_, g_, b_, 255))
            dg.text((fs * 1.5, fs * 1.5), ch, font=f, anchor="mm", fill=col)
            if ch in VROT:
                g = g.rotate(-90, resample=Image.BICUBIC)
            lay.alpha_composite(g, (int(cx - g.width / 2), int(cy - g.height / 2)))
    return lay


def draw_item(im, it, K):
    fs = max(1, round(it["size"] * K))
    fpath = L.find_font(it.get("font", "NanumSquareEB.ttf"))
    text = L.normalize(it["text"], [fpath])
    miss = [c for c in L.missing(text, fpath) if not c.isspace()]
    if miss:
        print(f"    [glyph] {os.path.basename(fpath)}에 없는 글자 {''.join(miss)} -> 대체 글꼴로 그림", flush=True)
    # 크게 기울인 가로쓰기 금지(사용자 기준, 2026-11-17): 세로 원문 자리의 "에헤헷"을 -62도로 눕혔다 -> 세로쓰기나 바로 선 가로쓰기
    rot = float(it.get("rot", 0) or 0)
    if not it.get("vertical") and abs(rot) > ROT_MAX:
        if abs(rot) >= 55:
            print(f"    [warn] '{it['text']}' rot {rot:g}도: 크게 기운 가로쓰기 대신 세로쓰기로 그림(\"vertical\": true 로 적어 두라)", flush=True)
            it = dict(it, vertical=True, rot=0)
        else:
            print(f"    [warn] '{it['text']}' rot {rot:g}도: 기운 가로쓰기 대신 바로 세워 그림(rot 0). 원문이 세로면 \"vertical\": true", flush=True)
            it = dict(it, rot=0)
    if it.get("vertical") and abs(float(it.get("rot", 0) or 0)) > ROT_MAX:
        print(f"    [warn] 세로쓰기 rot {it['rot']}도 -> {ROT_MAX}도로 줄임", flush=True)
        it = dict(it, rot=float(np.sign(it["rot"])) * ROT_MAX)
    if it.get("vertical"):
        lay = vertical_layer(it, text, fpath, fs)
        bb = lay.getbbox()
        if bb:
            lay = lay.crop(bb)
        if it.get("rot"):
            lay = lay.rotate(it["rot"], resample=Image.BICUBIC, expand=True)
        cx, cy = it["at"][0] * K, it["at"][1] * K
        im.alpha_composite(lay, (int(cx - lay.width / 2), int(cy - lay.height / 2)))
        return
    lines = text.split("\n"); lh = it.get("leading", 1.15) * fs
    sw = max((s[3] for s in it.get("stroke", [])), default=0)
    segs = [[(s, L.load(p, fs)) for s, p in L.split_font(l, fpath)] for l in lines]
    ws = [sum(f.getlength(s) for s, f in sg) for sg in segs]
    pad = 2 * sw + fs
    Wb, Hb = int(max(ws) + 2 * pad), int(lh * (len(lines) - 1) + fs * 1.6 + 2 * pad)
    lay = Image.new("RGBA", (Wb, Hb), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    asc = L.load(fpath, fs).getbbox("한")[1]
    for i, (sg, w) in enumerate(zip(segs, ws)):
        al = it.get("align", "center")
        x0 = pad + ((max(ws) - w) / 2 if al == "center" else 0 if al == "left" else max(ws) - w)
        y = pad + i * lh - asc
        for r_, g_, b_, w_ in sorted(it.get("stroke", []), key=lambda s: -s[3]):   # 바깥 외곽선부터
            x = x0
            for s, f in sg:
                d.text((x, y), s, font=f, fill=(r_, g_, b_, 255), stroke_width=int(w_), stroke_fill=(r_, g_, b_, 255)); x += f.getlength(s)
        x = x0
        for s, f in sg:
            d.text((x, y), s, font=f, fill=tuple(it.get("color", [0, 0, 0])) + (255,)); x += f.getlength(s)
    bb = lay.getbbox()
    if bb:
        lay = lay.crop(bb)        # 잉크 상자 기준으로 가운데 맞춤
    if it.get("rot"):
        lay = lay.rotate(it["rot"], resample=Image.BICUBIC, expand=True)
    cx, cy = it["at"][0] * K, it["at"][1] * K
    im.alpha_composite(lay, (int(cx - lay.width / 2), int(cy - lay.height / 2)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run"]); ap.add_argument("work"); ap.add_argument("out")
    ap.add_argument("--pages"); ap.add_argument("--no-webp", action="store_true")
    ap.add_argument("--input", choices=["auto", "current", "restore"], default="auto")
    a = ap.parse_args()
    only = set(a.pages.split(",")) if a.pages else None
    stopped = []
    for tf in sorted(glob.glob(os.path.join(a.work, "*.trans.json"))):
        if tf.endswith(".base.trans.json"):
            continue
        p = os.path.basename(tf)[:-11]
        if only and p not in only:
            continue
        t = json.load(open(tf, encoding="utf-8"))
        if not t.get("draw"):
            if stage.skip(a.out, p, "draw"):
                print(f"  {p}: draw 항목이 없어 이전 결과를 걷어냄", flush=True)
                if not a.no_webp:
                    stage.save_webp(os.path.join(a.out, p + ".png"), os.path.join(a.out, p + ".webp"))
            continue
        try:
            print(f"  {p}: {stage.begin(a.out, p, 'draw', a.input)}", flush=True)
        except stage.Changed as e:
            print(e, flush=True); stopped.append(p); continue
        png = os.path.join(a.out, p + ".png")
        canvas = np.array(Image.open(png).convert("RGB"))
        orig = np.array(Image.open(os.path.join(a.work, p + "_up4.png")).convert("RGB"))
        K = orig.shape[1] / Image.open(os.path.join(a.work, p + "_up.png")).width
        n_e = n_t = 0
        for it in t["draw"]:
            if "erase" in it:
                x, y, w, h = [int(round(v * K)) for v in it["erase"]]
                m = sel_mask(orig, (max(0, x), max(0, y), x + w, y + h), it.get("sel", "color"), it.get("halo", True), it.get("rgb"), it.get("tol", 45), it.get("halo_k", 13))
                for kx, ky, kw, kh in it.get("keep", []):
                    kx, ky, kw, kh = [int(round(v * K)) for v in (kx, ky, kw, kh)]
                    m[max(0, ky):ky + kh, max(0, kx):kx + kw] = 0
                if m.any():
                    canvas = flat_fill(canvas, m) if it.get("fill") == "flat" else lama(canvas, m); n_e += 1
        im = Image.fromarray(canvas).convert("RGBA")
        for it in t["draw"]:
            if "text" in it:
                draw_item(im, it, K); n_t += 1
        im.convert("RGB").save(png)
        stage.end(a.out, p, "draw")
        if not a.no_webp:
            stage.save_webp(png, os.path.join(a.out, p + ".webp"))
        print(f"  {p}: 지움 {n_e}곳, 글자 {n_t}개", flush=True)
    if stopped:
        sys.exit(3)


if __name__ == "__main__":
    main()
