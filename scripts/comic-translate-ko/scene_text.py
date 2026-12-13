"""장면 속 글자(간판·포스터·네온·낙서·라벨)를 그림의 재질에 맞춰 한글로 바꾼다.

원문 글자를 지우고, 원문의 자리·기울기·원근·색·빛번짐·흐림을 재서 같은 재질로 다시 그린다.
render.py / sfx_art.py 결과(OUT/<p>.png, 4배) 위에 덧그린다. 대상 글자는 렌더 때 건드리지 않게 둔다(블록 "").

trans.json "scene": [{...}]  (좌표는 모두 2배 기준)
  roi: [x,y,w,h]           글자가 있는 영역(글자 기울기·크기는 자동 측정)
  quad: [[x,y]×4]          간판 면의 네 모서리(왼위·오른위·오른아래·왼아래). 원근이 있는 면은 이것을 쓴다
  text: "퍼블릭\\n하우스"    또는 lines: [{"text":..., "font":..., "color":[r,g,b], "scale":1.2}, ...] 줄마다 다른 글꼴·색
  font: 글꼴 파일 이름     material: paint|neon|graffiti|poster|print|worn|none (생략 시 측정값으로 자동)
  fx: {...}                lettering.apply_fx 설정(stroke, glow, shadow, gradient, paint, wear, rough, drip, soft, opacity, grain)
  sel: 글자 픽셀 지정      (sfx_art와 같음: {"hue":[[..]],"smin":..,"smax":..,"vmin":..,"vmax":..})
  rois: 지울 영역 추가     color: 글자색 고정     justify: true면 줄마다 폭을 같게     pad: 면 안쪽 여백 비율(기본 .06)
  tracking: 자간           leading: 행간(기본 1.12)     align: center|left|right     erase_only: true면 지우기만
  bg: "surface"(고른 면, 실제 면 색으로 메움·가장 깨끗함) | "telea" | "auto" | [r,g,b] = LaMa 대신 쓴다. 그림이 복잡한 곳은 생략(LaMa)
  keep: [[x,y,w,h],...] 지우지도 덮지도 않을 영역(앞을 지나는 가로등 등)
  box: [x,y,w,h] 또는 text_quad: [[x,y]×4] 글자가 들어갈 면(지울 영역 roi/quad와 별개)    max_h: 이보다 높은 같은 색 덩어리는 글자에서 뺀다
  hand: 0~1 글자마다 기울기·크기·위치를 조금씩 흔든다    behind: 색 범위(또는 목록) = 그 그림 뒤로 글자를 넣는다
  italic: 기울임(전단, 예 .2)    stretch: true면 글자 덩어리를 틀에 꽉 차게 늘인다(세로로 긴 로고)
  roi_exact: true면 영역 경계에 걸친 글자를 자동으로 넣거나 빼지 않는다
  angle: 글줄 기울기(도, 시계방향 +). 생략하면 재되 ±45도 안에서 본다    clip: 지우기가 영역 밖으로 나갈 수 있는 폭(px@4배, 기본 6)
  flat: false면 단색 정리를 끈다    dil: 지우는 여유 고정(px@4배)    fill_holes: 외곽선 색으로 고른 글자의 속을 채운다
  bg: "rows" 위에서 아래로 색이 변하는 큰 간판: 행마다 바탕색을 재서 메운다(앞을 가린 말풍선·먹선은 건드리지 않는다)
  occlude: true 영역 안에서 간판 바탕이 아닌 곳(앞을 가린 말풍선·인물)에는 글자를 그리지 않고, 영역 밖으로도 나가지 않는다. 흰 간판 위의 흰 말풍선은 구분 못 하니 keep을 쓴다
  lines의 항목별 추가: tracking, italic, sel(그 줄의 원문 글자 색 범위 -> 글자색을 재서 쓴다)
  repeat: {"page":"012","index":0,"scale":.62,"from":[x,y],"to":[x,y]} 다른 쪽(또는 같은 쪽)의 box가 있는 항목을 재사용한다. from(원본 쪽의 기준점)이 to에 오도록 box를 옮기고 scale배 한다. 같은 간판이 다른 칸에 잘려 나올 때 쓴다. roi·sel은 이 항목에 따로 준다
  glyphs: [{"text":"꺄","at":[x,y],"size":78,"angle":6},...] 글자를 하나씩 직접 놓는다(at·size는 2배 좌표). 계단식처럼 자동 배치가 안 되는 큰 효과음용.
          함께 쓰는 값: fill: [[위 r,g,b],[아래 r,g,b]] 또는 color, outline_w(px@4배), outline_color, extrude: [dx,dy](px@4배, 외곽선 덩어리를 그 방향으로 늘려 두께감을 준다)

usage: python scene_text.py run WORK OUT [--pages a,b] [--no-webp]   # 비교 시트: WORK/scene_check/
"""
import argparse, glob, json, os, sys
import numpy as np, cv2
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import lettering as LT
import sfx_art as A
import stage


def item_box(sp):
    """항목의 대략적인 자리 [x,y,w,h](작업 좌표). 보고서와 비교 타일용."""
    if "roi" in sp:
        return [int(v) for v in sp["roi"]]
    if "quad" in sp:
        xs_ = [v[0] for v in sp["quad"]]; ys_ = [v[1] for v in sp["quad"]]
        return [int(min(xs_)), int(min(ys_)), int(max(xs_) - min(xs_)), int(max(ys_) - min(ys_))]
    return None


def item_label(sp):
    return sp.get("text") or " / ".join(l.get("text", "") for l in sp.get("lines", [])) or "".join(g.get("text", "") for g in sp.get("glyphs", []))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
surface_fill = LT.surface_fill

MATERIALS = {
    "paint": {"paint": .8, "soft": .8, "rough": .9},
    "worn": {"paint": .8, "wear": .42, "soft": .8, "rough": 1.2},
    "poster": {"paint": .5, "soft": .6},
    "print": {"soft": .5},
    "neon": {"soft": .5},
    "graffiti": {"paint": .5, "rough": 2.6, "soft": .7, "drip": {"n": 9, "length": 75, "width": 9}},
    "inked": {"wobble": 1.2, "crisp": 2.2, "ink": {"width": 3}},   # 먹선이 또렷한 손그림 만화의 간판
    "none": {},
}


def text_box(m, angle=None):
    """글자 픽셀을 감싸는 상자(왼위·오른위·오른아래·왼아래)와 기울기(도). 글줄은 항상 가로에 가까운 쪽으로 본다.
    세로로 긴 영역(여러 줄)이어도 90도 돌리지 않는다. 45도 넘게 기운 글은 angle을 직접 준다."""
    pts = np.stack(np.nonzero(m)[::-1], 1).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    if angle is not None:          # 직접 준 기울기: 잉크의 긴 변·짧은 변을 그 각도로 눕힌 틀(대각선 글자가 원문 덩어리를 채운다)
        rw, rh = max(rect[1]), min(rect[1])
        return cv2.boxPoints((rect[0], (rw, rh), angle))[[1, 2, 3, 0]].astype(np.float32), float(angle)
    angle = ((rect[2] + 45) % 90) - 45
    if abs(angle) > 20:            # 짧은 글의 외곽 사각형은 기울기가 크게 틀린다(먹을! 시험: 40도). 크게 기운 글은 angle이나 quad로 직접 준다
        angle = 0.0
    th = np.deg2rad(angle)
    u = np.array([np.cos(th), np.sin(th)], np.float32); v = np.array([-np.sin(th), np.cos(th)], np.float32)
    a, b = pts @ u, pts @ v
    return np.array([u * a.min() + v * b.min(), u * a.max() + v * b.min(), u * a.max() + v * b.max(), u * a.min() + v * b.max()], np.float32), float(angle)


def settle_edges(m_all, sel_all, region):
    """영역 경계에 걸친 글자 조각을 정리한다. 조각 단위로 영역 안 비율을 본다.
    7할 이상 안쪽이면 영역을 살짝 벗어난 글자 끝이니 포함(add), 3할 이하이고 작으면 옆 글줄이 걸친 것이니 제외(drop), 애매하면 경고(unsure)."""
    n, lab_, _, _ = cv2.connectedComponentsWithStats(sel_all.astype(np.uint8), 8)
    total = max(1, int(m_all.sum()))
    add, drop, unsure = (np.zeros(m_all.shape, bool) for _ in range(3))
    for i in np.unique(lab_[m_all > 0]):
        if i == 0:
            continue
        comp = lab_ == i
        out_ = comp & (region == 0)
        if not out_.any():
            continue
        in_n = int((comp & (region > 0)).sum()); f = in_n / max(1, int(comp.sum()))
        if f >= .7:
            add |= out_
        elif f <= .3 and in_n <= .12 * total:
            drop |= comp
        else:
            unsure |= comp
    return add, drop, unsure


def cut_sides(m, sel_all, region):
    """글자가 지정 영역에 잘렸는가: 경계에 닿은 글자 픽셀 바로 바깥에 같은 글자 픽셀이 이어지면 잘린 것. 반환: 잘린 변 목록"""
    R = region > 0
    outside = sel_all & ~R
    if not outside.any():
        return []
    touch = (m > 0) & cv2.dilate(outside.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if touch.sum() < 12:
        return []
    ys, xs = np.nonzero(R); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    ty, tx = np.nonzero(touch)
    out = [n for n, k in (("왼쪽", tx < x0 + 8), ("오른쪽", tx > x1 - 8), ("위", ty < y0 + 8), ("아래", ty > y1 - 8)) if k.sum() >= 10]
    return out or ["경계"]


def row_background(img, region, exclude=None, tol=6, sigma=8, step=.8):
    """행마다 바탕색을 잰다. 위에서부터 바로 윗줄 색과 가까운 픽셀만 따라가므로 완만한 그라데이션은 따라가고 앞을 가린 말풍선은 건너뛴다.
    tol을 넓히거나 step 제한을 풀면 말풍선 가장자리의 중간색을 타고 추정값이 흰색으로 끌려간다(013 시험에서 재현)."""
    h, w = img.shape[:2]
    ys_, _ = np.nonzero(region); y0, y1 = int(ys_.min()), int(ys_.max()) + 1
    ok = (region > 0) & (img.max(2) >= 110)
    if exclude is not None:
        ok &= ~exclude
    head = img[y0:y0 + 14][ok[y0:y0 + 14]]
    cur = np.median(head if len(head) else img[ok], 0).astype(np.float32)
    rows = np.tile(cur, (h, 1)).astype(np.float32)
    for y in range(y0, y1):
        p = img[y][ok[y]].astype(np.float32)
        if len(p):
            near = p[np.abs(p - cur).max(1) <= tol]
            if len(near) >= 12:
                cur = cur + np.clip(np.median(near, 0) - cur, -step, step)
        rows[y] = cur
    rows[y1:] = cur
    rows = cv2.GaussianBlur(rows[:, None, :], (0, 0), sigmaX=.1, sigmaY=sigma)
    return np.repeat(rows.reshape(h, 1, 3), w, 1)


def draw_glyphs(out, sp, x0, y0, x1, y1):
    """글자를 하나씩 지정한 자리에 그린다(계단식 큰 효과음)."""
    SS = 3
    font = LT.find_font(sp.get("font", "BlackHanSans-Regular.ttf"))
    ow = int(sp.get("outline_w", 0)); oc = np.array(sp.get("outline_color", [12, 12, 16]), np.float32)
    ex = sp.get("extrude") or [0, 0]
    fill = sp.get("fill") or [sp.get("color", [255, 255, 255])] * 2
    img = out[y0:y1, x0:x1].astype(np.float32); CH, CW = img.shape[:2]
    for g in sp["glyphs"]:
        s = int(g["size"] * 2 * SS); cw = int(s * 2.4)
        cell = Image.new("L", (cw, cw), 0)
        ImageDraw.Draw(cell).text((cw / 2, cw / 2), g["text"], font=LT.load(font, s), fill=255, anchor="mm")
        core = np.array(cell)
        sil = cv2.dilate(core, A.ek(ow * SS)) if ow else core.copy()
        if ex != [0, 0]:
            shift = np.float32([[1, 0, ex[0] * SS], [0, 1, ex[1] * SS]])
            sil = np.maximum(sil, cv2.warpAffine(sil, shift, (cw, cw)))
        ang = float(g.get("angle", 0))
        R = cv2.getRotationMatrix2D((cw / 2, cw / 2), -ang, 1)
        sil = cv2.warpAffine(sil, R, (cw, cw), flags=cv2.INTER_LINEAR); core = cv2.warpAffine(core, R, (cw, cw), flags=cv2.INTER_LINEAR)
        cs = max(1, cw // SS)
        sil_a = cv2.resize(sil, (cs, cs), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        core_a = cv2.resize(core, (cs, cs), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        cx, cy = int(g["at"][0] * 2 - x0), int(g["at"][1] * 2 - y0)
        px0, py0 = cx - cs // 2, cy - cs // 2
        sx0, sy0 = max(0, -px0), max(0, -py0); px, py = max(0, px0), max(0, py0)
        w_, h_ = min(cs - sx0, CW - px), min(cs - sy0, CH - py)
        if w_ <= 0 or h_ <= 0:
            continue
        sa, ca = sil_a[sy0:sy0 + h_, sx0:sx0 + w_][..., None], core_a[sy0:sy0 + h_, sx0:sx0 + w_][..., None]
        ys_c = np.nonzero(core_a.max(1) > .1)[0]; top, bot = ys_c.min() - sy0, ys_c.max() + 1 - sy0
        t = np.clip((np.arange(h_, dtype=np.float32) - top) / max(1, bot - top), 0, 1)[:, None, None]
        col = np.array(fill[0], np.float32) * (1 - t) + np.array(fill[1], np.float32) * t
        reg = img[py:py + h_, px:px + w_]
        reg[:] = reg * (1 - sa) + oc * sa
        reg[:] = reg * (1 - ca) + col * ca
    out[y0:y1, x0:x1] = np.clip(img, 0, 255).astype(np.uint8)
    return out


def resolve_repeat(sp, work):
    """repeat 항목: 원본 항목을 가져와 box만 이 칸에 맞게 옮긴다."""
    r = sp.get("repeat")
    if not r:
        return sp
    src = json.load(open(os.path.join(work, f"{r['page']}.trans.json"), encoding="utf-8"))["scene"][int(r.get("index", 0))]
    if "box" not in src:
        raise ValueError("repeat의 원본 항목에는 box가 있어야 한다")
    merged = {k: v for k, v in src.items() if k not in ("roi", "quad", "rois", "keep", "behind", "text_quad", "sel")}
    merged.update({k: v for k, v in sp.items() if k != "repeat"})
    bx, by, bw, bh = src["box"]; s = float(r.get("scale", 1)); (ax, ay), (cx, cy) = r["from"], r["to"]
    merged["box"] = [cx + (bx - ax) * s, cy + (by - ay) * s, bw * s, bh * s]
    return merged


def build_lines(sp):
    if "lines" in sp:
        return [dict(l) for l in sp["lines"]]
    return [{"text": t} for t in sp.get("text", "").split("\n") if t.strip()]


def fit_layout(lines, Wbox, Hbox, sp, def_font):
    """줄별 글꼴을 재고, 면에 들어가는 크기를 찾는다. 반환: [(line, path, size, w)], 전체 높이"""
    track = float(sp.get("tracking", 0)); lead = float(sp.get("leading", 1.12))
    justify = sp.get("justify", False)
    for l in lines:
        l["path"] = LT.find_font(l.get("font", def_font))
        l["text"] = LT.normalize(l["text"], l["path"])

    def width(l, s):
        return sum(LT.load(q, s).getlength(t) for t, q in LT.split_font(l["text"], l["path"])) + float(l.get("tracking", track)) * s * len(l["text"])

    def layout(base):
        out = []; total = 0
        for l in lines:
            s = max(6, int(base * float(l.get("scale", 1))))
            w = width(l, s)
            if justify and w > 0:
                s = max(6, int(s * Wbox / w)); w = width(l, s)
            out.append((l, s, w)); total += s * lead
        return out, total - (out[-1][1] * (lead - .9) if out else 0)

    lo, hi = 6, 2000
    best = None
    while lo < hi:
        mid = (lo + hi + 1) // 2
        o, t = layout(mid)
        if max(w for _, _, w in o) <= Wbox and t <= Hbox:
            lo, best = mid, (o, t)
        else:
            hi = mid - 1
    return best or layout(lo)


def draw_layer(layout_, Wbox, Hbox, sp):
    """각 줄을 따로 그린 알파 목록을 돌려준다(줄마다 색이 다를 수 있어서)."""
    (o, total) = layout_
    track = float(sp.get("tracking", 0)); lead = float(sp.get("leading", 1.12)); align = sp.get("align", "center")
    W_, H_ = int(np.ceil(Wbox)), int(np.ceil(Hbox))
    y = (H_ - total) / 2
    hand = float(sp.get("hand", 0)); rng = np.random.default_rng(int(sp.get("seed", 11)))
    out = []
    for l, s, w in o:
        track = float(l.get("tracking", sp.get("tracking", 0)))
        im = Image.new("L", (W_, H_), 0); dr = ImageDraw.Draw(im)
        asc = LT.load(l["path"], s).getmetrics()[0]
        bb = LT.load(l["path"], s).getbbox("한")
        x = {"center": (W_ - w) / 2, "left": 0, "right": W_ - w}[align]
        base = y + (asc - bb[1])                        # 글자 윗면을 y에 맞춤
        for t, q in LT.split_font(l["text"], l["path"]):
            f = LT.load(q, s)
            if hand:
                for ch in t:
                    adv = f.getlength(ch)
                    if ch.strip():
                        cw = int(s * 2.4); cell = Image.new("L", (cw, cw), 0)
                        ImageDraw.Draw(cell).text((cw / 2, cw / 2), ch, font=f, fill=255, anchor="mm")
                        cell = cell.rotate(float(rng.uniform(-1, 1)) * hand * 4.5, resample=Image.BICUBIC)
                        k_ = 1 + float(rng.uniform(-1, 1)) * hand * .07
                        cw2 = max(4, int(cw * k_)); cell = cell.resize((cw2, cw2), Image.BICUBIC)
                        im.paste(255, (int(x + adv / 2 + rng.uniform(-1, 1) * hand * s * .04 - cw2 / 2), int(base - s * .4 + rng.uniform(-1, 1) * hand * s * .05 - cw2 / 2)), cell)
                    x += adv + track * s
            elif track:
                for ch in t:
                    dr.text((x, base), ch, font=f, fill=255, anchor="ls"); x += f.getlength(ch) + track * s
            else:
                dr.text((x, base), t, font=f, fill=255, anchor="ls"); x += f.getlength(t)
        arr = np.asarray(im)
        if l.get("italic", sp.get("italic")):            # 기울임: 위쪽을 오른쪽으로 민다
            sh = float(l.get("italic", sp.get("italic"))); h_ = arr.shape[0]
            ys_i = np.nonzero(arr.max(1))[0]
            mid_i = (ys_i.min() + ys_i.max()) / 2 if len(ys_i) else h_ / 2   # 줄 가운데를 축으로 밀어 여러 줄에서도 위치가 틀어지지 않게 한다
            arr = cv2.warpAffine(arr, np.float32([[1, -sh, sh * mid_i], [0, 1, 0]]), (arr.shape[1], h_), flags=cv2.INTER_LINEAR)
        out.append((arr, l))
        y += s * lead
    return out


def render_item(canvas, up4, sp, tag="", placed=None):
    IH, IW = up4.shape[:2]; pad = 110
    if "quad" in sp:
        q = np.array(sp["quad"], np.float32) * 2
        x0_, y0_, x1_, y1_ = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
    else:
        x, y, w, h = [v * 2 for v in sp["roi"]]; q = None
        x0_, y0_, x1_, y1_ = x, y, x + w, y + h
    x0, y0, x1, y1 = max(0, int(x0_) - pad), max(0, int(y0_) - pad), min(IW, int(x1_) + pad), min(IH, int(y1_) + pad)
    crop = up4[y0:y1, x0:x1]; CH, CW = crop.shape[:2]
    # 글자 선택
    region = np.zeros((CH, CW), np.uint8)
    if q is not None:
        cv2.fillPoly(region, [np.int32(q - [x0, y0])], 1)
    else:
        region[int(y0_) - y0:int(y1_) - y0, int(x0_) - x0:int(x1_) - x0] = 1
    for rx, ry, rw, rh in sp.get("rois", []):
        region[max(0, ry * 2 - y0):ry * 2 + rh * 2 - y0, max(0, rx * 2 - x0):rx * 2 + rw * 2 - x0] = 1
    ys_, xs_ = np.nonzero(region)
    bx0, bx1, by0, by1 = xs_.min(), xs_.max() + 1, ys_.min(), ys_.max() + 1
    if "sel" in sp:
        sel = A.explicit_select(crop, sp["sel"])
    else:
        sel = np.zeros((CH, CW), bool); sel[by0:by1, bx0:bx1] = A.auto_select(crop[by0:by1, bx0:bx1])
    m = (sel & (region > 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        raise ValueError("글자 픽셀 없음")
    if sp.get("max_h"):                                  # 글자보다 훨씬 큰 같은 색 덩어리(그림의 날개 등)는 글자가 아니다
        m = np.isin(lb, [i for i in range(1, n) if st[i, 3] <= sp["max_h"] * 2]).astype(np.uint8)
        n, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
        if n <= 1:
            raise ValueError("글자 픽셀 없음")
    m_all = m.copy()                                     # 말줄임표·점처럼 작은 조각도 지운다(글자 틀 계산에서만 뺀다)
    m = np.isin(lb, [i for i in range(1, n) if st[i, 4] >= max(20, .004 * m.sum())]).astype(np.uint8)
    sel_all = sel if "sel" in sp else A.auto_select(crop)
    warn = []
    drop = np.zeros(m.shape, bool)
    if sp.get("roi_exact"):
        cut = cut_sides(m_all, sel_all, region)
    else:                                                # 영역을 조금 빗나가도 글자 단위로 바로잡는다
        add, drop, unsure = settle_edges(m_all, sel_all, region)
        region[add] = 1
        m_all = ((m_all > 0) | add) & ~drop
        m = (((m > 0) | add) & ~drop).astype(np.uint8)
        m_all = m_all.astype(np.uint8)
        cut = cut_sides(m_all * unsure, sel_all, region)
    if cut and not (sp.get("erase_only") or sp.get("glyphs")):   # 지우기만 하거나 글자를 직접 놓는 항목은 틀을 재지 않는다
        warn.append(f"글자가 영역에 잘림({'·'.join(cut)}): roi를 넓히거나 옆 글줄과 함께 처리")
    if sp.get("fill_holes"):                             # 외곽선 색만 골랐을 때 글자 속까지 채운다
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(m, cnts, -1, 1, -1)
    m_erase = (m | m_all).astype(np.uint8) if "sel" in sp else m
    if sp.get("bg") == "surface":                        # 글자에 붙은 먹선 테두리까지 지운다(남으면 유령처럼 보인다)
        dark_ = (cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)[..., 2] < 95)
        nd_, ld_, sd_, _ = cv2.connectedComponentsWithStats(dark_.astype(np.uint8), 8)
        lim_d = sp.get("max_h", 60) * 2
        long_ = np.isin(ld_, [i for i in range(1, nd_) if sd_[i, 3] > lim_d or sd_[i, 2] > lim_d * 1.5])
        m_erase = (m_erase.astype(bool) | (dark_ & ~long_ & (cv2.dilate(m_erase, A.ek(4)) > 0) & (region > 0))).astype(np.uint8)
    for kx, ky, kw, kh in sp.get("keep", []):            # 지우지도 덮지도 않을 영역(앞을 지나는 가로등 등)
        m_erase[max(0, ky * 2 - y0):ky * 2 + kh * 2 - y0, max(0, kx * 2 - x0):kx * 2 + kw * 2 - x0] = 0
    pr = LT.probe(crop, m > 0)
    # 작은 글자에서 빛번짐이 잘못 측정되면 지우는 범위가 원판처럼 번진다(판다 고기 시험). 네온으로 지정했거나 빛이 뚜렷할 때만 믿는다
    if pr.get("glow") and not (sp.get("material") == "neon" or (sp.get("fx") or {}).get("glow") or (pr["glow"][2] > 25 and min(m.shape) > 160)):
        pr.pop("glow")
    # 지우기: 빛번짐·외곽선까지 포함해 바탕이 드러날 때까지
    start = 3 + (pr["outline"][1] if pr.get("outline") and not pr.get("fill_inner_only") else 0) + (pr["glow"][1] if pr.get("glow") else 0)
    M = np.zeros(canvas.shape[:2], np.uint8)
    M[y0:y1, x0:x1] = cv2.dilate(m, A.ek(start + 12)) * 255
    probe_bg = A.lama(canvas, M)[y0:y1, x0:x1]
    grow = LT.grow_clean(crop, probe_bg, m, start=start, max_grow=max(4, int(pr.get("stroke", 8) * .8))) if "dil" not in sp else sp["dil"]
    # 지우는 범위는 지정 영역 근처까지만, 영역 밖의 같은 글자(옆 글줄)는 건드리지 않는다
    lim = cv2.dilate(region, A.ek(sp.get("clip", 6 + (pr["glow"][1] if pr.get("glow") else 0))))
    protect = cv2.dilate(((sel_all & (region == 0)) | drop).astype(np.uint8), np.ones((3, 3), np.uint8))
    keep_ = cv2.dilate(placed[y0:y1, x0:x1].astype(np.uint8), np.ones((5, 5), np.uint8)) if placed is not None else np.zeros((CH, CW), np.uint8)   # 앞서 그린 한글은 지우지 않는다
    M[y0:y1, x0:x1] = cv2.dilate(m_erase, A.ek(grow)) * lim * (1 - protect) * (1 - keep_) * 255
    if sp.get("bg") == "surface":                        # 고른 면: 면의 실제 색으로 메운다(유령 자국·무늬 날조 없음)
        out = canvas.copy()
        Mc = M[y0:y1, x0:x1] > 0
        fill_ = surface_fill(canvas[y0:y1, x0:x1], Mc, region, float(sp.get("bg_sigma", 10)))
        crop_o = out[y0:y1, x0:x1]; a_ = np.maximum(Mc.astype(np.float32), cv2.GaussianBlur(Mc.astype(np.float32), (0, 0), float(sp.get("bg_feather", 2))))[..., None]
        crop_o[:] = (crop_o * (1 - a_) + fill_ * a_).astype(np.uint8); snapped = False
    elif sp.get("bg") == "rows":                         # 위아래로 색이 변하는 큰 간판: 행마다 잰 바탕색으로 메운다
        out = canvas.copy()
        cc_ = canvas[y0:y1, x0:x1]; Mc = M[y0:y1, x0:x1] > 0
        fill_ = row_background(cc_, cv2.dilate(region, A.ek(int(sp.get("clip", 6)))), cv2.dilate(Mc.astype(np.uint8), A.ek(5)) > 0)
        hc_ = cv2.cvtColor(cc_, cv2.COLOR_RGB2HSV).astype(np.int32)
        guard_ = (hc_[..., 2] < 105) | ((hc_[..., 1] < 14) & (hc_[..., 2] > 248) & (np.abs(cc_.astype(np.float32) - fill_).max(2) > 14))   # 앞을 가린 먹선·흰 말풍선은 칠하지 않는다
        Mc &= ~guard_
        # 가로 방향의 완만한 색 변화도 맞춘다: 지우지 않은 바탕과 행별 색의 차이를 번져서 더한다
        reg_ = cv2.dilate(region, A.ek(int(sp.get("clip", 6)))) > 0
        valid_ = (reg_ & ~(cv2.dilate(Mc.astype(np.uint8), A.ek(5)) > 0) & ~guard_ & (np.abs(cc_.astype(np.float32) - fill_).max(2) <= 12)).astype(np.float32)
        diff_ = (cc_.astype(np.float32) - fill_) * valid_[..., None]
        sig_ = float(sp.get("bg_sigma", 22))
        fill_ = fill_ + cv2.GaussianBlur(diff_, (0, 0), sig_) / np.maximum(cv2.GaussianBlur(valid_, (0, 0), sig_), .02)[..., None]
        out[y0:y1, x0:x1][Mc] = np.clip(fill_[Mc], 0, 255).astype(np.uint8); snapped = False
    elif sp.get("bg") == "telea":                          # 고른 면: 경계색을 안쪽으로 이어 칠한다(무늬를 지어내지 않고 색도 어긋나지 않는다)
        out = canvas.copy()
        out[y0:y1, x0:x1] = cv2.inpaint(out[y0:y1, x0:x1], M[y0:y1, x0:x1], 4, cv2.INPAINT_TELEA); snapped = False
    elif sp.get("bg") is not None:                       # 단색 면(차양·종이): LaMa가 주변 무늬를 지어내지 않게 바탕색으로 칠한다
        Mc = M[y0:y1, x0:x1] > 0
        ring = cv2.dilate(Mc.astype(np.uint8), A.ek(9)).astype(bool) & ~cv2.dilate(Mc.astype(np.uint8), A.ek(3)).astype(bool)
        col_ = np.median(canvas[y0:y1, x0:x1][ring], 0) if sp["bg"] == "auto" else np.array(sp["bg"], np.float32)
        out = canvas.copy(); out[y0:y1, x0:x1][Mc] = col_; snapped = False
    else:
        out = A.lama(canvas, M)
        snapped = sp.get("flat", True) and LT.snap_flat(out[y0:y1, x0:x1], M[y0:y1, x0:x1] > 0, canvas[y0:y1, x0:x1])
    if sp.get("erase_only"):
        return out, dict(pr=pr, grow=grow, snapped=bool(snapped), warn=warn)
    if sp.get("glyphs"):
        out = draw_glyphs(out, sp, x0, y0, x1, y1)
        return out, dict(pr=pr, grow=grow, snapped=bool(snapped), material="glyphs", warn=warn)
    # 글자가 들어갈 면
    tilt = None
    if "text_quad" in sp:                                # 글자가 들어갈 면(원근 있는 네 모서리, 지울 영역과 별개)
        qq = np.array(sp["text_quad"], np.float32) * 2 - np.array([x0, y0], np.float32)
    elif "box" in sp:                                      # 글자가 들어갈 면을 직접 지정(지울 영역과 별개)
        bx, by, bw, bh = [v * 2 for v in sp["box"]]
        qq = cv2.boxPoints(((bx + bw / 2 - x0, by + bh / 2 - y0), (bw, bh), sp.get("angle", 0)))[[1, 2, 3, 0]].astype(np.float32); tilt = sp.get("angle", 0)
    elif q is None:
        qq, tilt = text_box(m, sp.get("angle"))
    else:
        qq = q - np.array([x0, y0], np.float32)
    Wbox = max(np.linalg.norm(qq[1] - qq[0]), np.linalg.norm(qq[2] - qq[3]))
    Hbox = max(np.linalg.norm(qq[3] - qq[0]), np.linalg.norm(qq[2] - qq[1]))
    pad_r = float(sp.get("pad", .06 if q is not None else 0))
    lines = build_lines(sp)
    for l_ in lines:                                     # 줄별 원문 색을 재서 쓴다(같은 간판이라도 칸마다 색 보정이 다르다)
        if l_.get("sel") and "color" not in l_:
            px_ = crop[A.explicit_select(crop, l_["sel"]) & (region > 0)]
            if len(px_) > 20:
                l_["color"] = [int(v) for v in np.median(px_, 0)]
    # 글자를 크게 그린 뒤 줄인다: 캔버스 크기로 그려 비스듬히 펴면 가장자리가 흐려진다
    SS = 3 if max(CW, CH) <= 1500 else 2 if max(CW, CH) <= 3000 else 1
    Wt, Ht = Wbox * (1 - 2 * pad_r) * SS, Hbox * (1 - 2 * pad_r) * SS
    def_font = sp.get("font", "BlackHanSans-Regular.ttf")
    lay = fit_layout(lines, Wt, Ht, sp, def_font)
    # 색·재질: 측정값 + 재질 프리셋 + 직접 지정
    color = sp.get("color") or pr.get("fill") or [0, 0, 0]
    mat = sp.get("material")
    if mat is None:
        mat = "neon" if pr.get("glow") else "print"       # 낡은 칠·낙서는 눈으로 보고 material로 지정한다(자동으로 거칠게 만들면 인쇄 글자가 망가진다)
    fx = dict(MATERIALS.get(mat, {}))
    if mat != "inked":                                   # 손그림 재질은 측정값(흐림·외곽선)을 쓰지 않는다
        fx.update(LT.fx_from_probe(pr))
    fx.update(sp.get("fx") or {})
    fx = {k: v for k, v in fx.items() if v is not None}    # "shadow": null 처럼 자동 측정을 끌 수 있다
    img_ = out[y0:y1, x0:x1].astype(np.float32)
    off = int(Wbox * pad_r * SS), int(Hbox * pad_r * SS)
    items_ = draw_layer(lay, Wt, Ht, sp)
    src_ = np.array([[0, 0], [Wbox * SS, 0], [Wbox * SS, Hbox * SS], [0, Hbox * SS]], np.float32)
    if sp.get("stretch"):                                # 로고처럼 틀을 꽉 채운다: 글자 덩어리를 틀에 맞춰 늘인다
        ys_a, xs_a = np.nonzero(np.max([a_ for a_, _ in items_], 0) > 40)
        b_ = [xs_a.min() + off[0], ys_a.min() + off[1], xs_a.max() + 1 + off[0], ys_a.max() + 1 + off[1]]
        src_ = np.array([[b_[0], b_[1]], [b_[2], b_[1]], [b_[2], b_[3]], [b_[0], b_[3]]], np.float32)
    M_h = cv2.getPerspectiveTransform(src_, qq * SS)
    a_total = np.zeros((CH, CW), np.float32)
    base_ = img_.copy()
    occ_ = None
    if sp.get("behind") or sp.get("keep") or sp.get("occlude"):   # 앞에 있는 그림(먹선·전봇대 등) 뒤로 글자를 넣는다
        occ_ = np.zeros((CH, CW), bool)
        if sp.get("occlude"):                            # 간판 바탕이 아닌 곳 = 앞을 가린 말풍선·인물
            cr_ = out[y0:y1, x0:x1]
            d_ = np.abs(cr_.astype(np.float32) - row_background(cr_, region)).max(2) > float(sp.get("occlude_tol", 12))
            d_ = cv2.morphologyEx(d_.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            d_ = cv2.morphologyEx(d_, cv2.MORPH_CLOSE, A.ek(7))
            occ_ |= d_.astype(bool) | (region == 0)
        for b_s in (sp.get("behind", []) if isinstance(sp.get("behind", []), list) else [sp["behind"]]):
            occ_ |= A.explicit_select(out[y0:y1, x0:x1], b_s)
        occ_ = cv2.dilate(occ_.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        for kx, ky, kw, kh in sp.get("keep", []):
            occ_[max(0, ky * 2 - y0):ky * 2 + kh * 2 - y0, max(0, kx * 2 - x0):kx * 2 + kw * 2 - x0] = True
    for alpha, l in items_:
        layer = np.zeros((int(np.ceil(Hbox * SS)) + 1, int(np.ceil(Wbox * SS)) + 1), np.uint8)
        ah_, aw_ = min(alpha.shape[0], layer.shape[0] - off[1]), min(alpha.shape[1], layer.shape[1] - off[0])
        layer[off[1]:off[1] + ah_, off[0]:off[0] + aw_] = alpha[:ah_, :aw_]
        a = cv2.warpPerspective(layer, M_h, (CW * SS, CH * SS), flags=cv2.INTER_LINEAR if SS > 1 else cv2.INTER_CUBIC)
        if SS > 1:
            a = cv2.resize(a, (CW, CH), interpolation=cv2.INTER_AREA)
        a = a.astype(np.float32) / 255
        if occ_ is not None:
            a = a * (~occ_)
        a_total = np.maximum(a_total, a)
        c_ = l.get("color", color)
        fx_ = dict(fx)
        if "color" in l:
            fx_.pop("gradient", None)
        if l.get("fx"):
            fx_.update(l["fx"])
        LT.apply_fx(img_, a, c_, fx_)
    final = np.clip(img_, 0, 255).astype(np.uint8)
    out[y0:y1, x0:x1] = final
    glyph = a_total > .5
    if placed is not None:
        if (glyph & placed[y0:y1, x0:x1]).sum() >= 25:
            warn.append("앞서 넣은 한글과 겹침: 같은 간판의 여러 줄은 한 항목(lines)으로 처리")
        placed[y0:y1, x0:x1] |= glyph
    if glyph.sum() > 60:                                 # 글자가 간판 면을 벗어났는가: 글자 아래 바탕이 한 가지 면이 아니면 경고
        Lb = LT.lab(base_); med_ = np.median(Lb[glyph], 0)
        off_ = float((np.sqrt(((Lb - med_) ** 2).sum(-1))[glyph] > 34).mean())
        if off_ > .12:
            warn.append(f"새 글자가 바탕 면을 벗어남({off_:.0%}): box로 글자 틀을 줄임")
    ratio = float((a_total > .5).sum()) / max(1.0, float((m > 0).sum()))
    if ratio < .35:
        warn.append(f"새 글자가 원문보다 많이 작거나 가늚(잉크 {ratio:.2f}배): 글꼴·문구·영역 확인")
    elif ratio > 2.5:
        warn.append(f"새 글자가 원문보다 많이 큼(잉크 {ratio:.2f}배)")
    same = np.abs(final.astype(np.int16) - crop.astype(np.int16)).max(2) < 12
    left = (sel_all & (region > 0) & (M[y0:y1, x0:x1] == 0) & (a_total < .1) & same).astype(np.uint8)
    stroke_w = sum(int(s_[3]) for s_ in fx.get("stroke", []))
    others = (sel_all & (region == 0)) | drop
    if (cv2.dilate((a_total > .5).astype(np.uint8), A.ek(max(1, stroke_w))).astype(bool) & others).sum() >= 30:
        warn.append('새 글자가 옆 글자와 겹침: "pad"로 틀을 줄이거나 문구를 줄임')
    n_l, _, st_l, _ = cv2.connectedComponentsWithStats(left, 8)
    k_l = int((st_l[1:, 4] >= 8).sum()) if n_l > 1 else 0
    if k_l:
        warn.append(f"지우지 못한 원문 조각 {k_l}곳")
    return out, dict(pr=pr, grow=grow, snapped=bool(snapped), material=mat, fx=fx, color=[int(v) for v in color], tilt=tilt, ratio=round(ratio, 2), warn=warn)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run"]); ap.add_argument("work"); ap.add_argument("out")
    ap.add_argument("--pages"); ap.add_argument("--no-webp", action="store_true")
    ap.add_argument("--input", choices=["auto", "current", "restore"], default="auto", help="입력 PNG: auto=다시 돌리면 보관한 입력에서 시작 / current=지금 PNG 그대로 / restore=보관본으로 되돌림")
    a = ap.parse_args(); stopped = []
    only = set(a.pages.split(",")) if a.pages else None
    tiles = []
    for tf in sorted(glob.glob(os.path.join(a.work, "*.trans.json"))):
        if tf.endswith(".base.trans.json"):
            continue
        p = os.path.basename(tf)[:-11]
        t = json.load(open(tf, encoding="utf-8"))
        if only and p not in only:
            continue
        rec_f = os.path.join(a.work, p + ".scene.json")
        if not t.get("scene"):
            if stage.skip(a.out, p, "scene"):     # 항목을 뺀 쪽: 예전에 덧그린 장면 글자를 걷어낸다
                print(f"  {p}: scene 항목이 없어 이전 결과를 걷어냄", flush=True)
                if not a.no_webp:
                    stage.save_webp(os.path.join(a.out, p + ".png"), os.path.join(a.out, p + ".webp"))
            if os.path.exists(rec_f):
                os.remove(rec_f)
            continue
        try:
            print(f"  {p}: {stage.begin(a.out, p, 'scene', a.input)}", flush=True)
        except stage.Changed as e:
            print(e, flush=True); stopped.append(p); continue
        canvas = np.array(Image.open(os.path.join(a.out, p + ".png")).convert("RGB"))
        up4 = np.array(Image.open(os.path.join(a.work, p + "_up4.png")).convert("RGB"))
        placed = np.zeros(canvas.shape[:2], bool)
        checks = []
        for i, sp in enumerate(t["scene"]):
            try:
                before_c, before_p = canvas, placed.copy()
                sp = resolve_repeat(sp, a.work)
                canvas, info = render_item(canvas, up4, sp, f"{p}#{i}", placed)
                if sp.get("auto") and any(k_ in w_ for w_ in info["warn"] for k_ in ("벗어남", "겹침", "작거나", "많이 큼")):
                    canvas, placed = before_c, before_p        # 망가진 간판보다 원문 유지가 낫다
                    info["warn"] = ["자동 되돌림(원문 유지): " + "; ".join(info["warn"])]
            except Exception as e:
                print(f"  {p}#{i} 실패: {type(e).__name__} {e}", flush=True)
                canvas, placed = before_c, before_p
                checks.append(dict(index=i, text=item_label(sp), warn=[f"실패, 원문 그대로 남음({type(e).__name__}: {e})"], box=item_box(sp))); continue
            label = item_label(sp)
            tilt_ = info.get("tilt")
            print(f"  {p}#{i} '{label}' 재질 {info.get('material')} 기울기 {'-' if tilt_ is None else round(tilt_, 1)} 잉크비 {info.get('ratio')} 지움+{info['grow']}px 단색정리 {info['snapped']} fx {info.get('fx')}", flush=True)
            for w_ in info["warn"]:
                print(f"  [warn] {p}#{i}: {w_}", flush=True)
            checks.append(dict(index=i, text=label, warn=info["warn"], box=item_box(sp)))
            if "quad" in sp:
                q_ = np.array(sp["quad"]) * 2; x, y = q_.min(0); w, h = q_.max(0) - q_.min(0)
            else:
                x, y, w, h = [v * 2 for v in sp["roi"]]
            m_ = 50; xa, ya, xb, yb = max(0, int(x) - m_), max(0, int(y) - m_), int(x + w) + m_, int(y + h) + m_
            ca, cb = Image.fromarray(up4[ya:yb, xa:xb]), Image.fromarray(canvas[ya:yb, xa:xb])
            s = min(1, 430 / ca.width, 340 / ca.height); ca = ca.resize((max(1, int(ca.width * s)), max(1, int(ca.height * s)))); cb = cb.resize(ca.size)
            tile = Image.new("RGB", (ca.width * 2 + 4, ca.height + 14), "white"); tile.paste(ca, (0, 14)); tile.paste(cb, (ca.width + 4, 14))
            ImageDraw.Draw(tile).text((1, 1), f"{p}#{i}", fill="red"); tiles.append(tile)
        Image.fromarray(canvas).save(os.path.join(a.out, p + ".png"))
        stage.end(a.out, p, "scene")
        json.dump(checks, open(rec_f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        if not a.no_webp:
            A.save_webp(canvas, os.path.join(a.out, p + ".webp"))
    A.make_sheet(a.work, tiles, "scene_check")
    if stopped:
        sys.exit(3)


if __name__ == "__main__":
    main()
