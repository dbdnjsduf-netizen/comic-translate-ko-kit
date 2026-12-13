"""손으로 그린 간판·제목 글자를 직접 그릴 때 쓰는 도구(scene_text로 안 되는 곳).

합성한 티는 대부분 '원작 글자를 재지 않고 그린 것'에서 나온다. 그래서 순서를 고정한다.
  1) measure(): 원작 글자의 칠 색 변화(위/아래), 외곽선 색·굵기, 가장자리 무른 정도, 윗선·밑선 기울기를 잰다.
  2) draw(): 잰 값으로 그린다. 글자마다 크기·기울기를 조금씩 달리하고, 모서리를 굴리고, 윤곽을 흔든다.
     틀은 사각형이 아니라 '왼쪽 위·아래, 오른쪽 위·아래' 네 높이로 줘서 원작처럼 한쪽으로 커지는 글줄을 만든다.
     글자는 늘이지 않는다(가로세로 같은 비율로만 키운다). 폭은 문구 길이와 글꼴로 맞춘다.
  3) soften(): 인쇄된 원작처럼 가장자리를 무르게 하고 입자를 맞춘다.
좌표는 모두 그리는 이미지의 px다.

    import handdraw as hd
    m = hd.measure(orig_rgb, fill_mask, outline_mask)          # numpy 배열, 마스크는 bool. 지우기 전의 원본에서 잰다
    arr = hd.erase_surface(arr, box, text_mask)                # 고른 면의 간판: 글자 자리를 면 색으로 채운다
    hd.draw(page, "사탄 군대", font, x0, x1, (top0, bot0), (top1, bot1), fill=(m["fill_top"], m["fill_bot"]),
            outline=m["outline"], ow=m["ow"] + 1, slant=.10, hand=.25, round_=1.0, soft=m["sigma"] * .8, grain=m["grain"], persp=True)
처음부터 끝까지 도는 예시: examples/headlong/sign.py (원본 이미지 한 장만 있으면 된다).
"""
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import lettering as _ban  # noqa: F401  싫어하는 글꼴(Jua)을 PIL에서도 대체 글꼴로 바꾼다


def split_colors(rgb, mask):
    """마스크 안의 픽셀을 색 둘로 나눈다(칠/외곽선). 밝은 쪽이 칠이다. -> fill_mask, outline_mask"""
    px = rgb[mask].astype(np.float32)
    _, lab, cen = cv2.kmeans(px, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1), 3, cv2.KMEANS_PP_CENTERS)
    bright = int(np.argmax(cen.sum(1)))
    f = np.zeros(mask.shape, bool); o = np.zeros(mask.shape, bool)
    f[mask] = lab.ravel() == bright; o[mask] = lab.ravel() != bright
    return f, o


def measure(rgb, fill, outline=None):
    """원작 글자를 잰다. rgb: HxWx3 uint8, fill/outline: bool 마스크(같은 크기)."""
    out = {}
    core = cv2.erode(fill.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0     # 가장자리 섞인 색 제외
    if core.sum() < 50: core = fill
    ys, xs = np.nonzero(core)
    # 글자 윗선·밑선: 열마다 맨 위/맨 아래 -> 직선
    allm = fill | (outline if outline is not None else False)
    cols = np.nonzero(allm.any(0))[0]
    top = np.array([np.argmax(allm[:, c]) for c in cols]); bot = np.array([allm.shape[0] - 1 - np.argmax(allm[::-1, c]) for c in cols])
    def robust(c, v, upper):
        k = np.polyfit(c, v, 1)
        for _ in range(3):                                   # 글자 사이 빈틈·획의 들쭉날쭉을 빼고 바깥선만
            r = v - np.polyval(k, c); sel = (r <= np.percentile(r, 35)) if upper else (r >= np.percentile(r, 65))
            if sel.sum() < 4 or np.ptp(c[sel]) < .3 * np.ptp(c): break
            k = np.polyfit(c[sel], v[sel], 1)
        return k
    kt, kb = robust(cols, top, True), robust(cols, bot, False)
    out["top"] = (float(np.polyval(kt, cols[0])), float(np.polyval(kt, cols[-1])))
    out["bot"] = (float(np.polyval(kb, cols[0])), float(np.polyval(kb, cols[-1])))
    out["x"] = (int(cols[0]), int(cols[-1]))
    # 칠의 위아래 색 변화: 글줄 안에서의 상대 높이로
    t = (ys - np.polyval(kt, xs)) / np.maximum(1, np.polyval(kb, xs) - np.polyval(kt, xs))
    px = rgb[ys, xs].astype(float)
    out["fill_top"] = tuple(int(v) for v in np.median(px[t < .3], 0)) if (t < .3).sum() > 20 else tuple(int(v) for v in np.median(px, 0))
    out["fill_bot"] = tuple(int(v) for v in np.median(px[t > .7], 0)) if (t > .7).sum() > 20 else out["fill_top"]
    out["grain"] = float(np.std(px - cv2.blur(rgb.astype(np.float32), (5, 5))[ys, xs]))
    if outline is not None and outline.sum() > 30:
        oc = cv2.erode(outline.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
        out["outline"] = tuple(int(v) for v in np.median(rgb[oc if oc.sum() > 20 else outline], 0))
        dt = cv2.distanceTransform(outline.astype(np.uint8), cv2.DIST_L2, 3)
        out["ow"] = float(max(1.0, 4 * dt[outline].mean() - 1.5))   # 띠 안의 평균 거리 ≈ 굵기/4 (픽셀 중심 보정)
        a, b = np.array(out["fill_top"], float), np.array(out["outline"], float)
    else:
        out["outline"], out["ow"] = None, 0.0
        ring = (cv2.dilate(fill.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~(cv2.dilate(fill.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        a, b = np.array(out["fill_top"], float), np.median(rgb[ring], 0).astype(float)
    # 가장자리 무른 정도: 계단 경계를 가우시안으로 흐리면 최대 기울기 = 대비/(sigma*2.507)
    ch = int(np.argmax(np.abs(a - b))); con = abs(a[ch] - b[ch])
    g = rgb[..., ch].astype(np.float32)
    gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1) / 2 * 2, cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1) / 2 * 2) / 2
    edge = cv2.dilate(fill.astype(np.uint8), np.ones((3, 3), np.uint8)) - cv2.erode(fill.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    gmax = np.percentile(gm[edge], 97) if edge.sum() else con
    out["sigma"] = float(np.clip(con / max(1e-3, gmax) / 2.507, .3, 2.0))
    return out


def erase_surface(rgb, box, mask, surface=None, seed=0):
    """고른 면(단색·완만한 색 변화) 위의 글자를 지운다. rgb: HxWx3 uint8 전체 이미지, box=(x0,y0,x1,y1),
    mask: box 크기의 bool(지울 픽셀, 글자보다 2~3px 넓게), surface: box 크기의 bool(면 색 표본. 없으면 mask 밖 전부).
    표본에 3차 곡면을 맞춰 채우고 표본의 잔차만큼 입자를 넣는다. 테두리·불꽃 같은 그림은 mask에서 빼 둔다."""
    x0, y0, x1, y1 = box; c = rgb[y0:y1, x0:x1].astype(np.float64); h, w = mask.shape
    surf = (~mask) if surface is None else (surface & ~mask)
    def feats(y, x):
        y = y / h; x = x / w
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, x ** 3, y ** 3, x * x * y, x * y * y], 1)
    ys, xs = np.nonzero(surf); my, mx = np.nonzero(mask); A = feats(ys, xs); rng = np.random.default_rng(seed)
    n = rng.normal(0, 1, len(my))
    for ch in range(3):
        co = np.linalg.lstsq(A, c[ys, xs, ch], rcond=None)[0]
        c[my, mx, ch] = feats(my, mx) @ co + n * (c[ys, xs, ch] - A @ co).std() * .7
    out = rgb.copy(); out[y0:y1, x0:x1] = np.clip(c, 0, 255).astype(np.uint8)
    return out


def _noise(shape, wavelength, rng):
    h, w = shape; s = max(2, int(wavelength))
    n = rng.normal(0, 1, (h // s + 3, w // s + 3)).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    return n / (n.std() + 1e-6)


def draw(page, text, font, x0, x1, left, right, fill, outline=None, ow=0.0, slant=0.0, hand=.25, round_=1.0,
         track=.04, gap=.3, soft=.7, grain=0.0, seed=0, align="c", ss=3, persp=False):
    """page(PIL RGB)에 글줄을 그린다. left=(위y, 아래y) @x0, right=(위y, 아래y) @x1. fill은 색 하나 또는 (위색, 아래색).
    slant: 오른쪽으로 눕는 정도(0.1 ≈ 6도). hand: 손그림 흔들림 0~1. round_: 모서리 굴림(px). 돌려주는 값은 잉크 상자.
    persp=True: 글줄을 평평하게 그린 뒤 줄 전체를 한 면으로 원근 변형한다(간판 면이 3D로 기운 느낌).
    False면 글자마다 크기만 달라져 '글자를 하나씩 기울여 그린' 것처럼 보인다. 기운 간판은 True를 쓴다."""
    tgt = None
    if persp:
        tgt = (tuple(left), tuple(right)); Hm = ((left[1] - left[0]) + (right[1] - right[0])) / 2
        yc = (left[0] + left[1] + right[0] + right[1]) / 4
        left = right = (yc - Hm / 2, yc + Hm / 2)
    rng = np.random.default_rng(seed)
    f = ImageFont.truetype(font, 400) if isinstance(font, str) else font
    S = f.size
    glyphs = []                                               # (mask, advance) 또는 None(띄어쓰기)
    for ch in text:
        if ch == " ": glyphs.append(None); continue
        L = Image.new("L", (S * 2, S * 2), 0); ImageDraw.Draw(L).text((S // 2, S // 2), ch, font=f, fill=255)
        a = np.array(L); ys, xs = np.nonzero(a)
        glyphs.append((a[:, xs.min():xs.max() + 1], ys.min(), ys.max()))
    y_top = min(g[1] for g in glyphs if g); y_bot = max(g[2] for g in glyphs if g); ref_h = y_bot - y_top + 1
    glyphs = [None if g is None else g[0][y_top:y_bot + 1] for g in glyphs]   # 모든 글자를 같은 줄 높이로 자른다
    m = int((ow + 6) * ss)
    pad = (ow + 2)
    X0, X1 = x0 + pad, x1 - pad
    hL, hR = left[1] - left[0] - 2 * pad, right[1] - right[0] - 2 * pad
    def h_at(x): return hL + (hR - hL) * (x - X0) / max(1, X1 - X0)
    def mid_at(x): return ((left[0] + left[1]) + ((right[0] + right[1]) - (left[0] + left[1])) * (x - X0) / max(1, X1 - X0)) / 2
    def layout(k):
        x = float(X0); out = []
        for g in glyphs:
            h = h_at(x) * k
            if g is None: x += gap * h; continue
            s = h / ref_h; w = g.shape[1] * s
            s2 = h_at(x + w / 2) * k / ref_h; w = g.shape[1] * s2          # 글자 가운데의 높이로 다시
            out.append((x, s2)); x += w + track * h
        return out, x - track * h_at(x) * k
    lo, hi = .2, 1.0
    for _ in range(18):
        k = (lo + hi) / 2
        if layout(k)[1] <= X1: lo = k
        else: hi = k
    pos, xe = layout(lo)
    shift = {"c": (X1 - xe) / 2, "l": 0, "r": X1 - xe}[align]
    W, H = page.size
    bx0, bx1 = int(max(0, x0 - 20)), int(min(W, x1 + 20)); ylo = min(left[0], right[0], *(v[0] for v in (tgt or ()))); yhi = max(left[1], right[1], *(v[1] for v in (tgt or ())))
    by0, by1 = int(max(0, ylo - 20)), int(min(H, yhi + 20))
    cw, chh = (bx1 - bx0) * ss, (by1 - by0) * ss
    M = np.zeros((chh, cw), np.float32)
    it = iter(pos)
    for g in glyphs:
        if g is None: continue
        x, s = next(it); x += shift
        js = 1 + hand * rng.uniform(-.05, .05); rot = hand * rng.uniform(-3.0, 3.0); dy = hand * rng.uniform(-.03, .03)
        gh, gw = g.shape; s_ = s * js * ss
        nh, nw = max(2, int(round(gh * s_))), max(2, int(round(gw * s_)))
        gi = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
        ex = int(abs(slant) * nh) + int(nh * .12) + 4
        gi = cv2.copyMakeBorder(gi, ex, ex, ex, ex, cv2.BORDER_CONSTANT, value=0)
        hh, ww = gi.shape; c = (ww / 2, hh / 2)
        A = cv2.getRotationMatrix2D(c, rot, 1.0)
        Sh = np.array([[1, -slant, slant * hh / 2], [0, 1, 0]], np.float32)   # 위쪽이 오른쪽으로
        gi = cv2.warpAffine(cv2.warpAffine(gi, Sh, (ww, hh), flags=cv2.INTER_LINEAR), A, (ww, hh), flags=cv2.INTER_LINEAR)
        cx = x + gw * s / 2; cy = mid_at(cx) + dy * h_at(cx)
        px, py = int(round((cx - bx0) * ss - ww / 2)), int(round((cy - by0) * ss - hh / 2))
        ya, yb, xa, xb = max(0, py), min(chh, py + hh), max(0, px), min(cw, px + ww)
        if ya < yb and xa < xb:
            M[ya:yb, xa:xb] = np.maximum(M[ya:yb, xa:xb], gi[ya - py:yb - py, xa - px:xb - px])
    if round_ > 0:                                            # 흐린 뒤 다시 자르면 모서리가 붓글씨처럼 둥글어진다
        M = cv2.GaussianBlur(M, (0, 0), round_ * ss); M = np.clip((M - 127.5) * 4 / max(1, round_ * ss) * 3 + 127.5, 0, 255)
    if hand > 0:                                              # 윤곽 흔들림
        amp = hand * .75 * ss; yy, xx = np.mgrid[0:chh, 0:cw].astype(np.float32)
        M = cv2.remap(M, xx + amp * _noise(M.shape, 20 * ss, rng), yy + amp * _noise(M.shape, 20 * ss, rng), cv2.INTER_LINEAR)
    core = M > 127
    rgb = np.zeros((chh, cw, 3), np.float32); alpha = M / 255.0
    fa, fb = (fill, fill) if isinstance(fill[0], (int, float, np.integer)) else fill
    yy, xx = np.mgrid[0:chh, 0:cw].astype(np.float32); xr = xx / ss + bx0; yr = yy / ss + by0
    tx = np.clip((xr - x0) / max(1, x1 - x0), 0, 1)
    ty = np.clip((yr - (left[0] + (right[0] - left[0]) * tx)) / np.maximum(1, (left[1] - left[0]) + ((right[1] - right[0]) - (left[1] - left[0])) * tx), 0, 1)
    ty = np.clip((ty - .15) / .7, 0, 1)[..., None]
    rgb[:] = np.array(fa, np.float32) * (1 - ty) + np.array(fb, np.float32) * ty
    if outline is not None and ow > 0:
        dt = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
        wv = ow * ss * (1 + .22 * hand * _noise(M.shape, 22 * ss, rng))
        oa = np.clip(wv - dt + .5, 0, 1); oa[core] = 0
        oa = np.maximum(oa, 0)
        tot = np.maximum(alpha, oa)
        rgb = rgb * alpha[..., None] + np.array(outline, np.float32) * (1 - alpha[..., None])
        alpha = tot
    lay = np.dstack([rgb, alpha * 255]).astype(np.float32)
    if tgt:                                                   # 평평한 틀 -> 기운 사각형(세로변은 그대로 세로)
        def P(x, y): return [(x - bx0) * ss, (y - by0) * ss]
        src = np.float32([P(x0, left[0]), P(x1, right[0]), P(x1, right[1]), P(x0, left[1])])
        dst = np.float32([P(x0, tgt[0][0]), P(x1, tgt[1][0]), P(x1, tgt[1][1]), P(x0, tgt[0][1])])
        lay = cv2.warpPerspective(lay, cv2.getPerspectiveTransform(src, dst), (cw, chh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        lay[..., 3] = cv2.warpPerspective(alpha * 255, cv2.getPerspectiveTransform(src, dst), (cw, chh), flags=cv2.INTER_CUBIC)
    lay = cv2.resize(lay, (bx1 - bx0, by1 - by0), interpolation=cv2.INTER_AREA)
    a = lay[..., 3:] / 255.0; col = lay[..., :3]
    if soft > 0:
        a = cv2.GaussianBlur(a, (0, 0), soft)[..., None]; col = cv2.GaussianBlur(col, (0, 0), soft * .8)
    if grain > 0:
        col = col + cv2.GaussianBlur(rng.normal(0, grain, col.shape[:2]).astype(np.float32), (0, 0), .8)[..., None] * 1.2   # 흐린 입자(JPEG 결)
    base = np.asarray(page).astype(np.float32)
    reg = base[by0:by1, bx0:bx1]
    base[by0:by1, bx0:bx1] = reg * (1 - a) + np.clip(col, 0, 255) * a
    page.paste(Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)))
    ys, xs = np.nonzero(a[..., 0] > .5)
    return (bx0 + int(xs.min()), by0 + int(ys.min()), bx0 + int(xs.max()), by0 + int(ys.max())) if len(ys) else None


def soften(page, box, sigma, grain=0.0, seed=0):
    """이미 그린 반듯한 글자(인쇄체 제목·크레디트)의 가장자리를 원작만큼 무르게 한다. box=(x0,y0,x1,y1)"""
    a = np.asarray(page).astype(np.float32); x0, y0, x1, y1 = box
    r = cv2.GaussianBlur(a[y0:y1, x0:x1], (0, 0), sigma)
    if grain > 0: r += np.random.default_rng(seed).normal(0, grain, r.shape[:2] + (1,)).astype(np.float32)
    a[y0:y1, x0:x1] = r
    page.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)))
