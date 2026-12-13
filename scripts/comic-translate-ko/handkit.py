"""손작업(hand_<p>.py)용 공용 도우미. 좌표는 모두 출력 좌표(_up4.png px), o = 원본 RGB 배열, cur = 지금 결과 배열, im = RGBA PIL.

  import handkit as hk     (hand_template.py처럼 sys.path에 scripts 폴더를 넣은 뒤)

찾기:   comps(o, box)        어두운 연결 덩어리와 bbox — 좌표를 눈대중 대신 숫자로 뽑는다
        small_in / dark_in   작은 덩어리(글자)만 고른다. 큰 덩어리(인물·테두리)는 빠진다
지우기: 흰 바탕이면 cur[grow(mask,5)] = 255,  망점 위면 tone_rect / tone_fill(같은 망점의 다른 자리를 격자 맞춰 복사, LaMa보다 깨끗)
        checklist            체크리스트 상자: 글자만 지우고 체크 표시 마스크를 돌려준다
그리기: text / ltext / vtext(세로로 쌓기) / ttext(자간 좁히기, Gaegu) / vdots(… 없는 글꼴의 세로 말줄임표)
        screen_text          위는 검정, 아래로 갈수록 망점으로 옅어지는 붓 효과음
        white_erase(o, cur, rects)  흰 바탕 손글씨 한 번에(가장자리 안 닿는 덩어리 + 옅은 잔상 lift). 기본값 thr 720
        tone_text_mask + tone_band  망점 위 큰 글자(흰 테두리 포함)를 50px 띠별로 같은 망점에서 복사
        restore_marks        렌더러가 풍선 안 떨림 표시까지 지웠을 때 원본에서 되살림
머리말: o, cur, CHK, ORIG, PNG, K = setup()   끝: save(im, PNG)   글꼴: sysfont("Arita4.0_SB.otf", 30)
확인:   check(o, PNG, CHK, i, box)  원본|결과 나란히 시트
겐지로(works/kenjiro) 31쪽 작업에서 모았다(2026-11-16). 사용 예: works/kenjiro/hand_*.py
그라데이션·사진 바탕(2026-11-17, 단편 03쪽):
        color_text_mask(o, box, cond)  글자색 조건 + 가장자리 덩어리 제외(머리카락·테두리가 빠진다)
        outline_width(o, txt)          흰 테두리 두께 -> 마스크를 그만큼 넓힌다
        soft_fill(cur, box, mask, protect)  TELEA 인페인트 + 흐림. LaMa·erase_surface가 남긴 '글자 모양 흰 얼룩'이 안 생긴다
        track_line / redraw_line       글자 테두리에 가려 끊긴 풍선 테두리선을 따라가 다시 긋는다
        sparkle_mask / glow_text       흰 심 + 색 빛번짐 효과음(キラ -> 반짝) 지우기·그리기
그림 위 색 손글씨 + 흰 번짐(2026-11-18, TS 일러스트 08·16. 예: examples/ts-illust-08-16/):
        glow_hole(o, txt, protect)     번짐 두께를 밝기 곡선으로 재서(glow_width) 지울 마스크를 만든다. 두께를 어림하지 않는다
        restore_lines(cur, o, box, where)  LaMa가 흐린 먹선을 원본에서 되살림. 채도 낮은 것만(분홍 글자 유령 방지)
        oval_bubble(cur, o, box, hole, allow, fit_exclude)  타원 풍선 안 곡면 다시 칠하기 + 가려 있던 테두리 잇기
        ink_text(cur, items, font, fill, halo, grain)  여러 줄 한 번에, 흰 번짐·크레용 결, 없는 글리프 처리
        fit_size(lines, font, limit, smax)  줄별 폭 한도 안의 가장 큰 크기
컬러 일러스트 위 색 글자 + 두꺼운 흰 테두리(스티커형 효과음, 2026-11-21. 예: examples/pastel-sfx/hand_example.py):
        find_halo_text(o)              자리·글자색을 찾아 찍는다(검출기는 9곳 중 2곳만 잡았다). fontpick --ink 값도 함께
        halo_sfx(o, cur, items, font)  지우기(흰 테두리 두께 자동 측정, 항목마다 0.25배 LaMa, 경계 띠 재복원, 흰 얼룩 메우기) + 그리기
        halo_width / fill_surface_blobs / halo_draw / stripe_fill(문틀·기둥 세로 줄무늬를 단면으로 다시 채움)
"""
import os, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import lettering as _ban  # noqa: F401  싫어하는 글꼴(Jua)을 PIL에서도 대체 글꼴로 바꾼다
FONTS = os.path.expanduser("~/.cache/comic-translate-ko/fonts")
def comps(o, box, thr=300, close=5, minarea=150):
    x0,y0,x1,y1 = box; a = o[y0:y1,x0:x1].astype(int); m = (a.sum(2) < thr).astype(np.uint8)
    if close: m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close,close),np.uint8))
    n,l,st,_ = cv2.connectedComponentsWithStats(m)
    return [(l==i, [st[i,0]+x0, st[i,1]+y0, st[i,2], st[i,3], st[i,4]]) for i in range(1,n) if st[i,4] >= minarea], (x0,y0,x1,y1)
def full(o, box, sub):
    m = np.zeros(o.shape[:2], bool); x0,y0,x1,y1 = box; m[y0:y1,x0:x1] = sub; return m
def dark(o, box, thr=300):
    x0,y0,x1,y1 = box; a = o[y0:y1,x0:x1].astype(int); return full(o, box, a.sum(2) < thr)
def grow(m, px): return cv2.dilate(m.astype(np.uint8), np.ones((px,px),np.uint8)) > 0
def font(name, size):
    """파일 이름·절대경로 또는 글씨 종류 이름(font_presets.json: '얇은손글씨', 'thick_hand', '굵은손글씨:alt')."""
    return ImageFont.truetype(_ban.find_font(name).partition("@")[0], size)
def text(im, s, c, f, fill=(0,0,0), stroke=0, sfill=(255,255,255), rot=0):
    """c = 가운데. rot 반시계 도."""
    bb = f.getbbox(s, stroke_width=stroke); w, h = bb[2]-bb[0], bb[3]-bb[1]; pad = 10
    lay = Image.new("RGBA", (w+2*pad, h+2*pad), (0,0,0,0)); d = ImageDraw.Draw(lay)
    d.text((pad-bb[0], pad-bb[1]), s, font=f, fill=fill, stroke_width=stroke, stroke_fill=sfill)
    if rot: lay = lay.rotate(rot, expand=True, resample=Image.BICUBIC)
    im.alpha_composite(lay, (int(c[0]-lay.width/2), int(c[1]-lay.height/2)))
def vtext(im, s, cx, y0, f, step, **kw):
    for i, ch in enumerate(s): text(im, ch, (cx, y0 + step*i + step/2), f, **kw)
def check(o, PNG, CHK, i, box, pad=40):
    x0,y0,x1,y1 = max(0,box[0]-pad), max(0,box[1]-pad), box[2]+pad, box[3]+pad
    a = Image.fromarray(o[y0:y1,x0:x1]); b = Image.open(PNG).convert("RGB").crop((x0,y0,x1,y1))
    s = Image.new("RGB", (a.width*2+6, a.height), "red"); s.paste(a,(0,0)); s.paste(b,(a.width+6,0)); s.save(f"{CHK}{i}.png")
def small_in(o, panel, regions, thr=450, maxwh=90, minarea=3):
    """panel 안 어두운 덩어리 중 작은 것(글자)만, bbox가 regions 중 하나에 들어가면 고른다."""
    x0,y0,x1,y1 = panel; a = o[y0:y1,x0:x1].astype(int); m = (a.sum(2) < thr).astype(np.uint8)
    n,l,st,_ = cv2.connectedComponentsWithStats(m); out = np.zeros(o.shape[:2], bool)
    for i in range(1,n):
        bx,by,bw,bh,ar = st[i]; bx+=x0; by+=y0
        if ar < minarea or bw > maxwh or bh > maxwh: continue
        for rx0,ry0,rx1,ry1 in regions:
            if bx >= rx0 and by >= ry0 and bx+bw <= rx1 and by+bh <= ry1:
                out[y0:y1,x0:x1] |= (l==i); break
    return out
def screen_text(im, s, c, f, top=0.35, low=0.35, period=5, rot=0, seed=0):
    """위는 검정, 아래로 갈수록 망점으로 옅어지는 글자(먹 테두리 유지)."""
    bb = f.getbbox(s); w,h = bb[2]-bb[0], bb[3]-bb[1]; pad = 12
    L = Image.new("L", (w+2*pad, h+2*pad), 0); ImageDraw.Draw(L).text((pad-bb[0], pad-bb[1]), s, font=f, fill=255)
    if rot: L = L.rotate(rot, expand=True, resample=Image.BICUBIC)
    m = np.array(L) > 127; H,W = m.shape
    ys = np.nonzero(m.any(1))[0]; ya, yb = ys.min(), ys.max()
    t = np.clip((np.arange(H)[:,None] - ya) / max(1, yb-ya), 0, 1) * np.ones((1,W))
    cov = np.where(t < top, 1.0, 1.0 - (1.0-low) * (t-top)/(1-top))
    yy, xx = np.mgrid[0:H,0:W]
    u = ((xx + yy) % period) - period/2; v = ((xx - yy) % period) - period/2
    dist = np.sqrt(u*u + v*v) / (period/1.41)
    ink = dist < np.sqrt(cov) * 0.8 + (cov >= 0.98)
    edge = m & ~(cv2.erode(m.astype(np.uint8), np.ones((5,5),np.uint8)) > 0)
    paint = m & (ink | edge)
    rgba = np.zeros((H,W,4), np.uint8); rgba[...,3] = np.where(paint, 255, np.where(m, 255, 0))
    rgba[...,:3] = np.where(paint[...,None], 0, 255)
    lay = Image.fromarray(rgba, "RGBA")
    im.alpha_composite(lay, (int(c[0]-W/2), int(c[1]-H/2)))
def ltext(im, s, x, cy, f, fill=(0,0,0), stroke=0, sfill=(255,255,255)):
    """왼쪽 끝 x, 세로 가운데 cy (글꼴 기준선 높이로 맞춤)."""
    asc, desc = f.getmetrics(); d = ImageDraw.Draw(im)
    d.text((x, cy - (asc+desc)/2 + desc*0.3), s, font=f, fill=fill, stroke_width=stroke, stroke_fill=sfill)
def checklist(o, cur, box, xcut, ycut, thr=300):
    """체크리스트 상자: 글자 덩어리(=xcut 오른쪽 또는 ycut 위)는 흰색으로, 체크 표시 마스크를 돌려준다."""
    x0,y0,x1,y1 = box; a = o[y0:y1,x0:x1].astype(int); m = (a.sum(2) < thr).astype(np.uint8)
    n,l,st,_ = cv2.connectedComponentsWithStats(m)
    txt = np.zeros(o.shape[:2], bool); keep = np.zeros(o.shape[:2], bool)
    for i in range(1,n):
        bx,by = st[i,0]+x0, st[i,1]+y0
        if st[i,4] > 20000: continue
        if st[i,2] > 150: txt[y0:y1,x0:x1] |= (l==i); continue
        if st[i,4] > 3000: continue
        if by+st[i,3] > ycut and bx < xcut: keep[y0:y1,x0:x1] |= (l==i)
        else: txt[y0:y1,x0:x1] |= (l==i)
    return txt, keep

def ttext(im, s, c, f, k=0.62, **kw):
    """글자 사이를 좁혀 쓰는 한 줄(가운데 c). 공백은 반 칸."""
    sz = f.size; adv = [sz*k*(0.5 if ch == " " else 1) for ch in s]; w = sum(adv); x = c[0] - w/2
    for ch, a in zip(s, adv):
        if ch != " ": text(im, ch, (x + a/2, c[1]), f, **kw)
        x += a
def tone_fill(cur, mask, search=60, ring=10, avoid=None):
    """망점 위 글자 자리를 같은 그림의 다른 자리(평행 이동)로 메운다. 덩어리마다 테두리 오차가 가장 작은 이동을 고른다."""
    cur = cur.copy(); H, W = mask.shape
    av = grow(mask if avoid is None else (mask | avoid), 5)
    n, l, st, _ = cv2.connectedComponentsWithStats(grow(mask, 9).astype(np.uint8))
    g = cur.astype(np.float32).mean(2)
    for i in range(1, n):
        R = (l == i) & grow(mask, 3)
        bx, by, bw, bh, _ = st[i]; p = ring + 2
        x0, y0, x1, y1 = max(0,bx-p), max(0,by-p), min(W,bx+bw+p), min(H,by+bh+p)
        Rc = R[y0:y1, x0:x1]; ringm = grow(Rc, 2*ring) & ~grow(Rc, 2) & ~av[y0:y1, x0:x1]
        tgt = g[y0:y1, x0:x1]; best = None
        for dy in range(-search, search+1):
            for dx in range(-search, search+1):
                if abs(dx) + abs(dy) < 8: continue
                sx0, sy0 = x0+dx, y0+dy
                if sx0 < 0 or sy0 < 0 or sx0+(x1-x0) > W or sy0+(y1-y0) > H: continue
                if av[sy0:sy0+(y1-y0), sx0:sx0+(x1-x0)][Rc].any(): continue
                e = np.abs(g[sy0:sy0+(y1-y0), sx0:sx0+(x1-x0)][ringm] - tgt[ringm]).mean()
                if best is None or e < best[0]: best = (e, dx, dy)
        if best is None: continue
        _, dx, dy = best
        src = cur[y0+dy:y1+dy, x0+dx:x1+dx]
        cur[y0:y1, x0:x1][Rc] = src[Rc]
    return cur
def line_mask(shape, segs, w):
    m = np.zeros(shape, np.uint8)
    for (a, b) in segs: cv2.line(m, tuple(map(int,a)), tuple(map(int,b)), 255, int(w), lineType=cv2.LINE_AA)
    return m > 0
def dark_in(o, rect, thr=450, maxwh=90, minarea=4):
    """rect 안 어두운 덩어리 중 bw,bh <= maxwh 인 것(rect로 잘라서 본다)."""
    x0,y0,x1,y1 = rect; a = o[y0:y1,x0:x1].astype(int); m = (a.sum(2) < thr).astype(np.uint8)
    n,l,st,_ = cv2.connectedComponentsWithStats(m); out = np.zeros(o.shape[:2], bool)
    for i in range(1,n):
        bx,by,bw,bh,ar = st[i]
        if ar < minarea or bw > maxwh or bh > maxwh: continue
        out[y0:y1,x0:x1] |= (l==i)
    return out
def tone_rect(cur, rect, mask, search=120, ring=8):
    """망점 rect 전체를 같은 망점의 다른 자리에서 격자를 맞춰 가져와 mask 부분만 덮는다."""
    x0,y0,x1,y1 = rect; H,W = mask.shape; g = cur.astype(np.float32).mean(2)
    X0,Y0,X1,Y1 = max(0,x0-ring),max(0,y0-ring),min(W,x1+ring),min(H,y1+ring)
    rm = np.ones((Y1-Y0,X1-X0),bool); rm[y0-Y0:y1-Y0, x0-X0:x1-X0] = False
    rm &= ~grow(mask,5)[Y0:Y1,X0:X1]
    tgt = g[Y0:Y1,X0:X1]; best=None
    gm = grow(mask, 9); mfull = grow(mask,4)[Y0:Y1,X0:X1]; rm &= ~grow(mask,12)[Y0:Y1,X0:X1]; rm |= (grow(mask,14) & ~grow(mask,6))[Y0:Y1,X0:X1]
    for dy in range(-search,search+1):
        for dx in range(-search,search+1):
            sy0,sx0 = Y0+dy, X0+dx
            if sx0<0 or sy0<0 or sx0+(X1-X0)>W or sy0+(Y1-Y0)>H: continue
            if gm[sy0:sy0+(Y1-Y0), sx0:sx0+(X1-X0)][mfull].any(): continue
            src = g[sy0:sy0+(Y1-Y0), sx0:sx0+(X1-X0)]
            e = np.abs(src[rm]-tgt[rm]).mean()
            if best is None or e<best[0]: best=(e,dx,dy)
    _,dx,dy = best; out = cur.copy(); mm = mask[y0:y1,x0:x1]
    out[y0:y1,x0:x1][mm] = cur[y0+dy:y1+dy, x0+dx:x1+dx][mm]
    print("tone_rect", rect, best)
    return out

def vdots(im, cx, y0, n=3, gap=12, r=3, fill=(0,0,0), stroke=0, sfill=(255,255,255)):
    """세로 말줄임표(글꼴에 … 가 없을 때)."""
    d = ImageDraw.Draw(im)
    for i in range(n):
        y = y0 + i*gap
        if stroke: d.ellipse([cx-r-stroke, y-r-stroke, cx+r+stroke, y+r+stroke], fill=sfill)
        d.ellipse([cx-r, y-r, cx+r, y+r], fill=fill)

# ---------- 겐지로 2편 01~05쪽에서 보탬(2026-11-16): 한 번에 맞게 지우기 ----------
def setup():
    """hand_<p>.py 머리말을 한 줄로: o, cur, CHK, ORIG, PNG, K = hk.setup()  (sys.argv를 읽는다)"""
    import sys
    ORIG, PNG, K = sys.argv[1], sys.argv[2], float(sys.argv[3])
    o = np.array(Image.open(ORIG).convert("RGB")); cur = np.array(Image.open(PNG).convert("RGB"))
    return o, cur, os.path.splitext(PNG)[0] + "_hand_chk", ORIG, PNG, K

def save(im_or_arr, PNG):
    (im_or_arr if isinstance(im_or_arr, Image.Image) else Image.fromarray(im_or_arr)).convert("RGB").save(PNG)

def inside(o, rect, thr=720, maxwh=10000, minarea=2):
    """rect 안 어두운 덩어리 중 rect 가장자리에 닿지 않는 것(=글자). 지나가는 선·인물은 가장자리에 닿아 빠진다.
    thr 720: 450이면 jpeg 회색 테두리가 남아 옅은 잔상이 보였다."""
    x0,y0,x1,y1 = rect; a = o[y0:y1,x0:x1].astype(int); m = (a.sum(2) < thr).astype(np.uint8)
    n,l,st,_ = cv2.connectedComponentsWithStats(m); out = np.zeros(o.shape[:2], bool); W,H = x1-x0, y1-y0
    for i in range(1,n):
        bx,by,bw,bh,ar = st[i]
        if ar < minarea or bw > maxwh or bh > maxwh: continue
        if bx == 0 or by == 0 or bx+bw >= W or by+bh >= H: continue
        out[y0:y1,x0:x1] |= (l==i)
    return out

def lift(cur, rects, lo=212):
    """흰 바탕 rect 안의 옅은 회색(원문 jpeg 잔상, 245~252)을 흰색으로. 망점(검은 점)은 건드리지 않는다."""
    cur = cur.copy()
    for x0,y0,x1,y1 in rects:
        s = cur[y0:y1,x0:x1]; s[s.min(2) > lo] = 255
    return cur

def white_erase(o, cur, rects, maxwh=10000, px=4):
    """흰 바탕 손글씨 지우기 한 번에: inside -> 넓혀 흰색 -> lift. rects = [(x0,y0,x1,y1), ...]"""
    m = np.zeros(o.shape[:2], bool)
    for r in rects: m |= inside(o, r, maxwh=maxwh)
    cur = cur.copy(); cur[grow(m, px)] = 255
    return lift(cur, rects)

def tone_band(cur, rect, mask, avoid, search=150, ring=8):
    """tone_rect와 같되, 가져올 자리에 avoid(남은 글자 전체)가 없어야 한다. 큰 글자 덩어리는 50px 띠로 나눠 부른다:
       for yy in range(y0, y1, 50): band = mask & 띠;  cur = tone_band(cur, (x0,yy,x1,yy+50), band, mask)"""
    x0,y0,x1,y1 = rect; H,W = mask.shape; g = cur.astype(np.float32).mean(2)
    X0,Y0,X1,Y1 = max(0,x0-ring),max(0,y0-ring),min(W,x1+ring),min(H,y1+ring)
    rm = (grow(mask,14) & ~grow(mask,6))[Y0:Y1,X0:X1]
    tgt = g[Y0:Y1,X0:X1]; best=None; av = grow(avoid, 9); mf = grow(mask,4)[Y0:Y1,X0:X1]
    for dy in range(-search,search+1):
        for dx in range(-search,search+1):
            sy0,sx0 = Y0+dy, X0+dx
            if sx0<0 or sy0<0 or sx0+(X1-X0)>W or sy0+(Y1-Y0)>H: continue
            if av[sy0:sy0+(Y1-Y0), sx0:sx0+(X1-X0)][mf].any(): continue
            e = np.abs(g[sy0:sy0+(Y1-Y0), sx0:sx0+(X1-X0)][rm]-tgt[rm]).mean()
            if best is None or e<best[0]: best=(e,dx,dy)
    if best is None: print("tone_band: 옮길 자리 없음", rect); return cur
    _,dx,dy = best; out = cur.copy(); mm = mask[y0:y1,x0:x1]
    out[y0:y1,x0:x1][mm] = cur[y0+dy:y1+dy, x0+dx:x1+dx][mm]
    print("tone_band", rect, best); return out

def tone_text_mask(o, rect, thr=300, minarea=25, halo=13):
    """망점 위 글자: 망점 점보다 큰 덩어리 + 글자 둘레 흰 테두리(halo)까지. 말줄임표 점은 따로 rect로 더한다."""
    x0,y0,x1,y1 = rect; mm = (o[y0:y1,x0:x1].astype(int).sum(2) < thr).astype(np.uint8)
    n,l,st,_ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mm, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8)))
    m = np.zeros(o.shape[:2], bool)
    for i in range(1,n):
        if st[i,4] >= minarea: m[y0:y1,x0:x1] |= (l==i)
    m = grow(m, halo); out = np.zeros_like(m); out[y0:y1,x0:x1] = m[y0:y1,x0:x1]; return out

def restore_marks(o, cur, rect, keep_out, amin=8, amax=200, maxwh=30):
    """렌더러가 풍선 안의 작은 장식(떨림 표시 등)까지 지웠을 때 원본에서 되살린다. keep_out = 글자 자리 (x0,y0,x1,y1)."""
    x0,y0,x1,y1 = rect; mm = (o[y0:y1,x0:x1].astype(int).sum(2) < 450).astype(np.uint8)
    n,l,st,_ = cv2.connectedComponentsWithStats(mm); cur = cur.copy()
    for i in range(1,n):
        x,y,w,h,ar = st[i]; cx, cy = x0+x+w/2, y0+y+h/2
        if amin <= ar <= amax and w < maxwh and h < maxwh and not (keep_out[0] < cx < keep_out[2] and keep_out[1] < cy < keep_out[3]):
            s = np.zeros(o.shape[:2], bool); s[y0:y1,x0:x1] = (l==i); cur[s] = np.minimum(cur[s], o[s])
    return cur

def sysfont(name, size):
    """사용자·윈도우 글꼴 폴더까지 찾아 연다(Arita4.0_SB.otf 등)."""
    for p in [os.path.join(os.environ.get("LOCALAPPDATA",""), "Microsoft/Windows/Fonts", name), os.path.join("C:/Windows/Fonts", name), os.path.join(FONTS, name), os.path.join(FONTS, "nanum-hand", name)]:
        if os.path.exists(p): return ImageFont.truetype(p, size)
    raise SystemExit("글꼴 없음: " + name)

def hdots(im, x, y, n=3, gap=14, r=3, fill=(0,0,0)):
    """가로 말줄임표(글꼴에 … 가 없을 때)."""
    d = ImageDraw.Draw(im)
    for i in range(n): d.ellipse([x+i*gap-r, y-r, x+i*gap+r, y+r], fill=fill)

# ---- 그라데이션·사진 바탕 위 색 글자 + 흰 테두리 (03 생각 풍선, 2026-11-17) --------------------------------------------
# 시행착오: LaMa와 erase_surface(3차 곡면)는 흰 테두리 둘레를 흰색으로 채워 글자 모양 얼룩을 남겼다. 보호 문턱을 sum<620으로 두면
# 파란 바탕(sum≈560)까지 '보호'돼 원본으로 되돌아가 글자 모양 구멍이 생겼다. 통한 것: 글자색으로 마스크 → 흰 테두리 두께만큼 넓힘
# → 어두운 선(sum<400)만 보호 → cv2.inpaint(TELEA)에 보호선도 미지수로 넣어 선 색이 번지지 않게 → 흐림 섞기 → 보호선 되돌림 → 끊긴 테두리선 다시 긋기.
def color_text_mask(o, box, cond, maxarea=5000):
    """box 안에서 cond(R,G,B)->bool 인 덩어리 중 box 가장자리에 닿지 않는 것(글자). 머리카락·테두리처럼 큰 것·가장자리 것은 빠진다.
    예: cond=lambda R,G,B: ((R+G+B) < 500) & (R-B > 10) & (R-G > 22)   (갈색 손글씨). 글자색 거리(dist<55)만 쓰면 아래쪽 글자가 빠졌다."""
    x0,y0,x1,y1 = box; c = o[y0:y1,x0:x1].astype(int)
    t = cond(c[...,0], c[...,1], c[...,2]).astype(np.uint8)
    n,l,st,_ = cv2.connectedComponentsWithStats(t); H,W = t.shape; m = np.zeros((H,W), bool)
    # 상자 변이 이미지 끝과 겹치면 그 변은 '가장자리'로 치지 않는다: 이미지 위 끝에 닿은 장식 ◎가 남았다(16, 2026-11-18).
    # 반대로 상자 안쪽 변에 닿은 글자는 빠지니 상자는 글자보다 넉넉히 잡는다(08 「て」가 x1=1420 변에 닿아 남았다).
    IH, IW = o.shape[:2]; L0, T0, R0, B0 = x0 == 0, y0 == 0, x1 >= IW, y1 >= IH
    for i in range(1,n):
        bx,by,bw,bh,ar = st[i]
        if 30 <= ar <= maxarea and (bx > 0 or L0) and (by > 0 or T0) and (bx+bw < W or R0) and (by+bh < H or B0): m |= l == i
    return full(o, box, m)

def outline_width(o, txt, white=690, maxpx=40):
    """글자(txt 마스크) 둘레 흰 테두리 두께(px). 지울 마스크는 txt를 2*두께+여유 만큼 넓혀야 흰 잔상이 안 남는다."""
    s = o.astype(int).sum(2) > white; prev = txt.copy()
    for k in range(1, maxpx):
        g = grow(txt, 2*k+1); ring = g & ~prev; prev = g
        if ring.sum() and (s & ring).mean() < .5: return k
    return maxpx

def soft_fill(cur, box, mask, protect=None, radius=25, blur=6):
    """그라데이션·흐린 사진 바탕 지우기: TELEA 인페인트 + 흐림 섞기. protect(머리카락·선)는 미지수로 넣어 색이 번지지 않게 하고 끝에 원본(cur)대로 둔다."""
    x0,y0,x1,y1 = box; sub = cur[y0:y1,x0:x1].copy(); m = mask[y0:y1,x0:x1]
    unk = m | (grow(protect[y0:y1,x0:x1], 3) if protect is not None else False)
    f = cv2.inpaint(cv2.cvtColor(sub, cv2.COLOR_RGB2BGR), unk.astype(np.uint8)*255, radius, cv2.INPAINT_TELEA)
    f = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (0,0), blur)
    a = cv2.GaussianBlur(m.astype(np.float32), (0,0), 2)[...,None]
    out = cur.copy(); out[y0:y1,x0:x1] = (sub*(1-a) + f*a).astype(np.uint8)
    if protect is not None: out[protect] = cur[protect]
    return out

def track_line(o, x, ys, thr=330, half=20):
    """어두운 선(풍선 테두리)을 줄마다 따라가며 (y, x) 점을 모은다. 글자 테두리에 가려 끊긴 곳은 점이 없다 -> 양쪽 끝에서 따로 따라가 합친다."""
    pts = []
    for y in ys:
        xi = int(round(x)); seg = o[y, xi-half:xi+half+1].astype(int)
        idx = np.where((seg.sum(1) < thr) & (seg[:,0]-seg[:,2] < 25))[0]
        if len(idx):
            xs = idx + xi - half; c0 = xs[np.argmin(abs(xs - x))]; x = float(xs[abs(xs-c0) < 6].mean()); pts.append((y, x))
    return pts

def redraw_line(cur, o, pts, width=4.5, smooth=13):
    """track_line 점들로 선을 이어 다시 긋는다(색은 원본 선의 중앙값, 2배 그려 줄여 안티에일리어스)."""
    pts = sorted(pts); Y = np.array([p[0] for p in pts], float); X = np.array([p[1] for p in pts])
    yy = np.arange(int(Y[0]), int(Y[-1])+1); xx = np.interp(yy, Y, X)
    xx = np.convolve(np.pad(xx, smooth//2, mode="edge"), np.ones(smooth)/smooth, "valid")
    col = np.median(o[Y.astype(int), X.round().astype(int)], 0)
    Lm = Image.new("L", (o.shape[1]*2, o.shape[0]*2), 0)
    ImageDraw.Draw(Lm).line([(float(a)*2, float(b)*2) for a,b in zip(xx, yy)], fill=255, width=int(width*2))
    al = np.array(Lm.resize((o.shape[1], o.shape[0]), Image.LANCZOS)).astype(np.float32)[...,None]/255
    return (cur*(1-al) + col*al).astype(np.uint8)

def glow_text(im, s, c, f, fill=(255,255,255), edge=(236,120,222), glow=(240,110,225), ew=4, gw=12, blur=9, rot=0):
    """반짝이·빛나는 효과음(흰 글자 + 색 외곽선 + 색 빛번짐). c=가운데(출력 좌표). 03 キラ->반짝(2026-11-17)."""
    from PIL import ImageFilter
    sz = f.size; L_ = Image.new("RGBA", (int(f.getlength(s))+sz*2, sz*3), (0,0,0,0)); cx, cy = L_.width/2, L_.height/2
    ImageDraw.Draw(L_).text((cx,cy), s, font=f, anchor="mm", fill=glow+(255,), stroke_width=gw, stroke_fill=glow+(255,))
    G = L_.filter(ImageFilter.GaussianBlur(blur)); T = Image.new("RGBA", L_.size, (0,0,0,0))
    ImageDraw.Draw(T).text((cx,cy), s, font=f, anchor="mm", fill=fill+(255,), stroke_width=ew, stroke_fill=edge+(255,))
    G.alpha_composite(T); G = G.rotate(rot, resample=Image.BICUBIC, expand=True) if rot else G
    im.paste(G, (int(c[0]-G.width/2), int(c[1]-G.height/2)), G)

def sparkle_mask(o, box, grow_px=17):
    """흰 심 + 분홍 빛번짐 글자(キラ)의 마스크. LaMa로 지운다. draw sel color는 빛번짐을 남겼다."""
    x0,y0,x1,y1 = box; c = o[y0:y1,x0:x1].astype(int)
    pk = ((c[...,0] > 190) & (c[...,2] > 170) & (c[...,0]-c[...,1] > 30)) | (c.sum(2) > 735)
    return full(o, box, grow(pk, grow_px))


# ---- 그림 위 색 손글씨 + 흰 번짐 (2026-11-18 TS 일러스트 08·16에서 모음. 예: examples/ts-illust-08-16/) ----------------
def glow_hole(o, txt, margin=8, white=700, protect=None, maxpx=90, far=True):
    """색 글자(txt, 전체 크기 bool) + 둘레 흰 번짐을 통째로 지울 마스크와 번짐 두께(px)를 돌려준다.
    번짐 두께는 outline_width로 잰다. 눈대중 금지: 08 'んっ'을 14px로 넓혔다가 약 50px 번짐이 흰 글자 모양으로 그대로 남았다(사용자 지적).
    두께보다 멀리 퍼진 흰 번짐(크레용 외침의 흐린 번짐)은 txt에서 2배 거리 안의 흰 픽셀로 더 잡는다(far=False면 끈다). protect(먹선 등)는 뺀다.
    빽빽한 글자가 풍선 안을 거의 다 덮으면 LaMa에 문맥이 없어 풍선을 검게 칠한다(09, 2026-11-18: margin=20, 마스크 240만 px).
    자동 판별은 못 했다(채움 비율 09 75% / 문제없던 11 64~69%) -> 결과를 보고 grow(txt, 2*k+1) & ~grow(먹선, 3)으로 줄여 다시."""
    ys, xs = np.nonzero(txt)
    if not len(ys):
        return txt.copy(), 0
    p = 2 * maxpx + 10; H, W = txt.shape
    y0, y1, x0, x1 = max(0, ys.min() - p), min(H, ys.max() + p), max(0, xs.min() - p), min(W, xs.max() + p)
    t = txt[y0:y1, x0:x1]; oc = o[y0:y1, x0:x1]
    k = glow_width(oc, t, white=white, maxpx=maxpx)
    e = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    h = cv2.dilate(t.astype(np.uint8), e(k + margin)) > 0
    if far:
        h |= (cv2.dilate(t.astype(np.uint8), e(2 * k + margin)) > 0) & (oc.astype(int).sum(2) > white)
    out = np.zeros(txt.shape, bool); out[y0:y1, x0:x1] = h
    if protect is not None:
        out &= ~protect
    print(f"[glow_hole] 흰 번짐 두께 {k}px, 지울 마스크 {int(out.sum())}px" + ("  [warn] 번짐을 못 찾았다(white 문턱을 낮추거나 grow로 직접)" if k == 0 else ""))
    return out, k


def glow_width(o, txt, white=700, maxpx=90, verbose=False):
    """글자 둘레 흰 번짐 두께(px). 거리별 고리의 평균 밝기 곡선에서, 번짐의 가장 밝은 곳을 지나 '번짐 밝기와 먼 바탕 밝기의 중간'
    아래로 떨어지는 거리. 흰 비율로 재면 ① 글자 바로 옆이 안티에일리어스 띠라 1px(outline_width) ② 바탕이 밝은 풍선 안에서는
    끝없이 흰색이라 최대값이 나왔다(08, 2026-11-18). 크레용 결의 구멍은 닫아서 잰다. 번짐이 바탕과 구분되지 않으면 0."""
    t = cv2.morphologyEx(txt.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    d = cv2.distanceTransform((t == 0).astype(np.uint8), cv2.DIST_L2, 5)
    br = o.astype(np.float32).sum(2)
    di = np.minimum(np.ceil(d).astype(int), maxpx + 30)
    cnt = np.bincount(di.ravel(), minlength=maxpx + 31); tot = np.bincount(di.ravel(), br.ravel(), minlength=maxpx + 31)
    prof = tot / np.maximum(cnt, 1)
    lo = min(40, maxpx); kpk = 1 + int(np.argmax(prof[1:lo + 1])); peak = prof[kpk]
    bg = float(np.median(prof[maxpx + 10:maxpx + 31])) if cnt[maxpx + 10:].sum() else float(prof[maxpx])
    if verbose:
        print("[glow_width] 밝기", " ".join(f"{k}:{prof[k]:.0f}" for k in range(1, maxpx + 1, 6)), f"바탕 {bg:.0f}")
    if peak < white * .95 or peak - bg < 12:
        return 0
    mid = (peak + bg) / 2
    for k in range(kpk, maxpx + 1):
        if prof[k] < mid:
            return k
    return maxpx


def restore_lines(cur, o, box, where, dark=560, sat=95):
    """LaMa가 흐리거나 지운 먹선(풍선 가시 테두리 등)을 원본에서 되살린다. where(전체 크기 bool, 보통 grow(hole, 6)) 안에서만.
    어둡기만으로 고르면 안 된다: 분홍 글자(250,105,157)도 합이 512라 '어둡다'로 잡혀 지운 원문이 유령처럼 되살아났다(08).
    채도(max-min)가 낮은 것만, 어둡기·채도에 따라 부드럽게 섞는다."""
    x0, y0, x1, y1 = box
    oc = o[y0:y1, x0:x1].astype(np.float32); sm = oc.sum(2); st = oc.max(2) - oc.min(2)
    w = (np.clip((dark - sm) / 260, 0, 1) * np.clip((sat - st) / 30, 0, 1) * where[y0:y1, x0:x1])[..., None]
    out = cur.copy()
    out[y0:y1, x0:x1] = (cur[y0:y1, x0:x1] * (1 - w) + oc * w + .5).astype(np.uint8)
    return out


def oval_bubble(cur, o, box, hole, allow=None, fit_exclude=None, dark=360, label="bubble"):
    """타원 말풍선 안 글자를 hole로 지운 뒤(LaMa 다음에 부른다):
      ① 풍선 안쪽 전체(LaMa로 채운 곳 포함)에 2차 곡면을 맞춰 hole 자리를 그 곡면으로 바꾼다. LaMa만 쓰면 흰→살구 그라데이션
         풍선에 옅은 흰 얼룩이 남았고(08 응!), 지운 곳 밖 표본만으로 3차 곡면을 맞추면 표본이 없는 위쪽이 보라색으로 튀었다.
      ② 원문 번짐에 가려 원래부터 끊겨 있던 테두리를 맞춘 타원으로 잇는다. 실제 테두리에서 2.5배 두께 넘게 떨어진(=비어 있는)
         타원 구간과 그 양 끝만 긋는다. 타원 전체를 그으면 실제 테두리 옆에 이중선이 생겼다.
    box: 풍선을 감싸는 출력 좌표 (x0,y0,x1,y1). 꼬리는 fit_exclude=[(x0,y0,x1,y1),...](타원 맞출 때 뺌), 잇기는 allow=(x0,y0,x1,y1) 안으로만.
    잇기를 제한하지 않으면 꼬리 입구까지 막아 검은 덩어리가 생겼다(08)."""
    x0, y0, x1, y1 = box
    dk = (o[y0:y1, x0:x1].astype(int).sum(2) < dark).astype(np.uint8)
    ys, xs = np.nonzero(dk); sel = np.ones(len(xs), bool)
    for ex in (fit_exclude or []):
        sel &= ~((xs + x0 >= ex[0]) & (xs + x0 < ex[2]) & (ys + y0 >= ex[1]) & (ys + y0 < ex[3]))
    if sel.sum() < 20:
        print(f"[oval_bubble] {label}: 테두리 점이 부족해 건너뜀"); return cur
    el = cv2.fitEllipse(np.stack([xs[sel], ys[sel]], 1).astype(np.float32))
    dt = cv2.distanceTransform(dk, cv2.DIST_L2, 5); th = max(6, int(2 * np.percentile(dt[dt > 0], 90)))
    fm = np.zeros(dk.shape, np.uint8); cv2.ellipse(fm, el, 1, -1)
    inner = (cv2.erode(fm, np.ones((th + 9, th + 9), np.uint8)) > 0) & ~(cv2.dilate(dk, np.ones((13, 13), np.uint8)) > 0)
    hb = hole[y0:y1, x0:x1]; hin = hb & inner
    out = cur.copy()
    if hin.any():
        c = cur[y0:y1, x0:x1].astype(np.float64); h, w = dk.shape
        yy, xx = np.nonzero(inner); step = max(1, len(yy) // 40000); yy, xx = yy[::step], xx[::step]
        F2 = lambda Y, X: np.stack([np.ones_like(X, float), X / w, Y / h, (X / w) ** 2, X * Y / (w * h), (Y / h) ** 2], 1)
        my, mx = np.nonzero(hin); A = F2(yy, xx); M = F2(my, mx)
        sub = out[y0:y1, x0:x1].astype(np.float64)
        al = cv2.GaussianBlur(hin.astype(np.float32), (0, 0), 3)[my, mx]
        for ch in range(3):
            co = np.linalg.lstsq(A, c[yy, xx, ch], rcond=None)[0]
            sub[my, mx, ch] = sub[my, mx, ch] * (1 - al) + (M @ co) * al
        out[y0:y1, x0:x1] = np.clip(sub + .5, 0, 255).astype(np.uint8)
    ring = np.zeros(dk.shape, np.uint8); cv2.ellipse(ring, el, 255, th + 2, cv2.LINE_AA)
    ok = np.zeros(dk.shape, bool)
    if allow is None:
        ok[:] = True
    else:
        ok[max(0, allow[1] - y0):max(0, allow[3] - y0), max(0, allow[0] - x0):max(0, allow[2] - x0)] = True
    ddk = cv2.distanceTransform((dk == 0).astype(np.uint8), cv2.DIST_L2, 5)
    miss = (ring > 0) & (ddk > 2.5 * th) & ok
    reach = cv2.dilate(miss.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6 * th + 1,) * 2)) > 0
    gap = (ring > 0) & reach & ~(cv2.dilate(dk, np.ones((3, 3), np.uint8)) > 0) & ok
    a = cv2.GaussianBlur(ring.astype(np.float32) / 255 * gap, (0, 0), 1.2)[..., None]
    col = np.median(o[y0:y1, x0:x1][dk > 0], 0)
    out[y0:y1, x0:x1] = (out[y0:y1, x0:x1] * (1 - a) + col * a + .5).astype(np.uint8)
    print(f"[oval_bubble] {label}: 테두리 {th}px, 비어 있던 곳 {int(miss.sum())}px, 이은 곳 {int(gap.sum())}px")
    return out


def ink_text(cur, items, font, fill, halo=0, halo_soft=0, halo_col=(255, 255, 255), grain=0.0, grain_wl=3, seed=0, anchor="mm"):
    """손글씨 메모·크레용 외침을 그린다. items=[(문자열, (x, y), 크기), ...](출력 좌표). 줄을 한 번에 그려 흰 번짐이 앞 줄 글자를 덮지 않는다.
    halo: 흰 번짐 반지름(px), grain: 크레용·연필 결(0~1). 글꼴에 없는 '…'·'—'는 같은 글꼴의 '...'·'ㅡ'로 바꾸고(lettering.normalize),
    그래도 없는 글자는 [warn]으로 알린다: PIL로 직접 그리면 바른정신의 '……'가 □□로 나왔다(16)."""
    import lettering as L
    path = L.find_font(font)
    a = np.zeros(cur.shape[:2], np.float32)
    for s, xy, size in items:
        s = L.normalize(s, path)
        miss = L.missing(s, path)
        if miss:
            print(f"[warn] {os.path.basename(path)}에 없는 글자 {''.join(miss)} -> 문구를 바꾸거나 다른 글꼴로")
        Lm = Image.new("L", (cur.shape[1], cur.shape[0]), 0)
        ImageDraw.Draw(Lm).text(xy, s, font=ImageFont.truetype(path.partition("@")[0], int(size)), fill=255, anchor=anchor)
        a = np.maximum(a, np.array(Lm).astype(np.float32) / 255)
    out = cur.astype(np.float32)
    if halo:
        h = cv2.dilate((a > .3).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo + 1,) * 2)).astype(np.float32)
        h = (cv2.GaussianBlur(h, (0, 0), halo_soft) if halo_soft else h)[..., None]
        out = out * (1 - h) + np.array(halo_col, np.float32) * h
    if grain:
        n = cv2.GaussianBlur(np.random.default_rng(seed).standard_normal(a.shape).astype(np.float32), (0, 0), grain_wl)
        a = np.clip(a * (1 - grain * .6 * np.clip(n / (n.std() + 1e-6), 0, None)), 0, 1)
    a = a[..., None]
    return np.clip(out * (1 - a) + np.array(fill, np.float32) * a + .5, 0, 255).astype(np.uint8)


def fit_size(items_text, font, limit, smax, smin=20):
    """줄마다 폭 한도(limit: 숫자 하나 또는 줄별 목록, 출력 px) 안에 드는 가장 큰 크기. 줄별 한도로 손가락·그림을 피한다(16)."""
    import lettering as L
    path = L.find_font(font).partition("@")[0]
    lims = limit if isinstance(limit, (list, tuple)) else [limit] * len(items_text)
    s = smax
    while s > smin and any(ImageFont.truetype(path, s).getlength(L.normalize(t, path)) > l for t, l in zip(items_text, lims)):
        s -= 2
    return s


# ---- 말풍선 안쪽 다시 칠하기 (2026-11-18 TS 일러스트 03·05) -----------------------------------------
def _bubble_rim(o, box, dkthr=360):
    """box 안 가장 큰 먹선 덩어리(말풍선 테두리)의 라벨 마스크와 bbox. box는 풍선 전체(꼬리 포함)보다 넉넉히."""
    x0, y0, x1, y1 = box
    dk = (o[y0:y1, x0:x1].astype(int).sum(2) < dkthr).astype(np.uint8)
    n, l, st, _ = cv2.connectedComponentsWithStats(dk)
    i = 1 + int(np.argmax(st[1:, 4]))
    return dk, (l == i).astype(np.uint8), st[i][:4].tolist()

def bubble_hull(o, box, grow=0, dkthr=360):
    """말풍선 테두리의 볼록 껍질(전체 크기 bool). grow(px)만큼 넓힌다."""
    x0, y0, x1, y1 = box
    dk, rim, _ = _bubble_rim(o, box, dkthr)
    f = np.zeros_like(rim); cv2.fillConvexPoly(f, cv2.convexHull(cv2.findNonZero(rim)), 1)
    if grow: f = cv2.dilate(f, np.ones((grow, grow), np.uint8))
    out = np.zeros(o.shape[:2], bool); out[y0:y1, x0:x1] = f > 0
    return out

def bubble_interior(o, box, seed, dkthr=360):
    """글자가 테두리를 끊고 지나가는 말풍선의 안쪽(전체 크기 bool). seed는 풍선 안 한 점(출력 좌표).
    시드 채우기만 쓰면 글자·번짐이 끊은 테두리 틈으로 바깥까지 샜고(03 두 풍선, 05 분홍 풍선), 테두리를 81px로 닫아 윤곽을
    채워도 틈이 더 넓어 실패했다 -> 테두리의 볼록 껍질 안에서만 시드 채우기를 한다(먹선 5px 둘레 제외)."""
    x0, y0, x1, y1 = box
    dk, rim, bb = _bubble_rim(o, box, dkthr)
    f = np.zeros_like(rim); cv2.fillConvexPoly(f, cv2.convexHull(cv2.findNonZero(rim)), 1)
    free = ((f > 0) & ~(cv2.dilate(dk, np.ones((5, 5), np.uint8)) > 0)).astype(np.uint8)
    _, ll = cv2.connectedComponents(free); m = ll == ll[seed[1] - y0, seed[0] - x0]
    print(f"[bubble_interior] {box} 테두리 bbox {bb} 안쪽 {int(m.sum())}px")
    hit = [m[0].any(), m[-1].any(), m[:, 0].any(), m[:, -1].any()]
    if sum(hit) >= 3 or m.mean() > .8:
        # 09(2026-11-18): 원문 글자가 테두리를 여러 군데 끊은 구름 풍선 -> 볼록 껍질이 엉뚱한 먹선을 잡고 안쪽이 상자 전체로 샜다
        print("  [warn] 안쪽이 상자 변 3개 이상에 닿는다(샘). 끊긴 구름 풍선이면 이 함수 대신 글자 둘레만 지운다(grow(글자, 2*번짐)+LaMa)")
    out = np.zeros(o.shape[:2], bool); out[y0:y1, x0:x1] = m
    return out

def whiten(cur, mask, shrink=4, col=(255, 255, 255), blur=1.2):
    """mask(보통 bubble_interior)를 shrink px 줄여 col로 칠한다(가장자리 살짝 흐림). 흰 말풍선 안 글자·번짐을 통째로 지울 때.
    oval_bubble 뒤에 안쪽이 회색 곡면으로 칠해지면(03 「못 해」) shrink=10으로 한 번 더 부른다."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * shrink + 1,) * 2)
    m = cv2.erode(mask.astype(np.uint8), k) > 0
    a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), blur)[..., None]
    return (cur * (1 - a) + np.array(col, np.float32) * a + .5).astype(np.uint8)


def arrow(cur, p0, p1, col, th=12, head=.35):
    """손글씨 메모의 화살표(↗↘ 등)를 선으로 그린다: p0->p1 + 끝 두 갈래(출력 좌표). Gaegu·딸에게 엄마가 등 손글씨 글꼴에 화살표가 없다(10·11, 2026-11-18)."""
    cur = cur.copy(); p0 = np.array(p0, float); p1 = np.array(p1, float); v = p0 - p1; L = np.hypot(*v); v /= L
    cv2.line(cur, tuple(map(int, p0)), tuple(map(int, p1)), col, th, cv2.LINE_AA)
    for a in (.5, -.5):
        c, s_ = np.cos(a), np.sin(a); w = np.array([v[0] * c - v[1] * s_, v[0] * s_ + v[1] * c]) * L * head
        cv2.line(cur, tuple(map(int, p1)), tuple(map(int, p1 + w)), col, th, cv2.LINE_AA)
    return cur


def flux(cur, mask, maxres=1024, steps=8, pad=160):
    """FLUX.2-klein 확산 인페인트(flux_inpaint.py)를 전용 가상환경에서 돌려 mask(bool 또는 0/255) 자리를 채운다.
    잘하는 것(2026-11-18 비교): 글자에 끊긴 말풍선 테두리(구름·가시)를 다시 이어 그림, 풍선을 거의 다 덮는 큰 구멍.
    단색 바탕의 '유령 글자'(지운 글자 모양대로 색이 살짝 달라짐)는 둘레 고리 색 맞추기(flux_inpaint.color_match, 기본 켬)로 없앴다.
    시드 0 고정이라 같은 입력은 같은 결과. 남은 약점: 망점 그림에서 없던 것(머리 묶음, 말풍선 꼬리)을 지어낼 수 있다 -> 결과를 꼭 본다. 모델 올리는 데 시간이 걸리니 한 쪽에서 여러 번 부르지 말고 마스크를 합쳐 한 번에."""
    import os, subprocess, tempfile
    py = os.path.join(os.path.expanduser("~"), ".cache", "comic-translate-ko", "flux-venv", "Scripts", "python.exe")
    if not os.path.exists(py):
        raise SystemExit(f"[flux] 가상환경이 없다: {py} (references/hand-fixes.md 2026-11-18 flux 참고)")
    m = (np.asarray(mask) > 0).astype(np.uint8) * 255
    d = tempfile.mkdtemp(prefix="ctk_flux_")
    ip, mp, op = (os.path.join(d, n) for n in ("i.png", "m.png", "o.png"))
    Image.fromarray(cur).save(ip); Image.fromarray(m).save(mp)
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([py, os.path.join(here, "flux_inpaint.py"), ip, mp, op, "--maxres", str(maxres), "--steps", str(steps), "--pad", str(pad)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode or not os.path.exists(op):
        raise SystemExit("[flux] 실패: " + r.stderr[-2000:])
    out = np.array(Image.open(op).convert("RGB"))
    import shutil; shutil.rmtree(d, ignore_errors=True)
    return out


def flux_groups(cur, mask, gap=31, maxres=1024, steps=8, pad=160):
    """mask를 떨어진 덩어리(gap px 안이면 한 덩어리)로 나눠 덩어리마다 따로 FLUX로 채운다. 모델은 한 번만 올린다(flux_inpaint --batch).
    hk.flux는 마스크 전체를 감싸는 상자 하나를 maxres로 줄여 칠해, 쪽 전체에 흩어진 마스크를 넘기면 해상도가 크게 떨어진다(2026-11-19 우마무스메 1쪽)."""
    import os, subprocess, tempfile, shutil
    py = os.path.join(os.path.expanduser("~"), ".cache", "comic-translate-ko", "flux-venv", "Scripts", "python.exe")
    if not os.path.exists(py):
        raise SystemExit(f"[flux] 가상환경이 없다: {py} (references/hand-fixes.md 2026-11-18 flux 참고)")
    m = (np.asarray(mask) > 0).astype(np.uint8)
    n, lab = cv2.connectedComponents(cv2.dilate(m, np.ones((gap, gap), np.uint8)))
    d = tempfile.mkdtemp(prefix="ctk_fluxg_"); ip = os.path.join(d, "i.png")
    Image.fromarray(cur).save(ip); jobs = []
    for i in range(1, n):
        mi = ((lab == i) & (m > 0)).astype(np.uint8) * 255
        if not mi.any():
            continue
        mp, op = os.path.join(d, f"m{i}.png"), os.path.join(d, f"o{i}.png")
        Image.fromarray(mi).save(mp); jobs.append((mp, op, mi > 0))
    if not jobs:
        shutil.rmtree(d, ignore_errors=True); return cur.copy()
    bp = os.path.join(d, "jobs.tsv")
    open(bp, "w", encoding="utf-8").write("\n".join(f"{ip}\t{mp}\t{op}" for mp, op, _ in jobs))
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([py, os.path.join(here, "flux_inpaint.py"), "--batch", bp, "--maxres", str(maxres), "--steps", str(steps), "--pad", str(pad)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = cur.copy()
    for mp, op, sel in jobs:
        if r.returncode or not os.path.exists(op):
            shutil.rmtree(d, ignore_errors=True)
            raise SystemExit("[flux] 실패: " + r.stderr[-2000:])
        out[sel] = np.array(Image.open(op).convert("RGB"))[sel]
    shutil.rmtree(d, ignore_errors=True)
    return out



# ---- 컬러 일러스트 위 '색 글자 + 두꺼운 흰 테두리' 효과음(스티커형) ------------------------------------------
# 2026-11-21 편의점 점원 1장(효과음 7곳)에서 시행착오를 거쳐 굳힌 순서. 예: examples/pastel-sfx/hand_example.py
#   1) find_halo_text 로 자리·색을 찾는다(검출기는 이런 효과음을 거의 못 잡는다. 9곳 중 2곳)
#   2) halo_sfx 한 번으로 지우고 그린다. 안에서 지키는 것:
#      - 글자 둘레 12px 안의 어두운 픽셀은 먹선 보호에서 뺀다: 획 가장자리의 짙은 테두리가 남아 '글자 윤곽 유령'이 됐다
#      - LaMa는 효과음마다 줄여서(scale 0.25) 부른다. 원래 크기(1.0)로 부르면 흰 테두리 자리를 흰 덩어리로 채웠고,
#        쪽 전체를 한 번에 부르면 자동으로 많이 줄어(약 0.2배) 대체로 괜찮았지만 멀리 떨어진 자리끼리 해상도를 나눠 썼다.
#        0.25배에서 녹색 벽·문틀 세로줄·셔츠 선이 가장 잘 이어졌다(2026-11-21 비교 1.0/0.4/0.25)
#      - FLUX는 쓰지 않는다: 흰 테두리와 원문 획(ガチャ)까지 다시 지어냈다
#      - 그래도 남은 밝은 얼룩은 가장 가까운 둘레 색으로 메운다(fill_surface_blobs). TELEA는 두 면 색을 섞어 회색 덩어리를 남겼다
#      - 흰 테두리 두께는 고르지 않으니(탁점 둘레가 더 두꺼움) 글자에 이어진 흰 면을 따라 더 지운다("extra")

def find_halo_text(o, min_chroma=30, white=228, ring=14, white_frac=.4, gap=80, min_area=300, max_area=60000, verbose=True):
    """흰 테두리를 두른 색 글자 덩어리를 찾아 효과음 단위로 묶는다 -> [{"box": (x0,y0,x1,y1), "color": (r,g,b), "px": n}].
    채도 있는 덩어리 중 둘레(ring px)의 white_frac 이상이 흰색인 것만 남긴다(빨간 셔츠·피부·눈은 둘레가 희지 않아 빠진다)."""
    a = o.astype(int); chroma = a.max(2) - a.min(2)
    cand = ((chroma >= min_chroma) & (a.max(2) < 240) & (a.sum(2) > 200)).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand)
    H, W = cand.shape; keep = np.zeros((H, W), bool); wh = a.min(2) > white
    for i in range(1, n):
        x, y, w, h, ar = st[i]
        if ar < min_area or ar > max_area:
            continue
        x0, y0, x1, y1 = max(0, x - ring - 2), max(0, y - ring - 2), min(W, x + w + ring + 2), min(H, y + h + ring + 2)
        c = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        rg = (cv2.dilate(c, np.ones((2 * ring + 1,) * 2, np.uint8)) > 0) & ~(cv2.dilate(c, np.ones((7, 7), np.uint8)) > 0)
        if rg.any() and wh[y0:y1, x0:x1][rg].mean() >= white_frac:
            keep[y0:y1, x0:x1] |= c > 0
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(cv2.dilate(keep.astype(np.uint8), np.ones((gap, gap), np.uint8)))
    out = []
    for i in range(1, n2):
        m = keep & (lab2 == i)
        if m.sum() < min_area * 2:
            continue
        ys, xs = np.nonzero(m)
        col = tuple(int(v) for v in np.median(o[m], 0))
        out.append({"box": (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), "color": col, "px": int(m.sum())})
    out.sort(key=lambda d: (d["box"][1] // 400, d["box"][0]))
    if verbose:
        for d in out:
            x0, y0, x1, y1 = d["box"]
            print(f"[halo_text] box=({x0},{y0},{x1},{y1}) color={d['color']} px={d['px']}  "
                  f"작업좌표 {x0 // 2} {y0 // 2} {(x1 - x0) // 2} {(y1 - y0) // 2}  fontpick --ink {','.join(map(str, d['color']))}")
    return out


def halo_width(o, txt, white=228, maxpx=120, frac=.5):
    """글자(txt) 둘레를 1px 고리로 넓혀 가며 흰 픽셀 비율이 frac 아래로 떨어지는 거리 = 흰 테두리 두께(px).
    옆에 흰 말풍선이 붙어 있어도 고리 일부만 희므로 크게 부풀지 않는다."""
    ys, xs = np.nonzero(txt)
    if not len(ys):
        return 0
    p = maxpx + 4; H, W = txt.shape
    y0, y1, x0, x1 = max(0, ys.min() - p), min(H, ys.max() + p), max(0, xs.min() - p), min(W, xs.max() + p)
    d = cv2.distanceTransform((~txt[y0:y1, x0:x1]).astype(np.uint8), cv2.DIST_L2, 5)
    wh = o[y0:y1, x0:x1].astype(int).min(2) > white
    for r in range(3, maxpx):
        ringm = (d > r - 1) & (d <= r)
        if ringm.sum() and wh[ringm].mean() < frac:
            return r
    return maxpx


def fill_surface_blobs(cur, holes, white=200, ring=15, diff=60):
    # white: 둘레 중앙값의 최솟값 채널이 white-25를 넘으면(흰 둘레) 건너뛴다
    """지운 자리(holes)마다 둘레가 희지 않은데 LaMa가 밝게(흰·옅은 분홍) 칠한 픽셀을 가장 가까운 둘레 픽셀 색으로 바꾼다 -> (cur, 바꾼 px).
    두 면(녹색 벽|회색 판)에 걸친 자리도 면마다 제 색으로 메워진다. 어두운 쪽(LaMa가 이은 먹선)은 건드리지 않는다."""
    out = cur.copy(); n, lab, st, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8)); H, W = holes.shape; tot = 0
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        x0, y0, x1, y1 = max(0, x - ring - 2), max(0, y - ring - 2), min(W, x + w + ring + 2), min(H, y + h + ring + 2)
        comp = lab[y0:y1, x0:x1] == i
        c = out[y0:y1, x0:x1].astype(int)
        # 둘레에서 먹선(합<200)은 뺀다: 넣으면 머리카락 위 밝은 픽셀을 먹선 색으로 칠해 회색 반점이 생겼다
        rg = (cv2.dilate(comp.astype(np.uint8), np.ones((2 * ring + 1,) * 2, np.uint8)) > 0) & ~holes[y0:y1, x0:x1] & (c.sum(2) >= 200)
        if not rg.any() or np.median(c[rg].min(1)) > white - 25:
            continue                                   # 둘레가 흰 곳(풍선 안 등)은 그대로
        _, lbl = cv2.distanceTransformWithLabels((~rg).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        ry, rx = np.nonzero(rg); idx = np.zeros(lbl.max() + 1, int)
        idx[lbl[ry, rx]] = np.arange(len(ry))
        near = c[ry[idx[lbl]], rx[idx[lbl]]]           # 각 픽셀의 가장 가까운 둘레 색
        # 거의 흰 픽셀만(LaMa가 흰 테두리 자리를 흰 덩어리로 채운 것). 옅은 회색까지 넓히면 머리카락 하이라이트를 지웠다
        bad = comp & (c.min(2) > white) & ((c - near).sum(2) > diff)
        bad = (cv2.dilate(bad.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & comp & (c.sum(2) > near.sum(2))
        sub = out[y0:y1, x0:x1]; sub[bad] = near[bad].astype(np.uint8); tot += int(bad.sum())
    return out, tot


def halo_sfx(o, cur, items, font, lama=None, margin=30, rim=12, dark=170, halo=None, draw_halo=.9, halo_soft=1.5, verbose=True, draw=True, lama_scale=.25):
    """흰 테두리 색 효과음을 지우고 한글로 다시 그린다 -> (cur, holes, info).
    items: [{"name", "box": (x0,y0,x1,y1), "color": (r,g,b), "lines": [(글자, (x,y), 크기), ...],
             "tol": 60(글자색 거리), "cond": (R,G,B)->bool(있으면 tol 대신), "keep": [(x0,y0,x1,y1), ...](남길 원문: 점 등),
             "margin": 이 항목만 다른 여유, "lama_scale": 이 항목만 다른 복원 배율, "extra": 글자에 이어진 흰 면을 더 지울 거리(기본 20), "font", "fill"}]
    draw=False면 지우기만 하고, 사이에 다른 복원(stripe_fill 등)을 한 뒤 halo_draw(cur, items, font, info)로 그린다.
    크기는 Gaegu-Bold 기준 원문 글자 높이(출력 px)의 약 1.3배. 결과는 check 시트로 원본과 꼭 대조한다."""
    if lama is None:
        from sfx_art import lama
    # 먹선 보호 기준: 실제 먹선은 합 80~130. 250으로 두면 짙은 녹색 벽(합 245)까지 먹선으로 보고 지울 자리를 조각냈다
    a = o.astype(int); R, G, B = a[..., 0], a[..., 1], a[..., 2]
    dk = cv2.dilate((a.sum(2) < dark).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    holes = np.zeros(o.shape[:2], bool); info = []; halos = []
    for it in items:
        x0, y0, x1, y1 = it["box"]; t = np.zeros(o.shape[:2], np.uint8)
        if it.get("cond") is not None:
            t[y0:y1, x0:x1] = it["cond"](R[y0:y1, x0:x1], G[y0:y1, x0:x1], B[y0:y1, x0:x1])
        else:
            t[y0:y1, x0:x1] = np.sqrt(((a[y0:y1, x0:x1] - np.array(it["color"])) ** 2).sum(2)) < it.get("tol", 60)
        t = cv2.morphologyEx(t, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        for kx0, ky0, kx1, ky1 in it.get("keep", []):
            t[ky0:ky1, kx0:kx1] = 0
        n, lab, st, _ = cv2.connectedComponentsWithStats(t); txt = np.zeros(o.shape[:2], bool)
        for i in range(1, n):
            if st[i][4] >= 150 and min(st[i][2], st[i][3]) >= 15:   # 문틀 같은 가는 조각 제외
                txt |= lab == i
        hw = halo if halo else halo_width(o, txt)
        mg = it.get("margin", margin)
        hole = cv2.dilate(txt.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (hw + mg) + 1,) * 2)) > 0
        # 흰 테두리 두께는 고르지 않다(탁점 둘레가 더 두꺼웠다): 글자에 이어진 흰 면은 extra px 더, 가장자리 섞인 색까지 7px 넓혀 지운다
        ex = it.get("extra", 20)
        reach = cv2.dilate(txt.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (hw + mg + ex) + 1,) * 2)) > 0
        wh = (a.min(2) > 200) & reach
        nl, ll = cv2.connectedComponents((wh | txt).astype(np.uint8))
        conn = np.isin(ll, np.unique(ll[txt])) & (ll > 0) & wh
        hole |= cv2.dilate(conn.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & reach
        prot = dk & ~(cv2.dilate(txt.astype(np.uint8), np.ones((2 * rim + 1,) * 2, np.uint8)) > 0)
        for kx0, ky0, kx1, ky1 in it.get("keep", []):     # 남길 원문 점은 지우지 않는다(그 둘레 흰 테두리는 지운다)
            hole[ky0:ky1, kx0:kx1] &= ~(np.sqrt(((a[ky0:ky1, kx0:kx1] - np.array(it["color"])) ** 2).sum(2)) < it.get("tol", 60) + 30)
        hole &= ~prot; holes |= hole; halos.append(hw); info.append({"px": int(txt.sum()), "halo": hw})
        cur = lama(cur, hole.astype(np.uint8) * 255, it.get("lama_scale", lama_scale))   # 항목마다, 줄여서
        if verbose:
            print(f"[halo_sfx] {it.get('name', '')} 글자 {int(txt.sum())}px, 흰 테두리 {hw}px")
    # 줄여서 복원한 판을 키워 붙이면 구멍 경계에 1~2px 실선(흰·검은 점선)이 남는다 -> 경계 띠(9px)만 원래 크기로 한 번 더 복원.
    # TELEA로 메우면 점선이 짙게 번졌다(2026-11-21)
    band = (cv2.dilate(holes.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~(cv2.erode(holes.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    cur = lama(cur, band.astype(np.uint8) * 255, 1.0)
    cur, nb = fill_surface_blobs(cur, holes)
    if verbose:
        print(f"[halo_sfx] LaMa 뒤 밝은 얼룩 {nb}px를 둘레 색으로 메움")
    if draw:
        cur = halo_draw(cur, items, font, info, draw_halo, halo_soft)
    return cur, holes, info


def halo_draw(cur, items, font, info, draw_halo=.9, halo_soft=1.5):
    """halo_sfx(draw=False) 뒤에 글자를 그린다. 흰 테두리는 원문에서 잰 두께(info[i]["halo"])의 draw_halo배."""
    for it, inf in zip(items, info):
        if it.get("lines"):
            cur = ink_text(cur, it["lines"], it.get("font", font), it.get("fill", it["color"]),
                           halo=it.get("draw_halo", int(round(inf["halo"] * draw_halo))), halo_soft=halo_soft)
    return cur


def stripe_fill(cur, o, zone, ref, axis="v"):
    """세로(axis="v") 또는 가로("h") 줄무늬 면(문틀·기둥·창살)에서 지운 자리(zone)를 ref 구간의 단면으로 다시 채운다.
    ref=(시작, 끝): 세로 줄무늬면 행 범위, 가로면 열 범위. 원본 o에서 중앙값 단면을 잰다.
    LaMa가 흰 테두리 밑의 문틀 세로줄을 끊고 꺾어 놓았을 때 썼다(2026-11-21 ガチャ). 단면이 바뀌는(원근) 면에는 쓰지 않는다."""
    out = cur.copy(); ys, xs = np.nonzero(zone)
    if axis == "v":
        prof = np.median(o[ref[0]:ref[1]], axis=0).astype(np.uint8); out[ys, xs] = prof[xs]
    else:
        prof = np.median(o[:, ref[0]:ref[1]], axis=1).astype(np.uint8); out[ys, xs] = prof[ys]
    return out


# ---- 오돌토돌한 마커 효과음(2026-12-01, 커비 2차창작 01쪽 ドォン!! -> 콰앙!!) ----
# 원문이 붓이 아니라 '굵기 고른 마커 획 + 둥근 끝 + 작은 혹이 촘촘한 가장자리 + 흰 테두리'일 때.
# 붓 글꼴(기랑해랑·동해독도)은 끝이 가늘어져 "붓 느낌이 전혀 안 난다"는 평을 받았다. 글꼴만으로는 이 질감이 안 나니 마스크를 가공한다.
# 고딕A1 Black(마커효과음)을 쓴다. 흑한산스·기랑해랑은 둥글리면 ㅇ 안쪽이 막혔고, 도현은 ㅏ 세로획이 아래로 안 나오는 모양이라 금지됐다.
# 원문이 이렇게 오돌토돌한 글씨일 때만 쓴다(손글씨·한자 전반에 쓰는 것이 아니다). 예: hk.marker_sfx(im, "콰", (455,1900), font("마커효과음", 290), rot=-6)
def glyph_mask(s, f, rot=0, pad=40):
    """글자 s의 잉크 마스크(bool). rot 반시계 도."""
    bb = f.getbbox(s); w, h = bb[2]-bb[0]+2*pad, bb[3]-bb[1]+2*pad
    lay = Image.new("L", (w, h), 0); ImageDraw.Draw(lay).text((pad-bb[0], pad-bb[1]), s, font=f, fill=255)
    if rot: lay = lay.rotate(rot, expand=True, resample=Image.BICUBIC)
    return np.asarray(lay) > 127
def lumpy_edge(m, r=(2, 4), step=2, inset=2, seed=1):
    """가장자리 픽셀 1/step개에 반지름 r 원을 찍어 작은 혹을 만든다(안쪽은 inset만큼 깎은 심)."""
    rng = np.random.default_rng(seed); u8 = m.astype(np.uint8)
    out = cv2.erode(u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*inset+1,)*2))
    ys, xs = np.nonzero(u8 - cv2.erode(u8, np.ones((3, 3), np.uint8)))
    for i in rng.permutation(len(ys))[: max(1, len(ys)//step)]:
        cv2.circle(out, (int(xs[i]), int(ys[i])), int(rng.integers(r[0], r[1]+1)), 1, -1, cv2.LINE_AA)
    return out > 0
def marker_mask(m, round_px=3, r=(2, 4), step=2, inset=2, seed=1, thr=.4):
    """모서리를 가우스 round_px로 둥글려(경계 thr) 마커 끝을 만든 뒤 lumpy_edge. 혹을 키우면(4~7, 성기게) 자갈처럼 보이고 글자 속이 막힌다.
    round_px 6·thr .5는 짧게 튀어나온 획(콰의 ㅏ 가로획·세로획 끝)을 깎아 글자가 뭉개졌다(사용자 지적 12-01) -> 3·.4."""
    return lumpy_edge(cv2.GaussianBlur(m.astype(np.float32), (0, 0), round_px) > thr, r, step, inset, seed)
def marker_paint(im, m, center, halo=10, fill=(0, 0, 0), hfill=(255, 255, 255)):
    """im(RGBA PIL)에 마스크 m을 center 가운데로 칠한다. 흰 테두리 halo(출력 px)는 혹을 따라 둥글게. halo=0이면 없음."""
    p = halo + 4; mm = np.pad(m, p).astype(np.uint8); H, W = mm.shape
    lay = np.zeros((H, W, 4), np.uint8); lay[..., :3] = hfill
    if halo:
        hm = cv2.GaussianBlur(cv2.dilate(mm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*halo+1,)*2)).astype(np.float32), (0, 0), 1.0)
        lay[..., 3] = (np.clip(hm, 0, 1) * 255).astype(np.uint8)
    a = np.clip(cv2.GaussianBlur(mm.astype(np.float32), (0, 0), 0.7), 0, 1)[..., None]
    lay[..., :3] = (lay[..., :3] * (1 - a) + np.array(fill) * a).astype(np.uint8)
    lay[..., 3] = np.maximum(lay[..., 3], (a[..., 0] * 255).astype(np.uint8))
    im.alpha_composite(Image.fromarray(lay, "RGBA"), (int(center[0] - W/2), int(center[1] - H/2)))
def marker_sfx(im, s, center, f, rot=0, halo=10, fill=(0, 0, 0), hfill=(255, 255, 255), round_px=3, r=(2, 4), step=2, inset=2, seed=1, thr=.4):
    """오돌토돌한 마커 효과음 한 줄: glyph_mask -> marker_mask -> marker_paint. 혹 크기는 원문을 3배 확대해 잰다(출력 좌표 반지름)."""
    marker_paint(im, marker_mask(glyph_mask(s, f, rot), round_px, r, step, inset, seed, thr), center, halo, fill, hfill)
