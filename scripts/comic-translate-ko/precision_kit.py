"""
precision_kit.py — 만화·일러스트 정밀 역식 표준 툴킷 (comic-translate-task-ko 전용)
위치: scripts/comic-translate-ko/precision_kit.py

주요 기능:
- lama_feather(): 넓은 마스킹 + 풀해상도 big-lama.pt + 경계 가우시안 페더 합성 (원본 훼손 0)
- clean_halo_sfx(): 흰 테두리(halo) 포함 효과음·어두운 톤 위 대사 자동 마스킹 + lama_feather 복원
- clean_bubble_contour(): 단색/컬러/톱니 말풍선 윤곽선 정밀 연결 성분 채우기 (돌출 사각형 0, 아이콘/얼굴 보호)
- clean_curve_edge_bubble(): 곡선 경계에 글자가 맞닿은 말풍선 상단 곡선 보존 지우기
- measure_bubble_centroid(): 거리변환(distanceTransform) 기반 꼬리 영향 없는 말풍선 시각적 정중앙 (cx, cy) 측정
- place_in_bubble(): 말풍선 정중앙 자동 배치 + 안전 여백(pad_px) 경계/캐릭터 침범 자동 회피·축소 식자
- measure_text_metrics(): 원문 텍스트의 정확한 bbox·중심·실제 글자 픽셀 높이(p75)·권장 Pillow 폰트 크기·원본 흰 테두리 두께(halo_px) 실측
- pick_font_safe(): 희귀 한글 음절(뀽 등)·특수기호 글리프 누락 자동 감지 및 완성형 폰트 폴백
- draw_csp_border_text(): 클립스튜디오식 바깥 테두리 + 닫힌 속공간(ㅇ·ㅁ·ㅂ·ㅎ) 흰색 채우기 + 1px AA + 원본 굵기 본문 합성 (배경 침범·획 깎임 0)
- draw_out_text(): 말풍선 바깥 대사·손글씨 식자 (stroke_w>0 시 자동으로 draw_csp_border_text 사용 + 선택 회전)
- draw_with_ruby(): 겹침 없는 읽히는 루비(단어[루비]) 식자
- draw_rich_lines(): 한 줄 내 단어별 멀티컬러·멀티크기 식자
- make_compare_grid(): Before/After 1:1 확대 검수 시트 생성
- clear_clean_cache(): 재렌더 전 오래된 *.trans.clean.json 캐시 자동 삭제
"""
import os
import re
import tempfile
import subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

FONTS_DIR = os.environ.get("COMIC_FONTS_DIR", os.path.expanduser("~/.cache/comic-translate-ko/fonts"))
INPAINT_PY = os.environ.get("COMIC_INPAINT_PY", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "cover-title-ko", "inpaint.py")))
FALLBACK_FONTS = ["GowunBatang-Bold.ttf", "NanumGothic-Bold.ttf", "NanumBarunpenB.ttf"]


def font_path(name):
    if os.path.isabs(name) and os.path.exists(name):
        return name
    p = os.path.join(FONTS_DIR, name)
    if os.path.exists(p):
        return p
    for fb in FALLBACK_FONTS:
        fp = os.path.join(FONTS_DIR, fb)
        if os.path.exists(fp):
            return fp
    raise FileNotFoundError(f"Font not found: {name}")


def _glyph_supported(fpath, text):
    """Pillow 렌더링으로 모든 한글/문자 글리프가 빈칸 없이 그려지는지 검사."""
    try:
        f = ImageFont.truetype(fpath, 28)
    except Exception:
        return False
    for ch in set(text):
        if ch.isspace() or ch in "\n\r\t":
            continue
        im = Image.new("L", (40, 40), 0)
        ImageDraw.Draw(im).text((4, 4), ch, font=f, fill=255)
        if np.array(im).max() < 20:
            return False
    return True


def pick_font_safe(name, text, size, fallback="GowunBatang-Bold.ttf"):
    """희귀 음절(뀽 등) 누락 시 완성형 폰트로 자동 폴백해 ImageFont 반환.
    파일명, 절대경로, FONT_ROLES 역할명('hand_rough' 등), ImageFont 객체 모두 허용한다."""
    if isinstance(name, ImageFont.FreeTypeFont):
        return name
    if isinstance(name, str) and "FONT_ROLES" in globals() and name in FONT_ROLES:
        return pick_role_font(name, text, size)
    p = font_path(name)
    if _glyph_supported(p, text):
        return ImageFont.truetype(p, int(size))
    fb = font_path(fallback)
    return ImageFont.truetype(fb, int(size))


def lama_feather(img_arr, mask_u8, scale=1.0, feather=9, tmp_dir=None, tag="patch"):
    """넓은 마스크 + 풀해상도 big-lama.pt 인페인팅 + 마스크 경계 페더 합성."""
    own_tmp = tmp_dir is None
    if own_tmp:
        tmp_dir = tempfile.mkdtemp(prefix="pk_lama_")
    else:
        os.makedirs(tmp_dir, exist_ok=True)
    inp_p = os.path.join(tmp_dir, f"{tag}_in.png")
    msk_p = os.path.join(tmp_dir, f"{tag}_msk.png")
    out_p = os.path.join(tmp_dir, f"{tag}_out.png")
    Image.fromarray(img_arr).save(inp_p)
    Image.fromarray(mask_u8).save(msk_p)
    subprocess.run(
        ["python", "-X", "utf8", "-I", INPAINT_PY, inp_p, msk_p, out_p, "--scale", str(scale)],
        check=True,
    )
    res = np.array(Image.open(out_p).convert("RGB"))
    if res.shape != img_arr.shape:
        res = cv2.resize(res, (img_arr.shape[1], img_arr.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    k = feather if feather % 2 == 1 else feather + 1
    alpha = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (k, k), 0)[:, :, None]
    out = (res.astype(np.float32) * alpha + img_arr.astype(np.float32) * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
    if own_tmp:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return out


def clean_halo_sfx(img_arr, box, mode="dark", dilate_px=45, scale=1.0, feather=7, tag="sfx", clip_box=None):
    """
    흰 테두리(halo)가 있는 효과음·어두운 톤 위 대사를 바깥 흰 테두리 전체까지 삼켜 LaMa 페더 복원(v2.3).
    dilate_px는 타원 커널 지름(기본 45 ≈ 반경 22px). clip_box 지정 시 해당 범위 밖(눈썹/말풍선/장음선)을 보호.
    box: (x1, y1, x2, y2), mode: 'dark' | 'pink' | 'box'
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    roi = img_arr[y1:y2, x1:x2]
    m = np.zeros(img_arr.shape[:2], dtype=np.uint8)
    if mode == "box":
        m[y1:y2, x1:x2] = 255
    elif mode == "pink":
        rg = roi[:, :, 0].astype(int) - roi[:, :, 1].astype(int)
        seed = ((rg > 45) & (roi[:, :, 0] > 165)).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        m[y1:y2, x1:x2] = cv2.dilate(seed, k)
    else:
        g = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        seed = (g < 110).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        m[y1:y2, x1:x2] = cv2.dilate(seed, k)
    if clip_box is not None:
        cx1, cy1, cx2, cy2 = [int(v) for v in clip_box]
        m[:cy1, :] = 0
        m[cy2:, :] = 0
        m[:, :cx1] = 0
        m[:, cx2:] = 0
    return lama_feather(img_arr, m, scale=scale, feather=feather, tag=tag)


def clean_starburst_core(arr, orig_arr, text_box, sample_boxes=None):
    """
    열린 방사형 집중선(Starburst) 말풍선 전용(v2.3): 홍수채우기 대신 안쪽 순수 바탕 코어(text_box)만
    주변 실측 틴트(연분홍·흰색 등)로 채워 바깥 집중선을 1px도 건드리지 않는다.
    """
    out = arr.copy()
    x1, y1, x2, y2 = [int(v) for v in text_box]
    h, w = orig_arr.shape[:2]
    if sample_boxes:
        pts = np.concatenate(
            [orig_arr[sy1:sy2, sx1:sx2].reshape(-1, 3) for (sx1, sy1, sx2, sy2) in sample_boxes],
            axis=0,
        )
    else:
        pad = 16
        ring = np.concatenate([
            orig_arr[max(0, y1 - pad):y1, x1:x2].reshape(-1, 3),
            orig_arr[y2:min(h, y2 + pad), x1:x2].reshape(-1, 3),
            orig_arr[y1:y2, max(0, x1 - pad):x1].reshape(-1, 3),
            orig_arr[y1:y2, x2:min(w, x2 + pad)].reshape(-1, 3),
        ], axis=0)
        bright = ring[ring.min(axis=1) > 180]
        pts = bright if len(bright) > 20 else ring
    bg = np.median(pts, axis=0).astype(np.uint8)
    out[y1:y2, x1:x2] = bg
    return out


def mask_neutral_ink(mask, arr, box, thr=125, sat=35, dil=11):
    """컬러 그림·배경은 보호하고 중성 검은 글자 획만 정밀 마스킹(반투명 말풍선·아트 인접 텍스트용)."""
    x1, y1, x2, y2 = [int(v) for v in box]
    sub = arr[y1:y2, x1:x2]
    mx = sub.max(axis=2)
    mn = sub.min(axis=2)
    m = ((mx < thr) & ((mx - mn) < sat)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil, dil))
    mask[y1:y2, x1:x2] = np.maximum(mask[y1:y2, x1:x2], cv2.dilate(m, k))
    return mask


def _apply_hull_masked_extra_rects(out, box, interior_mask, fill_rgb, extra_rects, extra_erode_px=1):
    """벽에 맞닿은 잔여 글자 제거 시 말풍선 내부 convex hull 안쪽에만 fill_rgb를 적용해 외곽선 번짐을 원천 차단한다."""
    if not extra_rects:
        return out
    x1, y1, x2, y2 = [int(v) for v in box]
    cnts, _ = cv2.findContours(interior_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return out
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    hull_mask = np.zeros_like(interior_mask)
    cv2.drawContours(hull_mask, [hull], -1, 255, -1)
    if extra_erode_px > 0:
        k = extra_erode_px * 2 + 1
        hull_mask = cv2.erode(hull_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bh, bw = interior_mask.shape[:2]
    for rx1, ry1, rx2, ry2 in extra_rects:
        lx1, ly1 = max(0, int(rx1) - x1), max(0, int(ry1) - y1)
        lx2, ly2 = min(bw, int(rx2) - x1), min(bh, int(ry2) - y1)
        if lx2 > lx1 and ly2 > ly1:
            sub_m = hull_mask[ly1:ly2, lx1:lx2] > 0
            out[y1 + ly1:y1 + ly2, x1 + lx1:x1 + lx2][sub_m] = fill_rgb
    return out


def clean_closed_bubble_seed(arr, orig_arr, box, seed_xy=None, fill_rgb=None, wall_thr=120, erode_px=4, extra_rects=None, extra_erode_px=1):
    """
    검은 테두리로 닫힌 말풍선 내부만 시드(seed_xy) 기반 연결성분으로 채움.
    바깥 회색 그라데이션·배경으로 흰 박스가 새는 현상을 원천 차단한다.
    extra_rects 지정 시 말풍선 내부 convex hull 안쪽 픽셀만 마스킹해 테두리 밖 번짐 없이 벽 인접 글자를 제거한다.
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    sub = orig_arr[y1:y2, x1:x2]
    g = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY)
    wall = (g < wall_thr).astype(np.uint8)
    wall = cv2.dilate(wall, np.ones((3, 3), np.uint8), iterations=1)
    free = (1 - wall).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    if num <= 1:
        return arr
    if seed_xy is None:
        sx, sy = (x2 - x1) // 2, (y2 - y1) // 2
    else:
        sx, sy = int(seed_xy[0]) - x1, int(seed_xy[1]) - y1
    sx = max(0, min(sub.shape[1] - 1, sx))
    sy = max(0, min(sub.shape[0] - 1, sy))
    lbl = int(labels[sy, sx])
    if lbl == 0:
        # 시드가 글자 획 위에 떨어졌다면 가장 가까운 내부 비-벽 픽셀 탐색
        ys, xs = np.where(free > 0)
        if len(xs) == 0:
            return arr
        idx = int(np.argmin((xs - sx) ** 2 + (ys - sy) ** 2))
        lbl = int(labels[ys[idx], xs[idx]])
    comp = (labels == lbl).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
    if erode_px > 0:
        filled = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1)))
    if fill_rgb is None:
        inner_px = sub[(filled > 0) & (g >= wall_thr)]
        if len(inner_px) > 0:
            fill_rgb = tuple(int(v) for v in np.median(inner_px, axis=0))
        else:
            fill_rgb = (255, 255, 255)
    out = arr.copy()
    out[y1:y2, x1:x2][filled > 0] = fill_rgb
    if extra_rects:
        out = _apply_hull_masked_extra_rects(out, box, filled, fill_rgb, extra_rects, extra_erode_px=extra_erode_px)
    return out


def clean_bubble_contour(arr, orig_arr, box, bg_rgb=(255, 255, 255), tol=16, erode_px=4, min_area=2000, excl_rects=None, seed_xy=None):
    """
    윤곽선 정밀 연결 성분 채우기 (돌출 사각형 0, 말풍선 테두리 100% 보존).
    바깥 배경(회색 그라데이션 등)이 함께 선택되지 않도록 박스 중심(또는 seed_xy)이 속한
    단일 말풍선 내부 성분만 채운다.
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    roi = orig_arr[y1:y2, x1:x2]
    bg = np.array(bg_rgb, dtype=np.int16)
    diff = np.max(np.abs(roi.astype(np.int16) - bg[None, None, :]), axis=2)
    is_bg = (diff < tol).astype(np.uint8)
    num, labels, stats, cents = cv2.connectedComponentsWithStats(is_bg, connectivity=4)
    if num <= 1:
        return arr
    h, w = is_bg.shape
    cx, cy = (w / 2.0, h / 2.0) if seed_xy is None else (float(seed_xy[0] - x1), float(seed_xy[1] - y1))
    valid = [lb for lb in range(1, num) if stats[lb, cv2.CC_STAT_AREA] >= min_area]
    if not valid:
        return arr
    # 시드 좌표가 직접 속한 성분이 있으면 그 성분만, 없으면 중심에 가장 가까운 성분 1개만 선택
    sx, sy = int(max(0, min(w - 1, round(cx)))), int(max(0, min(h - 1, round(cy))))
    hit = int(labels[sy, sx])
    if hit in valid:
        chosen = hit
    else:
        chosen = min(valid, key=lambda lb: (cents[lb][0] - cx) ** 2 + (cents[lb][1] - cy) ** 2)
    comp = (labels == chosen).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
    if erode_px > 0:
        filled = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1)))
    arr[y1:y2, x1:x2][filled > 0] = bg_rgb
    if excl_rects:
        for (ex1, ey1, ex2, ey2) in excl_rects:
            arr[int(ey1):int(ey2), int(ex1):int(ex2)] = orig_arr[int(ey1):int(ey2), int(ex1):int(ex2)]
    return arr


def clean_curve_edge_bubble(arr, orig_arr, box, bg_rgb, tol=40, pad_y=2):
    """상단 곡선 경계에 원문이 맞닿은 말풍선에서 곡선 위 배경은 원본 복원하고 곡선 아래 내부만 정확히 채움."""
    x1, y1, x2, y2 = [int(v) for v in box]
    patch = orig_arr[y1:y2, x1:x2].copy()
    bg = np.array(bg_rgb, dtype=np.int16)
    diff = np.max(np.abs(patch.astype(np.int16) - bg[None, None, :]), axis=2)
    is_bg = (diff < tol).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(is_bg, connectivity=4)
    if num <= 1:
        return arr
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = labels == best
    for col in range(comp.shape[1]):
        ys = np.where(comp[:, col])[0]
        if len(ys) > 0:
            patch[int(ys.min()) + pad_y:, col] = bg_rgb
    arr[y1:y2, x1:x2] = patch
    return arr


def measure_bubble_centroid(clean_arr, box, bg_rgb=(255, 255, 255), tol=16):
    """
    지워진 말풍선 내부 배경 영역의 시각적 정중앙 (cx, cy)을 측정.
    단순 무게중심은 말풍선 꼬리/돌출부 쪽으로 치우치므로 거리변환(distanceTransform)
    최대 내접 중심과 가중 결합해 꼬리·캐릭터 겹침이 있어도 정중앙을 유지한다.
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    roi = clean_arr[y1:y2, x1:x2]
    bg = np.array(bg_rgb, dtype=np.int16)
    diff = np.max(np.abs(roi.astype(np.int16) - bg[None, None, :]), axis=2)
    is_bg = (diff < tol).astype(np.uint8)
    num, lbl, stats, cents = cv2.connectedComponentsWithStats(is_bg, connectivity=4)
    if num <= 1:
        return {"cx": (x1 + x2) // 2, "cy": (y1 + y2) // 2, "bbox": (x1, y1, x2, y2), "max_r": 0}
    h_r, w_r = is_bg.shape
    roi_c = lbl[h_r // 4 : max(h_r // 4 + 1, 3 * h_r // 4), w_r // 4 : max(w_r // 4 + 1, 3 * w_r // 4)]
    cvals, ccnts = np.unique(roi_c[roi_c > 0], return_counts=True)
    best = int(cvals[np.argmax(ccnts)]) if len(cvals) > 0 else (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    comp = (lbl == best).astype(np.uint8)
    dist = cv2.distanceTransform(cv2.copyMakeBorder(comp, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
    max_r = float(dist.max())
    # Top-10% deepest interior pixels -> tail-immune visual center
    core = dist >= (max_r * 0.85)
    ys, xs = np.where(core)
    if len(xs) > 0:
        vcx = int(round(x1 + float(xs.mean())))
        vcy = int(round(y1 + float(ys.mean())))
    else:
        vcx, vcy = int(round(x1 + cents[best][0])), int(round(y1 + cents[best][1]))
    bx, by, bw, bh, _ = stats[best]
    return {
        "cx": vcx, "cy": vcy,
        "centroid": (int(round(x1 + cents[best][0])), int(round(y1 + cents[best][1]))),
        "bbox": (x1 + bx, y1 + by, x1 + bx + bw, y1 + by + bh),
        "wh": (int(bw), int(bh)),
        "max_r": int(round(max_r)),
    }


def place_in_bubble(im, clean_arr, box, text, font_name="GowunBatang-Bold.ttf", size=56,
                    fill=(20, 20, 20), bg_rgb=(255, 255, 255), tol=16, pad_px=12,
                    spacing=14, min_size=36):
    """
    말풍선 내부 시각적 정중앙에 대사를 자동 배치하고, 텍스트 박스가 말풍선 경계·캐릭터를
    침범하면 안전 여백(pad_px) 안으로 자동 중심 보정 및 최소 축소 후 식자한다.
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    roi = clean_arr[y1:y2, x1:x2]
    bg = np.array(bg_rgb, dtype=np.int16)
    is_bg = (np.max(np.abs(roi.astype(np.int16) - bg[None, None, :]), axis=2) < tol).astype(np.uint8)
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(is_bg, connectivity=4)
    info = measure_bubble_centroid(clean_arr, box, bg_rgb=bg_rgb, tol=tol)
    cx, cy = info["cx"], info["cy"]
    if num <= 1:
        draw_out_text(im, cx, cy, text, font_name=font_name, size=size, fill=fill, stroke_w=0, spacing=spacing)
        return {"cx": cx, "cy": cy, "size": size, "overflow_ratio": 0.0}

    h_r, w_r = is_bg.shape
    roi_c = lbl[h_r // 4 : max(h_r // 4 + 1, 3 * h_r // 4), w_r // 4 : max(w_r // 4 + 1, 3 * w_r // 4)]
    cvals, ccnts = np.unique(roi_c[roi_c > 0], return_counts=True)
    best = int(cvals[np.argmax(ccnts)]) if len(cvals) > 0 else (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    comp = (lbl == best).astype(np.uint8)
    if pad_px > 0:
        safe = cv2.erode(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_px * 2 + 1, pad_px * 2 + 1)))
        if safe.sum() < 200:
            safe = comp
    else:
        safe = comp

    d_tmp = ImageDraw.Draw(Image.new("L", (10, 10)))
    cur_size = int(size)
    best_pos = (cx, cy)
    best_size = cur_size
    best_ov = 1.0

    while cur_size >= int(min_size):
        font = pick_font_safe(font_name, text, cur_size)
        bb = d_tmp.multiline_textbbox((0, 0), text, font=font, align="center", spacing=spacing)
        tw, th = max(1, int(round(bb[2] - bb[0]))), max(1, int(round(bb[3] - bb[1])))
        total_area = float(tw * th)
        # Check current (cx, cy) first, then small symmetric offsets; NEVER ignore out-of-box spill!
        found_zero = False
        for dy in (0, -10, 10, -20, 20):
            for dx in (0, -10, 10, -20, 20):
                raw_x0 = (cx + dx - x1) - tw // 2
                raw_y0 = (cy + dy - y1) - th // 2
                raw_x1 = raw_x0 + tw
                raw_y1 = raw_y0 + th
                tx0 = int(max(0, raw_x0))
                ty0 = int(max(0, raw_y0))
                tx1 = int(min(safe.shape[1], raw_x1))
                ty1 = int(min(safe.shape[0], raw_y1))
                inside = float(safe[ty0:ty1, tx0:tx1].sum()) if (tx1 > tx0 and ty1 > ty0) else 0.0
                # Tiny tie-break penalty for moving away from true visual center (cx, cy)
                dist_pen = (abs(dx) + abs(dy)) * 1e-5
                ov = 1.0 - (inside / total_area)
                if ov + dist_pen < best_ov:
                    best_ov = ov
                    best_pos = (cx + dx, cy + dy)
                    best_size = cur_size
                if ov <= 0.01:
                    best_pos = (cx + dx, cy + dy)
                    best_size = cur_size
                    best_ov = ov
                    found_zero = True
                    break
            if found_zero:
                break
        if found_zero:
            break
        cur_size -= 3

    draw_out_text(im, best_pos[0], best_pos[1], text, font_name=font_name, size=best_size, fill=fill, stroke_w=0, spacing=spacing)
    return {"cx": best_pos[0], "cy": best_pos[1], "size": best_size, "overflow_ratio": round(best_ov, 4)}


def measure_text_metrics(orig_arr, box, use_neutral=True, font_name="GowunBatang-Bold.ttf", max_comp_area=4000):
    """
    원본 텍스트 영역의 정확한 bbox, 중심(cx, cy), 실제 글자 픽셀 높이(p75_glyph_h),
    Pillow 폰트 보정 권장 크기(rec_font_size), 원본 흰 테두리 두께(halo_px)를 한 번에 실측한다.
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    roi = orig_arr[y1:y2, x1:x2]
    if use_neutral:
        r, g, b = roi[:, :, 0].astype(int), roi[:, :, 1].astype(int), roi[:, :, 2].astype(int)
        dark = (r < 145) & (g < 145) & (b < 145) & ((np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) < 48)
    else:
        dark = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY) < 135

    num, lbl, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    hs, coords = [], []
    text_bin = np.zeros(dark.shape, dtype=np.uint8)
    for i in range(1, num):
        bx, by, bw, bh, area = stats[i]
        if 40 < area < max_comp_area and 10 < bh < 140:
            hs.append(bh)
            coords.append((x1 + bx, y1 + by, x1 + bx + bw, y1 + by + bh))
            text_bin[lbl == i] = 1

    if not coords:
        return {"bbox": (x1, y1, x2, y2), "center": ((x1 + x2) // 2, (y1 + y2) // 2), "p75_glyph_h": 0, "rec_font_size": 0, "halo_px": 0}

    ax0 = min(c[0] for c in coords)
    ay0 = min(c[1] for c in coords)
    ax1 = max(c[2] for c in coords)
    ay1 = max(c[3] for c in coords)
    p75_h = float(np.percentile(hs, 75))

    # Measure Pillow font height ratio for target font_name so rendered Hangul matches p75_h
    try:
        f_ref = pick_font_safe(font_name, "가나다", 40)
        bb = ImageDraw.Draw(Image.new("L", (200, 200))).textbbox((0, 0), "가나다", font=f_ref)
        ratio = (bb[3] - bb[1]) / 40.0
    except Exception:
        ratio = 0.88
    rec_size = int(round(p75_h / max(ratio, 0.5)))

    # Measure original white halo thickness around text over non-white background
    white = ((roi[:, :, 0] > 240) & (roi[:, :, 1] > 240) & (roi[:, :, 2] > 240)).astype(np.uint8)
    dist = cv2.distanceTransform(1 - text_bin, cv2.DIST_L2, 5)
    non_white = (1 - white).astype(np.uint8)
    halo_edge = (white > 0) & (cv2.dilate(non_white, np.ones((3, 3), np.uint8)) > 0) & (dist > 1.5) & (dist < 22)
    vals = dist[halo_edge]
    halo_px = int(round(float(np.median(vals)))) if len(vals) > 20 else 0

    return {
        "bbox": (int(ax0), int(ay0), int(ax1), int(ay1)),
        "center": (int((ax0 + ax1) // 2), int((ay0 + ay1) // 2)),
        "wh": (int(ax1 - ax0), int(ay1 - ay0)),
        "p75_glyph_h": int(round(p75_h)),
        "rec_font_size": rec_size,
        "halo_px": halo_px,
    }


def draw_csp_border_text(im, pos, text, font_name="GowunBatang-Bold.ttf", size=32,
                         fill=(18, 18, 18), halo_r=4, halo_fill=(255, 255, 255),
                         align="left", anchor=None, spacing=8, fill_holes_max_area=1800):
    """
    클립스튜디오(CSP) 바깥 테두리 방식 식자:
    1) stroke_w=0으로 원본 굵기 그대로 텍스트 레이어 렌더링 (획 깎임 0)
    2) 알파 마스크를 halo_r만큼 바깥으로 확장 후 닫힌 속공간(ㅇ·ㅁ·ㅂ·ㅎ 등) 자동 채움 (배경 침범 0)
    3) 1px 부드러운 안티앨리어싱 후 테두리 레이어 → 본문 레이어 순으로 합성
    """
    was_rgb = (im.mode != "RGBA")
    base = im.convert("RGBA") if was_rgb else im
    font = pick_font_safe(font_name, text, size)
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    kw = dict(font=font, fill=tuple(fill) + (255,), align=align, spacing=spacing)
    if anchor is not None:
        kw["anchor"] = anchor
    d.multiline_text(pos, text, **kw)

    if halo_r > 0:
        alpha = np.array(layer)[:, :, 3]
        bin_m = (alpha > 20).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(halo_r) * 2 + 1, int(halo_r) * 2 + 1))
        dil = cv2.dilate(bin_m, k)
        inv = (dil == 0).astype(np.uint8)
        n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        for i in range(1, n_lbl):
            bx, by, bw, bh, area = stats[i]
            touches_edge = (bx == 0 or by == 0 or bx + bw >= dil.shape[1] or by + bh >= dil.shape[0])
            if not touches_edge and area <= fill_holes_max_area:
                dil[lbls == i] = 255
        halo_a = cv2.GaussianBlur(dil, (3, 3), 0)
        halo_rgba = np.zeros((base.height, base.width, 4), dtype=np.uint8)
        halo_rgba[:, :, 0] = halo_fill[0]
        halo_rgba[:, :, 1] = halo_fill[1]
        halo_rgba[:, :, 2] = halo_fill[2]
        halo_rgba[:, :, 3] = halo_a
        base.alpha_composite(Image.fromarray(halo_rgba, "RGBA"))

    base.alpha_composite(layer)
    if was_rgb:
        im.paste(base.convert("RGB"))
    return im


def draw_out_text(im, cx, cy, text, font_name="NanumBarunpenB.ttf", size=28,
                  fill=(30, 30, 35), stroke_w=0, stroke_fill=(255, 255, 255),
                  spacing=6, angle=0, fill_holes_max_area=1800):
    """말풍선 바깥 대사·손글씨 식자 (stroke_w>0 시 자동으로 CSP 바깥 테두리+속공간 채우기 적용 + 선택 회전)."""
    if angle == 0:
        if stroke_w > 0:
            return draw_csp_border_text(
                im, (cx, cy), text, font_name=font_name, size=size, fill=fill,
                halo_r=stroke_w, halo_fill=stroke_fill, align="center", anchor="mm",
                spacing=spacing, fill_holes_max_area=fill_holes_max_area,
            )
        font = pick_font_safe(font_name, text, size)
        ImageDraw.Draw(im).multiline_text(
            (cx, cy), text, font=font, fill=fill, anchor="mm", align="center", spacing=spacing,
        )
        return im
    tmp = Image.new("RGBA", (int(size * 24), int(size * 12)), (0, 0, 0, 0))
    draw_csp_border_text(
        tmp, (tmp.width // 2, tmp.height // 2), text, font_name=font_name, size=size,
        fill=fill, halo_r=stroke_w, halo_fill=stroke_fill, align="center", anchor="mm",
        spacing=spacing, fill_holes_max_area=fill_holes_max_area,
    )
    rot = tmp.rotate(angle, resample=Image.BICUBIC, expand=True)
    im.paste(rot, (int(cx - rot.width // 2), int(cy - rot.height // 2)), rot)
    return im


def draw_with_ruby(im, cx, cy, lines, size, font_name="GowunBatang-Bold.ttf",
                   ruby_font_name="GowunBatang-Bold.ttf", ruby_size=None,
                   line_gap=10, ruby_gap=None, fill=(20, 20, 20)):
    """'단어[루비]' 문법으로 본문과 겹치지 않는 읽히는 루비 식자."""
    if ruby_size is None:
        ruby_size = max(12, int(size * 0.58))
    if ruby_gap is None:
        ruby_gap = int(ruby_size * 1.25)
    all_text = "".join(lines)
    font = pick_font_safe(font_name, all_text, size)
    rfont = pick_font_safe(ruby_font_name, all_text, ruby_size)
    draw = ImageDraw.Draw(im)
    parsed, heights = [], []
    for ln in lines:
        segs, pos, has_rb = [], 0, False
        for m in re.finditer(r"([^\[\]\s]+)\[([^\]]+)\]", ln):
            if m.start() > pos:
                segs.append((ln[pos:m.start()], None))
            segs.append((m.group(1), m.group(2)))
            has_rb = True
            pos = m.end()
        if pos < len(ln):
            segs.append((ln[pos:], None))
        parsed.append((segs, has_rb))
        heights.append(int(size) + int(line_gap) + (int(ruby_gap) if has_rb else 0))
    total_h = sum(heights) - int(line_gap)
    y = int(cy) - total_h // 2
    for (segs, has_rb), _ in zip(parsed, heights):
        if has_rb:
            y += int(ruby_gap)
        widths = [draw.textlength(t, font=font) for t, _ in segs]
        x = cx - sum(widths) / 2
        for (t, rb), w in zip(segs, widths):
            draw.text((x, y), t, font=font, fill=fill)
            if rb:
                rw = draw.textlength(rb, font=rfont)
                draw.text((x + (w - rw) / 2, y - int(ruby_size) - 4), rb, font=rfont, fill=(40, 40, 40))
            x += w
        y += int(size) + int(line_gap)
    return im


def draw_rich_lines(im, lines_spans, center, default_font="NanumBarunpenB.ttf", line_gap=1.24):
    """단어별 멀티컬러·멀티크기 스팬 식자: lines_spans = [[(txt, fname, sz, rgb), ...], ...]"""
    draw = ImageDraw.Draw(im)
    metrics = []
    for spans in lines_spans:
        tw, mh, parts = 0, 0, []
        for txt, fname, sz, col in spans:
            f = pick_font_safe(fname or default_font, txt, sz)
            bb = draw.textbbox((0, 0), txt, font=f)
            w, h = bb[2] - bb[0], bb[3] - bb[1]
            parts.append((txt, f, w, h, col))
            tw += w
            mh = max(mh, h)
        metrics.append((parts, tw, mh))
    total_h = sum(int(mh * line_gap) for _, _, mh in metrics)
    y = center[1] - total_h / 2
    for parts, tw, mh in metrics:
        x = center[0] - tw / 2
        cy = y + mh / 2
        for txt, f, w, _, col in parts:
            draw.text((x, cy), txt, font=f, fill=col, anchor="lm")
            x += w
        y += int(mh * line_gap)
    return im


def make_compare_grid(orig_path, out_path, boxes, save_path, scale=1):
    """수정 영역별 원본(좌)|결과(우) 1:1 비교 그리드 이미지 생성."""
    out_im = Image.open(out_path).convert("RGB")
    orig_im = Image.open(orig_path).convert("RGB").resize(out_im.size, Image.LANCZOS)
    rows = []
    for (x1, y1, x2, y2) in boxes:
        co = orig_im.crop((x1, y1, x2, y2))
        cc = out_im.crop((x1, y1, x2, y2))
        if scale > 1:
            co = co.resize((co.width * scale, co.height * scale), Image.NEAREST)
            cc = cc.resize((cc.width * scale, cc.height * scale), Image.NEAREST)
        row = Image.new("RGB", (co.width * 2 + 8, co.height), (180, 180, 180))
        row.paste(co, (0, 0))
        row.paste(cc, (co.width + 8, 0))
        rows.append(row)
    W = max(r.width for r in rows)
    H = sum(r.height + 8 for r in rows)
    grid = Image.new("RGB", (W, H), (220, 220, 220))
    y = 0
    for r in rows:
        grid.paste(r, (0, y))
        y += r.height + 8
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    grid.save(save_path)
    return save_path


def clear_clean_cache(work_dir, pages):
    """재렌더링 전 오래된 *.trans.clean.json 캐시 삭제."""
    removed = []
    for p in pages:
        cp = os.path.join(work_dir, f"{p}.trans.clean.json")
        if os.path.exists(cp):
            os.remove(cp)
            removed.append(cp)
    return removed


def audit_qa_diff(orig_path, out_path, save_overlay_path=None):
    """
    원본 대비 최종본의 픽셀 차이를 자동 검사해
    1) 비흰색 배경 위 직사각형 흰색 박스 덮어쓰기 의심 영역
    2) 원본에 있던 길고 가느다란 검은 선(말풍선 테두리·모션선) 소실 의심 영역
    을 자동 탐지해 경고 리스트를 반환하고, 선택적으로 시각화 오버레이를 저장한다.
    """
    out_im = Image.open(out_path).convert("RGB")
    orig_im = Image.open(orig_path).convert("RGB").resize(out_im.size, Image.LANCZOS)
    orig = np.array(orig_im)
    out = np.array(out_im)
    g_o = cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY)
    g_n = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)

    warnings = []
    overlay = out.copy()

    # 1. 비흰색 밝은 배경(회색 그라데이션·컬러)을 균일한 흰색(>=240)으로 덮은 직사각형 의심 영역
    white_patch = ((g_n >= 240) & ((g_n.astype(np.int16) - g_o.astype(np.int16)) >= 12) & (g_o >= 150) & (g_o <= 236)).astype(np.uint8)
    white_patch = cv2.morphologyEx(white_patch, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    num, _, stats, _ = cv2.connectedComponentsWithStats(white_patch, connectivity=8)
    for lb in range(1, num):
        x, y, w, h, area = [int(v) for v in stats[lb]]
        rect_ratio = area / float(max(1, w * h))
        if area >= 1500 and (w >= 40 or h >= 40) and rect_ratio >= 0.45:
            warnings.append({"type": "white_box", "box": (x, y, x + w, y + h), "area": area, "rect_ratio": round(rect_ratio, 2)})
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (255, 0, 0), 4)

    # 2. 길고 가느다란 검은 테두리/선화 소실 의심 영역 (원본<95 -> 결과>185)
    erased_dark = ((g_o < 95) & (g_n > 185)).astype(np.uint8)
    num2, _, stats2, _ = cv2.connectedComponentsWithStats(erased_dark, connectivity=8)
    for lb in range(1, num2):
        x, y, w, h, area = [int(v) for v in stats2[lb]]
        long_side = max(w, h)
        short_side = max(1, min(w, h))
        fill_ratio = area / float(max(1, w * h))
        # 길고 가느다란 곡선/직선 테두리(글자보다 훨씬 길고 채움비가 낮음)
        if long_side >= 110 and (long_side / short_side >= 3.5 or fill_ratio < 0.18) and area >= 180:
            warnings.append({"type": "erased_border_or_line", "box": (x, y, x + w, y + h), "area": area})
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 128, 255), 3)

    if save_overlay_path and warnings:
        os.makedirs(os.path.dirname(save_overlay_path), exist_ok=True)
        Image.fromarray(overlay).save(save_overlay_path, quality=90)
    return warnings


# ============================================================================
# v2 Guardrails, Role-Based Font Matching & NB3 Watermark Auto-Stripper
# ============================================================================

FONT_ROLES = {
    "dialogue":        ["NanumBarunpenB.ttf", "NanumSquareRoundB.ttf", "GowunBatang-Bold.ttf"],
    "dialogue_bold":   ["NanumBarunpenB.ttf", "NanumMyeongjoExtraBold.ttf", "GothicA1-Black.ttf"],
    "narration":       ["GowunBatang-Regular.ttf", "GowunBatang-Bold.ttf", "NanumBarunpenR.ttf"],
    "hand_rough":      ["EastSeaDokdo-Regular.ttf", "NanumBarunpenB.ttf"],
    "hand_thin":       ["NanumBarunpenR.ttf", "NanumBarunpenB.ttf"],
    "hand_neat":       ["NanumBarunpenB.ttf", "NanumSquareRoundB.ttf"],
    "brush":           ["EastSeaDokdo-Regular.ttf", "NanumMyeongjoExtraBold.ttf"],
    "sfx_heavy":       ["BlackHanSans-Regular.ttf", "GothicA1-Black.ttf"],
    "digital_gothic":  ["IBMPlexSansKR-Bold.ttf", "GothicA1-Bold.ttf"],
    "round_pop":       ["NanumSquareRoundB.ttf", "NanumSquareRoundEB.ttf"],
}


def pick_role_font(role, text, size):
    """원본 글씨체 성격(role)에 맞는 로컬 폰트를 선택하고 글리프 누락을 자동 검증한다."""
    cands = FONT_ROLES.get(role)
    if not cands:
        raise ValueError(f"Unknown font role '{role}'. Available: {sorted(FONT_ROLES.keys())}")
    first_exist = None
    for fn in cands:
        fp = fn if os.path.isabs(fn) else os.path.join(FONTS_DIR, fn)
        if not os.path.exists(fp):
            continue
        if first_exist is None:
            first_exist = fn
        if _glyph_supported(fp, text):
            return ImageFont.truetype(fp, size)
    return pick_font_safe(first_exist or "GowunBatang-Bold.ttf", text, size)


def assert_border_intact(orig_arr, clean_arr, box, ring_px=10, max_loss_ratio=0.015, auto_restore=False):
    """
    지우기 전후 박스 외곽선(ring_px) 및 곡선 말풍선 바깥쪽 검은 테두리(외부 배경 인접 3px) 소실 여부를 검증한다.
    max_loss_ratio 초과 또는 곡선 외곽선 20px 이상 손상 시 auto_restore=True면 외곽 검은 선을 원본에서 복원하고,
    False면 RuntimeError('BORDER_DAMAGE')를 발생시켜 불량 저장을 원천 차단한다.
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = orig_arr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    go = cv2.cvtColor(orig_arr[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
    gn = cv2.cvtColor(clean_arr[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
    bh, bw = go.shape
    ring = np.ones((bh, bw), dtype=bool)
    if bh > ring_px * 2 and bw > ring_px * 2:
        ring[ring_px:-ring_px, ring_px:-ring_px] = False
    # 1) 말풍선 내부(중앙 연결성분)의 convex hull 바깥 영역(검은 테두리+외부 배경 전체)을 보호해 어두운 배경 위 곡선 테두리 침범도 차단
    non_dark = (go >= 95).astype(np.uint8)
    num_c, lbl_c, _, _ = cv2.connectedComponentsWithStats(non_dark, connectivity=4)
    cy0, cx0 = bh // 2, bw // 2
    int_lbl = int(lbl_c[cy0, cx0])
    if int_lbl == 0 and num_c > 1:
        ys, xs = np.where(non_dark > 0)
        if len(xs) > 0:
            best_i = int(np.argmin((xs - cx0) ** 2 + (ys - cy0) ** 2))
            int_lbl = int(lbl_c[ys[best_i], xs[best_i]])
    outside_hull = np.zeros((bh, bw), dtype=bool)
    if int_lbl > 0:
        icomp = (lbl_c == int_lbl).astype(np.uint8) * 255
        icnts, _ = cv2.findContours(icomp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if icnts:
            ihull = cv2.convexHull(max(icnts, key=cv2.contourArea))
            ihull_m = np.zeros((bh, bw), dtype=np.uint8)
            cv2.drawContours(ihull_m, [ihull], -1, 255, -1)
            ihull_m = cv2.dilate(ihull_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            outside_hull = ihull_m == 0
    guard_zone = ring | outside_hull
    orig_dark = guard_zone & (go < 85)
    dark_cnt = int(orig_dark.sum())
    if dark_cnt < 20:
        return {"ok": True, "loss_ratio": 0.0, "lost_px": 0}
    lost = orig_dark & ((gn.astype(np.int16) - go.astype(np.int16)) >= 60)
    lost_cnt = int(lost.sum())
    ratio = lost_cnt / float(dark_cnt)
    if ratio > max_loss_ratio or lost_cnt >= 25:
        if auto_restore:
            clean_arr[y1:y2, x1:x2][lost] = orig_arr[y1:y2, x1:x2][lost]
            return {"ok": True, "restored": True, "loss_ratio": round(ratio, 4), "lost_px": lost_cnt}
        raise RuntimeError(f"BORDER_DAMAGE in box {box}: lost {lost_cnt}/{dark_cnt} ({ratio:.1%}) border pixels")
    return {"ok": True, "loss_ratio": round(ratio, 4), "lost_px": lost_cnt}


def check_leftover_ink(clean_arr, box, bg_rgb=(255, 255, 255), pad_px=12, dark_thr=140, min_area=18):
    """
    지우기 완료 후 말풍선/박스 내부에 덜 지워진 원문 획(LEFTOVER_INK)이 남아있는지 자동 검사한다.
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = clean_arr.shape[:2]
    ix1, iy1 = min(w, max(0, x1 + pad_px)), min(h, max(0, y1 + pad_px))
    ix2, iy2 = min(w, max(ix1, x2 - pad_px)), min(h, max(iy1, y2 - pad_px))
    if ix2 - ix1 < 10 or iy2 - iy1 < 10:
        return []
    sub = clean_arr[iy1:iy2, ix1:ix2]
    g = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY)
    bg_luma = int(0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2])
    if bg_luma >= 160:
        ink = (g < dark_thr).astype(np.uint8)
    elif bg_luma < 90:
        ink = (g > (255 - dark_thr + 30)).astype(np.uint8)
    else:
        return []
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    leftovers = []
    for lb in range(1, n):
        lx, ly, lw, lh, area = [int(v) for v in stats[lb]]
        # 경계에 닿은 말풍선 테두리 일부는 제외하고 내부에 떠 있는 잔획만 탐지
        if lx <= 1 or ly <= 1 or lx + lw >= (ix2 - ix1) - 1 or ly + lh >= (iy2 - iy1) - 1:
            continue
        if area >= min_area:
            leftovers.append({"box": (ix1 + lx, iy1 + ly, ix1 + lx + lw, iy1 + ly + lh), "area": area})
    return leftovers


def safe_place_in_bubble(im, clean_arr, box, text, font_name="GowunBatang-Bold.ttf", size=56, fill=(20, 20, 20), bg_rgb=(255, 255, 255), tol=16, pad_px=12, spacing=14, min_size=28, max_overflow=0.01):
    """place_in_bubble 래퍼: 경계 침범(overflow_ratio > max_overflow) 시 즉시 경고."""
    res = place_in_bubble(im, clean_arr, box, text, font_name=font_name, size=size, fill=fill, bg_rgb=bg_rgb, tol=tol, pad_px=pad_px, spacing=spacing, min_size=min_size)
    ov = res.get("overflow_ratio", 0.0) if isinstance(res, dict) else 0.0
    if ov > max_overflow:
        print(f"[WARN OVERFLOW] box={box} overflow={ov:.3f} > {max_overflow} text={text[:20]!r}")
    return res


def strip_nb3_watermark(orig_path, nb3_path, out_path, resize_to_orig=True, webp_quality=95):
    """
    나노바나나3(NB3) 결과물을 원본 해상도에 맞춰 적용하면서 우측 하단 마름모 워터마크를 자동 제거한다.
    - 원본 우측 하단에 원문 글자가 겹치지 않으면(err < 12): 원본 코너 크롭 + 경계 페더 합성
    - 원본 우측 하단에 원문 글자가 겹쳐 있으면(err >= 12): 마름모 위치만 LaMa 인페인팅
    """
    im_in = Image.open(orig_path).convert("RGB")
    im_nb = Image.open(nb3_path).convert("RGB")
    w, h = im_in.size if resize_to_orig else im_nb.size
    if im_nb.size != (w, h):
        im_nb = im_nb.resize((w, h), Image.Resampling.LANCZOS)
    if im_in.size != (w, h):
        im_in = im_in.resize((w, h), Image.Resampling.LANCZOS)

    arr_in = np.array(im_in)
    arr_nb = np.array(im_nb)

    pw, ph = min(w, max(110, int(w * 0.095))), min(h, max(110, int(h * 0.075)))
    x0, y0 = w - pw, h - ph
    bx0, by0 = max(10, x0 - 40), max(10, y0 - 40)
    bx1, by1 = w - 10, h - 10

    ref_nb = arr_nb[by0:by1, bx0:bx1].astype(np.float32)
    align_mask = np.ones((by1 - by0, bx1 - bx0), dtype=np.float32)
    align_mask[y0 - by0:, x0 - bx0:] = 0.0
    m_sum = align_mask.sum() + 1e-6

    best_dx, best_dy, best_err = 0, 0, 1e18
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            sy0, sx0 = by0 + dy, bx0 + dx
            sy1, sx1 = by1 + dy, bx1 + dx
            if sy0 < 0 or sx0 < 0 or sy1 > h or sx1 > w:
                continue
            cand = arr_in[sy0:sy1, sx0:sx1].astype(np.float32)
            err = (np.abs(cand - ref_nb).mean(axis=2) * align_mask).sum() / m_sum
            if err < best_err:
                best_err = err
                best_dx, best_dy = dx, dy

    ys_chk = np.clip(np.arange(y0, h) + best_dy, 0, h - 1)
    xs_chk = np.clip(np.arange(x0, w) + best_dx, 0, w - 1)
    g_in_p = cv2.cvtColor(arr_in[np.ix_(ys_chk, xs_chk)], cv2.COLOR_RGB2GRAY)
    g_nb_p = cv2.cvtColor(arr_nb[y0:h, x0:w], cv2.COLOR_RGB2GRAY)
    # 원본 코너에 있던 어두운 원문 글자/말줄임표를 NB3가 지웠다면 orig_crop 금지 -> LaMa 분기
    erased_orig_ink = int(((g_in_p < 110) & (g_nb_p > 155)).sum())
    if best_err < 12.0 and erased_orig_ink < 25:
        ys = np.clip(np.arange(y0, h) + best_dy, 0, h - 1)
        xs = np.clip(np.arange(x0, w) + best_dx, 0, w - 1)
        patch_in = arr_in[np.ix_(ys, xs)].astype(np.float32)
        feather = 10
        ay = np.ones(ph, dtype=np.float32); ay[:feather] = np.linspace(0.0, 1.0, feather)
        ax = np.ones(pw, dtype=np.float32); ax[:feather] = np.linspace(0.0, 1.0, feather)
        alpha = np.outer(ay, ax)[:, :, None]
        arr_nb[y0:h, x0:w] = np.clip(arr_nb[y0:h, x0:w].astype(np.float32) * (1.0 - alpha) + patch_in * alpha, 0, 255).astype(np.uint8)
        mode = f"orig_crop(shift={best_dx},{best_dy},err={best_err:.1f})"
    else:
        mask = np.zeros((h, w), dtype=np.uint8)
        dy1, dy2 = max(0, h - int(h * 0.068)), max(0, h - int(h * 0.028))
        dx1, dx2 = max(0, w - int(w * 0.095)), max(0, w - int(w * 0.042))
        mask[dy1:dy2, dx1:dx2] = 255
        arr_nb = np.array(lama_feather(arr_nb, mask))
        mode = f"lama_inpaint(err={best_err:.1f})"

    if os.path.dirname(out_path):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_im = Image.fromarray(arr_nb)
    if out_path.lower().endswith(".webp"):
        out_im.save(out_path, "WEBP", quality=webp_quality)
    else:
        out_im.save(out_path)
    return {"out_path": out_path, "size": (w, h), "watermark_mode": mode}


# ==============================================================================
# v2.1 Precision Enhancements (2026-12-12)
# - Auto tint preservation, split-bubble exterior mask, tilted bubble PCA axis,
#   orig font-size estimator, connected-lobe counter, and auto-ring SFX cleaner.
# ==============================================================================

def sample_bubble_bg(orig_arr, box, bright_thr=205):
    """말풍선 내부 원본 배경색(미세 틴트 포함) 중앙값 RGB를 자동 추출한다."""
    x1, y1, x2, y2 = [int(v) for v in box]
    sub = orig_arr[y1:y2, x1:x2]
    if sub.size == 0:
        return (255, 255, 255)
    bright = sub[sub.mean(axis=2) > bright_thr]
    if len(bright) < 20:
        bright = sub[sub.mean(axis=2) > 170]
    if len(bright) == 0:
        return (255, 255, 255)
    return tuple(int(v) for v in np.median(bright, axis=0))


def clean_bubble_auto(arr, orig_arr, box, seed_xy=None, tol=22, erode_px=3, wall_thr=120, extra_rects=None, extra_erode_px=1):
    """
    원본 말풍선 틴트(fill_rgb)를 자동 실측해 보존하며 지운다.
    컬러/틴트 페이지에서는 윤곽선 기반(clean_bubble_contour)을 우선 적용해
    연한 테두리 너머 머리카락·배경 침범을 원천 차단한다.
    """
    bg_rgb = sample_bubble_bg(orig_arr, box)
    x1, y1, x2, y2 = [int(v) for v in box]
    sub = orig_arr[y1:y2, x1:x2]
    is_color = bool(np.any((sub.max(axis=2).astype(int) - sub.min(axis=2).astype(int)) > 14))
    if is_color:
        # 컬러 페이지에서는 외곽 머리카락/배경이 check_leftover_ink에 잡혀 시드 채우기로 넘어가면
        # 얇은 테두리를 넘어 배경을 침범할 수 있으므로 clean_bubble_contour 단독 적용을 유지한다.
        out = clean_bubble_contour(arr.copy(), orig_arr, box, bg_rgb=bg_rgb, tol=tol, erode_px=erode_px, seed_xy=seed_xy)
        if extra_rects:
            roi = out[y1:y2, x1:x2]
            dist = np.abs(roi.astype(np.int16) - np.array(bg_rgb, dtype=np.int16)).max(axis=2)
            interior = (dist <= 12).astype(np.uint8) * 255
            num, labels, stats, _ = cv2.connectedComponentsWithStats(interior)
            if num > 1:
                largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                interior = (labels == largest).astype(np.uint8) * 255
            out = _apply_hull_masked_extra_rects(out, box, interior, bg_rgb, extra_rects, extra_erode_px=extra_erode_px)
        return out
    return clean_closed_bubble_seed(arr, orig_arr, box, seed_xy=seed_xy, fill_rgb=bg_rgb, wall_thr=wall_thr, erode_px=erode_px, extra_rects=extra_rects, extra_erode_px=extra_erode_px)


def clean_split_bubble_by_exterior(arr, orig_arr, box, fill_rgb=None, tol=22, erode_px=5,
                                   ext_edges=("right", "top"), frame_pad_left=14, frame_pad_top=18):
    """
    큰 물결/손글씨 획이 말풍선 내부를 여러 구획으로 쪼개 단일 시드 채우기가 실패할 때,
    외부 배경·테두리를 4-연결 홍수채우기로 분리·반전해 바깥 벽면/머리카락 손상 0으로 내부만 완전 제거한다.
    반환: (out_arr, interior_safe_mask, fill_rgb)
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    sub = orig_arr[y1:y2, x1:x2]
    if fill_rgb is None:
        fill_rgb = sample_bubble_bg(orig_arr, box, bright_thr=215)
    diff = np.max(np.abs(sub.astype(np.int16) - np.array(fill_rgb, dtype=np.int16)[None, None, :]), axis=2)
    is_not_bub = (diff > tol).astype(np.uint8)
    num_l, labels, _, _ = cv2.connectedComponentsWithStats(is_not_bub, connectivity=4)
    ext_labels = set()
    if "right" in ext_edges:
        ext_labels |= set(np.unique(labels[:, -5:]))
    if "left" in ext_edges:
        ext_labels |= set(np.unique(labels[:, :5]))
    if "top" in ext_edges:
        ext_labels |= set(np.unique(labels[:15, :]))
    if "bottom" in ext_edges:
        ext_labels |= set(np.unique(labels[-15:, :]))
    ext_labels.discard(0)
    ext_mask = np.isin(labels, list(ext_labels)).astype(np.uint8)
    interior = (1 - ext_mask).astype(np.uint8)
    if x1 <= 5 and frame_pad_left > 0:
        interior[:, :frame_pad_left] = 0
    if frame_pad_top > 0:
        interior[:frame_pad_top, :] = 0
    k = max(3, erode_px * 2 - 1)
    pad_b = 12 if y2 >= orig_arr.shape[0] - 2 else 0
    if pad_b > 0:
        padded = np.pad(interior, ((0, pad_b), (0, 0)), mode="edge")
        interior_safe = cv2.erode(padded, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), iterations=1)[:-pad_b, :]
    else:
        interior_safe = cv2.erode(interior, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), iterations=1)
    out = arr.copy()
    out[y1:y2, x1:x2][interior_safe > 0] = fill_rgb
    return out, interior_safe, fill_rgb


def place_in_tilted_bubble(im, interior_mask, box, text, font_name="Gaegu-Bold.ttf", size=72,
                           fill=(28, 24, 24), spacing=18, max_angle=16.0):
    """
    기울어진 말풍선 내부 마스크(interior_mask)에서 행별 중심선 기울기와 시각적 중심을 자동 산출해
    반대 기울임 및 외곽선 접촉을 방지하며 배치한다.
    (PIL.Image.rotate 양수(+) = 반시계방향 = 좌상->우하 대각선)
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = interior_mask.shape
    ys_s, mids = [], []
    for ly in range(int(h * 0.14), int(h * 0.88), max(8, h // 24)):
        xs = np.where(interior_mask[ly] > 0)[0]
        if len(xs) > 20:
            ys_s.append(float(ly))
            mids.append(float((xs[0] + xs[-1]) / 2.0))
    if len(ys_s) >= 3:
        slope, _ = np.polyfit(ys_s, mids, 1)
        angle = float(np.clip(np.degrees(np.arctan(slope)), -max_angle, max_angle))
        cx = int(x1 + np.mean(mids))
        cy = int(y1 + np.mean(ys_s))
    else:
        angle = 0.0
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    draw_out_text(im, cx, cy, text, font_name=font_name, size=size, fill=fill,
                  stroke_w=0, spacing=spacing, angle=angle)
    return {"cx": cx, "cy": cy, "angle": round(angle, 2), "size": size}


def estimate_orig_font_size(orig_arr, box, dark_thr=145, min_ratio=1.25):
    """말풍선 내부 원본 글자 1자 평균 높이를 실측해 권장 한국어 폰트 크기(최소 하한 포함)를 반환한다."""
    x1, y1, x2, y2 = [int(v) for v in box]
    pad = max(8, min(x2 - x1, y2 - y1) // 14)
    sub = orig_arr[y1 + pad:max(y1 + pad + 1, y2 - pad), x1 + pad:max(x1 + pad + 1, x2 - pad)]
    if sub.size == 0:
        return {"orig_char_h": 32, "rec_ko_size": 28}
    g = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY)
    bw = (g < dark_thr).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    hs = [int(stats[i, cv2.CC_STAT_HEIGHT]) for i in range(1, n)
          if 10 <= stats[i, cv2.CC_STAT_HEIGHT] <= 180 and 8 <= stats[i, cv2.CC_STAT_WIDTH] <= 180
          and stats[i, cv2.CC_STAT_AREA] >= 30]
    if not hs:
        return {"orig_char_h": 32, "rec_ko_size": 28}
    p75 = float(np.percentile(hs, 75))
    return {"orig_char_h": round(p75, 1), "rec_ko_size": max(16, int(round(p75 * min_ratio)))}


def detect_bubble_lobes(clean_arr, box, seed_xy=None, bg_rgb=None, tol=22, min_dist=90):
    """결합 말풍선(3단/4단 등) 내부 단일 성분의 거리변환 국소 극대점으로 구획(lobe) 개수와 우->좌 중심 좌표를 반환한다."""
    x1, y1, x2, y2 = [int(v) for v in box]
    if bg_rgb is None:
        bg_rgb = sample_bubble_bg(clean_arr, box)
    sub = clean_arr[y1:y2, x1:x2]
    diff = np.max(np.abs(sub.astype(np.int16) - np.array(bg_rgb, dtype=np.int16)[None, None, :]), axis=2)
    raw = (diff <= tol).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=4)
    if n <= 1:
        return {"lobe_count": 0, "lobes_rtl": []}
    sx = (x2 - x1) // 2 if seed_xy is None else max(0, min(x2 - x1 - 1, int(seed_xy[0]) - x1))
    sy = (y2 - y1) // 2 if seed_xy is None else max(0, min(y2 - y1 - 1, int(seed_xy[1]) - y1))
    lbl = int(labels[sy, sx])
    if lbl == 0:
        lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = (labels == lbl).astype(np.uint8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    k = max(25, int(min_dist) | 1)
    dil = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    peaks = (dist == dil) & (dist > max(25.0, float(dist.max()) * 0.42))
    ys, xs = np.where(peaks)
    raw_pts = sorted([(int(x1 + x), int(y1 + y), round(float(dist[y, x]), 1)) for x, y in zip(xs, ys)],
                     key=lambda t: -t[2])
    pts = []
    for px, py, r in raw_pts:
        if all((px - qx) ** 2 + (py - qy) ** 2 >= (min_dist * 1.4) ** 2 for qx, qy, _ in pts):
            pts.append((px, py, r))
    pts.sort(key=lambda t: -t[0])
    return {"lobe_count": len(pts), "lobes_rtl": pts}


def clean_sfx_auto(arr, orig_arr, box, invert=False, dil=4, var_thr=18.0):
    """
    단색/준단색 배경 위 효과음을 외곽 4px 링 중앙값으로 자동 샘플링해 지운다.
    배경 분산이 크면(복잡한 그림/톤) 자동으로 mask_neutral_ink + lama_feather로 전환한다.
    """
    h, w = orig_arr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    rx1, ry1 = max(0, x1 - 5), max(0, y1 - 5)
    rx2, ry2 = min(w, x2 + 5), min(h, y2 + 5)
    ring_mask = np.ones((ry2 - ry1, rx2 - rx1), dtype=bool)
    ring_mask[(y1 - ry1):(y2 - ry1), (x1 - rx1):(x2 - rx1)] = False
    ring_px = orig_arr[ry1:ry2, rx1:rx2][ring_mask]
    if len(ring_px) > 0 and float(np.std(ring_px)) < var_thr:
        bg_rgb = tuple(int(v) for v in np.median(ring_px, axis=0))
        out = arr.copy()
        roi = out[y1:y2, x1:x2]
        g = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        bg_l = float(np.mean(bg_rgb))
        m = ((g > bg_l + 28) if invert else (g < bg_l - 28)).astype(np.uint8) * 255
        m = cv2.dilate(m, np.ones((dil, dil), np.uint8), iterations=1)
        roi[m > 0] = bg_rgb
        out[y1:y2, x1:x2] = roi
        return out
    mask = np.zeros((h, w), dtype=np.uint8)
    mask_neutral_ink(mask, arr, box, thr=135, sat=40, dil=7)
    return lama_feather(arr, mask, scale=1.0, feather=5, tag="sfx_auto")


# ==============================================================================
# v2.2 Dark / Colored Bubble Cleaner & Universal Centroid Placement (2026-12-12)
# ==============================================================================

def clean_dark_bubble(arr, orig_arr, box, bg_rgb=(0, 0, 0), dark_thr=45, erode_px=3, border_min_area=60):
    """
    검은색/어두운색 말풍선(시안·흰색·컬러 테두리 포함) 내부의 흰/밝은 원문 글자를
    외곽 배경·테두리 손상 0, JPEG 노이즈 잔흔 0으로 정밀 제거한다.
    테두리 벽은 area>=border_min_area 연결성분만 인정해 글자 주변 1px 색수차 노이즈를 차단한다.
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    sub = orig_arr[y1:y2, x1:x2]
    r = sub[:, :, 0].astype(int)
    g = sub[:, :, 1].astype(int)
    b = sub[:, :, 2].astype(int)
    h, w = r.shape
    # Detect colored/bright border ring (cyan/blue/red/green/yellow/bright outline) with noise filter
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    raw_wall = (((sat > 35) & (np.maximum(np.maximum(r, g), b) > 75))).astype(np.uint8)
    nc, clab, cstats, _ = cv2.connectedComponentsWithStats(raw_wall, connectivity=8)
    clean_wall = np.zeros((h, w), np.uint8)
    for i in range(1, nc):
        if cstats[i, cv2.CC_STAT_AREA] >= border_min_area:
            clean_wall[clab == i] = 1
    wall = cv2.dilate(clean_wall, np.ones((5, 5), np.uint8))

    # Pick central dark interior component
    bg = np.array(bg_rgb, dtype=int)
    dist_bg = np.max(np.abs(sub.astype(int) - bg[None, None, :]), axis=2)
    interior_px = ((dist_bg < dark_thr) & (wall == 0)).astype(np.uint8)
    _, labels = cv2.connectedComponents(interior_px, connectivity=8)
    roi = labels[h // 4 : max(h // 4 + 1, 3 * h // 4), w // 4 : max(w // 4 + 1, 3 * w // 4)]
    vals, cnts = np.unique(roi[roi > 0], return_counts=True)
    if len(vals) == 0:
        return arr
    best_id = int(vals[np.argmax(cnts)])
    interior = (labels == best_id).astype(np.uint8)
    contours, _ = cv2.findContours(interior, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros((h, w), np.uint8)
    cv2.drawContours(filled, contours, -1, 1, thickness=-1)
    if erode_px > 0:
        k = erode_px * 2 + 1
        filled = cv2.erode(filled, np.ones((k, k), np.uint8))
    filled[wall > 0] = 0
    out = arr.copy()
    out[y1:y2, x1:x2][filled > 0] = bg_rgb
    return out


def safe_place_in_dark_bubble(im, clean_arr, box, text, font_name="NanumBarunpenB.ttf", size=30,
                              fill=(255, 255, 255), bg_rgb=(0, 0, 0), tol=30, pad_px=10,
                              spacing=6, min_size=18, max_overflow=0.01):
    """검은/컬러 말풍선 내부 거리변환 정중앙 배치 (꼬리 영향 0, 테두리 충돌 자동 회피)."""
    return safe_place_in_bubble(
        im, clean_arr, box, text,
        font_name=font_name, size=size, fill=fill,
        bg_rgb=bg_rgb, tol=tol, pad_px=pad_px,
        spacing=spacing, min_size=min_size, max_overflow=max_overflow,
    )
