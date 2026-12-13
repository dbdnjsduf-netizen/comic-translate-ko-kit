"""역식 결과 자동 검수와 특수 요소 보고서.

모으는 것
  WORK/<p>.style.json    render.py: 글자 작음·자리 없음·대체 글꼴, 자동 특수효과
  WORK/<p>.scene.json    scene_text.py: 항목별 경고와 실패
  WORK/<p>.sfx_art.json  sfx_art.py: 항목별 경고와 실패
  WORK/sfx_check*/scores.json  sfx_auto.py(sfx_lab): 잔여·번짐·크기 점수가 나쁜 항목
  OUT/.stage             trans.json에 항목이 있는데 아직 돌리지 않은 단계
  trans.json "notes"     재현하지 못했거나 판단이 필요한 곳: [{"roi":[x,y,w,h], "what":"금속 양각 간판", "how":"원문 유지, 번역을 옆에 작게 병기"}]
만드는 것
  WORK/qa/report.md         고칠 것 + 특수 요소 처리 내역
  WORK/qa/sheetNN.png       확인이 필요한 곳의 원본|결과 비교
  WORK/review/<p>.png       페이지 전체 원본|결과
  WORK/review/<p>_zoom.png  그 쪽의 효과음·장면 글자·손작업(hand)·경고 자리를 크게 본 원본|결과(있는 쪽만)

usage: python qa.py WORK OUT [--pages a,b]
"""
import argparse, glob, json, os, sys
from PIL import Image, ImageDraw, ImageFont
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ap = argparse.ArgumentParser(); ap.add_argument("work"); ap.add_argument("out"); ap.add_argument("--pages")
a = ap.parse_args()
only = set(a.pages.split(",")) if a.pages else None
QA = os.path.join(a.work, "qa"); os.makedirs(QA, exist_ok=True)
R_ = os.path.join(a.work, "review"); os.makedirs(R_, exist_ok=True)


try:      # 타일 제목에 한글이 나오게(기본 글꼴은 한글이 네모로 찍힌다)
    import lettering
    LABEL = ImageFont.truetype(lettering.find_font("NanumGothic-Bold.ttf"), 12)
except Exception:
    LABEL = None


def lost_lines(p, t, src4, res):
    """원본의 긴 선(풍선 테두리·칸 경계선)이 결과에서 사라진 곳의 상자 목록(작업 좌표).
    번역한 블록의 글자 자리와 장면 글자·효과음 항목 자리는 일부러 지운 곳이라 뺀다."""
    import numpy as np, cv2
    a0 = np.asarray(src4.convert("L")); a1 = np.asarray(res.convert("L").resize(src4.size, Image.LANCZOS))
    dark = (a0 < 90).astype(np.uint8)
    lost = (dark > 0) & (a1 > 170)
    if lost.sum() < 30:
        return []
    H, W = a0.shape; long_ = max(H, W); k = 2.0     # _up4 = 작업 좌표의 2배
    ex = np.zeros((H, W), np.uint8)
    nz = os.path.join(a.work, p + ".det.npz")
    ids = [int(i) + 1 for i, v in t.get("blocks", {}).items() if (v.get("text", "") if isinstance(v, dict) else v).strip()]
    if os.path.exists(nz) and ids:
        ex |= cv2.resize(np.isin(np.load(nz)["block"], ids).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    q = max(5, int(long_ * .004)) | 1
    ex = cv2.dilate(ex, np.ones((q, q), np.uint8))
    boxes = [s.get("roi") or s.get("bbox") for key in ("scene", "sfx_art", "sfx_lab", "sfx_extra", "sfx", "extra", "hand") for s in t.get(key, [])]
    boxes += [[min(v[0] for v in s["quad"]), min(v[1] for v in s["quad"]), max(v[0] for v in s["quad"]) - min(v[0] for v in s["quad"]),
               max(v[1] for v in s["quad"]) - min(v[1] for v in s["quad"])] for s in t.get("scene", []) if "quad" in s]
    for b in [b for b in boxes if b] + list(t.get("erase", [])):
        x, y, w, h = [int(v * k) for v in b]
        ex[max(0, y - q):y + h + q, max(0, x - q):x + w + q] = 1
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    big = np.flatnonzero(np.maximum(st[:, 2], st[:, 3]) >= .06 * long_); big = big[big > 0]
    cand = (lost & np.isin(lab, big) & (ex == 0)).astype(np.uint8)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(cv2.dilate(cand, np.ones((q, q), np.uint8)), connectivity=8)
    out = []
    for i in range(1, n2):
        if int(cand[lab2 == i].sum()) >= 2 * q * q:
            x, y, w, h = st2[i, :4]
            out.append([int(x / k), int(y / k), int(w / k), int(h / k)])
    return out


def paper_tone(p, t, src4, res):
    """지운 자리가 원본 종이보다 밝게(또는 흐린 글자 유령으로) 남은 곳의 상자 목록(작업 좌표)과 종이 밝기.
    종이가 244 회색인 흑백 만화를 렌더러가 순백(255)으로 칠해, 통째 칠한 풍선이 흰 타원으로, 지운 글자가 흰 글자 모양으로
    남았는데 '선이 지워졌나'만 보는 검사로는 못 잡았다(에바 TS 팬만화, 2026-11-23).
      밝음: 결과가 종이보다 7 넘게 밝고 원본보다도 7 넘게 밝은 자리(새 글자 둘레 제외).
      유령: 번역한 블록 상자 안에서 원본은 글자(어두움)였는데 결과는 종이와 6~60 차이 나는 흐린 회색인 자리."""
    import numpy as np, cv2
    a0 = np.asarray(src4.convert("L")).astype(np.int16)
    a1 = np.asarray(res.convert("L").resize(src4.size, Image.LANCZOS)).astype(np.int16)
    br = a0[a0 > 190]
    if br.size < 1000:
        return [], [], None
    paper = int(np.bincount(br.ravel()).argmax())
    H, W = a0.shape; k = 2.0
    newtxt = cv2.dilate((a1 < 150).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    q = max(5, int(max(H, W) * .004)) | 1
    out_b, out_g = [], []
    if paper < 249:
        bright = ((a1 >= paper + 7) & (a1 >= a0 + 7) & ~newtxt).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(bright, np.ones((q, q), np.uint8)), connectivity=8)
        for i in range(1, n):
            if int(bright[lab == i].sum()) >= 4 * q * q:
                x, y, w, h = st[i, :4]; out_b.append([int(x / k), int(y / k), int(w / k), int(h / k)])
    det = os.path.join(a.work, p + ".det.json")
    if os.path.exists(det):
        blocks = json.load(open(det, encoding="utf-8")).get("blocks", [])
        for b in blocks:
            v = t.get("blocks", {}).get(str(b["id"]), "")
            if not (v.get("text", "") if isinstance(v, dict) else v).strip():
                continue
            x, y, w, h = [int(c * k) for c in b["bbox"]]
            s0, s1 = a0[y:y + h, x:x + w], a1[y:y + h, x:x + w]
            g = (s0 < paper - 60) & (np.abs(s1 - paper) >= 6) & (np.abs(s1 - paper) <= 60) & ~newtxt[y:y + h, x:x + w]
            if g.sum() > max(150, .004 * w * h):
                out_g.append([int(b["id"])] + [int(c) for c in b["bbox"]] + [int(g.sum())])
    return out_b, out_g, paper


def jload(f, default=None):
    return json.load(open(f, encoding="utf-8")) if os.path.exists(f) else default


def out_image(p):
    for e in (".png", ".webp"):
        f = os.path.join(a.out, p + e)
        if os.path.exists(f):
            return Image.open(f).convert("RGB")
    return None


def tile(p, src, res, box, label, k=1.0, m=30, cap=(420, 300)):
    """box는 작업 좌표. src가 작업 좌표의 k배 이미지면 k를 준다(_up4는 2)."""
    x, y, w, h = [v * k for v in box]; m = m * k
    S = res.width / src.width
    x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(src.width, x + w + m), min(src.height, y + h + m)   # 쪽 밖으로 나가면 검은 띠가 생긴다
    c1 = src.crop((int(x0), int(y0), int(x1), int(y1)))
    c2 = res.crop((int(x0 * S), int(y0 * S), int(x1 * S), int(y1 * S)))
    s = min(1, cap[0] / max(1, c1.width), cap[1] / max(1, c1.height))
    c1 = c1.resize((max(1, int(c1.width * s)), max(1, int(c1.height * s))), Image.LANCZOS); c2 = c2.resize(c1.size, Image.LANCZOS)
    t = Image.new("RGB", (c1.width * 2 + 4, c1.height + 16), "white")
    t.paste(c1, (0, 16)); t.paste(c2, (c1.width + 4, 16))
    ImageDraw.Draw(t).text((2, 1), f"{p} {label}"[:90], fill=(200, 0, 0), font=LABEL)
    return t


def pack(tiles, namer, Wd=1750, Hg=1900):
    """타일을 시트로 묶어 저장. 반환: 시트 수"""
    x = y = rh = k = n = 0; sh = Image.new("RGB", (Wd, Hg), (205, 205, 205))
    for t_ in tiles:
        if x + t_.width > Wd:
            x = 0; y += rh + 6; rh = 0
        if y + t_.height > Hg:
            sh.crop((0, 0, Wd, max(1, y))).save(namer(k)); k += 1
            sh = Image.new("RGB", (Wd, Hg), (205, 205, 205)); x = y = rh = 0
        sh.paste(t_, (x, y)); x += t_.width + 6; rh = max(rh, t_.height); n += 1
    if n:
        sh.crop((0, 0, Wd, y + rh + 2)).save(namer(k)); k += 1
    return k


def stem(f, suffix):
    return os.path.basename(f)[: -len(suffix)]


# 정밀 효과음(sfx_lab) 점수: 되돌린 뒤 다시 돌린 쪽은 _2의 점수가 최종이다
scores = jload(os.path.join(a.work, "sfx_check", "scores.json"), [])
sc2 = jload(os.path.join(a.work, "sfx_check_2", "scores.json"), [])
if sc2:
    redone = {s["page"] for s in sc2}
    scores = [s for s in scores if s["page"] not in redone] + sc2
plan = jload(os.path.join(a.work, "sfx_plan.json"), {})

problems, specials, tiles = [], [], []
names = set()
for suf in (".style.json", ".scene.json", ".sfx_art.json"):
    names |= {stem(f, suf) for f in glob.glob(os.path.join(a.work, "*" + suf))}
names |= {s["page"] for s in scores}
names |= {stem(f, ".trans.json") for f in glob.glob(os.path.join(a.work, "hand_*.py")) for f in [os.path.join(a.work, os.path.basename(f)[5:-3] + ".trans.json")] if os.path.exists(f)}
zoom_pages = 0
for p in sorted(names):
    if only and p not in only:
        continue
    d = jload(os.path.join(a.work, p + ".style.json"), {"blocks": []})
    t = jload(os.path.join(a.work, p + ".trans.json"), {})
    up, res = os.path.join(a.work, p + "_up.png"), out_image(p)
    src = Image.open(up).convert("RGB") if os.path.exists(up) else None
    up4f = os.path.join(a.work, p + "_up4.png")
    src4 = Image.open(up4f).convert("RGB") if os.path.exists(up4f) else None
    zoom = []

    def big(box, label):
        if box and res is not None and (src4 or src):
            zoom.append(tile(p, src4 or src, res, box, label, k=2.0 if src4 else 1.0, m=24, cap=(840, 620)))

    if src4 is not None and res is not None and t.get("lost_check", True):
        try:
            ll = lost_lines(p, t, src4, res)
        except Exception as e:
            ll = []; print(f"[qa] {p}: 지워진 선 검사 실패 {type(e).__name__} {e}")
        if ll:
            problems.append((p, "-", "", f'원본의 선(풍선 테두리·칸 경계선)이 지워진 듯한 곳 {len(ll)}곳 {ll[:4]} -> 확인 후 trans.json "restore": [[x,y,w,h]]'))
            for b_ in ll[:6]:
                tiles.append(tile(p, src, res, b_, "지워진 선?")) if src else None
                big(b_, "지워진 선?")
    if src4 is not None and res is not None and t.get("tone_check", True):
        try:
            pb, pg, paper = paper_tone(p, t, src4, res)
        except Exception as e:
            pb, pg, paper = [], [], None; print(f"[qa] {p}: 종이색 검사 실패 {type(e).__name__} {e}")
        if pb:
            problems.append((p, "-", "", f"지운 자리가 원본 종이({paper})보다 밝다 {len(pb)}곳 {pb[:4]}(작업 좌표) -> 흰 얼룩·흰 글자 유령. "
                                         "채움색·지운 범위를 확인(troubleshooting '회색 종이')"))
            for b_ in pb[:4]:
                big(b_, "종이보다 밝음")
        if pg:
            problems.append((p, ",".join(str(g[0]) for g in pg[:4]), "", f"지운 글자 자리에 흐린 원문 윤곽(유령) {len(pg)}블록 {[g[1:5] for g in pg[:4]]} -> 지우기 범위가 좁다"))
            for g in pg[:4]:
                big(g[1:5], "흐린 유령?")
    # render가 찾은 남은 원문 조각 중 최종 결과에도 그대로 남은 것(draw·hand가 지우지 않은 것). 새 글자 밑에 깔리면 눈으로는 놓친다(겐지로 2편 3쪽 親, 2026-11-16)
    if d.get("residue") and src is not None and res is not None and src4 is not None:
        k4 = src4.width / src.width; kr = res.width / src4.width
        o4 = np.asarray(src4.convert("L")).astype(np.int16); r4 = np.asarray(res.convert("L").resize(src4.size)).astype(np.int16)
        left = []
        for x_, y_, w_, h_ in d["residue"]:
            if any(x_ < rx + rw and rx < x_ + w_ and y_ < ry + rh and ry < y_ + h_ for rx, ry, rw, rh in t.get("restore", [])):
                continue   # restore로 되살린 선
            X0, Y0, X1, Y1 = [int(v * k4) for v in (x_ - 2, y_ - 2, x_ + w_ + 2, y_ + h_ + 2)]
            oo, rr = o4[Y0:Y1, X0:X1], r4[Y0:Y1, X0:X1]
            g_ = int(6 * k4); O2, R2 = o4[max(0, Y0 - g_):Y1 + g_, max(0, X0 - g_):X1 + g_], r4[max(0, Y0 - g_):Y1 + g_, max(0, X0 - g_):X1 + g_]
            if ((R2 < 110) & (np.abs(O2 - R2) >= 40)).sum() > 20:   # 새 글자와 겹친 자리는 원문 획과 구별이 안 된다 -> 빼기
                continue
            if ((oo < 110) & (rr < 110) & (np.abs(oo - rr) < 40)).sum() >= 6:
                left.append([x_, y_, w_, h_])
        if left:
            problems.append((p, "-", "", f"남은 원문 조각 {len(left)}곳 {left[:4]}(작업 좌표) -> 원문 획이면 hand에서 지우고(새 글자와 겹치면 블록 값을 U+200B로 비우고 직접 식자), 반쯤 지워진 선이면 trans.json restore"))
            for b_ in left[:6]:
                big(b_, "남은 원문?")
    pend = stage.pending(a.out, p, t, p in plan)
    if pend:
        problems.append((p, "-", "", "아직 안 돌린 단계: " + ", ".join(pend) + " -> pipeline.py post"))
    base = d.get("base")
    # "작다"의 기준은 작업 좌표 크기에 비례한다(1331x2047 원본은 작업 좌표가 665폭이라 11px도 정상)
    small_px = round(13 * min(1, max(src.size) / 1400)) if src else 13
    for b in d["blocks"]:
        fl = []
        if b.get("forced"): fl.append("자리 없음(최소 크기 강제)")
        if b.get("tight"): fl.append(f"글자 작음({b['size']}px, 기본 {base}px)")
        if b.get("size", 99) <= small_px: fl.append(f"{small_px}px 이하")
        if b.get("fallback"): fl.append("대체 글꼴: " + "".join(b["fallback"]))
        if b.get("broke"): fl.append("낱말 안에서 줄 나눔")
        if fl:
            problems.append((p, b["id"], b["text"], "; ".join(fl)))
            if src and res and b.get("bbox"):
                tiles.append(tile(p, src, res, b["bbox"], f"#{b['id']} " + "; ".join(fl)))
        if b.get("vertical"):
            specials.append((p, f"블록 {b['id']}", b["text"], "세로쓰기(가로로 못 넣는 곳인지 확인)"))
            big(b.get("bbox"), f"#{b['id']} 세로쓰기")
        if b.get("fx"):
            shown = {k: v for k, v in b["fx"].items() if k != "soft"}
            if shown:
                specials.append((p, f"블록 {b['id']}", b["text"], "자동 측정 재현: " + json.dumps(shown, ensure_ascii=False)))
                if src and res and b.get("bbox"):
                    tiles.append(tile(p, src, res, b["bbox"], f"#{b['id']} fx"))
    for key, label, recs in (("scene", "장면 글자", jload(os.path.join(a.work, p + ".scene.json"), [])),
                             ("sfx_art", "효과음 재현", jload(os.path.join(a.work, p + ".sfx_art.json"), []))):
        for c in recs:
            box = c.get("box") or c.get("roi")
            if c.get("warn"):
                problems.append((p, f"{label} {c['index']}", (c.get("text") or "").replace("\n", " / "), "; ".join(c["warn"])))
                if src and res and box:
                    tiles.append(tile(p, src, res, box, f"{label} {c['index']} " + "; ".join(c["warn"])))
            big(box, f"{label} {c['index']}" + (" [경고]" if c.get("warn") else ""))
        for i, s in enumerate(t.get(key, [])):
            txt = (s.get("text") or " / ".join(l["text"] for l in s.get("lines", [])) or "".join(g.get("text", "") for g in s.get("glyphs", []))).replace("\n", " / ")
            specials.append((p, f"{label} {i}", txt, f"재질 {s.get('material', '자동')}, 글꼴 {s.get('font', '자동')}"))
    for s in scores:
        if s["page"] != p:
            continue
        if not plan.get(p):      # 점수가 나빠 자동으로 되돌린 항목(그 쪽의 정밀 항목이 다 빠졌다)
            specials.append((p, f"정밀 효과음 {s['k']}", s.get("text", ""), "점수가 나빠 render.py 방식으로 되돌림: " + ", ".join(s.get("bad", []))))
            continue
        items_ = plan.get(p, []); roi = items_[s["k"]].get("roi") if s["k"] < len(items_) else None
        if s.get("bad"):
            problems.append((p, f"정밀 효과음 {s['k']}", s.get("text", ""), "점수 나쁨: " + ", ".join(s["bad"]) + f" (잔여 {s['residue']:.0%}, 크기비 {s['size']})"))
            if src and res and roi:
                tiles.append(tile(p, src, res, roi, f"정밀 효과음 {s['k']} " + ",".join(s["bad"])))
        else:
            specials.append((p, f"정밀 효과음 {s['k']}", s.get("text", ""), f"sfx_lab (잔여 {s['residue']:.0%}, 크기비 {s['size']})"))
        big(roi, f"정밀 효과음 {s['k']}" + (" [점수 나쁨]" if s.get("bad") else ""))
    for i, s in enumerate(t.get("hand", [])):   # 직접 처리한 효과음·간판(WORK/hand_<p>.py)
        specials.append((p, f"손작업 {i}", s.get("what", ""), f"WORK/hand_{p}.py"))
        big(s.get("roi"), f"손작업 {i}")
    for n in t.get("notes", []):
        n = {"what": n} if isinstance(n, str) else n     # 문자열 메모도 받는다(2026-11-17, 문자열이면 qa가 죽었다)
        specials.append((p, "메모", n.get("what", ""), n.get("how", "확인 필요")))
        if src and res and n.get("roi"):
            tiles.append(tile(p, src, res, n["roi"], "메모: " + n.get("what", "")))
        big(n.get("roi"), "메모: " + n.get("what", ""))

    # 페이지별 원본|결과 한 장: 검수 에이전트와 메인이 페이지당 이미지 하나만 보도록
    if res is not None and (src4 or src):
        x_ = src4 or src; y_ = res.resize(x_.size, Image.LANCZOS)
        pair = Image.new("RGB", (x_.width * 2 + 12, x_.height), "white"); pair.paste(x_, (0, 0)); pair.paste(y_, (x_.width + 12, 0))
        k_ = min(1, 1700 / pair.width)
        pair.resize((int(pair.width * k_), int(pair.height * k_)), Image.LANCZOS).save(os.path.join(R_, p + ".png"))
    zf = os.path.join(R_, p + "_zoom.png")
    for old in glob.glob(os.path.join(R_, p + "_zoom*.png")):
        os.remove(old)
    if zoom:   # 페이지 크기로는 안 보이는 간판·효과음의 지운 자리와 테두리를 한 장으로
        pack(zoom, lambda k, p=p: os.path.join(R_, f"{p}_zoom{k}.png"), Hg=2400)
        first = os.path.join(R_, p + "_zoom0.png")
        if os.path.exists(first) and not os.path.exists(os.path.join(R_, p + "_zoom1.png")):
            os.replace(first, zf)
        zoom_pages += 1

order = ("안 돌린", "실패", "지워진 듯", "자리 없음", "글자 작음", "겹침", "벗어남", "점수 나쁨")
problems.sort(key=lambda r: next((i for i, k in enumerate(order) if k in r[3]), len(order)))   # 실제로 고칠 것이 먼저 보이게

with open(os.path.join(QA, "report.md"), "w", encoding="utf-8") as f:
    f.write("# 역식 검수 보고\n\n## 고칠 것\n\n")
    if problems:
        f.write("| 페이지 | 블록 | 글 | 문제 |\n|---|---|---|---|\n")
        for r in problems:
            f.write("| " + " | ".join(str(v).replace("|", "/") for v in r) + " |\n")
    else:
        f.write("없음\n")
    f.write("\n## 특수 요소 처리 내역\n\n")
    if specials:
        f.write("| 페이지 | 대상 | 글 | 처리 |\n|---|---|---|---|\n")
        for r in specials:
            f.write("| " + " | ".join(str(v).replace("|", "/") for v in r) + " |\n")
    else:
        f.write("없음\n")

for old in glob.glob(os.path.join(QA, "sheet*.png")) if not only else []:
    os.remove(old)
n_sheets = pack(tiles, lambda k: os.path.join(QA, f"sheet{k:02d}.png"))
print(f"[qa] 고칠 것 {len(problems)}건, 특수 요소 {len(specials)}건 -> {QA}\\report.md, 비교 시트 {n_sheets}장, 확대 시트 {zoom_pages}쪽({R_}\\<p>_zoom.png)")
