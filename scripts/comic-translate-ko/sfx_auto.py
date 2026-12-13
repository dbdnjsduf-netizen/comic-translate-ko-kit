"""효과음 자동 판별 → 정밀 역식(sfx_lab) 설정 생성 → 기본 렌더/정밀 처리/검사 시트.

번역이 끝난 WORK 폴더에서 풍선 밖 효과음을 전부 모아, 생김새가 특이한 것(외곽선·큰 글자·기울기·곡선·
저대비·여러 단어)만 골라 sfx_lab으로 처리한다. 평범한 작은 효과음은 render.py 방식 그대로 둔다.

usage:
  python sfx_auto.py scan WORK [--thr 0.08]        # 놓친 효과음 후보(검출 문턱 낮춤) → WORK/sfx_scan/ 시트 + candidates.json
  python sfx_auto.py plan WORK                     # 판별·설정 생성 → WORK/sfx_plan.json, WORK/<p>.trans.base.json
  python sfx_auto.py run WORK OUT [--pages a,b]    # 기본 렌더(base) → sfx_lab → OUT/<p>.png/.webp + 검사 시트 WORK/sfx_check/

trans.json 확장:
  blocks의 값 {"text": "...", "sfx": "auto"|"lab"|"plain"}   auto(기본)=판별, lab=무조건 정밀, plain=정밀 처리 안 함
  "sfx" 항목(render.py 색 효과음)에도 "lab": true/false 로 같은 지정 가능
  "sfx_lab": [ {sfx_lab 항목}, ... ]   직접 쓴 정밀 설정(자동보다 우선, 그대로 사용)
  "sfx_extra": [ {"roi": [x,y,w,h], "text": "..."} ]   scan에서 찾은 놓친 효과음(번역 붙여 추가) → 항상 정밀 처리
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, HERE)
import stage
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ENV = dict(os.environ, PYTHONIOENCODING="utf-8")
FONTS = os.path.expanduser("~/.cache/comic-translate-ko/fonts")

def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
def imwrite(p, im):
    cv2.imencode(os.path.splitext(p)[1], im)[1].tofile(p)
def jload(p):
    return json.load(open(p, encoding="utf-8"))
def jsave(p, d):
    json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
def pages(work):
    return sorted(os.path.basename(f)[:-11] for f in glob.glob(os.path.join(work, "*.trans.json"))
                  if not f.endswith(".base.trans.json"))
def plain_text(v):
    t = v["text"] if isinstance(v, dict) else v
    return t.replace("**", "").replace("==", "").replace("~~", "")

def is_sfx_text(t):
    """효과음 같은 짧은 말인지: 12자 이하, 단어가 1개이거나 같은 말 반복."""
    t = t.strip()
    if not t or t == "~" or len(t.replace(" ", "")) > 12: return False
    ws = t.split()
    return len(ws) == 1 or len(set(w.strip("!?.~…") for w in ws)) == 1

# ---------------------------------------------------------------- 분석
def analyze(up2, roi, bubble_mask=None, ink=None):
    """roi(2배) 안의 효과음 글자: 채움·외곽선 색, 글자 조각, 판별 특징.
    ink: 이미 아는 글자 픽셀(페이지 크기 bool, 검출 block_map 또는 render.py 색 범위). 있으면 이것만 글자로 본다."""
    H, W = up2.shape[:2]
    x, y, w, h = roi
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    crop = up2[y0:y1, x0:x1]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bg = np.median(border, 0)
    bgstd = float(np.median(np.abs(border - bg).sum(1)))
    d_bg = np.sqrt(((lab - bg) ** 2).sum(-1))
    fg = d_bg > 26
    if ink is not None:   # 아는 글자 픽셀 + 거기 붙은 외곽선 후보(2px)
        ik = ink[y0:y1, x0:x1]
        fg = (ik | (cv2.dilate(ik.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & fg)) if ik.sum() >= 30 else fg
    if bubble_mask is not None:
        fg &= ~bubble_mask[y0:y1, x0:x1]
    out = dict(roi=[x0, y0, x1 - x0, y1 - y0], ok=False)
    if fg.sum() < 40:
        return out
    pix = lab[fg]
    K = 3 if len(pix) > 300 else 2
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, lbl, cen = cv2.kmeans(pix, K, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    lbl = lbl.ravel()
    cl = np.full(fg.shape, -1, np.int32); cl[fg] = lbl
    bgm = (~fg).astype(np.uint8)
    near_bg = cv2.dilate(bgm, np.ones((3, 3), np.uint8)).astype(bool)
    stats = []
    for k in range(K):
        mk = cl == k; n = int(mk.sum())
        if n < 0.06 * fg.sum(): continue
        stats.append(dict(k=k, n=n, edge=float((mk & near_bg).sum() / n), lab=cen[k]))
    if not stats:
        return out
    # 채움 = 바탕과 덜 닿는(안쪽) 큰 무리, 외곽선 = 채움을 둘러싸며 바탕과 많이 닿는 무리
    stats.sort(key=lambda s: (s["edge"], -s["n"]))
    if ink is not None and ink[y0:y1, x0:x1].sum() >= 30:
        ik = ink[y0:y1, x0:x1]
        for s_ in stats: s_["inink"] = int(((cl == s_["k"]) & ik).sum())
        fill = max(stats, key=lambda s_: s_["inink"] * (1.0 - 0.5 * s_["edge"]))
    else:   # 글자 픽셀을 모를 때: 그림 선(거의 검정)은 채움 후보에서 뺀다
        cand = [s_ for s_ in stats if s_["lab"][0] > 45 * 255 / 100] or stats
        fill = max(cand[:2], key=lambda s: s["n"]) if len(cand) > 1 and cand[1]["n"] > 2.5 * cand[0]["n"] else cand[0]
    fmask = (cl == fill["k"]).astype(np.uint8)
    outline = None; ow = 0.0
    ring = cv2.dilate(fmask, np.ones((7, 7), np.uint8)).astype(bool) & ~fmask.astype(bool)
    for s in stats:
        if s is fill: continue
        mk = cl == s["k"]
        cover = (mk & ring).sum() / max(ring.sum(), 1)   # 채움 둘레를 이 색이 얼마나 덮나
        if cover > 0.45 and np.linalg.norm(s["lab"] - fill["lab"]) > 25:
            outline = s
            dist = cv2.distanceTransform((fmask == 0).astype(np.uint8), cv2.DIST_L2, 5)
            ow = float(np.percentile(dist[mk & (dist < 12)], 90)) if (mk & (dist < 12)).any() else 0
            break
    n, labm, st, cc = cv2.connectedComponentsWithStats(cv2.morphologyEx(fmask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)))
    comps = [i for i in range(1, n) if st[i, 4] >= max(15, 0.01 * fmask.sum())]
    if not comps:
        return out
    ys, xs = np.nonzero(np.isin(labm, comps))
    P = np.stack([xs, ys], 1).astype(float)
    mu = P.mean(0); ev, evec = np.linalg.eigh(np.cov((P - mu).T)); u = evec[:, 1]
    if u[0] < 0: u = -u
    ang = float(np.degrees(np.arctan2(u[1], u[0])))
    C = np.array([cc[i] for i in comps]); hts = np.array([st[i, 3] for i in comps], float)
    curved = False
    if len(C) >= 5:
        t = (C - mu) @ u; v = (C - mu) @ np.array([-u[1], u[0]])
        r1 = np.abs(v - np.polyval(np.polyfit(t, v, 1), t)).mean()
        r2 = np.abs(v - np.polyval(np.polyfit(t, v, 2), t)).mean()
        curved = r1 > 0.18 * np.median(hts) and r2 < 0.6 * r1
    # 줄(단어) 묶음: 가까운 조각끼리
    med_h = float(np.median(hts))
    gm = cv2.dilate(np.isin(labm, comps).astype(np.uint8), np.ones((max(3, int(med_h * 0.3)),) * 2, np.uint8))
    ng, glab = cv2.connectedComponents(gm)
    groups = []
    for g in range(1, ng):
        sel = (glab == g) & np.isin(labm, comps)
        if sel.sum() < 0.08 * len(P): continue
        gy, gx = np.nonzero(sel); Q = np.stack([gx, gy], 1).astype(float); qm = Q.mean(0)
        _, ve = np.linalg.eigh(np.cov((Q - qm).T)); uu = ve[:, 1]
        if uu[0] < 0: uu = -uu
        tq = (Q - qm) @ uu
        a_, b_ = qm + tq.min() * uu, qm + tq.max() * uu
        groups.append([a_[0] + x0, a_[1] + y0, b_[0] + x0, b_[1] + y0])
    groups.sort(key=lambda g: g[0])
    fill_rgb = cv2.cvtColor(np.uint8([[fill["lab"]]]), cv2.COLOR_LAB2BGR)[0, 0][::-1].tolist()
    out_rgb = None if outline is None else cv2.cvtColor(np.uint8([[outline["lab"]]]), cv2.COLOR_LAB2BGR)[0, 0][::-1].tolist()
    spread = float(np.percentile(np.sqrt(((lab[fmask > 0] - fill["lab"]) ** 2).sum(-1)), 90))
    contrast = float(np.linalg.norm(fill["lab"] - bg))
    # 획 굵기(손글씨 판별): 거리 변환 최댓값의 중앙
    dt = cv2.distanceTransform(fmask, cv2.DIST_L2, 5)
    stroke = float(np.percentile(dt[dt > 0], 95)) * 2 if (dt > 0).any() else 0
    out.update(ok=True, fill=[int(v) for v in fill_rgb], outline=None if out_rgb is None else [int(v) for v in out_rgb],
               ow=ow, tol=float(np.clip(spread + 6, 14, 40)), height=med_h, angle=ang, curved=bool(curved),
               contrast=contrast, bgstd=bgstd, groups=groups, stroke=stroke, ncomp=len(comps))
    return out

def fancy_reasons(a, page_h, text=""):
    """정밀 처리할 이유. 기울기·글자 간격만으로는 넣지 않는다(작은 효과음은 render.py가 더 안정적)."""
    r = []
    if not a["ok"]: return r
    big = a["height"] >= 0.02 * page_h
    if a["outline"] is not None and a["ow"] >= 1.5 and a["height"] >= 0.012 * page_h: r.append("외곽선")
    if big: r.append("큰 글자")
    if a["curved"] and a["height"] >= 0.012 * page_h: r.append("곡선")
    if big and a["contrast"] < 32: r.append("저대비")
    ws = text.split()
    if len(ws) >= 2 and len(a["groups"]) == len(ws): r.append("여러 단어")
    return r

def make_item(a, text):
    it = dict(roi=a["roi"], fill=a["fill"], outline=a["outline"], tol=round(a["tol"], 1), grow=3,
              min_area=max(8, int(0.15 * a["height"] ** 2 / 4)), text=text)
    if a["outline"] is not None:
        it["otol"] = 22; it["outline_w"] = round(max(2.0, a["ow"] * 2), 1)
    thin = a["stroke"] < 0.22 * a["height"]
    it["font"] = "Gaegu-Bold.ttf" if thin and a["height"] < 40 else ("NanumSquareRoundEB.ttf" if a["outline"] is not None and not a["curved"] else "BlackHanSans-Regular.ttf")
    if it["font"] != "Gaegu-Bold.ttf": it["skew"] = 10
    ws = text.split()
    if len(ws) >= 2 and len(ws) == len(a["groups"]):
        it["words"] = [[round(v) for v in g] for g in a["groups"]]
    elif a["curved"]:
        it["rot"] = int(round(np.clip(a["angle"] * 0.15, -10, 10)))
    else:
        it["curve"] = 1
    if a["height"] < 30: it["scale"] = 1.25   # 작은 효과음은 한글이 원문보다 작아 보이기 쉽다
    return it

def sfx_ink(up2, sp):
    """render.py 색 효과음 항목과 같은 기준으로 글자 픽셀."""
    hsv = cv2.cvtColor(up2, cv2.COLOR_BGR2HSV)
    h0, h1 = sp["hue"]
    m = (hsv[..., 0] >= h0) & (hsv[..., 0] <= h1) & (hsv[..., 2] >= sp.get("min_val", 150)) & (hsv[..., 1] >= sp.get("loose_sat", 30))
    if "max_sat" in sp: m &= hsv[..., 1] <= sp["max_sat"]
    if "max_val" in sp: m &= hsv[..., 2] <= sp["max_val"]
    rx, ry, rw, rh = sp["roi"]; r = np.zeros(m.shape, bool); r[max(0, ry):ry + rh, max(0, rx):rx + rw] = True
    return m & r

# ---------------------------------------------------------------- plan
def cmd_plan(work):
    plan = {}
    for p in pages(work):
        tp = os.path.join(work, p + ".trans.json"); t = jload(tp)
        det = jload(os.path.join(work, p + ".det.json"))
        up2 = imread(os.path.join(work, p + "_up.png")); H = up2.shape[0]
        bmask = np.zeros(up2.shape[:2], bool)
        blocks = {str(b["id"]): b for b in det["blocks"]}
        block_map = np.load(os.path.join(work, p + ".det.npz"))["block"]
        for b in det["blocks"]:
            if b["kind"] == "bubble":
                x, y, w, h = det["bubbles"][b["bubble"]]["bbox"] if b["bubble"] < len(det["bubbles"]) else b["bbox"]
                bmask[y:y + h, x:x + w] = True
        base = json.loads(json.dumps(t)); items = list(t.get("sfx_lab", [])); log = []
        manual_rois = [it["roi"] for it in items]
        def covered(r):
            for m in manual_rois:
                ix = max(0, min(r[0] + r[2], m[0] + m[2]) - max(r[0], m[0])); iy = max(0, min(r[1] + r[3], m[1] + m[3]) - max(r[1], m[1]))
                if ix * iy > 0.4 * r[2] * r[3]: return True
            return False
        # 1) 풍선 밖 블록
        for k, v in t["blocks"].items():
            b = blocks.get(k)
            if not b or b["kind"] != "free": continue
            mode = v.get("sfx", "auto") if isinstance(v, dict) else "auto"
            tx = plain_text(v)
            if mode == "plain" or not tx.strip() or (mode == "auto" and (not is_sfx_text(tx) or (isinstance(v, dict) and "style" in v))):
                continue
            x, y, w, h = b["bbox"]; roi = [x - 6, y - 6, w + 12, h + 12]
            if covered(roi): base["blocks"][k] = ""; continue
            a = analyze(up2, roi, ink=block_map == int(k) + 1)
            rs = fancy_reasons(a, H, tx) if mode == "auto" else ["지정"]
            if rs and a["ok"]:
                items.append(dict(make_item(a, tx), src=["block", k])); base["blocks"][k] = ""
                log.append(("block %s" % k, tx, rs))
        # 2) render.py 색 효과음
        keep = []
        for si, s in enumerate(t.get("sfx", [])):
            if "roi" not in s or s.get("lab") is False or not s.get("text", "").strip() or covered(s["roi"]):
                keep.append(s) if not ("roi" in s and covered(s["roi"])) else None; continue
            a = analyze(up2, s["roi"], ink=sfx_ink(up2, s))
            rs = fancy_reasons(a, H, s["text"]) if not s.get("lab") else ["지정"]
            if rs and a["ok"]:
                items.append(dict(make_item(a, s["text"]), src=["sfx", si])); log.append(("sfx", s["text"], rs))
            else:
                keep.append(s)
        base["sfx"] = keep
        # 3) scan으로 추가한 놓친 효과음
        for e in t.get("sfx_extra", []):
            if not e.get("text", "").strip(): continue
            a = analyze(up2, e["roi"], bmask)
            if a["ok"]:
                it = make_item(a, e["text"]); it.update({k_: v_ for k_, v_ in e.items() if k_ not in ("roi", "text")})
                items.append(it); log.append(("extra", e["text"], fancy_reasons(a, H, e["text"]) or ["추가"]))
        base.pop("sfx_lab", None); base.pop("sfx_extra", None)
        if items:
            plan[p] = items
            jsave(os.path.join(work, p + ".base.trans.json"), base)
            for l in log: print(p, *l)
        else:
            bp = os.path.join(work, p + ".base.trans.json")
            if os.path.exists(bp): os.remove(bp)
    jsave(os.path.join(work, "sfx_plan.json"), plan)
    print("pages:", len(plan), "items:", sum(len(v) for v in plan.values()))

# ---------------------------------------------------------------- run
def _render_base(work, p, base_dir):
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "render.py"), os.path.join(work, p + "_up.png"), os.path.join(work, p),
                        os.path.join(work, p + ".base.trans.json"), os.path.join(base_dir, p + ".png"),
                        "--hires", os.path.join(work, p + "_up4.png")], capture_output=True, text=True, encoding="utf-8", errors="replace", env=ENV)
    if r.returncode: print("render FAIL", p, r.stderr[-500:])

def _lab(work, plan, base_dir, out, chk):
    sp = os.path.join(work, "sfx_plan.run.json"); jsave(sp, plan)
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "sfx_lab.py"), sp, work, base_dir, out, "--debug", chk],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=ENV)
    print(r.stdout); print(r.stderr[-2000:]) if r.returncode else None
    return jload(os.path.join(chk, "scores.json")) if os.path.exists(os.path.join(chk, "scores.json")) else []

def cmd_run(work, out, only):
    """기본 렌더 → sfx_lab → 점수가 나쁜 자동 항목은 render.py 방식으로 되돌려 다시(자동 처리가 기존보다 나빠지지 않게)."""
    plan = jload(os.path.join(work, "sfx_plan.json"))
    if only: plan = {k: v for k, v in plan.items() if k in only}
    base_dir = os.path.join(work, "sfx_base"); os.makedirs(base_dir, exist_ok=True); os.makedirs(out, exist_ok=True)
    chk = os.path.join(work, "sfx_check")
    for p in plan: _render_base(work, p, base_dir)
    scores = _lab(work, plan, base_dir, out, chk)
    # 실패 판정: 원문 색이 남음(8%+) 또는 한글이 거의 안 그려짐(원문 잉크의 0.15배 미만). 수동(sfx_lab)·추가(sfx_extra) 항목은 되돌리지 않음
    redo = {}
    for sc in scores:
        it = [i for i in plan[sc["page"]]][sc["k"]] if sc["k"] < len(plan[sc["page"]]) else None
        if it is None or "src" not in it: continue
        if sc["residue"] > 0.06 or sc.get("smear", 0) > 0.25 or sc["size"] < 0.15:
            redo.setdefault(sc["page"], []).append(sc["k"])
    for p, ks in redo.items():
        t = jload(os.path.join(work, p + ".trans.json")); bp = os.path.join(work, p + ".base.trans.json"); base = jload(bp)
        for k in ks:
            kind, ref = plan[p][k]["src"]
            if kind == "block": base["blocks"][ref] = t["blocks"][ref]
            else: base.setdefault("sfx", []).append(t["sfx"][ref])
            print("되돌림(render.py 방식)", p, plan[p][k]["text"])
        plan[p] = [it for i, it in enumerate(plan[p]) if i not in ks]
        jsave(bp, base); _render_base(work, p, base_dir)
    if redo:
        jsave(os.path.join(work, "sfx_plan.json"), dict(jload(os.path.join(work, "sfx_plan.json")), **plan))
        empty = [p for p in redo if not plan[p]]
        from PIL import Image
        for p in empty:   # 정밀 항목이 다 빠진 페이지는 기본 렌더가 최종
            Image.open(os.path.join(base_dir, p + ".png")).save(os.path.join(out, p + ".png"))
        sub = {p: plan[p] for p in redo if plan[p]}
        if sub:
            sc2 = _lab(work, sub, base_dir, out, chk + "_2")
    from PIL import Image
    for p in plan:
        f = os.path.join(out, p + ".png")
        if os.path.exists(f):   # PNG는 검수용 4배 그대로, WebP만 화면에 맞게 축소(pipeline.py와 같은 규칙)
            im = Image.open(f).convert("RGB")
            s = min(1, A.max_side / min(max(im.size), 2 * min(im.size))) if A.max_side > 0 else 1
            if s < 1: im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
            im.save(os.path.join(out, p + ".webp"), "WEBP", quality=88, method=6)
            stage.mark_base(out, p, "sfx")   # 이 PNG가 sfx_art·scene_text의 새 입력이다(이전 단계 기록은 지운다)
    print("pages:", len(plan), "되돌린 항목:", sum(len(v) for v in redo.values()))

# ---------------------------------------------------------------- scan
def cmd_scan(work, thr):
    import torch
    from PIL import Image, ImageDraw
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    M = os.path.expanduser("~/.cache/comic-translate-ko/models/ctbd")
    proc = AutoImageProcessor.from_pretrained(M); model = AutoModelForObjectDetection.from_pretrained(M).eval()
    sd = os.path.join(work, "sfx_scan"); os.makedirs(sd, exist_ok=True)
    cands = {}; tiles = []
    for p in pages(work):
        t = jload(os.path.join(work, p + ".trans.json")); det = jload(os.path.join(work, p + ".det.json"))
        img = imread(os.path.join(work, p + "_up.png")); H, W = img.shape[:2]
        with torch.inference_mode():
            o = model(**proc(images=Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), return_tensors="pt"))
        res = proc.post_process_object_detection(o, threshold=thr, target_sizes=[(H, W)])[0]
        have = [b["bbox"] for b in det["blocks"]] + [b["bbox"] for b in det["bubbles"]]
        have += [s["roi"] for s in t.get("sfx", []) if "roi" in s] + [s["roi"] for s in t.get("sfx_lab", [])] + [s["roi"] for s in t.get("sfx_extra", [])]
        def ov(r):
            for q in have:
                ix = max(0, min(r[0] + r[2], q[0] + q[2]) - max(r[0], q[0])); iy = max(0, min(r[1] + r[3], q[1] + q[3]) - max(r[1], q[1]))
                if ix * iy > 0.3 * r[2] * r[3]: return True
            return False
        n = 0
        for s, l, b in zip(res["scores"].tolist(), res["labels"].tolist(), res["boxes"].tolist()):
            if l != 2: continue   # 풍선 밖 글자만
            x0, y0, x1, y1 = [int(v) for v in b]; r = [x0, y0, x1 - x0, y1 - y0]
            if r[2] < 12 or r[3] < 10 or ov(r): continue
            a = analyze(img, [x0 - 6, y0 - 6, r[2] + 12, r[3] + 12])
            if not a["ok"]: continue
            # 효과음다운 것만: 대사보다 큰 글자 + 색이 있거나 흰 글자(검은 손글씨·그림 잔선 제외)
            if a["height"] < 0.014 * H: continue
            if not (max(a["fill"]) - min(a["fill"]) > 60 or min(a["fill"]) > 200): continue
            cid = "%s#%d" % (p, n); n += 1
            cands[cid] = dict(page=p, roi=[x0 - 6, y0 - 6, r[2] + 12, r[3] + 12], score=round(s, 2), why=fancy_reasons(a, H))
            c = img[max(0, y0 - 20):y1 + 20, max(0, x0 - 20):x1 + 20]
            sc = min(1.0, 300 / max(c.shape[1], 1)); c = cv2.resize(c, None, fx=sc, fy=sc)
            pil = Image.new("RGB", (c.shape[1], c.shape[0] + 16), "white"); pil.paste(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)), (0, 16))
            ImageDraw.Draw(pil).text((2, 2), "%s %.2f" % (cid, s), fill="red"); tiles.append(pil)
    jsave(os.path.join(sd, "candidates.json"), cands)
    # 시트(세로 1800px씩)
    k = 0; i = 0
    while i < len(tiles):
        col = []; hh = 0
        while i < len(tiles) and (hh + tiles[i].height < 1800 or not col):
            col.append(tiles[i]); hh += tiles[i].height + 4; i += 1
        Wd = max(t_.width for t_ in col); s = Image.new("RGB", (Wd, hh), (200, 200, 200)); yy = 0
        for t_ in col: s.paste(t_, (0, yy)); yy += t_.height + 4
        s.save(os.path.join(sd, "scan%02d.png" % k)); k += 1
    print(len(cands), "candidates,", k, "sheets ->", sd)

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["scan", "plan", "run"]); ap.add_argument("work"); ap.add_argument("out", nargs="?")
ap.add_argument("--thr", type=float, default=0.08); ap.add_argument("--pages")
ap.add_argument("--max-side", type=int, default=2400, help="WebP 긴 변 상한. 0 = 4배 그대로")
A = ap.parse_args()
if A.cmd == "plan": cmd_plan(A.work)
elif A.cmd == "run": cmd_run(A.work, A.out, A.pages.split(",") if A.pages else None)
else: cmd_scan(A.work, A.thr)
