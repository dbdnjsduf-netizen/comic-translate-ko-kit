"""여러 페이지 일괄 처리.

  python pipeline.py prep   IMG_DIR WORK_DIR [--lang en|ja] [--detector model|classic] [--series 이름] [--redetect]
      각 이미지: 업스케일 -> WORK/<이름>_up4.png(출력 좌표) + <이름>_up.png(작업 좌표 = 그 절반), 검출 -> WORK/<이름>.det.json/.npz/.annot.png
      긴 변이 --hires-min(기본 1800px) 이상인 원본은 업스케일하지 않는다(원본을 그대로 _up4, 절반을 _up으로).
      번역 템플릿 WORK/<이름>.trans.json 을 (없을 때만) 만든다.
      이미 검출한 쪽(det.json과 trans.json이 있는 쪽)은 다시 검출하지 않는다. 번호가 번역과 어긋나기 때문이다. 다시 하려면 --redetect.
      --series: <skill>/works/<이름>/ 의 glossary.md·styles.json·book_base.json 을 WORK로 가져온다(없는 것만).
  python pipeline.py render WORK_DIR [OUT_DIR] [--pages 006,013] [--rebase]
      WORK/<이름>.trans.json 이 있는 페이지를 식자 -> OUT/<원본이름>.png + .webp (긴 변 2400px로 축소, 품질 88). OUT_DIR 기본값: WORK/out
      작품 기준 글자 크기(WORK/book_base.json)가 이미 있으면 그대로 쓴다. 다시 재려면 --rebase.
      끝나면 qa.py로 검수 보고서를 만든다. 효과음·장면 글자가 있는 쪽은 이어서 post를 돌린다.
  python pipeline.py preclean WORK_DIR [--pages 01,02]
      render 전에 원문을 미리 지운 판(WORK/<이름>_clean_up4.png)을 만든다: 반투명·색 말풍선, 흰 테두리 색 글자, 칸 가장자리 캡션.
      trans.json에 "cleaned"가 적히고, render는 스스로 지우지 않고 그 판에 식자한다(preclean.py 맨 위 설명).
  python pipeline.py post   WORK_DIR [OUT_DIR] [--pages 006,013] [--input auto|current|restore]
      렌더 뒤의 단계를 순서대로 한 번에: sfx_auto run(sfx_plan.json이 있을 때) -> sfx_art -> scene_text -> draw_text -> hand(WORK/hand_<p>.py) -> qa.
      몇 번을 돌려도 겹치지 않는다(각 단계가 입력을 OUT/.stage 에 보관한다).
  python pipeline.py publish WORK_DIR [DEST_DIR] [--pages 006,013] [--force]
      검수가 끝난 WORK/out/*.webp 를 최종 폴더(기본 ~/Downloads/번역 완료)로 복사한다.
      PNG가 WebP보다 새것이면 WebP를 다시 만들고, post를 안 돌린 쪽이 있으면 멈춘다. 같은 이름이 최종 폴더에 있으면 목록만 보여 주고 멈춘다(--force).
  python pipeline.py keep   WORK_DIR 이름
      이 작업 폴더의 glossary.md·styles.json·book_base.json 을 <skill>/works/<이름>/ 에 저장한다(다음 묶음이 --series로 가져간다).
"""
import argparse, glob, json, os, shutil, statistics, subprocess, sys
os.environ.setdefault("PYTHONIOENCODING", "utf-8")   # 하위 스크립트까지 UTF-8로: Git Bash에서 한글 경고가 cp949로 깨졌다(2026-11-18)
try: sys.stdout.reconfigure(encoding="utf-8"); sys.stderr.reconfigure(encoding="utf-8")
except Exception: pass

HOME = os.path.expanduser("~")
ASSETS = os.path.join(HOME, ".cache", "comic-translate-ko")  # 폰트·모델(설치 위치 고정)
OUT_DEFAULT = os.path.join(HOME, "Downloads", "번역 완료")

HERE = os.path.dirname(os.path.abspath(__file__))
WORKS = os.path.join(os.path.dirname(HERE), "works")
SERIES_FILES = ("glossary.md", "styles.json", "book_base.json")
sys.dont_write_bytecode = True
sys.path.insert(0, HERE)
import stage
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["prep", "preclean", "render", "post", "publish", "keep"])
ap.add_argument("src"); ap.add_argument("dst", nargs="?", help="prep: WORK_DIR(필수) / render·post: 출력 폴더(기본 WORK/out) / publish: 최종 폴더(기본 ~/Downloads/번역 완료) / keep: 작품 이름(필수)")
ap.add_argument("--pages", help="render·post·publish: 이 쪽만 처리(쉼표로 구분, 예 006,013)")
ap.add_argument("--force", action="store_true", help="publish: 같은 이름의 최종본을 덮어쓰고, post가 남았다는 경고도 넘긴다")
ap.add_argument("--models", default=os.path.join(ASSETS, "models"))
ap.add_argument("--fonts", default=os.path.join(ASSETS, "fonts"))
ap.add_argument("--webp-quality", type=int, default=88, help="render 결과 WebP 품질(0 = PNG로만 저장)")
ap.add_argument("--keep-png", action="store_true", help="WebP 변환 후에도 PNG 원본을 남김")
ap.add_argument("--lang", choices=["en", "ja"], default="en", help="원문 언어: 원문 글자 크기를 한글 크기로 옮기는 비율에 쓴다")
ap.add_argument("--detector", choices=["model", "classic"], default="model", help="글자·말풍선 검출: model=RT-DETR(권장), classic=흰 말풍선 전용")
ap.add_argument("--hires-min", type=int, default=1800, help="긴 변이 이 값 이상인 원본은 업스케일하지 않음")
ap.add_argument("--upscale", choices=["lanczos", "esrgan", "none"], default="lanczos",
                help="prep: 긴 변이 --hires-min 미만인 원본의 출력 캔버스. lanczos(기본)=그림은 단순 2배 확대, 글자는 그 해상도에서 "
                     "선명하게 그림(작업 좌표 = 원본 픽셀) / esrgan=예전 방식(AI 4배, 회색 톤이 흰색으로 날아가는 문제) / "
                     "none=원본 크기 그대로(작업 좌표가 원본의 절반이라 저해상도에선 검출·작은 글자가 약하다)")
ap.add_argument("--max-side", type=int, default=2400, help="WebP 긴 변 상한(세로로 긴 스트립은 짧은 변을 절반으로 제한). 0 = 4배 그대로")
ap.add_argument("--redetect", action="store_true", help="prep: 이미 검출한 쪽도 다시 검출한다(블록 번호가 바뀔 수 있다)")
ap.add_argument("--rebase", action="store_true", help="render: 작품 기준 글자 크기를 다시 잰다")
ap.add_argument("--series", help="prep: works/<이름>/ 의 용어집·스타일·기준 크기를 가져온다")
ap.add_argument("--input", choices=["auto", "current", "restore"], default="auto", help="post: sfx_art·scene_text의 입력 PNG 처리(각 스크립트의 --input)")
ap.add_argument("--allow-legacy-render", action="store_true", help="[극약처방] 구형 자동 render.py 강제 실행(기본 차단됨; precision_kit.py 수동/정밀 스크립트 권장)")
a = ap.parse_args()
if a.dst is None:
    if a.cmd in ("prep", "keep"):
        ap.error("prep 에는 WORK_DIR, keep 에는 작품 이름이 필요하다")
    a.dst = OUT_DEFAULT if a.cmd == "publish" else os.path.join(a.src, "out")
    default_out = a.cmd == "render"
else:
    default_out = False
only = set(a.pages.split(",")) if a.pages else None
PG = ["--pages", a.pages] if a.pages else []


def run(*args, check=True):
    print("+", " ".join(args), file=sys.stderr)
    return subprocess.run([sys.executable, "-I", *args], check=check).returncode


def trans_pages(work):
    return [t for t in sorted(glob.glob(os.path.join(work, "*.trans.json"))) if not t.endswith(".base.trans.json")]


def page_name(tp):
    return os.path.basename(tp)[: -len(".trans.json")]


def median_side(pages):
    from PIL import Image
    v = [max(Image.open(tp[: -len(".trans.json")] + "_up.png").size) for tp in pages if os.path.exists(tp[: -len(".trans.json")] + "_up.png")]
    return int(statistics.median(v)) if v else 0


if a.cmd == "prep":
    os.makedirs(a.dst, exist_ok=True)
    if a.series:
        sd = os.path.join(WORKS, a.series)
        if not os.path.isdir(sd):
            sys.exit(f"works/{a.series} 가 없다. 있는 작품: " + ", ".join(sorted(os.listdir(WORKS)) if os.path.isdir(WORKS) else []))
        for f in SERIES_FILES:
            if os.path.exists(os.path.join(sd, f)) and not os.path.exists(os.path.join(a.dst, f)):
                shutil.copy2(os.path.join(sd, f), a.dst); print(f"가져옴: works/{a.series}/{f}")
    imgs = sorted(p for e in ("jpg", "jpeg", "png", "webp", "gif") for p in glob.glob(os.path.join(a.src, f"*.{e}")))
    from PIL import Image as _I
    _sides = {p: max(_I.open(p).size) for p in imgs}
    _hi = sorted(v for v in _sides.values() if v >= a.hires_min)
    HI_SIDE = _hi[len(_hi) // 2] if _hi and len(_hi) < len(imgs) else 0   # 섞인 묶음: 업스케일한 쪽을 이 긴 변으로 맞춘다
    for p in imgs:
        name = os.path.splitext(os.path.basename(p))[0]
        up = os.path.join(a.dst, f"{name}_up.png")
        pre = os.path.join(a.dst, name)
        up4 = os.path.join(a.dst, f"{name}_up4.png")
        if not os.path.exists(up4):  # ESRGAN 4배(출력용) 1회 -> 절반으로 줄여 작업 좌표용. 고해상도 원본은 그대로 쓴다
            from PIL import Image
            src = Image.open(p)
            if max(src.size) >= a.hires_min or a.upscale == "none":
                src.convert("RGB").save(up4)
            elif a.upscale == "lanczos":
                # AI 업스케일 없이 그림은 Lanczos 2배(뷰어가 화면에 맞춰 키우는 것과 같은 수준), 글자는 render가 이 해상도에서 그린다.
                # 작업 좌표(_up)는 원본 픽셀 그대로가 된다. ESRGAN은 연회색 톤을 흰색으로 날리고(마도카 238->254) 시간이 걸렸다(2026-11-23).
                s0 = src.convert("RGB"); s0.resize((s0.width * 2, s0.height * 2), Image.LANCZOS).save(up4)
                print(f"{name}: 업스케일 없이 Lanczos 2배 캔버스({s0.width * 2}x{s0.height * 2}), 글자는 이 해상도에서 그린다")
            else:
                run(f"{HERE}/upscale.py", f"{a.models}/RealESRGAN_x4plus_anime_6B.pth", p, up4, "--scale", "4")
                if HI_SIDE:   # 같은 묶음의 다른 쪽은 업스케일 없이 고해상도 -> 작업 좌표·글자 크기가 쪽마다 달라지지 않게 맞춘다(2026-11-15)
                    im4 = Image.open(up4); s_ = HI_SIDE / max(im4.size)
                    im4.resize((round(im4.width * s_), round(im4.height * s_)), Image.LANCZOS).save(up4)
                    print(f"{name}: 묶음의 고해상도 쪽에 맞춰 긴 변 {HI_SIDE}px로 맞춤(업스케일 후 축소)")
        if not os.path.exists(up):
            from PIL import Image
            im = Image.open(up4); im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(up)
        tp = pre + ".trans.json"
        if os.path.exists(pre + ".det.json") and os.path.exists(tp) and not a.redetect:
            print(f"{name}: 이미 검출함 -> 건너뜀(다시 검출하려면 --redetect. 블록 번호가 바뀌면 번역을 다시 맞춰야 한다)")
            continue
        run(f"{HERE}/detect_model.py" if a.detector == "model" else f"{HERE}/detect.py", up, pre)
        if not os.path.exists(tp):
            det = json.load(open(pre + ".det.json", encoding="utf-8"))
            from PIL import Image
            # 최소 글자 크기는 작업 좌표 크기에 비례한다(업스케일하지 않는 중간 해상도는 작업 좌표가 작아 12px이면 좁은 풍선을 넘친다)
            min_size = max(9, min(12, round(12 * max(Image.open(up).size) / 1400)))
            json.dump({"font": "GowunBatang-Bold.ttf", "font_bold": "NanumMyeongjoExtraBold.ttf",
                       "min_size": min_size, "margin": 3, "orig_scale": 1.2 if a.lang == "en" else 1.0,
                       "lama": f"{a.models}/big-lama.pt",
                       "blocks": {str(b["id"]): "" for b in det["blocks"]},
                       "sfx": []}, open(tp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        else:
            print(f"[warn] {name}: 다시 검출했다. trans.json의 블록 번호가 새 annot와 맞는지 확인할 것")
        print(f"{name}: annot -> {pre}.annot.png , 번역 -> {tp}")

elif a.cmd == "preclean":
    sys.exit("[BLOCKED] preclean은 페이지 전체를 뭉개고 테두리를 손상시키므로 영구 비활성화됨. precision_kit.py의 개별 정밀 지우기 함수를 사용할 것.")

elif a.cmd == "keep":
    sd = os.path.join(WORKS, a.dst); os.makedirs(sd, exist_ok=True)
    kept = []
    for f in SERIES_FILES:
        if os.path.exists(os.path.join(a.src, f)):
            shutil.copy2(os.path.join(a.src, f), sd); kept.append(f)
    print(f"works/{a.dst} 에 저장: " + (", ".join(kept) if kept else "없음(WORK에 glossary.md·styles.json·book_base.json이 없다)"))

elif a.cmd == "publish":
    src_dir = os.path.join(a.src, "out")
    files = sorted(f for f in glob.glob(os.path.join(src_dir, "*.webp")) if not only or os.path.basename(f)[:-5] in only)
    if not files:
        sys.exit(f"{src_dir} 에 저장할 webp가 없다")
    plan_f = os.path.join(a.src, "sfx_plan.json")
    plan = json.load(open(plan_f, encoding="utf-8")) if os.path.exists(plan_f) else {}
    todo = []
    for f in files:
        name = os.path.basename(f)[:-5]; png = f[:-5] + ".png"; tp = os.path.join(a.src, name + ".trans.json")
        t = json.load(open(tp, encoding="utf-8")) if os.path.exists(tp) else {}
        pend = stage.pending(src_dir, name, t, name in plan)
        if pend:
            todo.append(f"{name}({', '.join(pend)})")
        elif os.path.exists(png) and os.path.getmtime(png) > os.path.getmtime(f) + 1:
            stage.save_webp(png, f, a.max_side, a.webp_quality or 88)   # 렌더 뒤 PNG에 덧그린 것이 최종본에 빠지지 않게
            print(f"{name}: PNG가 더 새것이라 WebP를 다시 만들었다")
    if todo and not a.force:
        print("trans.json에 항목이 있는데 아직 반영되지 않은 단계가 있어 멈췄다 -> pipeline.py post 를 먼저 돌린다: " + "; ".join(todo))
        sys.exit(2)
    # 자동 Diff 감사 게이트: 흰 박스 덮어쓰기·말풍선 테두리 소실이 남아있으면 발행 차단
    if not a.force:
        import precision_kit as _pk
        bad = []
        for f in files:
            name = os.path.basename(f)[:-5]
            orig_cands = [os.path.join(a.src, f"{name}_up4.png")] + glob.glob(os.path.join(a.src, "in", f"{name}.*"))
            orig_p = next((p for p in orig_cands if os.path.exists(p)), None)
            if orig_p:
                warns = _pk.audit_qa_diff(orig_p, f)
                if warns:
                    bad.append(f"{name}({len(warns)}건: {warns[0]['type']})")
        if bad:
            print("[BLOCKED] publish 중단 — audit_qa_diff 경고 발견(수정 후 재발행하거나 확인 후 --force): " + ", ".join(bad))
            sys.exit(2)
    os.makedirs(a.dst, exist_ok=True)
    clash = [os.path.basename(f) for f in files if os.path.exists(os.path.join(a.dst, os.path.basename(f)))]
    if clash and not a.force:
        print("이미 있어 멈췄다(덮어쓰려면 사용자에게 확인 후 --force): " + ", ".join(clash))
        sys.exit(2)
    for f in files:
        shutil.copy2(f, a.dst)
    print(f"{len(files)}장 저장 -> {a.dst}")

elif a.cmd == "post":
    plan_f = os.path.join(a.src, "sfx_plan.json"); rc = 0
    INP = ["--input", a.input] if a.input != "auto" else []
    if os.path.exists(plan_f):
        newer = [page_name(t) for t in trans_pages(a.src) if os.path.getmtime(t) > os.path.getmtime(plan_f)]
        if newer:   # 번역이 바뀌었으면 정밀 효과음 계획도 다시 만든다(계획은 trans.json에서만 나온다)
            print(f"번역이 sfx_plan.json보다 새것({', '.join(newer[:8])}) -> plan 다시 만듦", file=sys.stderr)
            rc |= run(f"{HERE}/sfx_auto.py", "plan", a.src, check=False)
        plan = json.load(open(plan_f, encoding="utf-8"))
        if [p for p in plan if not only or p in only]:
            rc |= run(f"{HERE}/sfx_auto.py", "run", a.src, a.dst, *PG, "--max-side", str(a.max_side), check=False)
    rc |= run(f"{HERE}/sfx_art.py", "run", a.src, a.dst, *PG, *INP, check=False)
    rc |= run(f"{HERE}/scene_text.py", "run", a.src, a.dst, *PG, *INP, check=False)
    rc |= run(f"{HERE}/draw_text.py", "run", a.src, a.dst, *PG, *INP, check=False)
    rc |= run(f"{HERE}/hand_stage.py", "run", a.src, a.dst, *PG, *INP, check=False)
    run(f"{HERE}/qa.py", a.src, a.dst, *PG, check=False)
    if rc:
        print("[post] 실패하거나 멈춘 단계가 있다. 위 출력과 WORK/qa/report.md 를 본다.")
        sys.exit(rc if rc in (2, 3) else 1)

else:
    if not a.allow_legacy_render:
        sys.exit("[BLOCKED] 구형 자동 일괄 render.py는 말풍선 테두리 소실·중심축 어긋남·흰 박스 덮어쓰기를 유발하므로 기본 차단됨.\n"
                 "precision_kit.py(clean_closed_bubble_seed / mask_neutral_ink+lama_feather / safe_place_in_bubble / assert_border_intact / check_leftover_ink)로 페이지별 정밀 스크립트를 작성하거나, 순백 단순 페이지에 한해 --allow-legacy-render 를 명시할 것.")
    os.makedirs(a.dst, exist_ok=True)
    # 작품 전체 기본 글자 크기: 페이지별 기본값의 중앙값. 한 번 정하면 유지한다(쪽을 추가해도 앞쪽 글자 크기가 흔들리지 않게)
    pages_ = trans_pages(a.src)
    book_ = os.path.join(a.src, "book_base.json")
    side_ = median_side(pages_)
    if os.path.exists(book_) and not a.rebase:
        bk = json.load(open(book_, encoding="utf-8"))
        if bk.get("side") and side_ and abs(side_ / bk["side"] - 1) > .08:   # 다른 해상도의 묶음에서 가져온 기준은 비율로 옮긴다
            nb = max(1, round(bk["base"] * side_ / bk["side"]))
            print(f"작품 기준 글자 크기 {bk['base']}px(긴 변 {bk['side']}) -> {nb}px(긴 변 {side_})로 환산", file=sys.stderr)
            bk.update(base=nb, side=side_); json.dump(bk, open(book_, "w", encoding="utf-8"))
        elif not bk.get("side") and side_:
            bk["side"] = side_; json.dump(bk, open(book_, "w", encoding="utf-8"))
        print(f"작품 기준 글자 크기 {bk['base']}px 유지(다시 재려면 --rebase)", file=sys.stderr)
    else:
        bases = []
        for tp in pages_:
            pre = tp[: -len(".trans.json")]
            r = subprocess.run([sys.executable, "-I", f"{HERE}/render.py", pre + "_up.png", pre, tp, os.devnull, "--measure"], capture_output=True, text=True, encoding="utf-8", errors="replace")
            try:
                b_ = json.loads(r.stdout.strip().splitlines()[-1]).get("base")
                if b_: bases.append(b_)
            except Exception:
                print(f"[warn] {page_name(tp)}: 기준 크기 측정 실패 -> 이 쪽은 빼고 계산한다. {(r.stderr or r.stdout).strip()[-300:]}", file=sys.stderr)
        if bases:
            json.dump({"base": int(statistics.median(bases)), "pages": len(bases), "side": side_}, open(book_, "w", encoding="utf-8"))
            print(f"작품 기준 글자 크기 {int(statistics.median(bases))}px ({len(bases)}쪽 측정)", file=sys.stderr)
        else:
            print("[warn] 작품 기준 글자 크기를 정하지 못했다(일반 대사가 3개 이상인 쪽이 없다). 쪽마다 따로 정해진다.", file=sys.stderr)
    if only:
        pages_ = [t_ for t_ in pages_ if page_name(t_) in only]
    need_post = []
    for tp in pages_:
        pre = tp[: -len(".trans.json")]
        name = os.path.basename(pre)
        t = json.load(open(tp, encoding="utf-8"))
        empty = [k for k, v in t["blocks"].items() if v == ""]
        if empty:  # 빈 문자열 = 오검출/번역 안 함 -> 제거 후 사용
            t["blocks"] = {k: v for k, v in t["blocks"].items() if v != ""}
            tp2 = pre + ".trans.clean.json"; json.dump(t, open(tp2, "w", encoding="utf-8"), ensure_ascii=False, indent=1); tp = tp2
        hi = ["--hires", pre + "_up4.png"] if os.path.exists(pre + "_up4.png") else []
        png = os.path.join(a.dst, f"{name}.png")  # 원본과 같은 이름
        run(f"{HERE}/render.py", pre + "_up.png", pre, tp, png, *hi)
        later = any(t.get(k_) for k_ in ("scene", "sfx_art", "sfx_lab", "sfx_extra", "draw", "hand"))
        if later:
            need_post.append(name)
        if a.webp_quality > 0:  # 최종본은 WebP로 용량 축소(PNG의 약 1/7, 육안 차이 없음)
            w_, h_ = stage.save_webp(png, png[:-4] + ".webp", a.max_side, a.webp_quality)
            print(f"{name}: {os.path.getsize(png) // 1024}KB png -> {w_}x{h_} {os.path.getsize(png[:-4] + '.webp') // 1024}KB webp", file=sys.stderr)
            # 효과음·장면 글자 단계는 OUT/<p>.png를 입력으로 쓴다
            if not (a.keep_png or default_out or later):
                os.remove(png)
    subprocess.run([sys.executable, "-I", f"{HERE}/qa.py", a.src, a.dst, *PG])
    if os.path.exists(os.path.join(a.src, "sfx_plan.json")) or need_post:
        print(f"[next] 효과음·장면 글자가 남았다 -> python -I {HERE}/pipeline.py post {a.src}" + (f" --pages {a.pages}" if a.pages else ""))
