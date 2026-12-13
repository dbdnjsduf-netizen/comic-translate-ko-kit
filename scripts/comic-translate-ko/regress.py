"""회귀 시험: 마음에 든 결과를 보관해 두고, 스킬을 고친 뒤 같은 쪽을 다시 돌려 달라진 곳을 찾는다.

  python regress.py add WORK PAGE [--name 이름] [--note "무엇을 지키려는 사례인지"] [--with 012]
      WORK의 그 쪽 입력(_up.png, _up4.png, det, trans.json, styles.json, book_base.json)과 지금의 결과(WORK/out/PAGE.png)를
      ~/.cache/comic-translate-ko/regress/<이름>/ 에 보관한다. 결과는 사용자가 확인한 것만 넣는다.
  python regress.py run [이름 ...] [--keep]
      보관한 쪽을 임시 폴더에서 (preclean ->) render -> post 로 다시 만들고 보관한 결과와 픽셀 단위로 비교한다.
      달라진 곳은 ~/.cache/comic-translate-ko/regress/_report/<이름>.png (원본 | 보관한 결과 | 새 결과)로 남긴다.
      달라졌다고 다 나빠진 것은 아니다. 시트를 보고 새 결과가 낫다면 add로 다시 보관한다.
  python regress.py list
"""
import argparse, glob, json, os, shutil, subprocess, sys, tempfile

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.expanduser("~"), ".cache", "comic-translate-ko", "regress")
PAGE_FILES = ("_up.png", "_up4.png", ".det.json", ".det.npz", ".trans.json")
BOOK_FILES = ("styles.json", "book_base.json", "sfx_plan.json")

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["add", "run", "list"]); ap.add_argument("args", nargs="*")
ap.add_argument("--name"); ap.add_argument("--note", default=""); ap.add_argument("--with", dest="extra", help="add: 이 쪽이 참조하는 다른 쪽(scene의 repeat 등)도 함께 보관, 쉼표로 구분"); ap.add_argument("--keep", action="store_true", help="run: 임시 작업 폴더를 지우지 않는다")
a = ap.parse_args()


def meta(d):
    f = os.path.join(d, "case.json")
    return json.load(open(f, encoding="utf-8")) if os.path.exists(f) else {}


if a.cmd == "add":
    if len(a.args) != 2:
        ap.error("add WORK PAGE")
    work, p = a.args
    gold = os.path.join(work, "out", p + ".png")
    if not os.path.exists(gold):
        sys.exit(f"{gold} 가 없다(render·post를 끝낸 뒤 보관한다)")
    d = os.path.join(ROOT, a.name or p); os.makedirs(d, exist_ok=True)
    for q in [p] + (a.extra.split(",") if a.extra else []):
        for suf in PAGE_FILES:
            shutil.copy2(os.path.join(work, q + suf), d)
        hs = os.path.join(work, f"hand_{q}.py")   # 손작업 스크립트도 보관한다(빠지면 post가 멈춘다: konbini-halo-sfx, 2026-11-22)
        if os.path.exists(hs):
            shutil.copy2(hs, d)
    for f in BOOK_FILES:
        if os.path.exists(os.path.join(work, f)):
            shutil.copy2(os.path.join(work, f), d)
    if os.path.exists(os.path.join(work, p + ".base.trans.json")):
        shutil.copy2(os.path.join(work, p + ".base.trans.json"), d)
    shutil.copy2(gold, os.path.join(d, "golden.png"))
    json.dump({"page": p, "note": a.note}, open(os.path.join(d, "case.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(f"보관: {d}")

elif a.cmd == "list":
    for d in sorted(glob.glob(os.path.join(ROOT, "*"))):
        m = meta(d)
        if m:
            print(f"{os.path.basename(d):24s} 쪽 {m['page']:8s} {m.get('note', '')}")

else:
    import numpy as np
    from PIL import Image, ImageDraw
    names = a.args or [os.path.basename(d) for d in sorted(glob.glob(os.path.join(ROOT, "*"))) if meta(d)]
    rep = os.path.join(ROOT, "_report"); os.makedirs(rep, exist_ok=True)
    changed = 0
    for n in names:
        d = os.path.join(ROOT, n); m = meta(d)
        if not m:
            print(f"{n}: 보관한 사례가 없다"); changed += 1; continue
        p = m["page"]
        tmp = tempfile.mkdtemp(prefix="ctk_regress_")
        for f in os.listdir(d):
            if f not in ("golden.png", "case.json"):
                shutil.copy2(os.path.join(d, f), tmp)
        log = ""
        tj = json.load(open(os.path.join(tmp, p + ".trans.json"), encoding="utf-8"))
        steps = (["preclean"] if tj.get("preclean") is not None or tj.get("cleaned") else []) + ["render", "post"]   # 미리 지우기도 다시 시험한다
        for step in steps:
            r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "pipeline.py"), step, tmp, "--pages", p], capture_output=True, text=True, encoding="utf-8", errors="replace")
            log += r.stdout + r.stderr
            if r.returncode:
                break
        new = os.path.join(tmp, "out", p + ".png")
        rf = os.path.join(rep, n + ".png")
        if os.path.exists(rf):
            os.remove(rf)
        if r.returncode or not os.path.exists(new):
            print(f"{n}: 실행 실패\n{log[-600:]}"); changed += 1
        else:
            g = Image.open(os.path.join(d, "golden.png")).convert("RGB"); x = Image.open(new).convert("RGB")
            if g.size != x.size:
                print(f"{n}: 크기가 다르다 {g.size} -> {x.size}"); changed += 1
            else:
                diff = np.abs(np.asarray(g).astype(np.int16) - np.asarray(x).astype(np.int16)).max(2) > 24
                if not diff.any():
                    print(f"{n}: 같음")
                else:
                    import cv2
                    changed += 1
                    k = max(9, int(max(g.size) * .012)) | 1
                    nlab, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(diff.astype(np.uint8), np.ones((k, k), np.uint8)))
                    boxes = sorted((st[i] for i in range(1, nlab)), key=lambda s: -s[4])[:8]
                    src = Image.open(os.path.join(d, p + "_up4.png")).convert("RGB").resize(g.size)
                    rows = []
                    for bx, by, bw, bh, _ in boxes:
                        box = (max(0, bx - 30), max(0, by - 30), min(g.width, bx + bw + 30), min(g.height, by + bh + 30))
                        cs = [im.crop(box) for im in (src, g, x)]
                        s = min(1, 560 / cs[0].width, 420 / cs[0].height)
                        cs = [c.resize((max(1, int(c.width * s)), max(1, int(c.height * s))), Image.LANCZOS) for c in cs]
                        row = Image.new("RGB", (cs[0].width * 3 + 8, cs[0].height), "white")
                        for i, c in enumerate(cs):
                            row.paste(c, (i * (cs[0].width + 4), 0))
                        rows.append(row)
                    sheet = Image.new("RGB", (max(r_.width for r_ in rows), sum(r_.height + 6 for r_ in rows)), (205, 205, 205)); yy = 0
                    for r_ in rows:
                        sheet.paste(r_, (0, yy)); yy += r_.height + 6
                    sheet.save(rf)
                    print(f"{n}: 달라짐 {int(diff.sum())}px, {nlab - 1}곳 -> {rf} (원본 | 보관한 결과 | 새 결과)")
        if a.keep:
            print(f"   작업 폴더: {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"{len(names)}건 중 달라지거나 실패한 것 {changed}건")
    sys.exit(1 if changed else 0)
