"""post 마지막 단계: 효과음·간판처럼 복잡한 글자를 쪽마다 직접 쓴 스크립트(WORK/hand_<p>.py)로 처리한다.

  python -I hand_stage.py run WORK OUT [--pages 01] [--input auto|current|restore]   (pipeline.py post 가 draw_text 다음에 부른다)

복잡한 효과음·간판은 sfx_art·scene_text·sfx_auto에 맡기지 않는다(사용자 기준, 2026-11-16).
Claude가 원본을 확대해 보고, 재고, 지우고, 그리는 코드를 그 쪽 전용으로 직접 쓴다.
이 단계는 그 코드를 post 안에서 돌려 주기만 한다: 시작할 때 입력 PNG를 OUT/.stage에 보관하므로
몇 번을 다시 돌려도 글자가 겹치지 않고, render·post를 다시 돌려도 손작업이 사라지지 않는다.

trans.json:
  "hand": [{"roi": [x,y,w,h], "what": "간판 PUBLIC HOUSE -> 퍼블릭 하우스"}, ...]   작업 좌표. qa 확대 시트·보고서에 쓰인다
스크립트 WORK/hand_<p>.py 는 다음 인자로 불린다(틀: hand_template.py):
  argv[1] = 원본 WORK/<p>_up4.png (출력 좌표, 지우기 전 측정용)
  argv[2] = OUT/<p>.png (이 단계의 깨끗한 입력. 여기에 그려서 같은 경로로 저장한다)
  argv[3] = 작업 좌표 -> 출력 좌표 배율 K (보통 2)
  argv[4] = 이 스킬의 scripts 폴더(handdraw·sfx_art.lama 등을 import)
"""
import argparse, glob, json, os, shutil, subprocess, sys
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import stage


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run"]); ap.add_argument("work"); ap.add_argument("out")
    ap.add_argument("--pages"); ap.add_argument("--no-webp", action="store_true")
    ap.add_argument("--input", choices=["auto", "current", "restore"], default="auto")
    a = ap.parse_args()
    only = set(a.pages.split(",")) if a.pages else None
    stopped, failed = [], []
    for tf in sorted(glob.glob(os.path.join(a.work, "*.trans.json"))):
        if tf.endswith(".base.trans.json"):
            continue
        p = os.path.basename(tf)[:-11]
        if only and p not in only:
            continue
        t = json.load(open(tf, encoding="utf-8"))
        script = os.path.join(a.work, f"hand_{p}.py")
        png = os.path.join(a.out, p + ".png")
        if not t.get("hand"):
            if stage.skip(a.out, p, "hand"):
                print(f"  {p}: hand 항목이 없어 이전 손작업을 걷어냄", flush=True)
                if not a.no_webp:
                    stage.save_webp(png, os.path.join(a.out, p + ".webp"))
            continue
        if not os.path.exists(script):
            print(f"  {p}: trans.json에 hand가 있는데 {script} 가 없다", flush=True); failed.append(p); continue
        try:
            print(f"  {p}: {stage.begin(a.out, p, 'hand', a.input)}", flush=True)
        except stage.Changed as e:
            print(e, flush=True); stopped.append(p); continue
        orig = os.path.join(a.work, p + "_up4.png")
        K = Image.open(orig).width / Image.open(os.path.join(a.work, p + "_up.png")).width
        r = subprocess.run([sys.executable, "-I", script, orig, png, f"{K:g}", HERE])
        if r.returncode:
            # 실패하면 보관한 깨끗한 입력으로 되돌려 반쯤 그린 결과가 남지 않게 한다
            shutil.copyfile(stage.snap(a.out, p, "hand"), png)
            print(f"  {p}: hand_{p}.py 실패(코드 {r.returncode}) -> 입력으로 되돌림", flush=True); failed.append(p); continue
        stage.end(a.out, p, "hand")
        if not a.no_webp:
            stage.save_webp(png, os.path.join(a.out, p + ".webp"))
        print(f"  {p}: 손작업 {len(t['hand'])}곳 적용", flush=True)
    if stopped:
        sys.exit(3)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
