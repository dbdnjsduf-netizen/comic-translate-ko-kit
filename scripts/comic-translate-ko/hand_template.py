"""WORK/hand_<p>.py 의 틀. 복사해서 쪽마다 고쳐 쓴다(효과음·간판처럼 복잡한 글자를 직접 처리).

  pipeline.py post 가 hand_stage.py를 통해 이렇게 부른다:
      python -I WORK/hand_<p>.py  원본_up4.png  OUT/<p>.png  K  <skill>/scripts
  혼자 시험할 때도 같은 인자로 부르면 된다. 단 OUT/<p>.png를 덮어쓰므로 시험은 post --pages <p> 로 한다(입력이 보관돼 겹치지 않는다).

좌표: 아래 항목의 좌표는 출력 좌표(_up4.png의 px)로 적는다. 작업 좌표(annot·trans.json)에서 옮길 때는 K를 곱한다.
순서(항목마다): ① 원본을 3배로 확대해 본다 ② 글자 마스크를 색으로 고른다 ③ 지우기 전 원본에서 잰다(measure)
               ④ 지운다(면이 고르면 erase_surface, 그림 위면 lama) ⑤ 잰 값으로 그린다 ⑥ 원본|결과 확대 시트를 직접 본다
참고: references/lettering.md 7절 "직접 그릴 때", examples/headlong/sign.py, examples/oots_1073-1194/wham_make.py
기운 간판·벽 글씨(여러 줄, 원근)는 회전하지 말고: import signplane as sp; cur, pl = sp.sign(o, cur, box, ["줄1", "줄2"], 글꼴, ink=(r,g,b), chk=CHK + "0")
  (lettering.md 7절 "면에 칠하기", 예시 examples/transmet008/hand_008.py)
"""
import os, sys
ORIG, PNG, K, SK = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
sys.path.insert(0, SK)
sys.dont_write_bytecode = True
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import handdraw as hd
from sfx_art import lama                      # lama(rgb uint8, mask uint8 0/255) -> rgb

FONTS = os.path.expanduser("~/.cache/comic-translate-ko/fonts")
o = np.array(Image.open(ORIG).convert("RGB"))     # 원본: 재는 데만 쓴다
cur = np.array(Image.open(PNG).convert("RGB"))    # 지금까지의 결과: 여기서 지우고 그린다
CHK = os.path.splitext(PNG)[0] + "_hand_chk"      # 확대 시트(OUT/<p>_hand_chk<i>.png). publish는 webp만 옮기니 남아도 된다


def color_mask(box, cond):
    """box 안에서 cond(R,G,B -> bool)를 만족하는 픽셀. 전체 크기 bool 마스크."""
    x0, y0, x1, y1 = box; c = o[y0:y1, x0:x1].astype(int)
    m = np.zeros(o.shape[:2], bool); m[y0:y1, x0:x1] = cond(c[..., 0], c[..., 1], c[..., 2]); return m


def grow(m, px):
    return cv2.dilate(m.astype(np.uint8), np.ones((px, px), np.uint8)) > 0


def check(i, box, pad=40):
    """원본(위)|결과(아래)를 1.5배로 붙인 시트. 반드시 열어 본다."""
    x0, y0, x1, y1 = max(0, box[0] - pad), max(0, box[1] - pad), box[2] + pad, box[3] + pad
    a = Image.fromarray(o[y0:y1, x0:x1]); b = Image.open(PNG).convert("RGB").crop((x0, y0, x1, y1))
    s = Image.new("RGB", (a.width, a.height * 2 + 6), "red"); s.paste(a, (0, 0)); s.paste(b, (0, a.height + 6))
    s.resize((int(s.width * 1.5), int(s.height * 1.5)), Image.LANCZOS).save(f"{CHK}{i}.png")


# ---- 항목 0: (예) 빨간 외곽선 + 노랑 칠 효과음 BOOM -> 쾅!  ---------------------------------
BOX = (400, 300, 900, 520)                                                    # 출력 좌표 x0,y0,x1,y1
fill = color_mask(BOX, lambda R, G, B: (R > 220) & (G > 190) & (B < 120))     # 칠
line = color_mask(BOX, lambda R, G, B: (R > 180) & (G < 90) & (B < 90))       # 외곽선
A = hd.measure(o[BOX[1]:BOX[3], BOX[0]:BOX[2]], fill[BOX[1]:BOX[3], BOX[0]:BOX[2]], line[BOX[1]:BOX[3], BOX[0]:BOX[2]])
A["top"] = tuple(v + BOX[1] for v in A["top"]); A["bot"] = tuple(v + BOX[1] for v in A["bot"]); A["x"] = tuple(v + BOX[0] for v in A["x"])
hole = grow(fill | line, 7)
cur = lama(cur, hole.astype(np.uint8) * 255)          # 그림 위. 고른 면이면 hd.erase_surface(cur, BOX, hole[BOX[1]:BOX[3], BOX[0]:BOX[2]])
im = Image.fromarray(cur)
hd.draw(im, "쾅!", os.path.join(FONTS, "BlackHanSans-Regular.ttf"), A["x"][0], A["x"][1],
        (A["top"][0], A["bot"][0]), (A["top"][1], A["bot"][1]), fill=(A["fill_top"], A["fill_bot"]),
        outline=A["outline"], ow=A["ow"], hand=.25, soft=A["sigma"] * .8, grain=A["grain"], seed=1)
cur = np.array(im)

# ---- 항목 1 ... 같은 식으로 이어 쓴다. 글자별 색·회전이 필요하면 PIL로 글자마다 그린다 ------------

Image.fromarray(cur).save(PNG)
check(0, BOX)
