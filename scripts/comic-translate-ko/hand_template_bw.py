"""흑백 만화용 WORK/hand_<p>.py 틀(손글씨·효과음·명찰). 컬러 효과음은 hand_template.py.

좌표는 출력 좌표(_up4.png px). 지울 자리는 locate.py로 잰다:
    python -I <skill>/scripts/locate.py WORK <p> x0 y0 x1 y1      -> 3배 눈금 크롭 + 덩어리 bbox
흐름: 지우기(흰 바탕 white_erase / 망점 tone_text_mask+tone_band) -> 그리기(text/ttext/lines) -> save -> check
겐지로 2편 01~05쪽(works/kenjiro2-01-05/hand_*.py)에서 정리했다(2026-11-16).
"""
import os, sys
sys.path.insert(0, sys.argv[4]); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
import numpy as np
from PIL import Image
from handkit import *

o, cur, CHK, ORIG, PNG, K = setup()

# ---- 흰 바탕 손글씨: 상자 안에서 가장자리에 안 닿는 덩어리만 지운다(지나가는 선·인물은 남는다) ----
R = [(740, 220, 797, 368)]                      # (x0,y0,x1,y1) 글자를 넉넉히 감싸되 그림 선은 상자 밖으로 이어지게
cur = white_erase(o, cur, R)                    # 종이·작은 글자만이면 maxwh=45 처럼 큰 덩어리를 뺀다

# ---- 망점 위 글자(흰 테두리 포함): 50px 띠씩 같은 망점에서 복사 ----
# T = (1088, 172, 1228, 522); mt = tone_text_mask(o, T)
# for yy in range(T[1], T[3], 50):
#     band = mt.copy(); band[:yy] = False; band[yy+50:] = False
#     if band.any(): cur = tone_band(cur, (T[0], yy, T[2], min(T[3], yy+50)), band, mt)

im = Image.fromarray(cur).convert("RGBA")
G = lambda s: font("Gaegu-Bold.ttf", s)         # 손글씨. 자간이 넓으니 ttext(k=0.75~0.8)
ttext(im, "참 나", (764, 262), G(36), k=0.8)
hdots(im, 750, 302)                             # Gaegu에 … 없음
# text(im, "벌떡", (497, 1294), font("BlackHanSans-Regular.ttf", 128), rot=6)   # 굵은 효과음
# text(im, "도쿠가와  겐지로", (287, 606), sysfont("Arita4.0_SB.otf", 34))       # 명찰·대사 글꼴
save(im, PNG)
for i, r in enumerate(R): check(o, PNG, CHK, i, r)
