"""원본 글자 바깥의 흰 글로우(빛 번짐) 걷어내기.

글로우는 '배경 위에 흰색을 a만큼 섞은 것'(obs = bg*(1-a) + 255*a)이라, 글자에서의 거리별 a를 알면
bg = (obs - 255*a) / (1-a) 로 원래 배경(망점 무늬 포함)을 되살릴 수 있다.
a(d)는 글자 테두리 바깥 거리 d마다 밝기 중앙값을 먼 곳(기준)과 비교해 추정한다.
→ 마스크는 검은 테두리까지만(--grow 25~31) 지우면 되고, 흐린 LaMa 복원 면적이 크게 줄어든다.

사용: python -I deglow.py IMG WORK/mask_core.png WORK/deglow.png [--max-d 70] [--strength 1.0]
출력: deglow.png, 같은 이름 .json(거리별 a 프로파일, 새 글자 glow 설정 참고용)
"""
import argparse, json, os
import cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("img"); ap.add_argument("core"); ap.add_argument("out")
ap.add_argument("--max-d", type=int, default=70)
ap.add_argument("--strength", type=float, default=1.0, help="a에 곱하는 계수(덜 걷어내려면 0.8)")
a = ap.parse_args()

im = cv2.imdecode(np.fromfile(a.img, np.uint8), cv2.IMREAD_COLOR).astype(np.float32)
core = cv2.imdecode(np.fromfile(a.core, np.uint8), cv2.IMREAD_GRAYSCALE) > 127
gray = (np.abs(im - 128).max(2) < 4)
dist = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
lum = im.min(2)  # 흰색 섞임에 가장 민감한 채널
base_sel = (dist > a.max_d) & (dist < a.max_d + 25) & ~gray
base = float(np.median(lum[base_sel]))
# 자리마다 다른 배경 밝기: 글로우 바깥 고리(base_sel) 밝기를 넓게 번져 국소 기준으로 쓴다
sig = a.max_d * 0.8
wsum = cv2.GaussianBlur(base_sel.astype(np.float32), (0, 0), sig)
loc = cv2.GaussianBlur(np.where(base_sel, lum, 0).astype(np.float32), (0, 0), sig) / np.maximum(wsum, 1e-3)
loc = np.where(wsum > 1e-3, loc, base)
rel = (lum - loc) / np.maximum(1.0, 255 - loc)
prof = []
for d in range(a.max_d + 1):
    sel = (dist >= d) & (dist < d + 1) & ~gray
    prof.append(max(0.0, float(np.median(rel[sel]))) if sel.sum() > 50 else 0.0)
prof = np.array(prof)
# 검은 테두리 구간(가까운 쪽 어두움)은 0, 바깥으로 갈수록 0에 수렴하도록 단조 감소로 정리
peak = int(np.argmax(prof))
prof[:peak] = prof[peak]
prof[peak:] = np.minimum.accumulate(prof[peak:])
prof *= np.clip((a.max_d - np.arange(len(prof))) / 20.0, 0, 1)  # 끝 20px에서 0으로(경계 계단 방지)
prof *= a.strength
A = np.interp(dist, np.arange(len(prof)), prof, right=0.0)
A[core | gray] = 0
A = np.clip(A, 0, 0.9)[..., None]
bg = (im - 255 * A) / (1 - A)
out = np.where(A > 0.003, bg, im).clip(0, 255).astype(np.uint8)
cv2.imencode(os.path.splitext(a.out)[1], out)[1].tofile(a.out)
json.dump({"base_lum": base, "peak_d": peak, "profile": [round(float(v), 3) for v in prof]},
          open(os.path.splitext(a.out)[0] + ".json", "w"), indent=0)
print(f"기준 밝기 {base:.0f}, 글로우 최대 a={prof.max():.2f} (거리 {peak}px), "
      f"a>0.05 범위 ~{int(np.nonzero(prof > 0.05)[0].max()) if (prof > 0.05).any() else 0}px")
