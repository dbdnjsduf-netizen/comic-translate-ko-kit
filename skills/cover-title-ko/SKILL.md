---
name: cover-title-ko
description: 만화·동인지·라노베 표지의 큰 제목 로고(일본어·영어 등)를 지우고, 원본 글씨 느낌·색·크기·배치를 최대한 살려 한국어 제목으로 다시 그린 표지 이미지를 만들 때 사용. 굵고 둥근 팝 글씨 + 흰 테두리 + 검은 바깥 테두리 + 하이라이트 점 같은 장식 제목, 세로쓰기 제목, 큰 글자/작은 조사 리듬, 회색 가림판 표지까지 처리한다. "표지 역식", "제목 한글로 바꿔줘", "표지 글씨 그대로 재현해서 번역", "타이틀 로고 한국어판" 같은 요청이면 이 스킬을 쓸 것. 말풍선 대사 역식은 comic-translate-task-ko를 쓴다.
---
# 표지 제목 역식 (`cover-title-ko`)

표지 제목은 말풍선과 달리 **글자 자체가 디자인**이다. 자동 배치보다 "원본을 재서 그대로 따라 그리기"가 핵심이다.
순서: **원본 관찰 → 마스크 → 글로우 역산(deglow) → LaMa 지우기 → 색 측정 → 번역·배치 설정(cfg) → 식자 → 확대 검수 → 저장**.

환경은 `comic-translate-ko`와 같다(`python -X utf8 -I`, PyTorch+CUDA, `spandrel`, LaMa `~/.cache/comic-translate-ko/models/big-lama.pt`, 폰트 `~/.cache/comic-translate-ko/fonts`: `Jua`, `BlackHanSans`, `Gaegu`, `NanumGothic`).

## 1. 원본 관찰
- 이미지 크기 확인 후 제목 부분을 크롭해 확대 관찰한다.
  - 테두리 구조(보통 **글자색 → 흰 테두리 → 검은 바깥 테두리**), 테두리 두께
  - 글자별 색 묶음(핵심어 vs 조사), 큰 글자/작은 조사 크기 리듬, 열 중심 x, 가로 누운 숫자/부제
  - 하이라이트 점, 위아래 명암, 루비(후리가나), 바깥 흰 글로우(빛 번짐) 유무

## 2. 마스크 → 글로우 역산 → LaMa 지우기
```bash
python -X utf8 -I <REPO_DIR>/scripts/cover-title-ko/mask.py IMG WORK --roi x0,y0,x1,y1 [--box x0,y0,x1,y1:h0,h1,smin,vmin] --grow 31
python -X utf8 -I <REPO_DIR>/scripts/cover-title-ko/deglow.py IMG WORK/mask_core.png WORK/deglow.png
python -X utf8 -I <REPO_DIR>/scripts/cover-title-ko/inpaint.py WORK/deglow.png WORK/mask.png WORK/clean.png
```
- `mask.py`: 흰 테두리 연결영역의 바깥 윤곽을 채워 글자 전체를 잡는다. `WORK/maskvis.png`(파란색=지울 곳)를 **반드시 열어 확인**한다.
- `deglow.py`: 원본 글자 바깥에 흰 글로우가 있으면 먼저 역산해 걷어낸다(배경 망점·질감 보존).
- `inpaint.py`: 기본 `--scale 0.4`로 축소 인페인팅해 큰 구멍의 회색 얼룩을 방지한다. `WORK/clean_s.png`로 확인.

## 3. 색 측정
```bash
python -X utf8 -I <REPO_DIR>/scripts/cover-title-ko/colors.py IMG main=x0,y0,x1,y1
python -X utf8 -I <REPO_DIR>/scripts/cover-title-ko/colors.py IMG sub=x0,y0,x1,y1 --smin 0 --vmax 90
```
`mode`(최빈값)가 평면 채움색이며, cfg의 `light`/`dark` 그라데이션 기준으로 사용한다.

## 4. 번역·배치 (`title.py`)
- **번역**: 제목은 짧고 리듬 있게, 원본의 큰 글자(핵심어) / 작은 글자(조사) 구조를 유지한다. 루비(후리가나)와 권수·페이지 표기도 빠짐없이 살린다.
- **글씨체**: 둥근 팝 고딕 → `Jua-Regular.ttf`, 각진 굵은 제목 → `BlackHanSans-Regular.ttf`, 손글씨 → `Gaegu-Bold.ttf`.
- **비율 조정**: 한글은 한자보다 세로로 길쭉하므로 `w`(목표 폭)를 원본 폭에 맞춰 가로로 살짝 늘린다(최대 1.35배). 굵게 팽창은 큰 글자 `0.02h`, 작은 글자 `0.035h` 이내로 제한해 받침·ㅁ·ㅇ 속 구멍 막힘을 방지한다.
- 실행:
```bash
python -X utf8 -I <REPO_DIR>/scripts/cover-title-ko/title.py WORK/cfg.json
```

## 5. 확대 검수 및 저장
1. `WORK/ko_s.png` 전체를 원본과 나란히 비교(배치·크기 리듬·색).
2. 큰 글자 크롭 확대로 **받침·ㅁ·ㅇ 속 구멍 막힘 여부**, 하이라이트 점 위치, 지운 자리 잔여물 확인.
3. 검수 통과 후 `%USERPROFILE%\Downloads\번역 완료\<원본이름>.webp` (또는 원본 포맷)으로 저장한다.
