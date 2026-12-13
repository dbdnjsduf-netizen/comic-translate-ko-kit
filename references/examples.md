# 작품 폴더와 예시

## 이어서 하는 작품: `works/<이름>/`

용어집·스타일·기준 글자 크기는 `works/`에 둔다(`works/README.md`). `prep --series 이름`으로 가져오고 `keep WORK 이름`으로 저장한다.

| 이름 | 작품 | 진행 |
|---|---|---|
| `oots` | The Order of the Stick | #732~1194 완료. #1195부터 이 용어집을 쓴다 |
| `transmet` | 트랜스메트로폴리탄 | 006~016, 045~150 완료 |
| `rokunensei` | 6年生なのに! | 1권 139~148 완료 |
| `ossan-ts` | おっさんの俺がTSした(아재인 내가 TS했다) | 01~06 완료. `trans/`에 쪽별 trans.json(preclean·draw 예시) |
| `ts-illust-takumi` | TS 일러스트 타쿠미 군 연작(번역준비 01~05·09~11, 2026-11-18) | 전부 hand. `hand_02~05.py`, `hand_09~11.py`(흰 구름 풍선 크레용, 빨강·파랑 연필 메모, 화살표)(연필·펜 메모, 크레용 수다, 흰 말풍선 `hk.bubble_interior`), `glossary.md`(표기·글꼴) |

## 예시: `examples/` (OotS 완성본의 페이지별 설정)

블록 번호는 그때의 검출 결과 기준이라 다른 페이지에 그대로 쓰면 안 된다. 말투와 설정 참고용이다.

| 폴더 | 내용 |
|---|---|
| `oots_732-769/` | 44장. 처음 한 묶음. `early/`에 #732·#733의 첫 설정(더콘 사투리, 효과음, 강조, 강제 줄바꿈 예) |
| `oots_770-819/` | 63장(모델 검출 모드) |
| `oots_820-906/` | 105장 |
| `oots_907-1000/` | 128장 |
| `oots_1001-1072/` | 84장. `setb.py`(페이지별 `{id: text}` 일괄 기록), `sheet.py`(풍선 밖 블록·sfx 비교 시트), `tosfx.py`(실패한 효과음 블록 → 색 sfx 변환), `sfx_auto_plan.json` |
| `oots_1073-1194/` | 157장. `post4.py`, `curve1138.py`, `montage.py`(전체 페이지 몽타주), `art_apply.py`·`art_retest.py`·`art_drop.py`(sfx_art 일괄 적용·재실행·되돌리기), `wham_make.py` |

## 회귀 시험 사례: `~/.cache/comic-translate-ko/regress/`

스킬을 고친 뒤 `python -I <skill>/scripts/regress.py run`으로 같은 쪽을 다시 만들어 보관한 결과와 비교한다. 2026-11-15 기준 7건(트랜스메트로폴리탄 006·008·012·013, 6年生 142 세로쓰기, おっさんの俺がTSした 01 preclean·03 구름 풍선). trans에 `preclean`·`cleaned`가 있는 사례는 preclean부터 다시 돌린다. 사용자가 마음에 들어 한 결과가 나오면 `regress.py add WORK 쪽 --name 이름 --note "..."`로 보탠다.

## 손그림 간판·제목 쪽 (`examples/headlong/`)

말풍선이 없고 그림 속 글자만 있는 쪽을 `handdraw.py`로 처리한 예시다.

| 파일 | 내용 |
|---|---|
| `sign.py` | 기운 손그림 간판: 마스크 → 측정 → `erase_surface` → `draw(persp=True)` → 확대 비교. `python -I sign.py 원본.jpg 결과.png` |
| `draw2.py`, `textlib.py` | 인쇄체 제목 로고·크레디트(흰 바탕을 덮고 그림). 끝에 `handdraw.soften`으로 가장자리를 맞춘다 |

## 기운 벽 글씨 (`examples/transmet008/`)

| 파일 | 내용 |
|---|---|
| `hand_008.py` | 벽에 칠한 두 줄 글씨를 `signplane.sign` 한 줄로 다시 칠한다(hand_<p>.py 형식). 원본은 회귀 사례에 있다: `python -I hand_008.py ~/.cache/comic-translate-ko/regress/transmet-008/008_up4.png 결과.png 2 <skill>/scripts` |

## 그림 위 색 손글씨 일러스트 (`examples/ts-illust-08-16/`)

| 파일 | 내용 |
|---|---|
| `hand_08.py` | 크레용 외침 + 흰 번짐(가시 말풍선), 흰 테두리 노랑 효과음(세로), 번짐 두른 타원 말풍선 글자. handkit `color_text_mask` → `glow_hole` → LaMa → `restore_lines` → `oval_bubble` → `ink_text` |
| `hand_16.py` | 볼펜 메모 두 덩이: 줄별 폭 한도(`fit_size`)로 손가락 피하기, 원문 ◎ 강조 재현 |

원본 이미지는 보관하지 않았다(스크립트 형식과 함수 쓰는 법만 본다). 실패 사례는 `hand-fixes.md` "2026-11-18".

## 오돌토돌한 마커 효과음 (`examples/kirby-marker-sfx/`)

커비 2차창작 01쪽(2026-12-01) `hand_01.py`. ドォン!! -> 콰앙!!을 `hk.marker_sfx`(고딕A1 Black + 둥근 끝 + 작은 혹 가장자리 + 흰 테두리)로 그리고, 칸 경계를 넘는 큰 글자를 위·아래 칸 따로 LaMa로 지웠다. ガコンッ -> 덜컹(작은 LaMa), 검은 칸 흰 글씨 ぐっ… -> 꾹…(바탕색 칠). 경위는 sfx.md 맨 끝.
