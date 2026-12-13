---
name: comic-translate-task-ko
description: 내PC(로컬 GPU precision_kit.py v2.4 가드레일 툴킷 + 나노바나나3 선제 분기·마름모 자동 제거)와 표지(cover-title-ko), 구글 드라이브 검수 브리지를 통합해 일본어·영어 만화·일러스트·설정화를 한국어로 완결형 역식하는 스킬. 3등급 난이도 분류(A/B/C), 원본 말풍선 틴트 보존(clean_bubble_auto·sample_bubble_bg), 벽 인접 글자 안전 마스킹 지우기(extra_rects) 및 곡선 외곽선 자동 검증(assert_border_intact), 열린 집중선 코어 전용 지우기(clean_starburst_core), 흰 테두리 할로 확장 인페인팅(clean_halo_sfx), 연속 장음선 효과음 판독·보존, 자유 텍스트 인접 선화 보호, 검은/컬러 말풍선 정밀 지우기·거리변환 정중앙 배치, 1.2~1.3배 광학 글자 크기 실측, 원본 서체 1:1 매칭, NB3 가로쓰기 강제·워터마크 제거 및 1:1 육안 검수를 수행한다. "만화 역식해줘", "번역준비 폴더 역식", "만화 식자", "스캔레이션", "@내PC 만화 번역" 요청 시 사용한다.
---
# 만화·일러스트 완결형 정밀 역식 v2.9 (`comic-translate-task-ko`)

## 핵심 철학 (극약처방 원칙)

1. **구형 일괄 `pipeline.py render` / `preclean` 사용 금지(코드 레벨 차단됨)**:
   - `pipeline.py prep`은 **원본 검출 및 `*.annot.png` 생성 용도**로만 사용한다.
   - 실제 지우기·식자는 반드시 **`precision_kit.py` v2.4** 기반 페이지별 정밀 스크립트 + 자동 가드레일로 실행한다.
   - 사각형 단색 덮어쓰기(`arr[y1:y2, x1:x2] = 255`, `erase`), 컬러 말풍선 순백(`(255,255,255)`) 하드코딩, **검은/컬러 말풍선 단순 사각형 중심 배치(`draw_centered_block`)는 모두 금지**한다.
2. **고난이도 페이지는 억지 로컬 식자 금지 — 처음부터 나노바나나3(NB3) 선제 제안**:
   - 컬러·복잡한 톤·손글씨 다수·가시/겹침 말풍선·배경 결합 큰 글씨 페이지는 로컬 식자로 망치지 말고 **착수 시점에 바로 C등급(NB3 대상)으로 분류해 사용자에게 먼저 제안**한다.
3. **5~6장 청크 단위 작업 + 하드 가드레일 통과 후에만 발행**:
   - 대량 배치를 한 번에 밀어붙이지 않고 최대 5~6장 단위로 **가드레일 0건 → Before/After 1:1 육안 검수 → 확정** 순으로 진행한다.

---

## 표준 툴킷 (`precision_kit.py` v2.4)

기본 경로: `<REPO_DIR>\scripts\comic-translate-ko\precision_kit.py` (환경에 맞게 조정)

- **정밀 지우기 (원본 말풍선 틴트·컬러·검은 배경·집중선·할로 보존 필수)**:
  - `sample_bubble_bg(orig_arr, box)` + `clean_bubble_auto(arr, orig_arr, box, seed_xy=..., extra_rects=...)`: 원본 말풍선 내부 미세 색감(연보라·웜크림·쿨그레이 등)을 자동 실측·유지하며, 컬러 페이지에서는 윤곽선 기반 채우기를 단독 적용해 연한 테두리 너머 머리카락·배경 침범을 원천 차단. **단, 선 사이에 열린 틈이 있는 방사형 집중선(Starburst) 말풍선에는 절대 사용하지 않는다** (홍수채우기가 바깥으로 새어 집중선을 지움).
  - `clean_starburst_core(arr, orig_arr, text_box, sample_boxes=None)`: **열린 방사형 집중선 말풍선 전용**. 집중선 안쪽 순수 바탕 코어(`text_box`)만 지정해 주변 실측 틴트(연분홍·흰색 등)로 덮어 집중선을 1px도 건드리지 않는다.
  - `clean_dark_bubble(arr, orig_arr, box, bg_rgb=(0,0,0), ...)`: 검은색/어두운색/컬러 테두리(시안 등) 말풍선 전용 정밀 지우기. `border_min_area=60` 필터로 글자 주변 1px JPEG 색수차 노이즈를 배제하고 중앙 50% ROI 내부 성분만 추출·홀필링해 외곽 배경 손상 0 + 내부 잔흔 0을 보장한다.
  - `clean_closed_bubble_seed(arr, orig_arr, box, fill_rgb=None, extra_rects=None, ...)`: 반드시 `fill_rgb=None`(원본 내부색 자동 샘플링)으로 사용. 벽에 맞닿은 잔여 글자 추가 제거 시 직접 사각형 덮어쓰기 대신 `extra_rects` 인자를 넘겨 말풍선 내부 윤곽 안쪽만 마스킹해 테두리 밖 번짐을 방지한다.
  - `clean_split_bubble_by_exterior(arr, orig_arr, box, ...)`: 긴 물결·손글씨 획이 말풍선 내부를 여러 구획으로 갈라 단일 시드가 실패할 때, 외부 배경 4-연결 홍수채우기 반전으로 바깥 벽면/머리카락 손상 0 + 내부 잔획 0으로 완전 제거.
  - `clean_sfx_auto(arr, orig_arr, box, ...)`: 박스 외곽 링 배경색을 자동 샘플링해 단색 배경 효과음을 지우고, 배경 분산이 높으면 자동으로 `mask_neutral_ink` + `lama_feather`로 전환.
  - `clean_halo_sfx(arr, box, mode=..., dilate_px=45, clip_box=None, ...)`: **흰 테두리(할로) 포함 효과음·배경 위 대사 복원**. 기본값 `dilate_px=45`(반경 ~22px)로 검은 획 + 바깥 흰 테두리 전체를 삼켜 실제 배경에 닿게 확장하고, 인접한 눈썹·말풍선 선·장음선은 `clip_box`로 보호한다.
  - **자유 배치 텍스트(설정화 라벨·`ver.` 캡션 등)**: 닫힌 말풍선 밖 자유 텍스트는 확대 격자로 실제 글자 픽셀 외접 영역(+2~3px 최소 여유)만 정밀 지정해 인접 머리카락·캐릭터 선화 침범을 원천 차단한다.
- **실측·구획 탐지·하드 가드레일**:
  - `estimate_orig_font_size(orig_arr, box, min_ratio=1.25)`: 원본 글자 1자 높이를 실측한 뒤 **한국어 광학 보정 1.2~1.3배(`min_ratio=1.25` 기본)**를 적용해 권장 크기를 산출.
  - `detect_bubble_lobes(clean_arr, box)`: 결합 말풍선(3단/4단 등)의 거리변환 국소 극대점으로 실제 구획(lobe) 개수와 우→좌 중심 좌표를 자동 탐지.
  - `assert_border_intact(orig_arr, clean_arr, box, auto_restore=False)`: 말풍선 테두리·가시 및 곡선 외곽선(어두운 배경 위 포함) 소실 감지 시 `BORDER_DAMAGE` 차단.
  - `check_leftover_ink(clean_arr, box)`: 말풍선 내부 덜 지워진 원문 잔획(`LEFTOVER_INK`) 자동 탐지.
  - `audit_qa_diff(orig_path, out_path, save_overlay_path)`: 흰 박스 덮어쓰기(`white_box`)·테두리 소실(`erased_border_or_line`) 전 페이지 자동 감사.
- **정중앙 배치 & 원본 재현 식자 (흰색·컬러·검은 말풍선 공통)**:
  - `safe_place_in_bubble(im, clean_arr, box, text, font_name, size, bg_rgb=..., ...)`: 거리변환 시각적 정중앙 배치 + 경계 이탈(`overflow_ratio > 0.01`) 즉시 경고.
  - `safe_place_in_dark_bubble(im, clean_arr, box, text, font_name=..., size=30, fill=(255,255,255), bg_rgb=(0,0,0), ...)`: 검은/어두운/컬러 말풍선 전용 거리변환 정중앙 배치 래퍼.
  - `place_in_tilted_bubble(im, interior_mask, box, text, ...)`: 기울어진 말풍선 회전 부호·중심 자동 계산.
  - `measure_text_metrics(orig_arr, box)` + `draw_csp_border_text(...)` / `draw_out_text(...)` / `draw_with_ruby(...)` / `draw_rich_lines(...)`.
- **NB3 전용 적용·워터마크 자동 제거**:
  - `strip_nb3_watermark(orig_path, nb3_path, out_path)`: NB3 결과물을 원본 해상도로 정확히 맞추고 우측 하단 마름모 워터마크(`✦`)를 자동 제거.

---

## 폰트 매칭 및 크기 정책 (순수 원본 글씨체 1:1 매칭 + 1.2~1.3배 광학 크기)

- **역할이 아니라 '원본 글씨체의 시각적 형태'만으로 결정**: 오직 원본 이미지에 실제 인쇄된 글씨체의 형태·질감·굵기만 보고 매칭한다.
- **크기 기준**: `estimate_orig_font_size(min_ratio=1.25)` 기준으로 1차 식자부터 목표 크기를 충분히 설정한다.
- **핵심 8종 한국어 폰트 풀 (`~/.cache/comic-translate-ko/fonts`)**:
  - **깔끔한 손글씨·미국 코믹스 기본**: `NanumBarunpenB.ttf` (`NanumBarunpenR.ttf`)
  - **둥근 만화 기본·일본 만화 일상**: `NanumSquareRoundB.ttf` (`EB` / `R` / `L`)
  - **단정한 현대 고딕·UI·안내문**: `IBMPlexSansKR-Bold.ttf` (`IBMPlexSansKR-Regular.ttf`)
  - **굵고 묵직한 고딕·강한 강조**: `GothicA1-Black.ttf` (`GothicA1-Bold.ttf` / `GothicA1-Regular.ttf`)
  - **부드러운 명조·독백·편지**: `GowunBatang-Bold.ttf` (`GowunBatang-Regular.ttf`)
  - **정통 굵은 명조·진지·비장**: `NanumMyeongjoExtraBold.ttf` (`NanumMyeongjoBold.ttf` / `NanumMyeongjo.ttf`)
  - **거칠고 날카로운 손글씨·붓·괴물·포효**: `EastSeaDokdo-Regular.ttf`
  - **굵은 효과음(SFX)·간판·제목 전용**: `BlackHanSans-Regular.ttf` *(※ 본문 금지·SFX/제목 전용)*

---

## 4단계 완결형 워크플로우

### 환경 규칙
- 작업 폴더: `%USERPROFILE%\work\comic_work\WORK_<작품>` 아래 생성.
- 실행 셸: Windows `cmd.exe`에서 `python -X utf8 -I` 사용(멀티라인 `-c` 금지, `.py` 파일 작성 후 실행).
- 원격 MCP(`@내PC`)는 **턴당 1회 호출** 엄수(병렬 호출 시 세션 끊김 방지).
- 검수 브리지: `%USERPROFILE%\work\번역준비\chk` ↔ 구글 드라이브 동기화 폴더를 통해 1:1 육안 검수 후 `chk` 정리.

### 1단계. 난이도 3등급 분류(Triage) + 읽기 방향·화자·번역·원본 서체 태깅 확정
1. **읽기 방향 우선 확정**: 일본 만화·세로쓰기 = 우→좌(RTL), 영어/유럽 코믹·한국 웹툰 = 좌→우(LTR).
2. **표지 분기**: 미번역 표지는 `cover-title-ko` 적용(이미 한국어면 보존).
3. **3등급 난이도 분류 및 선제적 NB3 제안**:
   - **A등급**: 로컬 `precision_kit.py` v2.4 정밀 식자.
   - **B등급**: 기본은 로컬 식자, 배경 결합 효과음·복잡한 손글씨만 `nb3_todo` 크롭으로 선제 제안.
   - **C등급**: 로컬 식자를 시도하지 않고 처음부터 나노바나나3 통페이지 역식을 제안.
4. **전 페이지 번역·효과음 전체 맥락·원본 서체 태깅 확정**: 연속 장음선 효과음(`ー`, `~`)은 앞글자만 보지 말고 꼬리까지 한 덩어리로 확대 판독한다.

### 2단계. A/B등급 정밀 식자 (최대 5~6장 청크 단위)
- `clean_bubble_auto` / `clean_closed_bubble_seed(..., extra_rects=...)` / `clean_dark_bubble` / `clean_starburst_core` / `clean_halo_sfx`로 지우기 → `assert_border_intact` + `check_leftover_ink` 통과 확인.
- `estimate_orig_font_size(min_ratio=1.25)` + `safe_place_in_bubble` / `safe_place_in_dark_bubble` / `place_in_tilted_bubble`로 배치.

### 3단계. B/C등급 나노바나나3(NB3) 실행 및 워터마크 자동 제거
- 1차 프롬프트에 **"strictly HORIZONTAL Korean text (written left-to-right across stacked horizontal rows — DO NOT write vertical Korean columns anywhere)"** 명시. 세로쓰기가 남으면 2차 edit 패스로 교정.
- **`pk.strip_nb3_watermark(orig_path, nb3_path, out_path)`**로 원본 해상도 복원 및 우측 하단 마름모 워터마크 제거.

### 4단계. 자동 Diff 감사 + 1:1 확대 육안 검수 및 최종 발행
- 전 페이지 `pk.audit_qa_diff(orig, out)` 0건 확인 후 `pk.make_compare_grid`로 1:1 확대 육안 검수.
- 결함 0건 확인 후 `%USERPROFILE%\Downloads\번역 완료`에 발행하고 `chk` 임시 파일을 정리한다.
