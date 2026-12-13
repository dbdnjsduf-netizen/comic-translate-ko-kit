# comic-translate-ko-kit

AI 에이전트(Gemini 등) + 로컬 Windows NVIDIA GPU 환경에서 **일본어·영어 만화 및 표지를 한국어로 정밀 역식(번역·지우기·식자·자동 QA)** 하기 위한 오픈소스 툴킷 및 스킬 모음입니다.

단순 일괄 덮어쓰기 대신, **말풍선 원본 색감(틴트) 보존 · 곡선 테두리 자동 보호 · 거리변환(Distance Transform) 시각적 정중앙 배치 · 원본 글자 크기 1.25배 광학 실측 · LaMa GPU 인페인팅 · 자동 Diff QA**를 결합해 상업 출판 수준에 가까운 결과물을 안정적으로 뽑는 것을 목표로 합니다.

---

## 주요 기능

- **정밀 말풍선 지우기 (`precision_kit.py` v2.4)**
  - `clean_bubble_auto` / `sample_bubble_bg`: 순백이 아닌 미색·연녹·연보라 등 원본 말풍선 틴트를 실측해 보존
  - `clean_closed_bubble_seed(..., extra_rects=...)`: 테두리에 맞닿은 영문/일문 글자도 말풍선 내부 윤곽선(convex hull) 안쪽에만 마스킹해 검은 외곽선 번짐 원천 차단
  - `clean_dark_bubble`: 검은색·컬러 테두리 말풍선 전용 정밀 지우기 + 거리변환 정중앙 배치
  - `clean_starburst_core`: 열린 방사형 집중선(Starburst) 말풍선에서 집중선 손상 없이 코어만 지우기
  - `clean_halo_sfx`: 흰 테두리(할로) 포함 효과음·배경 위 대사를 LaMa 풀해상도 인페인팅 + 가우시안 페더로 자연 복원
- **자동 하드 가드레일 (불량 사전 차단)**
  - `assert_border_intact`: 박스 외곽 및 어두운 배경 위 곡선 말풍선 테두리 손상 즉시 감지·차단
  - `check_leftover_ink`: 말풍선 내부 덜 지워진 원문 잔획 자동 탐지
  - `audit_qa_diff`: 원본 대비 흰 박스 덮어쓰기·테두리 소실 전 페이지 자동 감사
- **원본 서체·크기 재현**
  - `estimate_orig_font_size(min_ratio=1.25)`: 원본 글자 높이를 실측해 한국어 가독성에 맞는 1.2~1.3배 크기로 자동 계산
  - `safe_place_in_bubble` / `safe_place_in_dark_bubble` / `place_in_tilted_bubble`: 꼬리 영향을 배제한 시각적 정중앙 자동 배치 및 경계 이탈 방지
  - 무료 한국어 폰트 핵심 8종 자동 다운로드(`setup/setup_windows.py`)
- **표지 제목 역식 (`scripts/cover-title-ko/`)**
  - `mask.py` → `deglow.py`(글로우 역산 제거) → `inpaint.py`(LaMa) → `colors.py` → `title.py`(이중 테두리·그라데이션·하이라이트 점·루비 재현)
- **고난이도 페이지 분기 & 검수 워크플로우 (`skills/`)**
  - A/B/C 3등급 난이도 분류(컬러·복잡한 손글씨는 이미지 생성 모델 선제 분기 + 워터마크 자동 제거 `strip_nb3_watermark`)
  - Before/After 1:1 확대 비교 시트(`make_compare_grid`) 기반 육안 검수

---

## 폴더 구조

```text
comic-translate-ko-kit/
├── README.md                              # 전체 설치 및 사용 설명서
├── LICENSE                                # GPL-3.0
├── requirements.txt                       # Python 의존성
├── setup/
│   └── setup_windows.py                   # 핵심 한글 폰트 8종 + LaMa/Real-ESRGAN 모델 자동 다운로드
├── scripts/
│   ├── comic-translate-ko/
│   │   ├── precision_kit.py               # 핵심 정밀 역식·가드레일 툴킷 (v2.4)
│   │   ├── pipeline.py                    # 원본 말풍선 검출 및 *.annot.png 생성
│   │   ├── detect.py / detect_model.py    # Comic Text Detector 기반 텍스트 영역 검출
│   │   ├── bt_vendor/                     # BallonsTranslator GPL-3.0 벤더 모듈 (LaMa/CTD)
│   │   ├── font_presets.json / fontpick.py# 폰트 프리셋 및 글리프 검사
│   │   └── ...                            # 효과음·간판·업스케일 보조 모듈
│   └── cover-title-ko/                    # 표지 제목 로고 전용 역식 스크립트
├── references/                            # 검출·식자·효과음·트러블슈팅 상세 기술 문서
└── skills/                                # AI 에이전트(Gemini 등)에 바로 등록하는 스킬 지침서
    ├── comic-translate-task-ko/SKILL.md   # 만화 역식 메인 워크플로우 스킬
    ├── cover-title-ko/SKILL.md            # 표지 제목 역식 스킬
    ├── drive-fonts-for-typesetting/SKILL.md
    └── my-pc-mcp-stability/SKILL.md       # 원격 MCP 안정 실행 규칙
```

---

## 1단계: 로컬 PC 환경 설치 (Windows + NVIDIA GPU 권장)

### 사전 요구사항
- **OS**: Windows 10/11 (Linux/macOS도 동일하게 동작)
- **GPU**: NVIDIA GPU (VRAM 6GB 이상 권장, CPU만으로도 동작하나 LaMa 인페인팅이 느림)
- **Python**: Python 3.10 ~ 3.12

### 설치 명령어
```powershell
# 1) 저장소 클론
git clone https://github.com/dbdnjsduf-netizen/comic-translate-ko-kit.git
cd comic-translate-ko-kit

# 2) PyTorch (NVIDIA CUDA 환경 예시: CUDA 12.4)
#    CPU 전용 환경이라면: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3) 필수 라이브러리 설치
pip install -r requirements.txt

# 4) 핵심 한국어 폰트 8종 + LaMa(big-lama.pt) + Real-ESRGAN 모델 자동 다운로드
python -X utf8 setup/setup_windows.py
```

설치가 완료되면 `~/.cache/comic-translate-ko/fonts/`에 무료 한글 폰트가, `~/.cache/comic-translate-ko/models/`에 `big-lama.pt`와 `RealESRGAN_x4plus_anime_6B.pth`가 자동 배치됩니다.

> **환경 변수로 경로 커스터마이징 (선택)**
> - `COMIC_FONTS_DIR`: 사용자 지정 폰트 폴더 경로 (기본값: `~/.cache/comic-translate-ko/fonts`)
> - `COMIC_INPAINT_PY`: `cover-title-ko/inpaint.py` 경로 (기본값: 저장소 내 상대경로 자동 탐색)

---

## 2단계: AI 에이전트 + 내PC(Desktop Commander MCP) 연동

이 툴킷은 **AI가 만화를 직접 보고 번역·좌표 판단·육안 검수를 수행**하고, **로컬 PC GPU가 지우기·LaMa 인페인팅·한글 식자를 실행**하는 협업 구조로 설계되었습니다.

1. **로컬 MCP 서버 준비**: PC에 [Desktop Commander MCP](https://github.com/wonderwhy-er/DesktopCommanderMCP)를 설치합니다.
   - Gemini 웹/앱에서 원격으로 내 PC를 호출하려면 `supergateway` + 인증 프록시 + Tailscale Funnel(또는 Cloudflare Tunnel)로 HTTPS MCP 엔드포인트를 연결합니다.
   - 로컬 CLI 에이전트(Gemini CLI, Claude Code 등)를 쓰면 별도 터널 없이 로컬 MCP로 바로 연결할 수 있습니다.
2. **작업 폴더 및 검수 브리지(구글 드라이브 동기화) 만들기**:
   - 작업할 원본 만화를 넣을 폴더(예: `C:\Users\<사용자명>\work\번역준비`)를 만들고, Google Drive 데스크톱 앱으로 동기화해 두면 AI가 원본과 `chk` 비교 이미지를 빠르게 직접 확인할 수 있습니다.
   - 최종 결과물 출력 폴더(예: `C:\Users\<사용자명>\Downloads\번역 완료`)를 준비합니다.

---

## 3단계: 스킬(`SKILL.md`) 등록

`skills/` 폴더 안의 스킬 파일들을 사용 중인 AI 에이전트의 스킬 관리자에 등록합니다.

| 스킬 | 용도 |
|---|---|
| `skills/comic-translate-task-ko/SKILL.md` | **메인 만화 역식 워크플로우** (난이도 분류, 정밀 지우기·식자, QA, 발행) |
| `skills/cover-title-ko/SKILL.md` | **표지 제목 로고 역식** (`mask → deglow → inpaint → title`) |
| `skills/my-pc-mcp-stability/SKILL.md` | 원격 MCP 타임아웃 방지 및 중단 시 이어서 재개 규칙 |
| `skills/drive-fonts-for-typesetting/SKILL.md` | 클라우드 샌드박스에서 구글 드라이브 폰트 불러오기 (선택) |

> **팁**: `comic-translate-task-ko/SKILL.md` 상단의 `<REPO_DIR>` 부분을 본인이 클론한 실제 경로(예: `C:\work\comic-translate-ko-kit`)로 한 번만 바꿔 두면 에이전트가 매번 경로를 찾을 필요 없이 바로 실행합니다.

---

## 4단계: 실제 사용 방법

1. 번역할 만화 이미지(`01.jpg`, `02.jpg`, ...)를 `번역준비` 폴더에 넣습니다.
2. AI 채팅창에 다음과 같이 요청합니다:
   ```text
   @내PC 번역준비 폴더의 만화 한국어로 역식해줘
   ```
3. 에이전트가 자동으로 아래 순서로 진행합니다:
   - **1단계 (분류·번역 확정)**: 페이지 난이도(A/B/C) 분류, 읽기 방향(RTL/LTR) 및 고유명사·원본 서체 확인
   - **2단계 (정밀 지우기·식자)**: `precision_kit.py` v2.4로 말풍선 틴트·테두리를 보존하며 5~6장 단위로 식자
   - **3단계 (자동 QA + 1:1 확대 육안 검수)**: `assert_border_intact`, `check_leftover_ink`, `audit_qa_diff` 0건 통과 후 Before/After 비교 이미지 직접 확인
   - **4단계 (최종 발행)**: 완성본을 `번역 완료` 폴더에 저장하고 `chk` 임시 파일 정리

### Python에서 `precision_kit.py` 직접 테스트 예시
```python
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, "scripts/comic-translate-ko")
import precision_kit as pk

orig_arr = np.array(Image.open("01.jpg").convert("RGB"))
box = (100, 120, 620, 480)

# 1) 원본 말풍선 틴트 보존 + 벽 인접 글자 안전 마스킹 지우기
bg = pk.sample_bubble_bg(orig_arr, box)
clean_arr = pk.clean_closed_bubble_seed(
    orig_arr.copy(), orig_arr, box,
    fill_rgb=bg, wall_thr=95, erode_px=1,
    extra_rects=None,  # 벽에 닿은 글자가 있으면 [(rx1, ry1, rx2, ry2)] 전달
)

# 2) 테두리 손상 & 잔여 잉크 자동 검증
pk.assert_border_intact(orig_arr, clean_arr, box, auto_restore=True)
assert pk.check_leftover_ink(clean_arr, box, bg_rgb=bg) == []

# 3) 원본 글자 크기 1.25배 실측 후 시각적 정중앙 배치
rec_size = pk.estimate_orig_font_size(orig_arr, box, min_ratio=1.25)
im = Image.fromarray(clean_arr)
pk.safe_place_in_bubble(im, clean_arr, box, "안녕하세요!\n테스트 대사입니다.",
                        font_name="NanumBarunpenB.ttf", size=rec_size, bg_rgb=bg)
im.save("01_ko.jpg", quality=95)
```

---

## 라이선스 및 오픈소스 크레딧

- 이 저장소는 `scripts/comic-translate-ko/bt_vendor/`에 포함된 [BallonsTranslator](https://github.com/dmMaze/BallonsTranslator) 모듈에 따라 **GNU General Public License v3.0 (GPL-3.0)** 을 따릅니다.
- 인페인팅 모델: [LaMa (Large Mask Inpainting)](https://github.com/advimman/lama)
- 업스케일 모델: [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- 기본 한국어 폰트: Google Fonts (SIL Open Font License) 및 네이버 나눔 글꼴 (나눔 글꼴 라이선스) — 저장소에는 폰트 바이너리를 포함하지 않으며 `setup/setup_windows.py`가 공식 배포처에서 직접 내려받습니다.
