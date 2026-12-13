---
name: drive-fonts-for-typesetting
description: 만화 역식(comic-translate-task-ko) 및 표지 역식(cover-title-ko) 작업 시 클라우드 샌드박스 환경에 없는 한국어 폰트를 구글 드라이브에서 검색해 내려받아 사용하는 방법을 안내한다.
allowed-tools: drive
---
# drive-fonts-for-typesetting

외부 인터넷 접속이 차단된 샌드박스 환경에서 만화·표지 식자를 수행할 때, 사용자의 구글 드라이브에 보관된 한국어 폰트를 내려받아 기본 폰트 경로(`~/.cache/comic-translate-ko/fonts/`)에 배치하는 절차다. (로컬 PC에서는 `setup/setup_windows.py`로 자동 다운로드한다.)

## Google Drive 폰트 폴더 구성
- 구글 드라이브 `만화역식/comic_fonts` 폴더에 핵심 8종 `.ttf` 파일을 보관한다:
  `NanumBarunpenB/R.ttf`, `NanumSquareRoundB/EB/R/L.ttf`, `IBMPlexSansKR-Bold/Regular.ttf`, `GothicA1-Black/Bold/Regular.ttf`, `GowunBatang-Bold/Regular.ttf`, `NanumMyeongjoExtraBold/Bold.ttf`, `EastSeaDokdo-Regular.ttf`, `BlackHanSans-Regular.ttf`.

## Steps
1. 작업 페이지에 필요한 폰트 목록을 먼저 파악한다.
2. `drive:search_files`로 `comic_fonts` 폴더 ID를 찾고 내부 `.ttf` 목록을 조회한다.
3. 필요한 `.ttf` 파일을 `drive:download_file_content`로 내려받아 `~/.cache/comic-translate-ko/fonts/`에 복사한다.
