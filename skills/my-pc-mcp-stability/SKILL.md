---
name: my-pc-mcp-stability
description: 내PC(원격 MCP / Desktop Commander) 도구를 사용할 때 HTTP 타임아웃으로 세션이 끊어지지 않도록 안정적으로 실행하고 중단 시 이어서 재개하는 범용 실행 규칙. 사용자가 "@내PC"를 언급하거나 내PC에서 터미널 명령 실행, 파일 처리, 배치 작업(만화 역식, 일괄 검출/업스케일 등), 또는 연결 중단 후 "이어서 계속"을 요청할 때 함께 참조한다.
---
# my-pc-mcp-stability

내PC 원격 MCP(Desktop Commander → supergateway → mcp-auth-proxy → Tailscale Funnel 등) 연결을 안정적으로 유지하고, 일시 끊김 시 손실 없이 재개하기 위한 실행 규칙이다.

## Steps

### 1. 턴당 1회 호출 + 짧은 타임아웃 (`15000`~`20000`ms)
- 원격 MCP 도구는 **한 턴에 1회만 호출**한다(병렬 호출 금지).
- `start_process`의 `timeout_ms`는 항상 `15000`~`20000`(15~20초 이하)으로 지정한다.
- 멀티라인 `python -c`나 파이프(`|`) 포함 셸 명령 대신 짧은 `.py` 파일로 작성 후 `cmd.exe`에서 `python -X utf8 -I`로 실행한다.

### 2. 드라이브 우선 조회 & 소단위 분할
- 구글 드라이브에 동기화된 원본·검수 이미지는 원격 MCP를 거치지 말고 **구글 드라이브에서 직접 내려받아 확인**해 호출 부하를 줄인다.
- 30초 이상 걸리는 배치 작업은 2~5장 단위로 분할하고 로그 파일과 디스크 산출물로 완료를 검증한다.

### 3. 일시 끊김(`MCP session with server terminated` / `URL_UNREACHABLE`) 재개 규칙
- 유휴 상태 후 첫 호출에서 세션 종료 오류가 나면 **1회만 조용히 재시도**한다.
- `URL_UNREACHABLE` / `CONNECTION_CLOSED`가 발생하면 **10~15초 간격으로 1~2회만 재시도**한다.
- 3회 연속 실패하면 중단 지점과 남은 작업만 정리해 사용자에게 알리고, 필요 시 로컬 MCP 브리지 재시작 스크립트(`%USERPROFILE%\services\mcp-auth-proxy\restart-mcp.ps1`) 실행을 안내한다.
- 재개 시 기존 산출물과 로그를 먼저 확인해 완료된 항목을 건너뛰고 중단 지점부터 이어서 진행한다.
