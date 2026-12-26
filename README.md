# AI Training Lab

가상 캐릭터들이 무음 피아노 과제를 반복해서 풀고, 실제 연습 횟수와 정답률이 변하는 과정을 보여주는 프로그램입니다. 현재 버전은 v0.2(Piano Lab)입니다.

## Windows에서 처음 실행하기

GitHub의 **Code → Download ZIP**으로 코드를 받은 뒤 압축을 풀고 폴더를 엽니다. Python 3.11, 3.12 또는 3.13과 Windows Python Launcher (`py`)가 필요합니다.

폴더의 `run.bat`을 더블클릭합니다. 첫 실행 시 `.venv`를 만들고 `requirements.txt`의 패키지를 설치하므로 인터넷 연결이 필요하며 시간이 걸릴 수 있습니다.

화면에서는 Space로 일시정지·재개하고 S로 저장, Tab으로 화면을 전환합니다. 자세한 조작과 점수, GPU 설정은 [사용 설명서](docs/사용설명서.md)를 참고하세요.

설치 후 자동 검사를 하려면 프로젝트 폴더의 PowerShell에서 `.\.venv\Scripts\python.exe -m pytest`를 실행합니다.

이 README는 main의 v0.2 기준입니다. 2026-12-26 문서 정리에서는 실제 Windows 화면·학습과 테스트를 재실행하지 않았습니다. 이후 버전은 [초안 PR #1](https://github.com/sun475300-sudo/AI-Training-Lab/pull/1)에서 별도로 작업 중입니다.

## 폴더 안내

| 폴더 | 내용 |
|---|---|
| `app/` | 화면과 시스템 사용량 |
| `games/` | 피아노 과제의 문제 생성과 채점 |
| `learning/` | 학습 모델, 기록·저장·재개, 방식 비교 |
| `tests/` | 자동 검사 |
| `results/` | 학습 기록 DB, CSV, 그래프 (실행하면 생성) |
| `checkpoints/` | 학습 저장본 (실행하면 생성) |
