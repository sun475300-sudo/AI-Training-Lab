# AI Training Lab

가상 캐릭터들이 무음 피아노 과제를 반복해서 풀고, 실제 연습 횟수와 정답률이 변하는 과정을 보여주는 프로그램입니다. 현재 버전은 v0.3(Piano Lab, CPU·GPU 비교, 독립 평가)입니다.

- 실행: Windows에서 `run.bat`을 더블클릭합니다. Python 3.11~3.13이 필요합니다.
- 사용법, 점수의 뜻, GPU 설정: [docs/사용설명서.md](docs/사용설명서.md)
- 자동 검사: `python -m pytest`

| 폴더 | 내용 |
|---|---|
| `app/` | 화면과 시스템 사용량 |
| `games/` | 피아노 과제의 문제 생성과 채점 |
| `learning/` | 학습 모델, 기록·저장·재개, 방식 비교, CPU·GPU 비교, 독립 평가 |
| `tests/` | 자동 검사 |
| `results/` | 학습 기록 DB, CSV, 그래프 (실행하면 생성) |
| `checkpoints/` | 학습 저장본 (실행하면 생성) |
