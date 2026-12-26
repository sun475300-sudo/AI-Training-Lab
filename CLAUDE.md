# AI Training Lab 작업 지침

가상 캐릭터가 피아노, 타자, 2048을 학습하는 과정을 보여 주는 Python 프로그램이다. 처음이면 [README](README.md)와 [사용 설명서](docs/사용설명서.md)를 먼저 읽는다.

## 구조

- `main.py`: 시작점. `app/`: 화면, `games/`: 과제와 채점, `learning/`: 학습·저장·비교
- `data/`: 타자 과제의 글자 그림, `tests/`: 시험
- `docs/`: 문서와 그림. 새 문서는 최상위가 아니라 여기에 둔다.
- `results/`, `checkpoints/`: 실행하면 생기는 학습 기록. 커밋하지 않는다.

## 안전 규칙

1. 파일 삭제, 큰 구조 변경, 외부 모듈 제거는 목록(Before, After)을 먼저 보여 주고 승인받는다.
2. `git push -f`, `git reset --hard`처럼 기록을 없애는 명령을 쓰지 않는다. 파일은 `git mv`로 옮긴다.
3. 병합되지 않은 브랜치는 `archive/<브랜치명>` 태그를 만들고 SHA를 확인한 뒤 지운다.
4. 파일을 옮기면 `import`, 상대 경로, `run.bat`, `build.bat`, `lab.spec`, 문서 링크를 함께 고친다.
5. `.env`, API 키, 토큰, 인증서를 커밋하지 않는다.
6. 기존 학습 기록(`results/training.db`)과 저장본을 계속 읽을 수 있어야 한다.

## 확인과 커밋

- 바꾼 뒤 `python -m pytest`를 실행한다. 화면이 없으면 `SDL_VIDEODRIVER=dummy`를 설정한다.
- 커밋 메시지는 `<타입>: <변경 요약>`으로 쓴다. 예: `docs: README 실행 안내 수정`
- README를 바꾸면 `README.en.md`도 함께 바꾼다.
- 직접 재지 않은 성적이나 확인하지 않은 동작을 확인한 것처럼 쓰지 않는다.
