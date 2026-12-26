# AI Training Lab: watch AI learn

[한국어](README.md) | **English**

Virtual characters that start out knowing nothing **practise the piano, Korean typing and the 2048 puzzle, and you watch them improve**. This is not a prepared animation: the program really trains and scores the AI on your computer. The program is in Korean.

![The practice room: 16 characters solve piano problems while the accuracy graph rises on the right](docs/images/practice.png)

This picture was taken after 16 characters had practised 512,000 piano problems. Accuracy on problems they had never practised rose from 0% to 86%.

## How do they learn?

![How the AI learns](docs/images/how-it-works-en.svg)

A large batch of these rounds is called a **generation** (세대). Each character learns on its own, so their skills differ a little.

## What do they practise?

![Piano, typing and 2048, from left to right](docs/images/tasks.png)

| Task | What the character does |
|---|---|
| 피아노 (Piano) | Looks at a picture of sheet music and presses the right keys. There is no sound. |
| 타자 (Typing) | Looks at a picture of a Korean syllable and presses the keys in order. |
| 2048 | Solves a puzzle by merging equal numbers to score points. |

On the keys, green is correct, a red X is wrong and an empty circle is a missed answer.

You can also choose how they learn.

| Method | In simple words |
|---|---|
| 무작위 (Random) | Does not learn and picks anything. Used for comparison. |
| 지도학습 (Supervised learning) | A teacher shows the full answer after each try. Not available for 2048, which has no single right answer. |
| 강화학습 (Reinforcement learning) | Only hears whether it was right or how many points it earned, and works out the rest. |

## Getting started (Windows)

1. Install [Python 3.13](https://www.python.org/downloads/windows/) (3.11 and 3.12 also work). If the installer offers the `py` launcher, install it too.
2. Press the green **Code** button at the top of this page, choose **Download ZIP** and unzip the file.
3. Double-click `run.bat` in the folder. The first run downloads the required packages and can take several minutes.
4. When the window opens, choose a task and a method and press **새로 시작** (New run).

| Key | Action |
|---|---|
| Space | Pause and resume |
| S | Save |
| Tab | Switch between the practice room and the results |

The program saves after every generation, when you pause and when you close the window. You can continue next time.

## See the results

![The results screen: run comparison, accuracy graph, types of mistakes and history](docs/images/results.png)

On the **결과** (Results) screen you can compare runs, see common mistakes and save a CSV file.

## Do more

| Goal | How |
|---|---|
| Train on an NVIDIA graphics card (GPU) | Run `run.bat` once, then double-click `gpu_setup.bat`. It downloads several GB. |
| Build a program that runs without Python | Run `run.bat` once, then double-click `build.bat`. The result is in `dist\AI-Training-Lab`. |
| Compare learning methods | In Command Prompt: `run.bat compare --game typing` |
| Compare CPU and GPU speed | `run.bat bench --game 2048` |
| Score a saved AI again | `run.bat evaluate --run 3` (3 is the run number) |

The [user guide](docs/사용설명서.md) (Korean) explains everything in detail.

## Measured results

These are long training runs with 64 characters (average of 3 runs; 3,000 generations for piano and typing, 1,000 for 2048). Conditions and original records are in [PR 1](https://github.com/sun475300-sudo/AI-Training-Lab/pull/1).

| Task | Random | Supervised | Reinforcement |
|---|---|---|---|
| Piano accuracy | 0.0% | 98.4% | 97.9% |
| Typing accuracy | 0.0% | 91.6% | 83.4% |
| 2048 average score | 1,114 | Not available | 18,648 |

## Not tested yet

- Using the window and its buttons by hand on Windows. The pictures above were taken by running the same program on Linux.
- Running on another computer without Python or an NVIDIA graphics card
- Installing by double-clicking `run.bat` and `gpu_setup.bat`

## Folders

| Location | Contents |
|---|---|
| [`main.py`](main.py) | Starts the program |
| [`app/`](app/) | Screens |
| [`games/`](games/) | Problems, rules and scoring of the three tasks |
| [`learning/`](learning/) | Training, saving and comparison |
| [`data/`](data/) | Letter pictures for the typing task |
| [`tests/`](tests/) | Automated tests |
| [`docs/`](docs/) | User guide and pictures |
| `results/`, `checkpoints/` | Records and saved AIs. Created when you run the program and not uploaded to GitHub. |

## For developers

Run `run.bat` once, then:

```powershell
.venv\Scripts\python -m pytest
```

## License

[MIT](LICENSE). The letter pictures for the typing task were made with the Nanum Gothic font. See [data/README.md](data/README.md) for its source.
