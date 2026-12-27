# Emoji Pong autoplayer

Plays the **Instagram emoji paddle game** on your iPhone from your Mac, using iPhone Mirroring. It watches the ball, predicts where it will land (including wall bounces) and drags the paddle there.

## Requirements

- A Mac and iPhone that support iPhone Mirroring (macOS Sequoia 15 or later)
- Python 3 with Tkinter (with Homebrew Python, also run `brew install python-tk`)

## Install

```bash
git clone <your-repo-url> emojipong
cd emojipong
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Permissions

On first run, macOS asks you to let your terminal app record the screen, control the computer and monitor input. Allow these in **System Settings > Privacy & Security**, then quit and reopen the terminal.

## Usage

```bash
python3 emojipong.py
```

1. Open iPhone Mirroring and open the game.
2. Drag a rough box around the phone screen.
3. Press **Right Option (⌥)** to start.

| Key | Action |
| --- | --- |
| Right Option (⌥) | Start / stop |
| Esc | Stop |

To check that mouse control works, run `python3 emojipong.py --test`, select the screen and press Right Option. The paddle should move left, right, then back to the centre.

## Training

```bash
caffeinate -di python3 train.py     # play, learn, press Play again, repeat
python3 train.py --best             # repeat with the best settings, no learning
python3 train.py --report           # progress
```

Select the phone screen and press Right Option. Esc stops; progress is saved after every game. The program controls your mouse while it runs.

- **Reward:** log of the hit count, plus up to 1 point for catching near the middle of the paddle.
- **Settings search:** cross-entropy method, 8 candidates playing 2 games each per generation (16 games).
- **Landing correction:** ridge regression on all logged landings, used only if it cuts error by 5% on held-out games.
- **Unfair games:** if the picture froze near the end, the game is logged but replayed (up to twice).

Hits are counted from ball tracking, so check `last.png` against the game's own score now and then. To start learning afresh, move `runs/` somewhere else.

## Screen capture

`fastcapture.py` uses Apple's ScreenCaptureKit and captures from the main display, so keep iPhone Mirroring there. If fast capture fails, the program falls back to slower screenshots and prints the reason in the terminal.

## Troubleshooting

Nothing is overwritten. Each game has its own folder in `runs/`:

| File | Contents |
| --- | --- |
| `log.csv` | Frame-by-frame tracking data |
| `landings.csv` | Training data for the landing correction |
| `miss.png` | The frames leading up to the miss |
| `last.png` | The final frame (normally the score screen) |

`runs/games.csv` has one line per training game; `runs/learner.json` is the current learner, with past generations in `learner_history.jsonl`.

## Disclaimer

For personal and educational use. Automating a game may break its rules or the platform's terms. Use it at your own risk. Not affiliated with Instagram, Meta or Apple.
