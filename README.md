# Emoji Pong autoplayer

Plays the **Instagram emoji paddle game**. It watches the emoji, predicts where it will land (including wall bounces), drags the paddle there and learns from the games it plays.
On android, the peak seems to be around ~300, around which point the game breaks and the emoji goes off screen.
This limitation doesn't exist on iPhone, but I haven't found a good way to simulate iPhone instagram other than using iPhone mirroring (which introduces latency and makes scores of over ~100 almost impossible)

- Another note - the rules are different on android vs iOS; on iOS the paddle shrinks over time, but the angle is always a constant 45 degrees, whereas on android the paddle remains a fixed size but the emoji spawns with a random angle at the start (which then remains for the duration of the round)

It works with:

- **iPhone**, from a Mac using iPhone Mirroring. It controls your mouse while it plays.
- **Android**, over USB. Your mouse stays free.

## Install

```bash
git clone <your-repo-url> EmojiPongBot
cd EmojiPongBot
python3 -m venv .venv
source .venv/bin/activate
```

Then install the packages for your phone (below).

## iPhone

### Requirements

- A Mac and iPhone that support iPhone Mirroring (macOS Sequoia 15 or later)
- Python 3 with Tkinter (with Homebrew Python, also run `brew install python-tk`)

```bash
pip install -r requirements.txt
```

### Permissions

On first run, macOS asks you to let your terminal or editor record the screen, control the computer and monitor input. Allow these in **System Settings > Privacy & Security**, then quit and reopen it.

### Play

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

To check mouse control, run `python3 emojipong.py --test`, select the screen and press Right Option. The paddle should move left, right, then back to the centre.

### Train

```bash
caffeinate -di python3 train.py     # play, learn, press Play again, repeat
python3 train.py --best             # repeat with the best settings, no learning
python3 train.py --report           # progress
```

Select the phone screen and press Right Option. Esc stops.

## Android

### Requirements

- An Android phone with **USB debugging** turned on (in Developer options)
- `adb` (on a Mac: `brew install android-platform-tools`)

```bash
pip install -r requirements-android.txt
```

Connect the phone, unlock it, accept the debugging prompt and check that `adb devices` lists it.

The first run downloads [scrcpy](https://github.com/Genymobile/scrcpy)'s server from its GitHub releases and verifies its checksum. It is used to read the screen and send touches.

### Set up

Open the game on the phone, then:

```bash
python3 android.py --calibrate      # you play by hand, for 30 seconds or more
python3 android.py --test           # the paddle should move left, right, centre
```

Calibration measures where the walls and paddle height are on your phone and saves them to `android.json`. It finishes at the game-over screen. If it reports too few bounces, run it again and play longer.

### Train and play

```bash
python3 android.py                  # play, learn, Play again, repeat
python3 android.py --best           # repeat with the best settings, no learning
python3 android.py --report         # progress
```

Press Ctrl+C to stop.

### Faster improvement

To fit the prediction settings to your saved games without using the phone:

```bash
python3 tune.py --android           # takes a few minutes; run between training sessions
```

Calibration (`android.py --calibrate`) still assumes a 45° ball and can put the floor too low, so keep the supplied `android.json`.

## Graphs

```bash
python3 plot.py
```

Choose a phone, what data to look at and what to put on each axis; the graph redraws as you go.

| Data | What you can see |
| --- | --- |
| All training games | Hits and other results per game, with a rolling average |
| Training generations | Whether the settings search is still improving |
| One game: frame by frame | Ball, target and paddle positions over time |
| One game: landing predictions | How far off the predicted landing spot was |

**Open a CSV file** plots any other log. Zoom and pan with the toolbar under the graph. **Save graph** writes a PNG, PDF or SVG.

It needs Tkinter (with Homebrew Python, `brew install python-tk`).

## How it learns

- **Ball angle:** each Android game serves at its own angle, so it is measured during the game.
- **Reward:** log of the hit count, plus up to 1 point for catching near the middle of the paddle.
- **Settings search:** cross-entropy method on aim, deadband and paddle speed, 6 candidates playing 2 games each.
- **Prediction settings:** fitted to saved games by `tune.py`.
- **Landing correction:** ridge regression on all logged landings, used only if it cuts error by 5% on held-out games.
- **Unfair games:** if the picture froze near the end, the game is logged but replayed (up to twice).

Progress is saved after every game. iPhone and Android learn separately, in `runs/` and `runs_android/`. To start again from scratch, move that folder somewhere else.

## Storage

When `runs/` and `runs_android/` together pass 5 GB, training deletes `log.csv`, `miss.png` and `last.png` from old games, those with the fewest hits first, until the total is about 4.5 GB. The newest 20 and best 10 games keep their files. Nothing used for learning is deleted. Change `STORAGE_LIMIT` in `train.py` to alter the limit.

## Logs and troubleshooting

Each game gets its own folder:

| File | Contents |
| --- | --- |
| `log.csv` | Frame-by-frame tracking data |
| `bounces.csv` | Training data for the landing correction |
| `miss.png` | The frames leading up to the miss |
| `last.png` | The final frame (normally the score screen) |

`games.csv` has one line per training game. `learner.json` is the current learner, with past generations in `learner_history.jsonl`.

- Hits are counted from ball tracking, so compare `last.png` with the game's own score now and then.
- On iPhone, fast capture only sees the main display, so keep iPhone Mirroring there. If it fails, the program uses slower screenshots and prints the reason in the terminal.

## Files

| File | Purpose |
| --- | --- |
| `emojipong.py` | Tracking, prediction and the iPhone app |
| `train.py` | Training and progress reports |
| `tune.py` | Fits prediction settings from saved games |
| `android.py` | Android capture, touch and calibration |
| `fastcapture.py` | Fast screen capture on macOS |
| `plot.py` | Graphs of the recorded data |

## Disclaimer

For personal and educational use. Automating a game may break its rules or the platform's terms. Use it at your own risk. Not affiliated with Instagram, Meta or Apple.