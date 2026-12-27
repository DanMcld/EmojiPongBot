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

Note, on intel macs;
pip install "pyobjc-core==12.2.2" "pyobjc-framework-Cocoa==12.2.2" "pyobjc-framework-Quartz==12.2.2" "pyobjc-framework-CoreMedia==12.2.2" "pyobjc-framework-ScreenCaptureKit==12.2.2"
is usually also required, though not always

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

## Screen capture

`fastcapture.py` uses Apple's ScreenCaptureKit and captures from the main display, so keep iPhone Mirroring there. If fast capture fails, the program falls back to slower screenshots and prints the reason in the terminal.

## Troubleshooting

These files are written next to the script:

| File | Contents |
| --- | --- |
| `pong_debug.png` | The last frame, with detected objects outlined |
| `pong_miss.png` | The frames leading up to a miss |
| `pong_log.csv` | Frame-by-frame tracking data |

## Disclaimer

For personal and educational use. Automating a game may break its rules or the platform's terms. Use it at your own risk. Not affiliated with Instagram, Meta or Apple.
