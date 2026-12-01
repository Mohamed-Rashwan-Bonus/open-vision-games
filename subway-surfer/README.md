# Subway Surfer – Pose Control

Control Subway Surfers (browser version) with your **full body** using webcam pose tracking, powered by MediaPipe PoseLandmarker.

## Features

- **Full-Body Pose Detection** – MediaPipe Tasks API, works with latest mediapipe
- **Threaded Camera** – zero-lag background capture with multi-backend fallback
- **Professional UI** – dark-themed tkinter panel with live stats, direction indicators, session tracking
- **Visual Feedback** – skeleton overlay, direction arrow flashes, progress ring on startup
- **Auto Model Download** – pose model downloaded on first run (~14 MB)

## Controls

| Action | How To |
|---|---|
| Start game | **Join both hands** together (hold ~3 sec) |
| Move left | **Lean your body left** |
| Move right | **Lean your body right** |
| Jump | **Jump up** (raise shoulders) |
| Slide | **Crouch down** (lower shoulders) |
| Resume | **Join hands** again |

## Quick Start

From the repo root, run `setup.bat` (Windows) or `./setup.sh` — it creates the
shared `.venv` and installs everything. Then double-click `run.bat`.

```bash
# Manual path, if you prefer a per-game environment
# 1. Create virtual environment (one time)
python -m venv .venv

# 2. Activate
.venv\Scripts\activate    # Windows
source .venv/bin/activate  # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Open Subway Surfers in browser (fullscreen)
# 5. Run the controller
python subway_surfer.py
```

Or double-click **`run.bat`** on Windows (`./run.sh` on macOS/Linux).

## Booth Setup

1. Open [Subway Surfers](https://poki.com/en/g/subway-surfers) in a browser, make it fullscreen
2. Run `subway_surfer.py` (or `run.bat`)
3. Position/resize the camera window so player can see both screens
4. Player joins hands → calibration → game starts
5. Player leans, jumps, crouches to control the character

## Tips

- **Stand 3-5 feet** from the camera so full upper body is visible
- **Good lighting** – even front light, avoid backlight
- **Resize the camera window** – drag corners to make it smaller alongside the game
- The controller sends arrow key presses – works with any game that uses arrow keys

## Requirements

- Python 3.9+
- Webcam
- `opencv-python`, `mediapipe`, `pyautogui`, `numpy`, `Pillow`
