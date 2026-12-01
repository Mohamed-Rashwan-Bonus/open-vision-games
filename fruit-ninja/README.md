# Fruit Ninja – Vision Control

Slice fruits with your **index finger** using webcam hand-tracking, powered by MediaPipe and Pygame.

## Features

- **Hand Tracking** – One Euro filtered, threaded camera, adaptive smoothing
- **Real Assets** – Fruit images, slice halves, sound effects
- **Gesture Controls** – Open palm to start, swipe to slice
- **Visual Polish** – Juice particles, score popups, screen shake, combo display
- **Difficulty Progression** – Levels 1-10 with faster/more fruit spawns
- **60 FPS** – Smooth gameplay with background camera capture

## What's tuned

The tracker and the throw arc have both been reworked; the knobs are all
grouped near the top of `fruit_ninja.py` and in the `PHASES` table.

| Knob | What it does |
|---|---|
| `GRAVITY` | Gravity, px/frame² at the 60 Hz tick (default `0.26`) |
| `SPAWN_Y_PAD` | How far below the bottom edge fruit starts |
| `CAPTURE_MODES` | Camera resolutions tried in order — `1280x720` first |
| `GHOST_FRAMES` | Frames the blade keeps coasting after the hand drops out |
| `PHASES[].apex_range` | **How high fruit flies** — the peak as a fraction of screen height measured from the top, so `0.0` touches the top edge. Smaller = higher toss. |

**Fruit arc.** The launch speed is no longer a hand-tuned `vy` range. Each
phase declares an `apex_range` and `vy_for_apex()` inverts
`rise = vy²/(2g)` to hit it, so raising or lowering the whole game's arc is a
one-number edit per phase. Current arcs:

| Phase | Apex (fraction of screen height) | Old tallest point |
|---|---|---|
| WARM UP | 0.40 – 0.60 | bottom quarter |
| GETTING GOOD | 0.30 – 0.52 | bottom quarter |
| HEATING UP | 0.24 – 0.46 | bottom third |
| ON FIRE | 0.16 – 0.40 | bottom third |
| BLAZING | 0.10 – 0.34 | middle |
| FRENZY! | 0.05 – 0.30 | near the top |

**Tracking.** The hand model now runs with `num_hands=2` and a continuity lock
so it stays on the hand it was already following instead of hopping between
both (which read as the blade teleporting). The outlier gate scales with the
measured frame interval, so a legitimately fast swipe is no longer damped just
because the detector is running at ~20 fps. When MediaPipe loses the hand for a
frame or two mid-swipe, the blade coasts on its last velocity for
`GHOST_FRAMES` instead of freezing and dropping the cut.

`python fruit_ninja.py --frames 120` runs exactly 120 frames and exits — handy
for a smoke test without sitting through a whole game.

## Controls

| Action | How To |
|---|---|
| Move cursor | Point your **index finger** |
| Slice fruit | **Swipe fast** through fruits |
| Start game | **Open palm** (5 fingers) or **SPACE** |
| Pause | **ESC** |
| Fullscreen | **F** |
| Quit | **ESC** from menu |

## Quick Start

From the repo root, run `setup.bat` (Windows) or `./setup.sh` — it creates the
shared `.venv` and installs everything. Then double-click `run.bat`.

Doing it by hand instead:

```bash
# 1. Create a virtual environment (one time)
python -m venv .venv

# 2. Activate it
.venv\Scripts\activate    # Windows
source .venv/bin/activate  # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python fruit_ninja.py
```

Or just double-click **`run.bat`** on Windows (`./run.sh` on macOS/Linux).

## Booth Setup

1. Position the webcam so the player's hand is clearly visible
2. Run `fruit_ninja.py` (or `run.bat`)
3. Player shows open palm (5 fingers) to start
4. Point index finger and swipe to slice!
5. Avoid the bombs!

## Tips

- **Good lighting** – face a light source, avoid backlight
- **Distance** – keep hand 1-2 feet from camera
- **Plain background** – helps detection accuracy
- **Swipe fast** – slow movement = aiming, fast = slicing

## Requirements

- Python 3.9+
- Webcam
- `opencv-python`, `mediapipe`, `pygame`, `numpy`
