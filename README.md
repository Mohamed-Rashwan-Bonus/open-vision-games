# Open Vision Games

Two games you control with your body using only a webcam — no keyboard, no controller. Built with OpenCV and MediaPipe for live demos.

| Game | How you play | Built with |
| --- | --- | --- |
| **[Fruit Ninja](fruit-ninja/README.md)** | Point your index finger and swipe to slice fruit. Open your palm to start. | MediaPipe HandLandmarker, Pygame, OpenCV |
| **[Subway Surfers](subway-surfer/README.md)** | Lean, jump, and crouch in front of the camera to control the game. | MediaPipe PoseLandmarker, OpenCV, pyautogui, tkinter |

## Requirements

- Python 3.9+ (3.11 or 3.12 works best)
- A webcam
- Windows, macOS, or Linux

## Quick Start

**Windows:** double-click `setup.bat`.
**macOS / Linux:** run `chmod +x setup.sh && ./setup.sh`.

The setup script creates one shared virtual environment (`.venv`), installs all dependencies, and runs `verify_env.py` to check versions, models, and the camera.

Then start a game:

| Game | Windows | macOS / Linux |
| --- | --- | --- |
| Fruit Ninja | double-click `fruit-ninja\run.bat` | `./fruit-ninja/run.sh` |
| Subway Surfers | double-click `subway-surfer\run.bat` | `./subway-surfer/run.sh` |

- The AI models (`hand_landmarker.task`, `pose_landmarker.task`) download automatically on the first run.
- For Subway Surfers, open the browser game in Chrome or Edge in fullscreen before you start.

## Demo Tips

- Use bright, even lighting and a plain background.
- **Fruit Ninja:** put the camera at desk level and keep your hand 1–2 feet away.
- **Subway Surfers:** put the camera at eye level and stand 3–5 feet back so your whole upper body is visible.
- Click the game window first so it receives the keyboard input.

Full setup steps, troubleshooting, and the booth checklist are in [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md).

## Project Structure

```text
open-vision-games/
├── setup.bat / setup.sh      one-time setup for both games
├── verify_env.py             checks Python, packages, models, and camera
├── requirements.txt          shared dependencies
├── fruit-ninja/              hand tracking game (Pygame)
│   ├── fruit_ninja.py
│   ├── run.bat / run.sh
│   └── Fruit-Ninja-master/   fruit images and sounds
└── subway-surfer/            pose control game (tkinter UI)
    ├── subway_surfer.py
    └── run.bat / run.sh
```

## Tech Stack

| Part | Fruit Ninja | Subway Surfers |
| --- | --- | --- |
| Vision | MediaPipe HandLandmarker | MediaPipe PoseLandmarker |
| Display | Pygame | tkinter + OpenCV |
| Input | Camera only | Camera + simulated key presses |

## License

MIT — see [LICENSE](LICENSE).
