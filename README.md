# Open Vision Games

Two camera-powered games controlled entirely by your body — no controllers, no keyboards. Built for live booth demos using OpenCV and MediaPipe.

---

## The Games

### 🍉 Fruit Ninja – Hand Tracking (Laptop 1)

Point your **index finger** and swipe to slice fruits. Open your **palm** to start.

- Pygame window with real fruit images, sounds, and particle effects
- One Euro adaptive filter for buttery-smooth tracking
- Difficulty progression, combos, score popups, screen shake

📂 [fruit-ninja/](fruit-ninja/) · [Full README](fruit-ninja/README.md)

### 🏃 Subway Surfer – Pose Control (Laptop 2)

**Lean**, **jump**, and **crouch** with your full body to control the character in Subway Surfers (browser).

- MediaPipe PoseLandmarker with skeleton overlay
- Professional dark-themed UI with live stats and direction indicators
- Sends arrow key presses to control any browser/desktop game

📂 [subway-surfer/](subway-surfer/) · [Full README](subway-surfer/README.md)

---

## ⚡ Quick setup (one click)

In the repo root:

| OS | Do this |
|---|---|
| **Windows** | double-click **`setup.bat`** |
| macOS / Linux | `chmod +x setup.sh && ./setup.sh` |

That one script will:

1. find Python (3.9+, 3.12 recommended) and check the version,
2. create a single shared virtual environment at `.venv/`,
3. install everything from the root **`requirements.txt`**,
4. run **`verify_env.py`** — versions, the MediaPipe Tasks API, both models and the webcam.

Then start a game with `fruit-ninja\run.bat` or `subway-surfer\run.bat`
(`./fruit-ninja/run.sh`, `./subway-surfer/run.sh` on macOS/Linux). Those
launchers pick the shared `.venv` automatically and fall back to system Python.

Everything is plain `pip` — no build tools, no compiler needed.

---

## 🚀 Complete Setup Guide (New Laptop)

Follow these steps **in order**. This assumes a fresh Windows laptop.

### Step 1 — Install Python

1. Go to [python.org/downloads](https://www.python.org/downloads/)
2. Download **Python 3.11** or **3.12** (avoid 3.13+ for best compatibility)
3. Run the installer — **CHECK** ✅ "Add Python to PATH" at the bottom
4. Click "Install Now"
5. Verify: open **Command Prompt** or **PowerShell** and type:
   ```
   python --version
   ```
   You should see something like `Python 3.11.9`

> ⚠️ If you see `Python was not found` or it opens the Microsoft Store, Python is not on PATH. Reinstall and check "Add to PATH", or manually add it.

### Step 2 — Get the Code

Copy the entire `open-vision-games` folder to the laptop, or clone:
```
git clone <your-repo-url>
cd open-vision-games
```

### Step 3 — Set Up Fruit Ninja (Laptop 1)

> The root `setup.bat` / `setup.sh` already installs both games into one shared
> `.venv`. Follow the manual steps below only if you want a **separate**
> environment just for this game.

```powershell
cd fruit-ninja

# Create virtual environment
python -m venv .venv

# Activate it
.venv\Scripts\activate

# Install dependencies (this may take 1-2 minutes)
pip install -r requirements.txt

# Test run
python fruit_ninja.py
```

The hand tracking model (`hand_landmarker.task`) downloads automatically on first run (~12 MB).

### Step 4 — Set Up Subway Surfer (Laptop 2)

> Same as above — the root `setup.bat` / `setup.sh` covers this game too.

```powershell
cd subway-surfer

# Create virtual environment
python -m venv .venv

# Activate it
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Test run
python subway_surfer.py
```

The pose model (`pose_landmarker.task`) downloads automatically on first run (~14 MB).

> Before running: open [Subway Surfers on Poki](https://poki.com/en/g/subway-surfers) in Chrome/Edge and make it fullscreen.

### Step 5 — Quick Launch on Demo Day

After the one-time setup above, just **double-click**:

| Game | File to double-click |
|---|---|
| Fruit Ninja | `fruit-ninja/run.bat` |
| Subway Surfer | `subway-surfer/run.bat` |

---

## 🔧 Troubleshooting

### Python / pip issues

| Problem | Fix |
|---|---|
| `python` opens Microsoft Store | Reinstall Python, check ✅ "Add to PATH". Or try `py` instead of `python` |
| `pip` not found | Try `python -m pip install -r requirements.txt` |
| `pip install` fails with red errors | You may need [Visual C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) — install "Desktop development with C++" workload |
| Permission denied during `pip install` | Run PowerShell as Administrator, or add `--user` flag |

### Camera issues

| Problem | Fix |
|---|---|
| "Could not open camera" | 1. Make sure webcam is plugged in. 2. Close any other app using the camera (Zoom, Teams, etc.). 3. Try unplugging and replugging USB camera |
| Camera permission denied | Windows → Settings → Privacy → Camera → make sure apps can access camera |
| Wrong camera selected (external vs built-in) | Edit the script: change `camera_id=0` to `camera_id=1` in the CameraThread constructor |
| Camera shows black/frozen | Close ALL apps, restart the laptop, try again |

### mediapipe issues

| Problem | Fix |
|---|---|
| `No module named 'mediapipe'` | Run `pip install -r requirements.txt` again. Make sure the venv is activated |
| Model download fails (no internet) | Download the model files manually (URLs are printed in the error message) and place them in the game folder |
| `DLL load failed` or numpy errors | Run `pip install --upgrade numpy opencv-python mediapipe` |

### Game-specific issues

| Problem | Fix |
|---|---|
| Fruit Ninja: hand not detected | Improve lighting. Keep hand 1-2 feet from camera. Use plain background |
| Fruit Ninja: cursor is jittery | The One Euro filter handles this — make sure lighting is decent |
| Subway Surfer: no key presses sent | Make sure the browser game window is focused/active. Try clicking on the game first, then join hands |
| Subway Surfer: `pyautogui.FailSafeException` | You moved the mouse to corner of screen. This is a safety feature. Just restart the script |
| Subway Surfer: jump/crouch not registering | Stand further back so full upper body is visible. Exaggerate movements |

### Performance issues

| Problem | Fix |
|---|---|
| Game is laggy / low FPS | Close other applications (especially Chrome tabs, Zoom). Plug in the laptop charger |
| pip install is very slow | Check internet connection. Try `pip install --no-cache-dir -r requirements.txt` |

---

## 🎪 Booth Demo Tips

### Hardware Checklist (per station)
- [ ] Laptop with webcam (or external USB camera)
- [ ] Charger plugged in (performance drops on battery)
- [ ] Python 3.11+ installed with PATH
- [ ] Game tested and working before the event

### Environment Setup
- **Lighting** — bright, even front lighting; no strong backlight or windows behind the player
- **Background** — plain wall behind the player if possible
- **Camera position** — Fruit Ninja: desk level, close to hand · Subway Surfer: eye level, 3-5 ft away
- **Screen** — set laptop display brightness to max for visibility

### During the Demo
- Fruit Ninja: if something breaks, just close and double-click `run.bat` again
- Subway Surfer: make sure the browser game is the active window before joining hands
- If camera stops working: close everything, unplug/replug camera, restart the script

---

## Project Structure

```
open-vision-games/
├── README.md                       ← this file
├── .gitignore
│
├── requirements.txt                ← all deps for both games
├── setup.bat                       ← Windows one-click setup
├── setup.sh                        ← macOS / Linux setup
├── verify_env.py                   ← versions + models + camera check
│
├── fruit-ninja/
│   ├── fruit_ninja.py              ← main game (Laptop 1)
│   ├── run.bat / run.sh            ← launchers
│   ├── requirements.txt            ← fruit-ninja only
│   ├── README.md
│   ├── hand_landmarker.task        ← AI model (auto-downloaded)
│   └── Fruit-Ninja-master/         ← image & sound assets
│       └── Fruit-Ninja-master/
│           ├── images/             ← fruit PNGs, backgrounds
│           └── sounds/             ← slice, boom, game-over MP3s
│
└── subway-surfer/
    ├── subway_surfer.py            ← main controller (Laptop 2)
    ├── run.bat / run.sh            ← launchers
    ├── requirements.txt            ← subway-surfer only
    ├── README.md
    └── pose_landmarker.task        ← AI model (auto-downloaded)
```

## Tech Stack

| | Fruit Ninja | Subway Surfer |
|---|---|---|
| Vision | MediaPipe HandLandmarker (Tasks API) | MediaPipe PoseLandmarker (Tasks API) |
| Display | Pygame | tkinter + OpenCV |
| Input | Direct game rendering | pyautogui key simulation |
| Camera | Threaded (zero-lag) | Threaded (zero-lag) |
| Smoothing | One Euro Filter | Raw pose landmarks |
| Python | 3.9+ | 3.9+ |
