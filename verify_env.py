"""
Environment check for open-vision-games.

Called at the end of setup.bat / setup.sh, and safe to run any time:

    python verify_env.py

Prints installed versions, confirms the MediaPipe Tasks API is present, and
probes the webcam. Exits non-zero if a hard requirement is missing.
Works on Windows, macOS, and Linux.
"""

import os
import sys

OK = "\u2713"
BAD = "\u2717"

# Keep the import noise down: pygame's banner and OpenCV's backend warnings
# are not useful in a setup log.
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def main():
    print("Python  :", sys.version.split()[0], "|", sys.executable)

    failures = []

    try:
        import cv2
        print("OpenCV  :", cv2.__version__)
        try:
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
        except Exception:                        # noqa: BLE001
            pass
    except Exception as e:                       # noqa: BLE001
        print("OpenCV  : %s MISSING (%s)" % (BAD, e))
        failures.append("opencv-python")

    try:
        import numpy as np
        print("NumPy   :", np.__version__)
    except Exception as e:                       # noqa: BLE001
        print("NumPy   : %s MISSING (%s)" % (BAD, e))
        failures.append("numpy")

    try:
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        has_tasks = (hasattr(vision, "HandLandmarker")
                     and hasattr(vision, "PoseLandmarker"))
        print("MediaPipe: %s  (Tasks API: %s)"
              % (mp.__version__, "yes" if has_tasks else "no"))
        if not has_tasks:
            failures.append("mediapipe Tasks API")
    except Exception as e:                       # noqa: BLE001
        print("MediaPipe: %s MISSING (%s)" % (BAD, e))
        failures.append("mediapipe")

    try:
        import pygame
        print("pygame  :", pygame.version.ver)
    except Exception as e:                       # noqa: BLE001
        print("pygame  : not installed (%s) — needed by fruit-ninja" % e)

    try:
        import pyautogui
        print("pyautogui:", pyautogui.__version__)
    except Exception as e:                       # noqa: BLE001
        print("pyautogui: not installed (%s) — needed by subway-surfer" % e)

    try:
        import PIL
        print("Pillow  :", PIL.__version__)
    except Exception as e:                       # noqa: BLE001
        print("Pillow  : not installed (%s) — needed by subway-surfer" % e)

    # MediaPipe models are downloaded on first run; report only.
    here = os.path.dirname(os.path.abspath(__file__))
    for label, rel in (("hand_landmarker.task",
                        os.path.join(here, "fruit-ninja")),
                       ("pose_landmarker.task",
                        os.path.join(here, "subway-surfer"))):
        exists = os.path.isfile(os.path.join(rel, label))
        print("%-19s %s" % (label + ":", OK if exists
                            else "not yet (auto-download on first run)"))

    # Camera probe — informational; a busy camera is not a setup failure.
    try:
        import cv2
        found = []
        for i in range(4):
            cap = cv2.VideoCapture(
                i, cv2.CAP_DSHOW if sys.platform == "win32" else 0)
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    found.append((i, frame.shape[1], frame.shape[0]))
            cap.release()
        if found:
            for idx, w, h in found:
                print("Camera %d: %s %dx%d" % (idx, OK, w, h))
        else:
            print("Camera  : %s none responded (close Zoom/Teams/Camera and "
                  "retry)" % BAD)
    except Exception as e:                       # noqa: BLE001
        print("Camera  : probe failed (%s)" % e)

    print()
    if failures:
        print("%s Missing: %s" % (BAD, ", ".join(failures)))
        print("  Fix: python -m pip install -r requirements.txt")
        return 1

    print("%s Environment looks good." % OK)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
