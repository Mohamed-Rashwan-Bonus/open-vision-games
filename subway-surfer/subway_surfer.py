"""
Subway Surfer – Pose Control | Booth Edition
=============================================
Full-body pose tracking controller for Subway Surfers.
Uses MediaPipe Tasks API (PoseLandmarker) for modern compatibility.
Lean left/right · Jump · Crouch · Join hands to start
"""

import os
import sys
import cv2
import time
import math
import pyautogui
import numpy as np
import mediapipe as mp
import threading
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk, ImageDraw, ImageFont
from math import hypot
from typing import Tuple, Optional
from collections import deque
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ─── Model download ─────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "pose_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/"
    "pose_landmarker_full.task"
)

def ensure_model():
    """Download the pose model if it doesn't exist."""
    if os.path.exists(MODEL_PATH):
        return True
    print("  Downloading pose tracking model (~14 MB)...")
    try:
        import urllib.request
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("  ✓ Model downloaded")
        return True
    except Exception as e:
        print(f"  ✗ Could not download model: {e}")
        print(f"    Download manually from:\n    {MODEL_URL}")
        print(f"    Save to: {MODEL_PATH}")
        return False

# ─── Skeleton drawing data ──────────────────────────────────────────────────
# Core connections for drawing (upper body focused)
SKELETON_CONNECTIONS = [
    (11, 12),           # shoulders
    (11, 13), (13, 15), # left arm
    (12, 14), (14, 16), # right arm
    (11, 23), (12, 24), # torso sides
    (23, 24),           # hips
    (23, 25), (25, 27), # left leg
    (24, 26), (26, 28), # right leg
]

# Landmark indices
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_WRIST = 15
RIGHT_WRIST = 16


# ─── One Euro Filter (for pose smoothing) ───────────────────────────────────
class OneEuroFilter:
    """Adaptive low-pass: smooth when slow, responsive when fast."""

    def __init__(self, min_cutoff=1.5, beta=0.8, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0

    def reset(self, value=None):
        self.x_prev = value
        self.dx_prev = 0.0

    def _alpha(self, cutoff, dt):
        dt = max(dt, 1e-6)
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, dt):
        if self.x_prev is None:
            self.x_prev = x
            return x
        dx = (x - self.x_prev) / max(dt, 1e-6)
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


# ─── Threaded Camera ────────────────────────────────────────────────────────
class CameraThread:
    """Background camera capture for zero-lag frames.

    Fixes for OpenCV 4.13.0:
    - Resolution set BEFORE first read (avoids buffer corruption)
    - MJPG codec for better USB camera compatibility
    - try/except around cap.read() to survive transient errors
    - 640x480 (most universally supported resolution)
    """

    def __init__(self, camera_id=0):
        self.frame = None
        self.running = False
        self.lock = threading.Lock()
        self.cap = None

        backends = [
            (cv2.CAP_DSHOW, "DirectShow"),
            (cv2.CAP_MSMF, "Media Foundation"),
            (cv2.CAP_ANY, "Default"),
        ]
        for backend, name in backends:
            try:
                cap = cv2.VideoCapture(camera_id, backend)
                if not cap.isOpened():
                    cap.release()
                    continue

                # Set format & resolution BEFORE first read
                try:
                    cap.set(cv2.CAP_PROP_FOURCC,
                            cv2.VideoWriter_fourcc(*'MJPG'))
                except Exception:
                    pass
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                # Read a few warmup frames to stabilise pipeline
                ok = False
                for _ in range(5):
                    try:
                        ret, frame = cap.read()
                        if ret and frame is not None and frame.size > 0:
                            ok = True
                            break
                    except cv2.error:
                        pass
                    time.sleep(0.03)

                if ok:
                    print(f"  ✓ Camera opened with {name}")
                    self.cap = cap
                    break
                cap.release()
            except Exception:
                continue

    def start(self) -> bool:
        if not self.cap or not self.cap.isOpened():
            return False
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()
        for _ in range(40):
            if self.frame is not None:
                return True
            time.sleep(0.025)
        return False

    def _loop(self):
        fail_count = 0
        while self.running:
            try:
                ret, frame = self.cap.read()
                if ret and frame is not None and frame.size > 0:
                    frame = cv2.flip(frame, 1)
                    with self.lock:
                        self.frame = frame
                    fail_count = 0
                else:
                    fail_count += 1
                    if fail_count > 30:
                        time.sleep(0.01)
            except cv2.error:
                fail_count += 1
                if fail_count > 30:
                    time.sleep(0.01)
            except Exception:
                time.sleep(0.01)

    def get_frame(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.running = False
        time.sleep(0.15)
        if self.cap:
            self.cap.release()


# ─── Pose Analyser (Tasks API) — Smoothed + Hysteresis ──────────────────────
class PoseAnalyser:
    """Precise pose detection with smoothing and hysteresis.

    Improvements over basic analyser:
    - One Euro filter on all key landmark positions (kills jitter)
    - Ratio-based lean detection (shoulder midpoint vs hip midpoint)
    - Hysteresis zones to prevent flickering at boundaries
    - Adaptive calibration that slowly adjusts standing reference
    - Confirmation frames: a state must be held for N frames to trigger
    """

    HANDS_JOIN_DIST = 150
    CONFIRM_FRAMES = 2        # frames a new state must hold before accepted
    CALIBRATION_DRIFT = 0.005 # slow adaptation rate for standing reference

    def __init__(self):
        self.mid_y: Optional[float] = None    # smoothed standing ref (normalised)
        self.frame_id = 0
        self.last_ts = time.perf_counter()

        base_options = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH)
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = mp.tasks.vision.PoseLandmarker.create_from_options(
            options)

        # One Euro filters for key landmarks (normalised coords)
        # Shoulders
        self.f_ls_x = OneEuroFilter(min_cutoff=1.8, beta=1.0)
        self.f_ls_y = OneEuroFilter(min_cutoff=1.8, beta=1.0)
        self.f_rs_x = OneEuroFilter(min_cutoff=1.8, beta=1.0)
        self.f_rs_y = OneEuroFilter(min_cutoff=1.8, beta=1.0)
        # Hips
        self.f_lh_x = OneEuroFilter(min_cutoff=1.5, beta=0.6)
        self.f_lh_y = OneEuroFilter(min_cutoff=1.5, beta=0.6)
        self.f_rh_x = OneEuroFilter(min_cutoff=1.5, beta=0.6)
        self.f_rh_y = OneEuroFilter(min_cutoff=1.5, beta=0.6)
        # Wrists (for hand-join)
        self.f_lw_x = OneEuroFilter(min_cutoff=2.5, beta=1.5)
        self.f_lw_y = OneEuroFilter(min_cutoff=2.5, beta=1.5)
        self.f_rw_x = OneEuroFilter(min_cutoff=2.5, beta=1.5)
        self.f_rw_y = OneEuroFilter(min_cutoff=2.5, beta=1.5)

        # Smoothed landmark positions (normalised 0-1)
        self.s_ls = (0.0, 0.0)  # left shoulder
        self.s_rs = (0.0, 0.0)  # right shoulder
        self.s_lh = (0.0, 0.0)  # left hip
        self.s_rh = (0.0, 0.0)  # right hip
        self.s_lw = (0.0, 0.0)  # left wrist
        self.s_rw = (0.0, 0.0)  # right wrist

        # Hysteresis state
        self._h_state = 'Center'   # current confirmed horizontal state
        self._v_state = 'Standing' # current confirmed vertical state
        self._h_candidate = 'Center'
        self._v_candidate = 'Standing'
        self._h_confirm = 0
        self._v_confirm = 0

        # Lean thresholds (normalised). Hysteresis = different enter/exit
        self.lean_enter = 0.06     # ratio offset to enter Left/Right
        self.lean_exit  = 0.03     # ratio offset to return to Center

        # Vertical thresholds (normalised y offset from calibration)
        self.jump_enter  = -0.025   # shoulder y must be this far above ref
        self.jump_exit   = -0.012
        self.crouch_enter =  0.07    # shoulder y must be this far below ref
        self.crouch_exit  =  0.04

    def detect(self, frame):
        """Run pose detection and smooth landmarks. Returns raw landmarks."""
        self.frame_id += 1
        now = time.perf_counter()
        dt = max(now - self.last_ts, 1 / 120)
        self.last_ts = now

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int(self.frame_id * 33.33)
        result = self.detector.detect_for_video(mp_img, ts_ms)

        if result.pose_landmarks and len(result.pose_landmarks) > 0:
            lm = result.pose_landmarks[0]
            # Smooth key landmarks
            self.s_ls = (self.f_ls_x(lm[LEFT_SHOULDER].x, dt),
                         self.f_ls_y(lm[LEFT_SHOULDER].y, dt))
            self.s_rs = (self.f_rs_x(lm[RIGHT_SHOULDER].x, dt),
                         self.f_rs_y(lm[RIGHT_SHOULDER].y, dt))
            self.s_lh = (self.f_lh_x(lm[23].x, dt),
                         self.f_lh_y(lm[23].y, dt))
            self.s_rh = (self.f_rh_x(lm[24].x, dt),
                         self.f_rh_y(lm[24].y, dt))
            self.s_lw = (self.f_lw_x(lm[LEFT_WRIST].x, dt),
                         self.f_lw_y(lm[LEFT_WRIST].y, dt))
            self.s_rw = (self.f_rw_x(lm[RIGHT_WRIST].x, dt),
                         self.f_rw_y(lm[RIGHT_WRIST].y, dt))
            return lm
        return None

    def calibrate(self, landmarks, h):
        """Set the standing shoulder reference from smoothed positions."""
        try:
            self.mid_y = (self.s_ls[1] + self.s_rs[1]) / 2.0
            return True
        except Exception:
            return False

    def hands_joined(self, landmarks, w, h) -> Tuple[bool, int]:
        """Return (joined?, distance) using smoothed wrist positions."""
        try:
            dx = (self.s_lw[0] - self.s_rw[0]) * w
            dy = (self.s_lw[1] - self.s_rw[1]) * h
            dist = int(hypot(dx, dy))
            return dist < self.HANDS_JOIN_DIST, dist
        except Exception:
            return False, 999

    def horizontal(self, landmarks, w) -> str:
        """Ratio-based lean detection with hysteresis.

        Computes shoulder midpoint vs hip midpoint (normalised).  This
        measures actual body lean instead of absolute screen position,
        so it works regardless of where the player stands."""
        try:
            shoulder_cx = (self.s_ls[0] + self.s_rs[0]) / 2.0
            hip_cx = (self.s_lh[0] + self.s_rh[0]) / 2.0
            offset = shoulder_cx - hip_cx  # positive = leaning right on screen

            raw = 'Center'
            if self._h_state == 'Center':
                if offset < -self.lean_enter:
                    raw = 'Left'
                elif offset > self.lean_enter:
                    raw = 'Right'
            elif self._h_state == 'Left':
                if offset > -self.lean_exit:
                    raw = 'Center'
                else:
                    raw = 'Left'
            elif self._h_state == 'Right':
                if offset < self.lean_exit:
                    raw = 'Center'
                else:
                    raw = 'Right'

            # Confirmation frames
            if raw == self._h_candidate:
                self._h_confirm += 1
            else:
                self._h_candidate = raw
                self._h_confirm = 1

            if self._h_confirm >= self.CONFIRM_FRAMES:
                self._h_state = raw

            return self._h_state
        except Exception:
            return 'Center'

    def vertical(self, landmarks, h) -> str:
        """Smoothed vertical detection with hysteresis and adaptive calibration.

        Uses normalised shoulder midpoint Y relative to calibration reference.
        Slowly drifts the reference toward current position when standing
        (adaptive calibration) so the player doesn't have to stay perfectly
        still."""
        if self.mid_y is None:
            return 'Standing'
        try:
            shoulder_my = (self.s_ls[1] + self.s_rs[1]) / 2.0
            offset = shoulder_my - self.mid_y  # negative = up, positive = down

            raw = 'Standing'
            if self._v_state == 'Standing':
                if offset < self.jump_enter:
                    raw = 'Jumping'
                elif offset > self.crouch_enter:
                    raw = 'Crouching'
                else:
                    # Adaptive calibration: slowly drift ref toward current
                    self.mid_y += (shoulder_my - self.mid_y) * self.CALIBRATION_DRIFT
            elif self._v_state == 'Jumping':
                if offset > self.jump_exit:
                    raw = 'Standing'
                else:
                    raw = 'Jumping'
            elif self._v_state == 'Crouching':
                if offset < self.crouch_exit:
                    raw = 'Standing'
                else:
                    raw = 'Crouching'

            # Confirmation frames
            if raw == self._v_candidate:
                self._v_confirm += 1
            else:
                self._v_candidate = raw
                self._v_confirm = 1

            if self._v_confirm >= self.CONFIRM_FRAMES:
                self._v_state = raw

            return self._v_state
        except Exception:
            return 'Standing'

    def close(self):
        self.detector.close()


# ─── Overlay Renderer ───────────────────────────────────────────────────────
class Overlay:
    """Professional HUD elements drawn on the camera feed."""

    GREEN  = (0, 255, 65)
    CYAN   = (0, 255, 255)
    ORANGE = (0, 170, 255)
    WHITE  = (255, 255, 255)
    BLACK  = (0, 0, 0)
    RED    = (80, 80, 255)
    MAGENTA = (255, 0, 255)
    BLUE   = (255, 180, 0)
    DARK   = (30, 30, 30)

    @staticmethod
    def draw_skeleton(frame, landmarks, w, h):
        """Draw clean skeleton overlay."""
        points = {}
        for idx in range(33):
            try:
                lm = landmarks[idx]
                if lm.visibility and lm.visibility < 0.4:
                    continue
                px = int(lm.x * w)
                py = int(lm.y * h)
                points[idx] = (px, py)
            except (IndexError, AttributeError):
                continue

        # Draw connections
        for (a, b) in SKELETON_CONNECTIONS:
            if a in points and b in points:
                cv2.line(frame, points[a], points[b], (49, 125, 237), 3)

        # Draw joints
        for idx, pt in points.items():
            cv2.circle(frame, pt, 5, Overlay.WHITE, -1)
            cv2.circle(frame, pt, 6, (49, 125, 237), 1)

    @staticmethod
    def corners(frame):
        h, w = frame.shape[:2]
        sz = max(20, min(50, w // 16))
        col = Overlay.GREEN
        for (x0, y0, dx, dy) in [
            (10, 10, sz, sz),
            (w - 10, 10, -sz, sz),
            (10, h - 10, sz, -sz),
            (w - 10, h - 10, -sz, -sz),
        ]:
            cv2.line(frame, (x0, y0), (x0 + dx, y0), col, 2)
            cv2.line(frame, (x0, y0), (x0, y0 + dy), col, 2)

    @staticmethod
    def center_guide(frame):
        """Draw center line with zone labels."""
        h, w = frame.shape[:2]
        cx = w // 2
        # Dashed center line
        for y in range(0, h, 12):
            cv2.line(frame, (cx, y), (cx, min(y + 6, h)), (80, 80, 80), 1)
        # Zone labels
        cv2.putText(frame, "LEFT", (cx // 2 - 25, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)
        cv2.putText(frame, "RIGHT", (cx + cx // 2 - 30, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)

    @staticmethod
    def scan_line(frame):
        h, w = frame.shape[:2]
        y = int((time.time() * 100) % h)
        overlay = frame.copy()
        cv2.line(overlay, (0, y), (w, y), Overlay.CYAN, 1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    @staticmethod
    def direction_arrow(frame, direction: str):
        """Draw a large semi-transparent directional arrow flash."""
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        sz = max(60, min(120, w // 6))
        overlay = frame.copy()

        arrow_data = {
            'Left': {
                'pts': np.array([
                    [cx - sz, cy], [cx - sz // 3, cy - sz // 2],
                    [cx - sz // 3, cy - sz // 4], [cx + sz // 3, cy - sz // 4],
                    [cx + sz // 3, cy + sz // 4], [cx - sz // 3, cy + sz // 4],
                    [cx - sz // 3, cy + sz // 2],
                ], np.int32),
                'color': (255, 160, 0),
            },
            'Right': {
                'pts': np.array([
                    [cx + sz, cy], [cx + sz // 3, cy - sz // 2],
                    [cx + sz // 3, cy - sz // 4], [cx - sz // 3, cy - sz // 4],
                    [cx - sz // 3, cy + sz // 4], [cx + sz // 3, cy + sz // 4],
                    [cx + sz // 3, cy + sz // 2],
                ], np.int32),
                'color': (0, 180, 255),
            },
            'Jump': {
                'pts': np.array([
                    [cx, cy - sz], [cx - sz // 2, cy - sz // 3],
                    [cx - sz // 4, cy - sz // 3], [cx - sz // 4, cy + sz // 3],
                    [cx + sz // 4, cy + sz // 3], [cx + sz // 4, cy - sz // 3],
                    [cx + sz // 2, cy - sz // 3],
                ], np.int32),
                'color': (0, 255, 255),
            },
            'Crouch': {
                'pts': np.array([
                    [cx, cy + sz], [cx - sz // 2, cy + sz // 3],
                    [cx - sz // 4, cy + sz // 3], [cx - sz // 4, cy - sz // 3],
                    [cx + sz // 4, cy - sz // 3], [cx + sz // 4, cy + sz // 3],
                    [cx + sz // 2, cy + sz // 3],
                ], np.int32),
                'color': (255, 0, 255),
            },
        }

        if direction in arrow_data:
            d = arrow_data[direction]
            cv2.fillPoly(overlay, [d['pts']], d['color'])
            cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
            cv2.polylines(frame, [d['pts']], True, Overlay.WHITE, 2)

    @staticmethod
    def progress_ring(frame, cx, cy, radius, progress, color, thickness=4):
        """Draw a circular progress ring."""
        angle = int(360 * progress)
        cv2.ellipse(frame, (cx, cy), (radius, radius), -90, 0, 360,
                    (40, 40, 40), thickness)
        if angle > 0:
            cv2.ellipse(frame, (cx, cy), (radius, radius), -90, 0, angle,
                        color, thickness + 2)

    @staticmethod
    def status_pill(frame, text, pos, color, bg=(20, 20, 20)):
        """Draw a rounded-rect status badge."""
        x, y = pos
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        (tw, th), baseline = cv2.getTextSize(text, font, scale, 2)
        pad_x, pad_y = 14, 8
        w = tw + pad_x * 2
        h = th + pad_y * 2

        # Background pill
        cv2.rectangle(frame, (x, y), (x + w, y + h), bg, -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # Accent bar on left
        cv2.rectangle(frame, (x, y), (x + 4, y + h), color, -1)

        # Text
        cv2.putText(frame, text, (x + pad_x, y + th + pad_y - 2),
                    font, scale, color, 2)
        return w, h


# ─── Main Controller ────────────────────────────────────────────────────────
class SubwaySurferController:
    """Full-body pose controller for Subway Surfers – booth ready."""

    COLORS = {
        'bg': '#0d1117',
        'surface': '#161b22',
        'border': '#30363d',
        'text': '#c9d1d9',
        'text_dim': '#8b949e',
        'green': '#3fb950',
        'yellow': '#d29922',
        'red': '#f85149',
        'blue': '#58a6ff',
        'purple': '#bc8cff',
        'cyan': '#39d353',
        'accent': '#1f6feb',
    }

    def __init__(self):
        # Camera and model are loaded in parallel during run()
        self.cam = None
        self.pose = None
        self.game_started = False
        self.join_counter = 0
        self.JOIN_TARGET = 30
        self.x_idx = 1
        self.y_idx = 1
        self.last_h_move = 0.0
        self.last_v_move = 0.0
        self.cooldown = 0.45
        self.move_count = 0
        self.start_time = 0.0
        self.session_moves = {'left': 0, 'right': 0, 'jump': 0, 'crouch': 0}

        # Arrow flash
        self.flash_dir = ""
        self.flash_until = 0.0

        # FPS
        self.fps = 0
        self._fcount = 0
        self._flast = time.time()

        # Move history for activity bar
        self.move_history: deque = deque(maxlen=40)

        self._build_ui()

    # ─── Professional UI ─────────────────────────────────────────────────
    def _build_ui(self):
        C = self.COLORS
        self.root = tk.Tk()
        self.root.title("Subway Surfer – Pose Control")
        self.root.geometry("960x740")
        self.root.configure(bg=C['bg'])
        self.root.resizable(True, True)
        self.root.minsize(640, 480)

        # ── Top bar ──
        top = tk.Frame(self.root, bg=C['surface'], height=48)
        top.pack(fill='x', side='top')
        top.pack_propagate(False)

        tk.Label(
            top, text="  SUBWAY SURFER", bg=C['surface'],
            fg=C['green'], font=('Segoe UI Semibold', 13),
        ).pack(side='left', padx=8, pady=8)

        tk.Label(
            top, text="POSE CONTROL", bg=C['surface'],
            fg=C['text_dim'], font=('Segoe UI', 10),
        ).pack(side='left', padx=2, pady=8)

        self.fps_lbl = tk.Label(
            top, text="-- FPS", bg=C['surface'],
            fg=C['text_dim'], font=('Consolas', 10),
        )
        self.fps_lbl.pack(side='right', padx=12, pady=8)

        self.status_dot = tk.Label(
            top, text="●", bg=C['surface'],
            fg=C['yellow'], font=('Segoe UI', 14),
        )
        self.status_dot.pack(side='right', padx=4)

        # Divider
        tk.Frame(self.root, bg=C['border'], height=1).pack(fill='x')

        # ── Main content: camera + side panel ──
        content = tk.Frame(self.root, bg=C['bg'])
        content.pack(fill='both', expand=True)

        # Camera
        self.cam_lbl = tk.Label(content, bg='black')
        self.cam_lbl.pack(side='left', fill='both', expand=True,
                          padx=(6, 3), pady=6)

        # Side panel
        side = tk.Frame(content, bg=C['surface'], width=220)
        side.pack(side='right', fill='y', padx=(3, 6), pady=6)
        side.pack_propagate(False)

        # Status section
        self._side_header(side, "STATUS")
        self.game_status_lbl = tk.Label(
            side, text="STANDBY", bg=C['surface'],
            fg=C['yellow'], font=('Consolas', 14, 'bold'),
        )
        self.game_status_lbl.pack(pady=(2, 8))

        self.pose_status_lbl = tk.Label(
            side, text="No pose detected", bg=C['surface'],
            fg=C['text_dim'], font=('Segoe UI', 9),
        )
        self.pose_status_lbl.pack(pady=(0, 6))

        # Divider
        tk.Frame(side, bg=C['border'], height=1).pack(fill='x', padx=12, pady=4)

        # Direction section
        self._side_header(side, "DIRECTION")

        dir_frame = tk.Frame(side, bg=C['surface'])
        dir_frame.pack(pady=4)

        #    UP
        self.arrow_up = tk.Label(
            dir_frame, text="▲", bg=C['surface'],
            fg=C['border'], font=('Segoe UI', 20),
        )
        self.arrow_up.grid(row=0, column=1, padx=4, pady=1)

        # LEFT · CENTER · RIGHT
        self.arrow_left = tk.Label(
            dir_frame, text="◄", bg=C['surface'],
            fg=C['border'], font=('Segoe UI', 20),
        )
        self.arrow_left.grid(row=1, column=0, padx=4, pady=1)

        self.arrow_center = tk.Label(
            dir_frame, text="●", bg=C['surface'],
            fg=C['text_dim'], font=('Segoe UI', 14),
        )
        self.arrow_center.grid(row=1, column=1, padx=4, pady=1)

        self.arrow_right = tk.Label(
            dir_frame, text="►", bg=C['surface'],
            fg=C['border'], font=('Segoe UI', 20),
        )
        self.arrow_right.grid(row=1, column=2, padx=4, pady=1)

        #    DOWN
        self.arrow_down = tk.Label(
            dir_frame, text="▼", bg=C['surface'],
            fg=C['border'], font=('Segoe UI', 20),
        )
        self.arrow_down.grid(row=2, column=1, padx=4, pady=1)

        # Divider
        tk.Frame(side, bg=C['border'], height=1).pack(fill='x', padx=12, pady=4)

        # Stats section
        self._side_header(side, "SESSION STATS")

        stats_frame = tk.Frame(side, bg=C['surface'])
        stats_frame.pack(fill='x', padx=16, pady=4)

        self.stat_labels = {}
        for i, (key, label) in enumerate([
            ('moves', 'Total Moves'),
            ('time', 'Play Time'),
            ('left', '← Left'),
            ('right', 'Right →'),
            ('jump', '↑ Jumps'),
            ('crouch', '↓ Crouches'),
        ]):
            tk.Label(
                stats_frame, text=label, bg=C['surface'],
                fg=C['text_dim'], font=('Segoe UI', 9), anchor='w',
            ).grid(row=i, column=0, sticky='w', pady=1)
            lbl = tk.Label(
                stats_frame, text="0", bg=C['surface'],
                fg=C['text'], font=('Consolas', 9, 'bold'), anchor='e',
            )
            lbl.grid(row=i, column=1, sticky='e', padx=(12, 0), pady=1)
            self.stat_labels[key] = lbl

        stats_frame.columnconfigure(0, weight=1)
        stats_frame.columnconfigure(1, weight=0)

        # ── Bottom bar ──
        tk.Frame(self.root, bg=C['border'], height=1).pack(fill='x', side='bottom')

        bottom = tk.Frame(self.root, bg=C['surface'], height=36)
        bottom.pack(fill='x', side='bottom')
        bottom.pack_propagate(False)

        self.action_lbl = tk.Label(
            bottom, text="Join both hands to activate",
            bg=C['surface'], fg=C['text_dim'],
            font=('Segoe UI', 9),
        )
        self.action_lbl.pack(side='left', padx=12, pady=6)

        self.hint_lbl = tk.Label(
            bottom, text="Resize window · Drag to reposition",
            bg=C['surface'], fg=C['border'],
            font=('Segoe UI', 8),
        )
        self.hint_lbl.pack(side='right', padx=12, pady=6)

        self.running = True
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _side_header(self, parent, text):
        tk.Label(
            parent, text=text, bg=self.COLORS['surface'],
            fg=self.COLORS['text_dim'], font=('Segoe UI', 8),
            anchor='w',
        ).pack(fill='x', padx=16, pady=(10, 2))

    # ─── Direction indicator helpers ─────────────────────────────────────
    def _reset_arrows(self):
        C = self.COLORS
        self.arrow_up.configure(fg=C['border'])
        self.arrow_down.configure(fg=C['border'])
        self.arrow_left.configure(fg=C['border'])
        self.arrow_right.configure(fg=C['border'])

    def _highlight_arrow(self, direction):
        self._reset_arrows()
        C = self.COLORS
        mapping = {
            'Left':   (self.arrow_left,  C['blue']),
            'Right':  (self.arrow_right, C['purple']),
            'Jump':   (self.arrow_up,    C['cyan']),
            'Crouch': (self.arrow_down,  C['red']),
        }
        if direction in mapping:
            widget, color = mapping[direction]
            widget.configure(fg=color)

    # ─── Processing ──────────────────────────────────────────────────────
    def _process(self, frame):
        h, w = frame.shape[:2]
        now = time.time()
        landmarks = self.pose.detect(frame)
        C = self.COLORS

        # Always draw HUD
        Overlay.corners(frame)
        Overlay.scan_line(frame)

        action_text = "Show yourself to the camera"
        pose_detected = False

        if landmarks is not None:
            pose_detected = True
            Overlay.draw_skeleton(frame, landmarks, w, h)
            joined, dist = self.pose.hands_joined(landmarks, w, h)

            if not self.game_started:
                # ── Pre-game: waiting for hand join ──
                Overlay.center_guide(frame)

                if joined:
                    self.join_counter += 1
                    pct = min(1.0, self.join_counter / self.JOIN_TARGET)

                    # Progress ring at center
                    Overlay.progress_ring(frame, w // 2, h // 2, 60,
                                          pct, Overlay.GREEN, 5)
                    pct_text = f"{int(pct * 100)}%"
                    (tw, _), _ = cv2.getTextSize(
                        pct_text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
                    cv2.putText(frame, pct_text,
                                (w // 2 - tw // 2, h // 2 + 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                                Overlay.GREEN, 2)

                    action_text = f"Keep hands joined... {int(pct * 100)}%"
                    self.pose_status_lbl.configure(
                        text="Hands joined", fg=C['green'])

                    if self.join_counter >= self.JOIN_TARGET:
                        self.game_started = True
                        self.pose.calibrate(landmarks, h)
                        self.start_time = now
                        pyautogui.click(x=1300, y=800, button='left')
                        self.join_counter = 0
                        action_text = "GAME STARTED!"
                        logger.info("Game started")
                else:
                    self.join_counter = max(0, self.join_counter - 2)
                    Overlay.status_pill(frame, "JOIN HANDS TO START",
                                        (10, 10), Overlay.GREEN)
                    action_text = "Join both hands together"
                    self.pose_status_lbl.configure(
                        text="Waiting for hand join", fg=C['yellow'])
            else:
                # ── Active game controls ──
                Overlay.center_guide(frame)
                horiz = self.pose.horizontal(landmarks, w)
                vert = self.pose.vertical(landmarks, h)

                moved_dir = None

                # Horizontal movement
                if now - self.last_h_move >= self.cooldown:
                    if (horiz == 'Left' and self.x_idx != 0) or \
                       (horiz == 'Center' and self.x_idx == 2):
                        pyautogui.press('left')
                        self.x_idx -= 1
                        self.last_h_move = now
                        moved_dir = 'Left'
                        self.session_moves['left'] += 1
                    elif (horiz == 'Right' and self.x_idx != 2) or \
                         (horiz == 'Center' and self.x_idx == 0):
                        pyautogui.press('right')
                        self.x_idx += 1
                        self.last_h_move = now
                        moved_dir = 'Right'
                        self.session_moves['right'] += 1

                # Vertical movement
                if now - self.last_v_move >= self.cooldown:
                    if vert == 'Jumping' and self.y_idx == 1:
                        pyautogui.press('up')
                        self.y_idx = 2
                        self.last_v_move = now
                        moved_dir = 'Jump'
                        self.session_moves['jump'] += 1
                    elif vert == 'Crouching' and self.y_idx == 1:
                        pyautogui.press('down')
                        self.y_idx = 0
                        self.last_v_move = now
                        moved_dir = 'Crouch'
                        self.session_moves['crouch'] += 1
                    elif vert == 'Standing' and self.y_idx != 1:
                        self.y_idx = 1

                if moved_dir:
                    self.move_count += 1
                    self.flash_dir = moved_dir
                    self.flash_until = now + 0.35
                    self.move_history.append(moved_dir)
                    self._highlight_arrow(moved_dir)
                else:
                    if now > self.flash_until + 0.3:
                        self._reset_arrows()

                # Re-join to resume
                if joined:
                    self.join_counter += 1
                    if self.join_counter >= self.JOIN_TARGET:
                        pyautogui.press('space')
                        self.join_counter = 0
                        logger.info("Game resumed")
                else:
                    self.join_counter = 0

                # Position / posture indicators on camera feed
                pos_colors = {
                    'Left': (255, 160, 0), 'Center': (0, 255, 65),
                    'Right': (0, 180, 255),
                }
                Overlay.status_pill(frame, f"POS  {horiz.upper()}",
                                    (10, h - 45),
                                    pos_colors.get(horiz, Overlay.WHITE))

                vert_colors = {
                    'Jumping': (0, 255, 255), 'Standing': (0, 255, 65),
                    'Crouching': (255, 0, 255),
                }
                Overlay.status_pill(frame, f"POSE  {vert.upper()}",
                                    (w - 210, h - 45),
                                    vert_colors.get(vert, Overlay.WHITE))

                # Flash arrow overlay
                if now < self.flash_until:
                    Overlay.direction_arrow(frame, self.flash_dir)

                elapsed = int(now - self.start_time)
                action_text = f"Playing  ·  {self.move_count} moves  ·  {elapsed}s"

                self.pose_status_lbl.configure(
                    text=f"{horiz} · {vert}", fg=C['green'])

        else:
            self.join_counter = 0
            self.pose_status_lbl.configure(
                text="No pose detected", fg=C['red'])
            action_text = "Step into camera view"

        return frame, action_text, pose_detected

    # ─── Display ─────────────────────────────────────────────────────────
    def _show(self, frame):
        try:
            cw = self.cam_lbl.winfo_width()
            ch = self.cam_lbl.winfo_height()
            if cw > 10 and ch > 10:
                frame = cv2.resize(frame, (cw, ch))
            else:
                frame = cv2.resize(frame, (640, 480))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            photo = ImageTk.PhotoImage(img)
            self.cam_lbl.configure(image=photo)
            self.cam_lbl.image = photo
        except Exception:
            pass

    # ─── Main loop ───────────────────────────────────────────────────────
    def run(self):
        print()
        print("=" * 55)
        print("  SUBWAY SURFER – Pose Control | Booth Edition")
        print("=" * 55)
        print()

        # ── Parallel init: camera + model at the same time ───────────
        cam_ready = threading.Event()
        model_ready = threading.Event()
        init_errors = []

        def _init_camera():
            try:
                self.cam = CameraThread()
                if self.cam.cap and self.cam.start():
                    cam_ready.set()
                else:
                    init_errors.append("camera")
                    cam_ready.set()
            except Exception as e:
                init_errors.append("camera")
                cam_ready.set()

        def _init_model():
            try:
                self.pose = PoseAnalyser()
                model_ready.set()
            except Exception as e:
                init_errors.append("model")
                model_ready.set()

        print("  Loading camera + pose model (parallel)...")
        self.game_status_lbl.configure(text="LOADING", fg=self.COLORS['yellow'])
        self.action_lbl.configure(text="Starting camera and loading AI model...")
        self.root.update()

        t_cam = threading.Thread(target=_init_camera, daemon=True)
        t_model = threading.Thread(target=_init_model, daemon=True)
        t_cam.start()
        t_model.start()

        # Show progress while waiting (keeps UI responsive)
        dots = 0
        while not (cam_ready.is_set() and model_ready.is_set()):
            dots = (dots + 1) % 4
            status_parts = []
            status_parts.append("Camera ✓" if cam_ready.is_set() else "Camera" + "." * dots)
            status_parts.append("Model ✓" if model_ready.is_set() else "Model" + "." * dots)
            self.action_lbl.configure(text="  ".join(status_parts))
            try:
                self.root.update_idletasks()
                self.root.update()
            except tk.TclError:
                return
            time.sleep(0.15)

        t_cam.join(timeout=2)
        t_model.join(timeout=2)

        if "camera" in init_errors or self.cam is None:
            print("  ✗ Could not open camera!")
            print()
            print("  Troubleshooting:")
            print("    1. Make sure your webcam is connected")
            print("    2. Close any other apps using the camera")
            print("    3. Try unplugging and replugging USB camera")
            print("    4. Check Windows Camera privacy settings")
            self.action_lbl.configure(text="Camera failed — see terminal")
            self.game_status_lbl.configure(text="ERROR", fg=self.COLORS['red'])
            self.root.update()
            print()
            input("  Press Enter to exit...")
            return

        if "model" in init_errors or self.pose is None:
            print("  ✗ Could not load pose model!")
            self.action_lbl.configure(text="Model failed — see terminal")
            self.game_status_lbl.configure(text="ERROR", fg=self.COLORS['red'])
            self.root.update()
            print()
            input("  Press Enter to exit...")
            return

        print("  ✓ Camera + Model ready!")
        print()
        print("  CONTROLS:")
        print("    Join hands     → Start / Resume game")
        print("    Lean left      → Move left")
        print("    Lean right     → Move right")
        print("    Jump up        → Jump")
        print("    Crouch down    → Slide")
        print()
        print("  1. Open Subway Surfers in browser")
        print("  2. Position this window so you can see both")
        print("  3. Join your hands to start!")
        print()

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.05
        C = self.COLORS

        try:
            while self.running:
                frame = self.cam.get_frame()
                if frame is None:
                    time.sleep(0.01)
                    continue

                processed, action_text, pose_ok = self._process(frame)
                self._show(processed)

                # FPS
                self._fcount += 1
                if time.time() - self._flast >= 1.0:
                    self.fps = self._fcount
                    self._fcount = 0
                    self._flast = time.time()
                    self.fps_lbl.configure(text=f"{self.fps} FPS")

                # UI updates
                self.action_lbl.configure(text=action_text)

                if self.game_started:
                    self.game_status_lbl.configure(
                        text="LIVE", fg=C['green'])
                    self.status_dot.configure(fg=C['green'])

                    elapsed = int(time.time() - self.start_time)
                    mins, secs = divmod(elapsed, 60)
                    self.stat_labels['moves'].configure(
                        text=str(self.move_count))
                    self.stat_labels['time'].configure(
                        text=f"{mins}:{secs:02d}")
                    self.stat_labels['left'].configure(
                        text=str(self.session_moves['left']))
                    self.stat_labels['right'].configure(
                        text=str(self.session_moves['right']))
                    self.stat_labels['jump'].configure(
                        text=str(self.session_moves['jump']))
                    self.stat_labels['crouch'].configure(
                        text=str(self.session_moves['crouch']))
                else:
                    self.game_status_lbl.configure(
                        text="STANDBY", fg=C['yellow'])
                    self.status_dot.configure(
                        fg=C['green'] if pose_ok else C['yellow'])

                self.root.update_idletasks()
                self.root.update()
                time.sleep(0.008)

        except tk.TclError:
            pass
        except Exception as e:
            logger.error(f"Error: {e}")
        finally:
            if self.cam:
                self.cam.stop()
            if self.pose:
                self.pose.close()
            cv2.destroyAllWindows()

    def _on_close(self):
        self.running = False
        try:
            if self.cam:
                self.cam.stop()
            if self.pose:
                self.pose.close()
            self.root.quit()
            self.root.destroy()
        except Exception:
            pass


# ─── Entry ───────────────────────────────────────────────────────────────────
def main():
    if not ensure_model():
        input("  Press Enter to exit...")
        return
    try:
        ctrl = SubwaySurferController()
        ctrl.run()
    except KeyboardInterrupt:
        print("\n  Stopped by user.")
    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("  Goodbye!")


if __name__ == "__main__":
    main()
