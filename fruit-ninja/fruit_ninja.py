"""
Fruit Ninja – Vision Control | Booth Edition
=============================================
Ultra-smooth hand-tracking fruit slicing.  Wave-based difficulty that
starts easy and ramps up to FRENZY mode.

Tracking: Wrist-anchored · Adaptive One Euro · Predictive velocity
Gameplay: 6 named phases · Frenzy bursts · Combos · Peak bonus
"""

import pygame
import cv2
import numpy as np
import random
import math
import os
import sys
import threading
from collections import deque
from enum import Enum
from typing import List, Tuple, Optional
import time

# ─── Paths ───────────────────────────────────────────────────────────────────
ASSETS_PATH = os.path.join(os.path.dirname(__file__),
                           "Fruit-Ninja-master", "Fruit-Ninja-master")
IMAGES_PATH = os.path.join(ASSETS_PATH, "images")
SOUNDS_PATH = os.path.join(ASSETS_PATH, "sounds")

# ─── Physics ────────────────────────────────────────────────────────────────
# Velocities below are per-frame at the 60 Hz tick, matching the original code.
GRAVITY = 0.26        # px / frame²
SPAWN_Y_PAD = 40      # fruit starts this far below the bottom edge

# ─── Camera capture ─────────────────────────────────────────────────────────
# Tried in order; the first mode the webcam really delivers wins.
# 640x480 was the old fixed value -- 1280x720 gives markedly better landmark
# precision (the detector sees ~4x the pixels per hand) at almost no extra
# cost, because the hand model resizes its input internally anyway.
CAPTURE_MODES = [(1280, 720), (960, 540), (640, 480)]

# Frames the blade "coasts" on its last velocity after the hand disappears.
# MediaPipe drops the hand for a frame or two during fast swipes; without this
# the cursor freezes mid-cut and the slice is lost.
GHOST_FRAMES = 4


# ─── Game States ─────────────────────────────────────────────────────────────
class GameState(Enum):
    MENU = 0
    COUNTDOWN = 1
    PLAYING = 2
    PAUSED = 3
    GAME_OVER = 4


# ═══════════════════════════════════════════════════════════════════════════
#  TRACKING  –  Wrist-anchored, adaptive One Euro, predictive velocity
# ═══════════════════════════════════════════════════════════════════════════

class OneEuroFilter:
    """Adaptive low-pass: smooth when slow, responsive when fast.

    Tuning notes for hand tracking:
      min_cutoff  – higher = less lag at rest (2.5 is snappy)
      beta        – higher = more speed adaptation (1.8 follows fast swipes)
      d_cutoff    – derivative smoothing (1.0 is fine)
    """

    def __init__(self, min_cutoff=2.5, beta=1.8, d_cutoff=1.0):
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


class CameraThread:
    """Zero-lag background camera capture."""

    def __init__(self, camera_id=0):
        self.frame = None
        self.running = False
        self.thread = None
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

                # Configure BEFORE first read for better OpenCV/driver stability
                try:
                    cap.set(cv2.CAP_PROP_FOURCC,
                            cv2.VideoWriter_fourcc(*'MJPG'))
                except Exception:
                    pass
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                # Resolution ladder: ask for the sharpest mode the webcam can
                # actually deliver and keep the first one that gives us a
                # frame.  More pixels in = tighter landmark estimates, which
                # is what makes the tracker feel "stronger".
                ret, frame = False, None
                got = None
                for want_w, want_h in CAPTURE_MODES:
                    try:
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, want_w)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, want_h)
                    except Exception:
                        pass

                    start = time.time()
                    ret, frame = False, None
                    while time.time() - start < 1.5:
                        try:
                            ret, frame = cap.read()
                        except cv2.error:
                            ret, frame = False, None
                        if ret and frame is not None and frame.size > 0:
                            break
                        time.sleep(0.05)

                    if ret and frame is not None and frame.size > 0:
                        got = (frame.shape[1], frame.shape[0])
                        break

                if got is not None:
                    print(f"  ✓ Camera opened with {name} "
                          f"({got[0]}x{got[1]})")
                    self.cap = cap
                    self.size = got
                    break
                cap.release()
            except Exception:
                continue

        if self.cap is None:
            print("  ✗ Could not open any camera backend")
            return

    def start(self) -> bool:
        if self.cap is None or not self.cap.isOpened():
            return False
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        for _ in range(60):
            if self.frame is not None:
                return True
            time.sleep(0.05)
        return False

    def _loop(self):
        while self.running:
            try:
                ret, frame = self.cap.read()
                if ret and frame is not None and frame.size > 0:
                    frame = cv2.flip(frame, 1)
                    with self.lock:
                        self.frame = frame
            except cv2.error:
                time.sleep(0.005)
            except Exception:
                time.sleep(0.005)

    def get_frame(self) -> Optional[np.ndarray]:
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1)
        if self.cap:
            self.cap.release()


class UltraTracker:
    """Wrist-anchored hand tracker with adaptive smoothing pipeline.

    Pipeline per frame:
      1. Read index-finger tip/dip/pip as weighted blend
      2. Compute offset relative to WRIST (anchor stabilisation)
      3. Outlier gate – sigmoid-clamp sudden jumps instead of hard cut
      4. One Euro adaptive filter (tuned: mc=2.5, β=1.8)
      5. Micro-deadzone to kill sub-pixel jitter at rest
      6. Velocity from filtered position (smooth, no spikes)
    """

    def __init__(self, screen_w, screen_h):
        import mediapipe as mp
        self.mp = mp
        self.screen_w = screen_w
        self.screen_h = screen_h

        model_path = os.path.join(os.path.dirname(__file__),
                                  "hand_landmarker.task")
        if not os.path.exists(model_path):
            import urllib.request
            print("  Downloading hand tracking model...")
            url = ("https://storage.googleapis.com/mediapipe-models/"
                   "hand_landmarker/hand_landmarker/float16/latest/"
                   "hand_landmarker.task")
            urllib.request.urlretrieve(url, model_path)

        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            # Two hands: whatever hand the player throws at the camera is
            # tracked, and if one drops out mid-swipe the other keeps the
            # blade alive instead of freezing the game.
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.6,
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(
            options)
        self.camera = CameraThread()

        # Continuity lock: the wrist we were following last frame, so the
        # tracker sticks to one hand instead of hopping between the two.
        self.prev_wrist = None

        # Position state
        self.x = float(screen_w // 2)
        self.y = float(screen_h // 2)
        self.prev_raw_x = self.x
        self.prev_raw_y = self.y

        # Filtered output position (for velocity calc)
        self.out_x = self.x
        self.out_y = self.y

        # One Euro filters – tuned for lower-lag precision
        self.filter_x = OneEuroFilter(min_cutoff=3.2, beta=2.4)
        self.filter_y = OneEuroFilter(min_cutoff=3.2, beta=2.4)

        # Wrist anchor (smoothed separately)
        self.wrist_x = 0.5
        self.wrist_y = 0.5
        self.wrist_filter_x = OneEuroFilter(min_cutoff=1.5, beta=0.5)
        self.wrist_filter_y = OneEuroFilter(min_cutoff=1.5, beta=0.5)

        # Outlier gate
        self.max_jump_px = 180       # anything beyond this per frame = suspect
        self.gate_softness = 0.008   # sigmoid steepness

        # Deadzone
        self.deadzone_px = 2.5

        # State
        self.raw_history: deque = deque(maxlen=3)
        self.was_visible = False
        self.loss_frames = 0
        self.last_ts = time.perf_counter()

        self.trail: deque = deque(maxlen=30)
        self.fingers_up = 0
        self.palm_frames = 0
        self.hand_visible = False
        self.frame_id = 0
        self.vx = 0.0
        self.vy = 0.0

        # Adaptive control area (feels closer to 1:1 hand movement)
        self.map_ready = False
        self.map_min_x = 0.20
        self.map_max_x = 0.80
        self.map_min_y = 0.15
        self.map_max_y = 0.85
        self.map_margin = 0.02
        self.map_expand_rate = 0.08
        self.map_relax_rate = 0.003
        self.raw_blend = 0.35  # mix some raw into filtered to reduce "air" feel

    def start(self) -> bool:
        return self.camera.start()

    def stop(self):
        self.camera.stop()
        self.detector.close()

    # ── sigmoid gate: smoothly attenuates outlier jumps ──────────────────
    @staticmethod
    def _sigmoid_gate(delta, threshold, softness):
        """Returns a 0-1 multiplier: ~1 if |delta| < threshold, fades to
        ~0.15 for extreme jumps.  Much better than a hard clamp."""
        x = abs(delta) - threshold
        if x <= 0:
            return 1.0
        gate = 1.0 / (1.0 + math.exp(x * softness * 20))
        return max(gate, 0.15)   # never fully zero – keep tracking

    def _adaptive_map(self, nx, ny):
        """Map normalized landmark coords into an adaptive control area.

        Expands quickly when user reaches farther positions, relaxes slowly
        when centered. This gives full-screen reach with 1:1-like movement.
        """
        if not self.map_ready:
            self.map_min_x = max(0.0, nx - 0.18)
            self.map_max_x = min(1.0, nx + 0.18)
            self.map_min_y = max(0.0, ny - 0.22)
            self.map_max_y = min(1.0, ny + 0.22)
            self.map_ready = True

        # Expand quickly when reaching new extremes
        self.map_min_x = min(self.map_min_x, nx - self.map_margin)
        self.map_max_x = max(self.map_max_x, nx + self.map_margin)
        self.map_min_y = min(self.map_min_y, ny - self.map_margin)
        self.map_max_y = max(self.map_max_y, ny + self.map_margin)

        # Clamp valid range
        self.map_min_x = max(0.0, self.map_min_x)
        self.map_max_x = min(1.0, self.map_max_x)
        self.map_min_y = max(0.0, self.map_min_y)
        self.map_max_y = min(1.0, self.map_max_y)

        # Very slow relaxation toward default center zone
        self.map_min_x += (0.20 - self.map_min_x) * self.map_relax_rate
        self.map_max_x += (0.80 - self.map_max_x) * self.map_relax_rate
        self.map_min_y += (0.15 - self.map_min_y) * self.map_relax_rate
        self.map_max_y += (0.85 - self.map_max_y) * self.map_relax_rate

        rx = max(0.08, self.map_max_x - self.map_min_x)
        ry = max(0.08, self.map_max_y - self.map_min_y)
        mx = (nx - self.map_min_x) / rx
        my = (ny - self.map_min_y) / ry
        return min(1.0, max(0.0, mx)), min(1.0, max(0.0, my))

    def process(self) -> dict:
        frame = self.camera.get_frame()
        if frame is None:
            return self._empty()

        self.frame_id += 1
        now = time.perf_counter()
        dt = max(now - self.last_ts, 1 / 120)
        self.last_ts = now

        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mp_img = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int(self.frame_id * 16.67)
        results = self.detector.detect_for_video(mp_img, ts_ms)

        palm_open = False

        hands = results.hand_landmarks or []
        if hands:
            lm = self._pick_hand(hands)
            self.hand_visible = True
            self.loss_frames = 0

            # ── Step 1: Weighted fingertip blend ─────────────────────────
            tip, dip, pip_ = lm[8], lm[7], lm[6]
            fx = tip.x * 0.65 + dip.x * 0.25 + pip_.x * 0.10
            fy = tip.y * 0.65 + dip.y * 0.25 + pip_.y * 0.10

            # ── Step 2: Wrist-anchored stabilisation ─────────────────────
            # The wrist (lm[0]) is the most stable landmark.  We smooth the
            # wrist heavily, then compute finger offset relative to it.
            # This cancels whole-hand jitter from camera/detection noise.
            wrist = lm[0]
            sw_x = self.wrist_filter_x(wrist.x, dt)
            sw_y = self.wrist_filter_y(wrist.y, dt)

            # Offset from raw wrist to finger, added to smoothed wrist
            off_x = fx - wrist.x
            off_y = fy - wrist.y
            stab_x = sw_x + off_x
            stab_y = sw_y + off_y

            # Adaptive 1:1-ish map to screen (feels less "air" and more direct)
            map_x, map_y = self._adaptive_map(stab_x, stab_y)
            raw_x = map_x * self.screen_w
            raw_y = map_y * self.screen_h

            # ── Step 3: Median of last 3 raw samples (outlier removal) ───
            self.raw_history.append((raw_x, raw_y))
            if len(self.raw_history) >= 3:
                xs = sorted(p[0] for p in self.raw_history)
                ys = sorted(p[1] for p in self.raw_history)
                raw_x = xs[1]   # median of 3
                raw_y = ys[1]

            # ── Step 4: Sigmoid outlier gate ─────────────────────────────
            if self.was_visible:
                dx = raw_x - self.prev_raw_x
                dy = raw_y - self.prev_raw_y
                # The gate exists to reject detector glitches, not fast
                # swipes.  At ~20 fps a real swipe legitimately moves far
                # more than one 60 Hz frame's worth, so scale the allowance
                # by the measured frame interval.
                frame_scale = max(1.0, dt * 60.0)
                limit = self.max_jump_px * frame_scale
                gx = self._sigmoid_gate(dx, limit, self.gate_softness)
                gy = self._sigmoid_gate(dy, limit, self.gate_softness)
                raw_x = self.prev_raw_x + dx * gx
                raw_y = self.prev_raw_y + dy * gy

            self.prev_raw_x = raw_x
            self.prev_raw_y = raw_y

            # ── Step 5: One Euro adaptive filter ─────────────────────────
            if not self.was_visible:
                # First frame after reappearance: snap, don't smooth
                filtered_x = raw_x
                filtered_y = raw_y
                self.filter_x.reset(raw_x)
                self.filter_y.reset(raw_y)
                self.out_x = raw_x
                self.out_y = raw_y
            else:
                filtered_x = self.filter_x(raw_x, dt)
                filtered_y = self.filter_y(raw_y, dt)

            # Blend a little raw back in to reduce input lag feel
            filtered_x = filtered_x * (1.0 - self.raw_blend) + raw_x * self.raw_blend
            filtered_y = filtered_y * (1.0 - self.raw_blend) + raw_y * self.raw_blend

            # ── Step 6: Micro-deadzone ───────────────────────────────────
            if abs(filtered_x - self.out_x) < self.deadzone_px:
                filtered_x = self.out_x
            if abs(filtered_y - self.out_y) < self.deadzone_px:
                filtered_y = self.out_y

            # ── Velocity from filtered positions (no spikes) ─────────────
            self.vx = (filtered_x - self.out_x) / max(dt, 1e-6)
            self.vy = (filtered_y - self.out_y) / max(dt, 1e-6)

            self.out_x = filtered_x
            self.out_y = filtered_y
            self.x = filtered_x
            self.y = filtered_y
            self.trail.append((int(self.x), int(self.y)))

            # ── Finger counting / palm detection ─────────────────────────
            self.fingers_up = self._count_fingers(lm)
            if self.fingers_up >= 4:
                self.palm_frames += 1
            else:
                self.palm_frames = 0
            palm_open = self.palm_frames >= 8

            # ── Camera overlay drawing ───────────────────────────────────
            h, w = frame.shape[:2]
            cx, cy = int(tip.x * w), int(tip.y * h)
            cv2.circle(frame, (cx, cy), 12, (0, 255, 0), -1)
            cv2.circle(frame, (cx, cy), 15, (255, 255, 255), 2)
            cv2.putText(frame, str(self.fingers_up), (cx + 20, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            if palm_open:
                cv2.putText(frame, "PALM!", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            self.prev_wrist = (wrist.x, wrist.y)
            self.was_visible = True
        else:
            self.palm_frames = 0
            self.fingers_up = 0
            self.prev_wrist = None
            self.loss_frames += 1

            # Ghost coast (see GHOST_FRAMES): keep the blade gliding on the
            # last measured velocity for a few frames instead of freezing it.
            if self.was_visible and self.loss_frames <= GHOST_FRAMES:
                nx = self.out_x + self.vx * dt
                ny = self.out_y + self.vy * dt
                self.out_x = min(max(nx, 0.0), self.screen_w - 1.0)
                self.out_y = min(max(ny, 0.0), self.screen_h - 1.0)
                self.x, self.y = self.out_x, self.out_y
                self.trail.append((int(self.x), int(self.y)))
                self.vx *= 0.90
                self.vy *= 0.90
                self.hand_visible = True      # keep the cut alive
            else:
                self.hand_visible = False
                if self.loss_frames > 6:
                    self.was_visible = False
                if self.frame_id % 3 == 0 and len(self.trail) > 0:
                    self.trail.popleft()

        velocity = math.sqrt(self.vx ** 2 + self.vy ** 2)
        return {
            'pos': (int(self.x), int(self.y)),
            'velocity': velocity,
            'is_slicing': velocity > 800 and self.hand_visible,
            'fingers_up': self.fingers_up,
            'palm_open': palm_open,
            'frame': frame,
            'hand_visible': self.hand_visible,
            'trail': list(self.trail),
        }

    def _pick_hand(self, hands):
        """Choose which detected hand to follow.

        With num_hands=2 the detector can alternate between hands frame to
        frame, which reads as the blade teleporting.  Stick to the hand whose
        wrist is closest to the one we locked onto last frame; when we have no
        lock yet, take the hand that looks biggest (i.e. nearest the camera).
        """
        if len(hands) == 1:
            return hands[0]

        if self.prev_wrist is not None:
            px, py = self.prev_wrist
            return min(hands, key=lambda lm: (lm[0].x - px) ** 2 +
                                             (lm[0].y - py) ** 2)

        def _span(lm):
            xs = [p.x for p in lm]
            ys = [p.y for p in lm]
            return (max(xs) - min(xs)) * (max(ys) - min(ys))

        return max(hands, key=_span)

    def _count_fingers(self, lm) -> int:
        count = 0
        if abs(lm[4].x - lm[2].x) > 0.045:
            count += 1
        for tip_id, pip_id in zip([8, 12, 16, 20], [6, 10, 14, 18]):
            if lm[tip_id].y < lm[pip_id].y - 0.015:
                count += 1
        return count

    def _empty(self) -> dict:
        return {
            'pos': (int(self.x), int(self.y)),
            'velocity': 0, 'is_slicing': False,
            'fingers_up': 0, 'palm_open': False,
            'frame': None, 'hand_visible': False,
            'trail': list(self.trail),
        }


# ═══════════════════════════════════════════════════════════════════════════
#  GAME OBJECTS
# ═══════════════════════════════════════════════════════════════════════════

class Fruit:
    __slots__ = ['x', 'y', 'vx', 'vy', 'size', 'image', 'sliced1', 'sliced2',
                 'fruit_type', 'rotation', 'rot_speed', 'sliced', 'is_bomb',
                 'peak_y', 'passed_peak']

    def __init__(self, x, y, vx, vy, image, sliced1, sliced2,
                 fruit_type, is_bomb=False):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.size = 65
        self.image = image
        self.sliced1 = sliced1
        self.sliced2 = sliced2
        self.fruit_type = fruit_type
        self.rotation = random.uniform(0, 360)
        self.rot_speed = random.uniform(-6, 6)
        self.sliced = False
        self.is_bomb = is_bomb
        self.peak_y = y          # will be updated each frame
        self.passed_peak = False  # True once vy becomes positive


class ScorePopup:
    """Floating score text that rises and fades."""

    def __init__(self, x, y, text, color, font, scale_boost=0.0):
        self.x = x
        self.y = y
        self.text = text
        self.color = color
        self.font = font
        self.birth = time.time()
        self.lifetime = 1.0
        self.vy = -2.5
        self.scale_boost = scale_boost   # extra initial scale for big numbers

    def alive(self):
        return time.time() - self.birth < self.lifetime

    def draw(self, screen):
        age = time.time() - self.birth
        t = age / self.lifetime
        alpha = int(255 * (1 - t))
        self.y += self.vy
        scale = 1.0 + self.scale_boost + t * 0.3
        rendered = self.font.render(self.text, True, self.color)
        scaled = pygame.transform.smoothscale(
            rendered,
            (int(rendered.get_width() * scale),
             int(rendered.get_height() * scale)))
        scaled.set_alpha(max(0, alpha))
        rect = scaled.get_rect(center=(int(self.x), int(self.y)))
        screen.blit(scaled, rect)


# ═══════════════════════════════════════════════════════════════════════════
#  DIFFICULTY PHASES  –  The heart of the progression system
# ═══════════════════════════════════════════════════════════════════════════

# Each phase defines:
#   name          – shown on screen when phase changes
#   duration      – seconds (0 = infinite / final phase)
#   spawn_ms      – base spawn interval in ms
#   max_count     – max fruits per spawn event
#   apex_range    – (low, high) highest point reached, as a fraction of the
#                   screen height measured from the TOP.  0.0 = touches the
#                   very top edge, 1.0 = never leaves the bottom.  SMALLER =
#                   HIGHER TOSS.  (Was a raw vy range before; expressing it
#                   as an apex makes "throw them higher" a one-number change.)
#   bomb_pct      – probability of a bomb per spawn event
#   frenzy_every  – seconds between frenzy bursts (0 = none)
#   grace_miss    – True = first miss in this phase is free

PHASES = [
    {
        'name': 'WARM UP',
        'duration': 25,
        'spawn_ms': 1500,
        'max_count': 1,
        'apex_range': (0.40, 0.60),
        'bomb_pct': 0.00,
        'frenzy_every': 0,
        'grace_miss': True,
    },
    {
        'name': 'GETTING GOOD',
        'duration': 30,
        'spawn_ms': 1200,
        'max_count': 2,
        'apex_range': (0.30, 0.52),
        'bomb_pct': 0.05,
        'frenzy_every': 0,
        'grace_miss': False,
    },
    {
        'name': 'HEATING UP',
        'duration': 35,
        'spawn_ms': 950,
        'max_count': 2,
        'apex_range': (0.24, 0.46),
        'bomb_pct': 0.08,
        'frenzy_every': 40,
        'grace_miss': False,
    },
    {
        'name': 'ON FIRE',
        'duration': 40,
        'spawn_ms': 750,
        'max_count': 3,
        'apex_range': (0.16, 0.40),
        'bomb_pct': 0.10,
        'frenzy_every': 35,
        'grace_miss': False,
    },
    {
        'name': 'BLAZING',
        'duration': 50,
        'spawn_ms': 600,
        'max_count': 4,
        'apex_range': (0.10, 0.34),
        'bomb_pct': 0.12,
        'frenzy_every': 30,
        'grace_miss': False,
    },
    {
        'name': 'FRENZY!',
        'duration': 0,           # endless
        'spawn_ms': 450,
        'max_count': 5,
        'apex_range': (0.05, 0.30),
        'bomb_pct': 0.15,
        'frenzy_every': 25,
        'grace_miss': False,
    },
]


def vy_for_apex(height, apex_frac):
    """Initial vy that makes a fruit peak at apex_frac * height.

    apex_frac is measured from the top of the screen (0 = top edge), so a
    smaller value means a higher toss.  Inverts the discrete ballistic
    equation  rise = vy² / (2 * g)  with g = GRAVITY.
    """
    y0 = height + SPAWN_Y_PAD                 # launch position (below frame)
    apex_y = max(0.0, min(1.0, apex_frac)) * height
    rise = max(60.0, y0 - apex_y)
    return -math.sqrt(2.0 * GRAVITY * rise)


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN GAME
# ═══════════════════════════════════════════════════════════════════════════

class FruitNinjaGame:
    """Fruit Ninja with wave-based difficulty, frenzy mode, and polish."""

    def __init__(self, width=1280, height=720):
        pygame.init()
        pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode(
            (width, height), pygame.DOUBLEBUF)
        pygame.display.set_caption("Fruit Ninja – Vision Control")
        pygame.mouse.set_visible(False)
        self.clock = pygame.time.Clock()

        self.state = GameState.MENU
        self._load_assets()

        # ── Core state ───────────────────────────────────────────────────
        self.score = 0
        self.lives = 3
        self.high_score = 0
        self.combo = 0
        self.combo_time = 0
        self.best_combo = 0
        self.fruits_sliced = 0
        self.total_frenzy_sliced = 0

        # ── Phase / difficulty ───────────────────────────────────────────
        self.phase_index = 0
        self.phase_start_time = 0        # ms
        self.grace_used = False
        self.last_frenzy_time = 0        # ms
        self.frenzy_active = False
        self.frenzy_count = 0
        self.frenzy_spawned = 0
        self.frenzy_last_spawn = 0

        # ── Phase announcement ───────────────────────────────────────────
        self.phase_announce = ""
        self.phase_announce_time = 0

        # ── Objects ──────────────────────────────────────────────────────
        self.fruits: List[Fruit] = []
        self.sliced_parts: List[dict] = []
        self.particles: List[dict] = []
        self.score_popups: List[ScorePopup] = []

        # ── Timing ───────────────────────────────────────────────────────
        self.last_spawn = 0
        self.game_start_time = 0

        # ── Cursor ───────────────────────────────────────────────────────
        self.cursor_pos = (width // 2, height // 2)
        self.cursor_vel = 0
        self.is_slicing = False
        self.trail: List[Tuple[int, int]] = []
        self.hand_visible = False

        # ── Camera surface ───────────────────────────────────────────────
        self.camera_surf = pygame.Surface((200, 150))

        # ── Fonts ────────────────────────────────────────────────────────
        self.font_huge = pygame.font.Font(None, 96)
        self.font_large = pygame.font.Font(None, 64)
        self.font_medium = pygame.font.Font(None, 48)
        self.font_small = pygame.font.Font(None, 32)
        self.font_popup = pygame.font.Font(None, 56)
        self.font_phase = pygame.font.Font(None, 72)

        # ── FX ───────────────────────────────────────────────────────────
        self.gesture_msg = ""
        self.gesture_time = 0
        self.shake_intensity = 0
        self.shake_decay = 0.85
        self.countdown_start = 0
        self.menu_pulse = 0

    # ── Asset loading ────────────────────────────────────────────────────
    def _load_assets(self):
        bg_path = os.path.join(IMAGES_PATH, "background.jpg")
        if os.path.exists(bg_path):
            self.background = pygame.image.load(bg_path).convert()
            self.background = pygame.transform.scale(
                self.background, (self.width, self.height))
        else:
            self.background = pygame.Surface((self.width, self.height))
            for y in range(self.height):
                r = y / self.height
                pygame.draw.line(self.background,
                                 (int(20 + 30 * r), int(15 + 25 * r),
                                  int(40 + 40 * r)),
                                 (0, y), (self.width, y))

        self.menu_imgs = {}
        for name in ['fruit', 'ninja', 'new-game', 'game-over', 'score']:
            path = os.path.join(IMAGES_PATH, f"{name}.png")
            if os.path.exists(path):
                self.menu_imgs[name] = pygame.image.load(
                    path).convert_alpha()

        self.lives_imgs = []
        self.lives_lost_imgs = []
        for i in range(1, 4):
            for lst, prefix in [(self.lives_imgs, 'x'),
                                (self.lives_lost_imgs, 'xx')]:
                path = os.path.join(IMAGES_PATH, f"{prefix}{i}.png")
                if os.path.exists(path):
                    lst.append(pygame.image.load(path).convert_alpha())

        self.fruit_types = ['apple', 'banana', 'peach',
                            'strawberry', 'watermelon']
        self.fruit_imgs = {}
        self.fruit_sliced = {}

        for fruit in self.fruit_types:
            path = os.path.join(IMAGES_PATH, f"{fruit}.png")
            if os.path.exists(path):
                img = pygame.image.load(path).convert_alpha()
                self.fruit_imgs[fruit] = pygame.transform.scale(
                    img, (65, 65))
            p1 = os.path.join(IMAGES_PATH, f"{fruit}-1.png")
            p2 = os.path.join(IMAGES_PATH, f"{fruit}-2.png")
            if os.path.exists(p1) and os.path.exists(p2):
                s1 = pygame.image.load(p1).convert_alpha()
                s2 = pygame.image.load(p2).convert_alpha()
                self.fruit_sliced[fruit] = (
                    pygame.transform.scale(s1, (45, 45)),
                    pygame.transform.scale(s2, (45, 45)))

        bomb_path = os.path.join(IMAGES_PATH, "boom.png")
        self.bomb_img = None
        if os.path.exists(bomb_path):
            self.bomb_img = pygame.image.load(bomb_path).convert_alpha()
            self.bomb_img = pygame.transform.scale(self.bomb_img, (65, 65))

        self.sounds = {}
        for name in ['splatter', 'boom', 'missed', 'over', 'start']:
            path = os.path.join(SOUNDS_PATH, f"{name}.mp3")
            if os.path.exists(path):
                try:
                    snd = pygame.mixer.Sound(path)
                    snd.set_volume(0.4)
                    self.sounds[name] = snd
                except Exception:
                    pass

    # ── Current phase helper ─────────────────────────────────────────────
    @property
    def phase(self) -> dict:
        return PHASES[min(self.phase_index, len(PHASES) - 1)]

    def _advance_phase(self, now):
        """Check if it's time to move to the next phase."""
        p = self.phase
        if p['duration'] <= 0:
            return  # final phase – no advancing
        elapsed = (now - self.phase_start_time) / 1000
        if elapsed >= p['duration'] and self.phase_index < len(PHASES) - 1:
            self.phase_index += 1
            self.phase_start_time = now
            self.grace_used = False
            self.last_frenzy_time = now
            self.phase_announce = self.phase['name']
            self.phase_announce_time = now

    # ── Spawning ─────────────────────────────────────────────────────────
    def _spawn_fruit(self, apex_min=None, apex_max=None, force_no_bomb=False):
        """Spawn a single fruit (and maybe a bomb) using current phase."""
        p = self.phase
        x = random.randint(80, self.width - 80)
        y = self.height + SPAWN_Y_PAD
        vx = random.uniform(-3, 3)
        if x < self.width // 3:
            vx = abs(vx) + 1
        elif x > 2 * self.width // 3:
            vx = -abs(vx) - 1

        a_lo = apex_min if apex_min is not None else p['apex_range'][0]
        a_hi = apex_max if apex_max is not None else p['apex_range'][1]
        vy = vy_for_apex(self.height, random.uniform(a_lo, a_hi))

        fruit_type = random.choice(self.fruit_types)
        if fruit_type in self.fruit_imgs:
            img = self.fruit_imgs[fruit_type]
            s1, s2 = self.fruit_sliced.get(fruit_type, (None, None))
            self.fruits.append(
                Fruit(x, y, vx, vy, img, s1, s2, fruit_type))

        # Bomb – same throw height as the fruit it hides among
        if not force_no_bomb and random.random() < p['bomb_pct'] \
                and self.bomb_img:
            bx = random.randint(100, self.width - 100)
            bvy = vy_for_apex(self.height, random.uniform(a_lo, a_hi))
            self.fruits.append(
                Fruit(bx, self.height + SPAWN_Y_PAD, random.uniform(-2, 2),
                      bvy, self.bomb_img, None, None, 'boom', True))

    def _start_frenzy(self, now):
        """Start a frenzy burst – rapid chain of 6-10 fruits."""
        self.frenzy_active = True
        self.frenzy_count = random.randint(6, 10)
        self.frenzy_spawned = 0
        self.frenzy_last_spawn = now
        self.last_frenzy_time = now
        self.phase_announce = "FRENZY!"
        self.phase_announce_time = now

    # ── Update ───────────────────────────────────────────────────────────
    def update(self, data: dict):
        self.cursor_pos = data['pos']
        self.cursor_vel = data['velocity']
        self.is_slicing = data['is_slicing']
        self.trail = data.get('trail', [])
        self.hand_visible = data.get('hand_visible', False)

        # Camera frame → surface
        frame = data.get('frame')
        if frame is not None:
            small = cv2.resize(frame, (200, 150))
            small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            small = np.rot90(small)
            small = np.flipud(small)
            pygame.surfarray.blit_array(self.camera_surf, small)

        # ── Gesture controls ─────────────────────────────────────────────
        if data.get('palm_open', False):
            if self.state == GameState.MENU:
                self._gesture("Get Ready!")
                self._start_countdown()
            elif self.state == GameState.GAME_OVER:
                self._gesture("New Game!")
                self.state = GameState.MENU
            elif self.state == GameState.PAUSED:
                self._gesture("Resuming!")
                self.state = GameState.PLAYING

        # ── Countdown ────────────────────────────────────────────────────
        if self.state == GameState.COUNTDOWN:
            if time.time() - self.countdown_start >= 3.0:
                self.reset()
            return

        if self.state != GameState.PLAYING:
            return

        now = pygame.time.get_ticks()

        # ── Phase advancement ────────────────────────────────────────────
        self._advance_phase(now)
        p = self.phase

        # ── Normal spawning ──────────────────────────────────────────────
        if now - self.last_spawn > p['spawn_ms']:
            count = random.randint(1, p['max_count'])
            for _ in range(count):
                self._spawn_fruit()
            self.last_spawn = now

        # ── Frenzy bursts ────────────────────────────────────────────────
        if p['frenzy_every'] > 0 and not self.frenzy_active:
            if (now - self.last_frenzy_time) / 1000 >= p['frenzy_every']:
                self._start_frenzy(now)

        if self.frenzy_active:
            if self.frenzy_spawned < self.frenzy_count:
                if now - self.frenzy_last_spawn > 120:   # rapid fire
                    self._spawn_fruit(apex_min=0.12, apex_max=0.30,
                                      force_no_bomb=True)
                    self.frenzy_spawned += 1
                    self.frenzy_last_spawn = now
            else:
                self.frenzy_active = False

        # ── Combo timeout ────────────────────────────────────────────────
        if now - self.combo_time > 700:
            self.combo = 0

        # ── Physics + collision ──────────────────────────────────────────
        gravity = GRAVITY
        for fruit in self.fruits[:]:
            fruit.vy += gravity
            fruit.x += fruit.vx
            fruit.y += fruit.vy
            fruit.rotation += fruit.rot_speed

            # Track peak height for peak bonus
            if fruit.vy < 0:
                fruit.peak_y = min(fruit.peak_y, fruit.y)
            elif not fruit.passed_peak:
                fruit.passed_peak = True

            # Off-screen
            if fruit.y > self.height + 80:
                self.fruits.remove(fruit)
                if not fruit.sliced and not fruit.is_bomb:
                    # Grace miss in WARM UP phase
                    if p.get('grace_miss') and not self.grace_used:
                        self.grace_used = True
                        self._gesture("Free pass!")
                    else:
                        self.lives -= 1
                        self.combo = 0
                        if 'missed' in self.sounds:
                            self.sounds['missed'].play()
                        if self.lives <= 0:
                            self._game_over()
                continue

            # Slice detection – check cursor AND recent trail points
            if not fruit.sliced and self.is_slicing:
                hit = False
                # Check cursor position
                dx = fruit.x - self.cursor_pos[0]
                dy = fruit.y - self.cursor_pos[1]
                if dx * dx + dy * dy < 55 * 55:
                    hit = True
                # Check last few trail points for better swipe coverage
                if not hit and len(self.trail) >= 2:
                    for i in range(max(0, len(self.trail) - 4),
                                   len(self.trail)):
                        tx, ty = self.trail[i]
                        tdx = fruit.x - tx
                        tdy = fruit.y - ty
                        if tdx * tdx + tdy * tdy < 50 * 50:
                            hit = True
                            break
                if hit:
                    self._slice(fruit, now)

        # ── Sliced halves ────────────────────────────────────────────────
        for part in self.sliced_parts[:]:
            part['vy'] += gravity * 0.6
            part['x'] += part['vx']
            part['y'] += part['vy']
            part['rotation'] += part['rot_speed']
            part['life'] -= 1
            if part['life'] <= 0:
                self.sliced_parts.remove(part)

        # ── Juice particles ──────────────────────────────────────────────
        for pa in self.particles[:]:
            pa['x'] += pa['vx']
            pa['y'] += pa['vy']
            pa['vy'] += 0.2
            pa['life'] -= 1
            if pa['life'] <= 0:
                self.particles.remove(pa)

        self.score_popups = [sp for sp in self.score_popups if sp.alive()]
        self.shake_intensity *= self.shake_decay

    def _gesture(self, msg):
        self.gesture_msg = msg
        self.gesture_time = pygame.time.get_ticks()

    def _start_countdown(self):
        self.state = GameState.COUNTDOWN
        self.countdown_start = time.time()

    def _slice(self, fruit: Fruit, now):
        fruit.sliced = True

        if fruit.is_bomb:
            if 'boom' in self.sounds:
                self.sounds['boom'].play()
            self.fruits.remove(fruit)
            self.shake_intensity = 25
            self._game_over()
            return

        if 'splatter' in self.sounds:
            self.sounds['splatter'].play()

        self.combo += 1
        self.combo_time = now
        self.best_combo = max(self.best_combo, self.combo)
        self.fruits_sliced += 1

        # ── Scoring ──────────────────────────────────────────────────────
        base = 10
        combo_bonus = (self.combo - 1) * 5

        # Peak bonus: slicing near the top of the arc = extra points
        peak_bonus = 0
        peak_text = ""
        if fruit.passed_peak and abs(fruit.y - fruit.peak_y) < 40:
            peak_bonus = 15
            peak_text = " PEAK!"

        # Speed bonus: faster swipe = more points
        speed_bonus = 0
        if self.cursor_vel > 2000:
            speed_bonus = int(min(self.cursor_vel - 2000, 3000) / 200) * 5

        points = base + combo_bonus + peak_bonus + speed_bonus
        self.score += points

        # Popup
        if self.combo > 1 or peak_bonus or speed_bonus:
            txt = f"+{points}"
            if self.combo > 1:
                txt += f" x{self.combo}"
            txt += peak_text
            color = (255, 255, 0) if self.combo > 2 else (255, 255, 255)
            boost = 0.2 if points >= 30 else 0.0
            self.score_popups.append(ScorePopup(
                fruit.x, fruit.y - 20, txt, color,
                self.font_popup, boost))
        else:
            self.score_popups.append(ScorePopup(
                fruit.x, fruit.y - 20, f"+{points}",
                (255, 255, 255), self.font_popup))

        # Sliced halves
        if fruit.sliced1 and fruit.sliced2:
            for i, img in enumerate([fruit.sliced1, fruit.sliced2]):
                d = -1 if i == 0 else 1
                self.sliced_parts.append({
                    'x': fruit.x, 'y': fruit.y,
                    'vx': fruit.vx + d * 4, 'vy': fruit.vy - 2,
                    'image': img, 'rotation': fruit.rotation,
                    'rot_speed': fruit.rot_speed * 2, 'life': 45,
                })

        # Juice particles
        colors = {
            'apple': (220, 50, 50), 'banana': (255, 230, 50),
            'peach': (255, 180, 150), 'strawberry': (255, 80, 80),
            'watermelon': (255, 100, 100),
        }
        col = colors.get(fruit.fruit_type, (255, 255, 255))
        for _ in range(14):
            self.particles.append({
                'x': fruit.x, 'y': fruit.y,
                'vx': random.uniform(-6, 6),
                'vy': random.uniform(-8, -2),
                'color': col, 'life': random.randint(20, 40),
            })

        self.fruits.remove(fruit)

    def _game_over(self):
        self.state = GameState.GAME_OVER
        if 'over' in self.sounds:
            self.sounds['over'].play()
        if self.score > self.high_score:
            self.high_score = self.score

    def reset(self):
        self.score = 0
        self.lives = 3
        self.combo = 0
        self.best_combo = 0
        self.fruits_sliced = 0
        self.phase_index = 0
        self.grace_used = False
        self.frenzy_active = False
        self.frenzy_count = 0
        self.fruits.clear()
        self.sliced_parts.clear()
        self.particles.clear()
        self.score_popups.clear()
        self.shake_intensity = 0
        now = pygame.time.get_ticks()
        self.last_spawn = now
        self.game_start_time = now
        self.phase_start_time = now
        self.last_frenzy_time = now
        self.phase_announce = self.phase['name']
        self.phase_announce_time = now
        if 'start' in self.sounds:
            self.sounds['start'].play()
        self.state = GameState.PLAYING

    # ═════════════════════════════════════════════════════════════════════
    #  DRAWING
    # ═════════════════════════════════════════════════════════════════════

    def draw(self):
        sx = int(random.uniform(-1, 1) * self.shake_intensity)
        sy = int(random.uniform(-1, 1) * self.shake_intensity)
        self.screen.blit(self.background, (sx, sy))

        if self.state == GameState.MENU:
            self._draw_menu()
        elif self.state == GameState.COUNTDOWN:
            self._draw_countdown()
        elif self.state == GameState.PLAYING:
            self._draw_game()
        elif self.state == GameState.PAUSED:
            self._draw_game()
            self._draw_overlay("PAUSED",
                               "Open palm to resume  |  SPACE to resume")
        elif self.state == GameState.GAME_OVER:
            self._draw_game()
            self._draw_game_over()

        # Camera overlay
        pygame.draw.rect(self.screen, (50, 50, 50), (18, 548, 204, 154))
        self.screen.blit(self.camera_surf, (20, 550))
        dot = (0, 255, 0) if self.hand_visible else (255, 50, 50)
        pygame.draw.circle(self.screen, dot, (235, 560), 8)

        # Gesture flash
        if self.gesture_msg \
                and pygame.time.get_ticks() - self.gesture_time < 800:
            t = self.font_medium.render(
                self.gesture_msg, True, (255, 255, 0))
            self.screen.blit(
                t, (self.width // 2 - t.get_width() // 2, 80))

        # Phase announcement
        if self.phase_announce and self.state == GameState.PLAYING:
            age = pygame.time.get_ticks() - self.phase_announce_time
            if age < 2000:
                alpha = 255 if age < 1500 else int(
                    255 * (1 - (age - 1500) / 500))
                pulse = 1.0 + 0.1 * math.sin(age * 0.01)
                t = self.font_phase.render(
                    self.phase_announce, True, (255, 200, 50))
                scaled = pygame.transform.smoothscale(
                    t, (int(t.get_width() * pulse),
                        int(t.get_height() * pulse)))
                scaled.set_alpha(max(0, alpha))
                rect = scaled.get_rect(
                    center=(self.width // 2, self.height // 2 - 50))
                self.screen.blit(scaled, rect)
            else:
                self.phase_announce = ""

        # Cursor
        self._draw_cursor()

        # Score popups
        for sp in self.score_popups:
            sp.draw(self.screen)

        pygame.display.flip()

    def _draw_menu(self):
        self.menu_pulse += 0.04
        pulse = 1.0 + 0.05 * math.sin(self.menu_pulse)

        if 'fruit' in self.menu_imgs:
            img = pygame.transform.scale(
                self.menu_imgs['fruit'],
                (int(280 * pulse), int(150 * pulse)))
            self.screen.blit(img, (self.width // 2 - 260, 50))
        if 'ninja' in self.menu_imgs:
            img = pygame.transform.scale(
                self.menu_imgs['ninja'],
                (int(260 * pulse), int(130 * pulse)))
            self.screen.blit(img, (self.width // 2 + 10, 70))

        y = 300
        lines = [
            ("OPEN PALM (5 fingers) TO START",
             (255, 255, 0), self.font_medium),
            ("", None, None),
            ("Point INDEX FINGER to move",
             (200, 200, 200), self.font_small),
            ("SWIPE FAST to slice fruits",
             (200, 200, 200), self.font_small),
            ("Avoid the BOMBS!",
             (255, 120, 120), self.font_small),
            ("", None, None),
            ("[SPACE] Start   [F] Fullscreen   [ESC] Quit",
             (150, 150, 150), self.font_small),
        ]
        for text, color, font in lines:
            if text:
                t = font.render(text, True, color)
                self.screen.blit(
                    t, (self.width // 2 - t.get_width() // 2, y))
            y += 40

        if self.high_score > 0:
            hs = self.font_medium.render(
                f"Best: {self.high_score}", True, (255, 200, 50))
            self.screen.blit(
                hs, (self.width // 2 - hs.get_width() // 2,
                     self.height - 70))

    def _draw_countdown(self):
        elapsed = time.time() - self.countdown_start
        number = 3 - int(elapsed)
        if number < 1:
            number = 1

        scale = 1.0 + 0.3 * math.sin(elapsed * 8)
        colors = [(255, 80, 80), (255, 200, 50), (80, 255, 80)]
        color = colors[min(3 - number, 2)]
        rendered = self.font_huge.render(str(number), True, color)
        scaled = pygame.transform.smoothscale(
            rendered,
            (int(rendered.get_width() * scale * 2),
             int(rendered.get_height() * scale * 2)))
        rect = scaled.get_rect(
            center=(self.width // 2, self.height // 2))
        self.screen.blit(scaled, rect)

        sub = self.font_small.render(
            "Get ready to SLICE!", True, (200, 200, 200))
        self.screen.blit(
            sub, (self.width // 2 - sub.get_width() // 2,
                  self.height // 2 + 100))

    def _draw_game(self):
        # Particles behind fruits
        for pa in self.particles:
            size = max(2, int(5 * pa['life'] / 30))
            pygame.draw.circle(self.screen, pa['color'],
                               (int(pa['x']), int(pa['y'])), size)

        # Fruits
        for fruit in self.fruits:
            rot = pygame.transform.rotate(fruit.image, fruit.rotation)
            rect = rot.get_rect(center=(int(fruit.x), int(fruit.y)))
            self.screen.blit(rot, rect)

        # Sliced halves
        for part in self.sliced_parts:
            alpha = int(255 * part['life'] / 45)
            img = part['image'].copy()
            img.set_alpha(alpha)
            rot = pygame.transform.rotate(img, part['rotation'])
            rect = rot.get_rect(
                center=(int(part['x']), int(part['y'])))
            self.screen.blit(rot, rect)

        # Slice trail glow
        if len(self.trail) > 1:
            for i in range(1, len(self.trail)):
                t = i / len(self.trail)
                width = int(3 + 9 * t)
                glow = (100 + int(55 * t), 100 + int(55 * t), 255)
                pygame.draw.line(self.screen, glow,
                                 self.trail[i - 1], self.trail[i],
                                 width + 5)
                pygame.draw.line(self.screen, (255, 255, 255),
                                 self.trail[i - 1], self.trail[i],
                                 width)

        self._draw_hud()

    def _draw_hud(self):
        # Score
        if 'score' in self.menu_imgs:
            img = pygame.transform.scale(self.menu_imgs['score'], (35, 35))
            self.screen.blit(img, (10, 10))
        score_txt = self.font_large.render(
            str(self.score), True, (255, 150, 20))
        self.screen.blit(score_txt, (55, 6))

        # Combo
        if self.combo > 1:
            pulse = 1.0 + 0.15 * math.sin(
                pygame.time.get_ticks() * 0.01)
            combo_txt = self.font_medium.render(
                f"x{self.combo} COMBO!", True, (255, 255, 0))
            scaled = pygame.transform.smoothscale(
                combo_txt,
                (int(combo_txt.get_width() * pulse),
                 int(combo_txt.get_height() * pulse)))
            rect = scaled.get_rect(center=(self.width // 2, 50))
            self.screen.blit(scaled, rect)

        # Lives
        x = self.width - 110
        for i in range(3):
            if i < len(self.lives_imgs):
                if self.lives > 2 - i:
                    self.screen.blit(self.lives_imgs[i], (x, 15))
                elif i < len(self.lives_lost_imgs):
                    self.screen.blit(self.lives_lost_imgs[i], (x, 15))
            x += 32

        # Phase name (top-right)
        phase_txt = self.font_small.render(
            self.phase['name'], True, (180, 180, 180))
        self.screen.blit(phase_txt, (self.width - 20 - phase_txt.get_width(),
                                     55))

        # Frenzy indicator
        if self.frenzy_active:
            pulse = 1.0 + 0.2 * math.sin(
                pygame.time.get_ticks() * 0.02)
            ft = self.font_medium.render("FRENZY!", True, (255, 100, 50))
            scaled = pygame.transform.smoothscale(
                ft, (int(ft.get_width() * pulse),
                     int(ft.get_height() * pulse)))
            rect = scaled.get_rect(
                center=(self.width // 2, self.height - 50))
            self.screen.blit(scaled, rect)

    def _draw_cursor(self):
        x, y = self.cursor_pos
        if self.is_slicing:
            t = pygame.time.get_ticks() * 0.008
            r = 22 + int(5 * math.sin(t))
            pygame.draw.circle(
                self.screen, (255, 255, 255), (x, y), r, 3)
            pygame.draw.circle(
                self.screen, (255, 200, 100), (x, y), r - 5, 2)
        color = (0, 255, 0) if self.hand_visible else (255, 100, 100)
        pygame.draw.circle(self.screen, (255, 255, 255), (x, y), 8)
        pygame.draw.circle(self.screen, color, (x, y), 5)

    def _draw_overlay(self, title, sub):
        overlay = pygame.Surface(
            (self.width, self.height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 150))
        self.screen.blit(overlay, (0, 0))
        t = self.font_huge.render(title, True, (255, 255, 255))
        self.screen.blit(
            t, (self.width // 2 - t.get_width() // 2,
                self.height // 2 - 50))
        s = self.font_small.render(sub, True, (255, 255, 0))
        self.screen.blit(
            s, (self.width // 2 - s.get_width() // 2,
                self.height // 2 + 30))

    def _draw_game_over(self):
        overlay = pygame.Surface(
            (self.width, self.height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 180))
        self.screen.blit(overlay, (0, 0))

        if 'game-over' in self.menu_imgs:
            img = pygame.transform.scale(
                self.menu_imgs['game-over'], (400, 80))
            self.screen.blit(
                img, (self.width // 2 - 200, self.height // 3 - 20))
        else:
            t = self.font_huge.render("GAME OVER", True, (255, 80, 80))
            self.screen.blit(
                t, (self.width // 2 - t.get_width() // 2,
                    self.height // 3))

        # Play time
        play_secs = (pygame.time.get_ticks() - self.game_start_time) // 1000
        mins, secs = divmod(play_secs, 60)

        stats = [
            (f"Score: {self.score}", (255, 255, 255)),
            (f"Fruits Sliced: {self.fruits_sliced}", (200, 200, 200)),
            (f"Best Combo: x{self.best_combo}", (255, 200, 50)),
            (f"Reached: {self.phase['name']}", (180, 180, 180)),
            (f"Time: {mins}:{secs:02d}", (180, 180, 180)),
        ]
        y = self.height // 2 - 20
        for text, color in stats:
            rendered = self.font_medium.render(text, True, color)
            self.screen.blit(
                rendered,
                (self.width // 2 - rendered.get_width() // 2, y))
            y += 42

        if self.score >= self.high_score and self.score > 0:
            hs = self.font_medium.render(
                "NEW HIGH SCORE!", True, (255, 215, 0))
        else:
            hs = self.font_medium.render(
                f"Best: {self.high_score}", True, (200, 200, 200))
        self.screen.blit(
            hs, (self.width // 2 - hs.get_width() // 2, y + 5))

        restart = self.font_medium.render(
            "Open Palm = New Game", True, (255, 255, 0))
        self.screen.blit(
            restart,
            (self.width // 2 - restart.get_width() // 2,
             self.height * 3 // 4 + 10))

    # ── Events ───────────────────────────────────────────────────────────
    def handle_events(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if self.state == GameState.PLAYING:
                        self.state = GameState.PAUSED
                    elif self.state == GameState.PAUSED:
                        self.state = GameState.PLAYING
                    else:
                        return False
                elif event.key == pygame.K_SPACE:
                    if self.state == GameState.MENU:
                        self._start_countdown()
                    elif self.state == GameState.PAUSED:
                        self.state = GameState.PLAYING
                    elif self.state == GameState.GAME_OVER:
                        self.state = GameState.MENU
                elif event.key == pygame.K_f:
                    pygame.display.toggle_fullscreen()
        return True

    def tick(self):
        self.clock.tick(60)

    def cleanup(self):
        pygame.quit()


# ═══════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def main(max_frames=0):
    print()
    print("=" * 55)
    print("  FRUIT NINJA – Vision Control | Booth Edition")
    print("=" * 55)
    print()

    game = FruitNinjaGame()
    tracker = UltraTracker(game.width, game.height)

    print("  Starting camera...")
    if not tracker.start():
        print()
        print("  Could not start camera!")
        print()
        print("  Troubleshooting:")
        print("    1. Make sure your webcam is connected")
        print("    2. Close any other apps using the camera")
        print("    3. Try unplugging and replugging USB camera")
        print()
        input("  Press Enter to exit...")
        return

    print()
    print("  CONTROLS:")
    print("    Open palm  = Start / Resume")
    print("    Index finger = Move cursor")
    print("    Fast swipe = Slice fruits")
    print("    [SPACE] Start   [F] Fullscreen")
    print("    [ESC] Pause / Quit")
    print()
    print("  Phases: WARM UP → GETTING GOOD → HEATING UP")
    print("          → ON FIRE → BLAZING → FRENZY!")
    print()
    print("  Ready! Show your hand to the camera.")
    print()

    running = True
    frames = 0
    while running:
        data = tracker.process()
        game.update(data)
        if not game.handle_events():
            running = False
        game.draw()
        game.tick()
        frames += 1
        if max_frames and frames >= max_frames:
            running = False

    tracker.stop()
    game.cleanup()
    print("  Goodbye!")


if __name__ == "__main__":
    _frames = 0
    if "--frames" in sys.argv:            # smoke-test: exit after N frames
        _frames = int(sys.argv[sys.argv.index("--frames") + 1])
    main(max_frames=_frames)
