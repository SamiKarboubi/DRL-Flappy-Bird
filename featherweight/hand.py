"""Hand controller: close your fist in front of the webcam to flap.

Capture and detection run in a background thread, so a slow camera never
slows the game down.
"""

import threading
import time

import cv2
import mediapipe as mp
import numpy as np
import pygame

from . import ui
from .paths import ASSETS

FLAP_COOLDOWN = 250          # ms between two flaps while the fist stays closed
MAX_FAILED_READS = 30
PREVIEW_SIZE = (160, 120)
PREVIEW_POS = (10, 10)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def is_fist(hand):
    """True when the four fingers are folded (image y grows downwards)."""
    return (
        hand[8].y > hand[7].y          # Index: the last joint reacts slightly earlier
        and hand[12].y > hand[10].y    # Middle
        and hand[16].y > hand[14].y    # Ring
        and hand[20].y > hand[18].y    # Pinky
    )


def draw_hands(frame, hands):
    """Draw the detected skeletons on an RGB frame."""
    h, w = frame.shape[:2]
    for hand in hands:
        points = [(int(p.x * w), int(p.y * h)) for p in hand]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, points[a], points[b], ui.YELLOW, 6)
        for point in points:
            cv2.circle(frame, point, 8, ui.RED, -1)


def create_landmarker():
    vision = mp.tasks.vision
    # Passing the bytes avoids MediaPipe's trouble with some Windows paths.
    model = (ASSETS / "hand_landmarker.task").read_bytes()
    return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    ))


class HandController:
    mode = "hand"

    def __init__(self, camera=0):
        self.camera = camera
        self.error = None
        self.ready = False
        self.fist = False
        self._preview = None
        self._last_flap = -FLAP_COOLDOWN
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._track, daemon=True)
        self._thread.start()

    @property
    def hint(self):
        return "Close your fist to flap" if self.ready else "Starting the camera..."

    def _track(self):
        capture = None
        try:
            capture = cv2.VideoCapture(self.camera)
            if not capture.isOpened():
                self.error = "No webcam found"
                return
            with create_landmarker() as landmarker:
                self._track_frames(capture, landmarker)
        except Exception as err:    # Reported in the menu instead of dying silently
            print(f"Hand tracking failed: {err}")
            self.error = "Hand tracking failed (see console)"
        finally:
            if capture is not None:
                capture.release()

    def _track_frames(self, capture, landmarker):
        failed_reads = 0
        timestamp = 0
        start = time.monotonic()
        while not self._stop.is_set():
            ok, frame = capture.read()
            if not ok:
                failed_reads += 1
                if failed_reads > MAX_FAILED_READS:
                    self.error = "The webcam stopped responding"
                    return
                time.sleep(0.03)
                continue
            failed_reads = 0

            # Mirrored, so that the preview behaves like a mirror.
            frame = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
            # MediaPipe requires strictly increasing timestamps.
            timestamp = max(timestamp + 1, int((time.monotonic() - start) * 1000))
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            hands = landmarker.detect_for_video(image, timestamp).hand_landmarks

            self.fist = any(is_fist(hand) for hand in hands)
            preview = frame.copy()
            draw_hands(preview, hands)
            self._preview = cv2.resize(preview, PREVIEW_SIZE)
            self.ready = True

    def wants_flap(self, events):
        now = pygame.time.get_ticks()
        if self.fist and now - self._last_flap >= FLAP_COOLDOWN:
            self._last_flap = now
            return True
        return False

    def draw(self, win):
        preview = self._preview
        if preview is None:
            return
        # pygame expects (width, height, channels), OpenCV gives (height, width, channels).
        surface = pygame.surfarray.make_surface(np.swapaxes(preview, 0, 1))
        rect = win.blit(surface, PREVIEW_POS)
        pygame.draw.rect(win, ui.GREEN if self.fist else ui.INK, rect.inflate(6, 6), 4, border_radius=4)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=3)
