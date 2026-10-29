"""Поиск руки и её 21 ключевой точки с помощью MediaPipe HandLandmarker."""

import time
import urllib.request
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from src.config import MODELS_DIR

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = MODELS_DIR / "hand_landmarker.task"

# Пары точек, которые соединяются линиями при отрисовке руки
HAND_CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]


@dataclass
class Hand:
    landmarks: np.ndarray  # (21, 3): x и y в долях ширины и высоты кадра, z — относительная глубина
    handedness: str        # "Left" или "Right"
    score: float           # уверенность в определении руки


def ensure_model(path=MODEL_PATH, url=MODEL_URL):
    """Скачивает модель MediaPipe при первом запуске."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Скачиваю модель {path.name}...")
        urllib.request.urlretrieve(url, path)
    return path


class HandTracker:
    """Находит руки на кадрах видеопотока."""

    def __init__(self, num_hands=1, min_confidence=0.5, mirrored=False):
        # MediaPipe Tasks определяет левую и правую руку по незеркальному изображению.
        # Если на вход идут зеркальные кадры, метки нужно поменять местами.
        self.mirrored = mirrored
        model = ensure_model()
        options = vision.HandLandmarkerOptions(
            # Модель передаётся байтами: MediaPipe на Windows не открывает файлы по путям с кириллицей
            base_options=BaseOptions(model_asset_buffer=model.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, frame_bgr):
        """Возвращает список найденных рук (объекты Hand) для одного кадра BGR."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # В режиме VIDEO метки времени должны строго возрастать
        ts = max(int(time.monotonic() * 1000), self._last_ts + 1)
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)

        hands = []
        for points, categories in zip(result.hand_landmarks, result.handedness):
            coords = np.array([[p.x, p.y, p.z] for p in points], dtype=np.float32)
            handedness = categories[0].category_name
            if self.mirrored:
                handedness = {"Left": "Right", "Right": "Left"}.get(handedness, handedness)
            hands.append(Hand(coords, handedness, categories[0].score))
        return hands

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def draw_hand(frame, hand, color=(0, 255, 0)):
    """Рисует скелет руки поверх кадра."""
    h, w = frame.shape[:2]
    points = [(int(x * w), int(y * h)) for x, y, _ in hand.landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], color, 2, cv2.LINE_AA)
    for p in points:
        cv2.circle(frame, p, 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, p, 4, color, 1, cv2.LINE_AA)
