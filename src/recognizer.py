"""Распознавание жеста по точкам руки и геометрия руки для управления."""

import math

import joblib
import numpy as np

from src.config import ROOT
from src.features import INDEX_MCP, MIDDLE_MCP, PINKY_MCP, WRIST, to_features

THUMB_TIP, INDEX_TIP = 4, 8
FINGERTIPS = [8, 12, 16, 20]   # кончики указательного, среднего, безымянного, мизинца
FINGER_PIPS = [6, 10, 14, 18]  # их средние суставы
PALM_POINTS = [WRIST, INDEX_MCP, MIDDLE_MCP, 13, PINKY_MCP]
# Палец вытянут, если кончик дальше от запястья, чем средний сустав, больше чем в 1,1 раза.
# Отношение не зависит от поворота руки. По данным: все четыре пальца вытянуты у 99,6% palm
# в своих записях и у 100% в HaGRID test, а у fist, one, peace, like, dislike — меньше чем у 0,5%
EXTENDED_FINGER = 1.1


def hand_xy(hand, aspect):
    """Точки руки (21, 2) в одних единицах по обеим осям (доли высоты кадра)."""
    xy = hand.landmarks[:, :2].astype(float).copy()
    xy[:, 0] *= aspect
    return xy


def palm_length(xy):
    return float(np.linalg.norm(xy[MIDDLE_MCP] - xy[WRIST]))


def pinch_distance(xy):
    """Расстояние между кончиками большого и указательного пальцев в длинах ладони."""
    return float(np.linalg.norm(xy[THUMB_TIP] - xy[INDEX_TIP])) / max(palm_length(xy), 1e-6)


def fingers_extended(xy):
    """Вытянуты ли все четыре пальца (кроме большого): так выглядит открытая ладонь."""
    tips = np.linalg.norm(xy[FINGERTIPS] - xy[WRIST], axis=1)
    pips = np.linalg.norm(xy[FINGER_PIPS] - xy[WRIST], axis=1)
    return bool((tips > EXTENDED_FINGER * np.maximum(pips, 1e-6)).all())


def palm_center(hand):
    """Центр ладони в долях кадра: от него считаются свайпы и прокрутка."""
    return hand.landmarks[PALM_POINTS, :2].mean(axis=0)


class GestureRecognizer:
    def __init__(self, model_path):
        path = model_path if model_path.is_absolute() else ROOT / model_path
        if not path.exists():
            raise SystemExit(f"Модель {path} не найдена. Обучи её: python -m src.experiments")
        artifact = joblib.load(path)
        self.model = artifact["model"]
        self.classes = list(self.model.classes_)
        self.name = artifact.get("name", path.stem)

    def predict(self, hand, aspect):
        """Самый вероятный жест и уверенность модели в нём."""
        features = to_features(hand_xy(hand, aspect)[None])
        proba = self.model.predict_proba(features)[0]
        best = int(np.argmax(proba))
        return self.classes[best], float(proba[best])


class OneEuroFilter:
    """Сглаживание дрожания (Casiez и др., «1€ Filter», CHI 2012).

    Когда рука почти неподвижна, фильтр сглаживает сильно и убирает дрожание.
    Когда рука движется быстро, сглаживает слабо, чтобы курсор не отставал.
    """

    def __init__(self, min_cutoff=1.0, beta=0.05, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, x, t):
        x = np.asarray(x, dtype=float)
        if self.t is None or t <= self.t:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = t - self.t
        dx = (x - self.x) / dt
        self.dx = self.dx + self._alpha(self.d_cutoff, dt) * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        self.x = self.x + self._alpha(cutoff, dt) * (x - self.x)
        self.t = t
        return self.x
