"""Нормализация ключевых точек руки."""

import numpy as np

WRIST = 0
INDEX_MCP = 5    # основание указательного пальца
MIDDLE_MCP = 9   # основание среднего пальца
PINKY_MCP = 17   # основание мизинца
FINGERTIPS = {"большой": 4, "указательный": 8, "средний": 12, "безымянный": 16, "мизинец": 20}

# Аугментация, с которой обучаются все модели проекта
DEFAULT_AUGMENT = {"mirror": True, "stretch": 0.4, "rotate": 15, "noise": 0.02}


def normalize(xy):
    """Переносит запястье в начало координат и делит на длину ладони.

    Длина ладони — расстояние от запястья до основания среднего пальца.
    После этого координаты не зависят от того, где рука в кадре и как далеко от камеры.
    Поворот специально не выравнивается: иначе like и dislike стали бы одинаковыми.
    """
    centered = xy - xy[:, WRIST:WRIST + 1]
    palm = np.linalg.norm(centered[:, MIDDLE_MCP], axis=1)
    return centered / np.maximum(palm, 1e-6)[:, None, None]


def to_features(xy):
    """Признаки для классификатора: нормализованные точки, вытянутые в вектор из 42 чисел."""
    return normalize(xy).reshape(len(xy), -1)


def augment(xy, rng, mirror=True, stretch=0.4, rotate=15, noise=0.02):
    """Случайные искажения точек для обучения. Возвращает нормализованные точки.

    mirror  — отразить половину рук, чтобы модель не зависела от того, левая рука или правая;
    stretch — растянуть по горизонтали в exp(±stretch) раз, потому что размер кадров HaGRID неизвестен;
    rotate  — повернуть на угол до ±rotate градусов (немного, чтобы like не превратился в dislike);
    noise   — сдвинуть каждую точку на случайную величину, в долях длины ладони.
    """
    out = normalize(xy)
    n = len(out)
    if mirror:
        out[rng.random(n) < 0.5, :, 0] *= -1
    if stretch:
        out[:, :, 0] *= np.exp(rng.uniform(-stretch, stretch, n))[:, None]
    if rotate:
        angle = np.radians(rng.uniform(-rotate, rotate, n))[:, None]
        x, y = out[:, :, 0].copy(), out[:, :, 1].copy()
        out[:, :, 0] = np.cos(angle) * x - np.sin(angle) * y
        out[:, :, 1] = np.sin(angle) * x + np.cos(angle) * y
    if noise:
        out += rng.normal(0, noise, out.shape)
    # Растяжение и шум меняют длину ладони и сдвигают запястье, поэтому нормализуем ещё раз
    return normalize(out)


def canonical_side(xy):
    """Отражает руки так, чтобы левая и правая выглядели одинаково.

    Обход «запястье → основание указательного → основание мизинца» у левой и правой руки
    идёт в разные стороны, как у зеркальных отражений, и не зависит от поворота руки в кадре.
    Знак этого обхода — знак векторного произведения. Ожидает нормализованные точки
    (запястье в начале координат).
    """
    index, pinky = xy[:, INDEX_MCP], xy[:, PINKY_MCP]
    cross = index[:, 0] * pinky[:, 1] - index[:, 1] * pinky[:, 0]
    out = xy.copy()
    out[cross < 0, :, 0] *= -1
    return out
