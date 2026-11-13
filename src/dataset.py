"""Загрузка ключевых точек из всех источников в общий формат.

Источники:
    data/hagrid_landmarks.csv  разметка HaGRID (python -m src.convert_hagrid)
    data/own_landmarks.csv     записи скрипта src/collect_data.py
    data/own/*.csv             записи со страницы web/collect.html
"""

import numpy as np
import pandas as pd

from src.config import DATA_DIR, NUM_LANDMARKS

HAGRID_CSV = DATA_DIR / "hagrid_landmarks.csv"
OWN_CSV = DATA_DIR / "own_landmarks.csv"
OWN_DIR = DATA_DIR / "own"

X_COLS = [f"x{i}" for i in range(NUM_LANDMARKS)]
Y_COLS = [f"y{i}" for i in range(NUM_LANDMARKS)]
# aspect — отношение ширины кадра к высоте; у HaGRID оно неизвестно
COLUMNS = ["source", "split", "user_id", "label", "handedness", "aspect"] + X_COLS + Y_COLS


def load_hagrid(path=HAGRID_CSV):
    df = pd.read_csv(path, dtype={"user_id": str})
    df["source"] = "hagrid"
    df["handedness"] = np.nan
    df["aspect"] = np.nan
    return df[COLUMNS]


def load_own(path=OWN_CSV, folder=OWN_DIR):
    files = [path] if path.exists() else []
    if folder.exists():
        files += sorted(folder.glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=COLUMNS)

    df = pd.concat([pd.read_csv(f, dtype={"user_id": str, "session": str}) for f in files], ignore_index=True)
    # Если человек скачал файл со страницы дважды, второй файл повторяет строки первого
    df = df.drop_duplicates(ignore_index=True)
    df["source"] = "own"
    df["split"] = "own"
    df["aspect"] = df["width"] / df["height"]
    return df[COLUMNS]


def load_all():
    return pd.concat([load_hagrid(), load_own()], ignore_index=True)


def landmarks_xy(df):
    """Массив точек (N, 21, 2).

    MediaPipe даёт x в долях ширины кадра, а y в долях высоты. Для своих записей
    x умножается на ширину/высоту, и обе оси получаются в одних единицах.
    Для HaGRID размеры кадров неизвестны, там координаты остаются как есть.
    """
    xy = np.stack([df[X_COLS].to_numpy(float), df[Y_COLS].to_numpy(float)], axis=-1)
    aspect = df["aspect"].astype(float).fillna(1.0).to_numpy()
    xy[:, :, 0] *= aspect[:, None]
    return xy
