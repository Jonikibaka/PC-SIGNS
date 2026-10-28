"""Общие настройки проекта: пути и список жестов."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

# Жесты, которые распознаёт классификатор, и команды, которые за ними стоят.
# Названия совпадают с классами HaGRID, чтобы не переименовывать разметку.
GESTURES = {
    "one": "движение курсора",
    "fist": "перетаскивание",
    "peace": "прокрутка",
    "palm": "вкл/выкл управления",
    "like": "громкость +",
    "dislike": "громкость -",
    "no_gesture": "нет команды",
}
CLASSES = list(GESTURES)

# MediaPipe находит на руке 21 ключевую точку
NUM_LANDMARKS = 21
