"""Настройки системы управления: значения по умолчанию и чтение settings.toml."""

import copy
import tomllib

from src.config import CLASSES, ROOT

SETTINGS_PATH = ROOT / "settings.toml"

ACTIONS = {"cursor", "scroll", "toggle", "play_pause", "volume_up", "volume_down", "mute", "next_slide", "prev_slide", "none"}
SWIPES = ("swipe_left", "swipe_right")

# Должны совпадать с settings.toml: это проверяет tests/test_controller.py
DEFAULTS = {
    "model": {"path": "models/gesture_classifier.joblib", "min_confidence": 0.75},
    "camera": {"index": 0},
    "timing": {"hold_s": 0.25, "toggle_hold_s": 1.0, "command_cooldown_s": 0.8, "repeat_s": 0.3, "hand_lost_s": 0.4},
    "commands": {
        "one": "cursor", "fist": "play_pause", "peace": "scroll", "palm": "toggle",
        "like": "volume_up", "dislike": "volume_down",
        "swipe_left": "next_slide", "swipe_right": "prev_slide",
    },
    "cursor": {
        "mode": "relative", "speed": 1.2, "acceleration": 6,
        "active_zone": [0.3, 0.3, 0.7, 0.7], "smoothing": 0.5, "responsiveness": 20, "min_move_px": 2,
        "pinch_close": 0.3, "pinch_open": 0.45,
        "drag_threshold_px": 30, "right_click": True, "long_press_s": 0.8,
        "dwell_click": False, "dwell_s": 1.0, "dwell_radius_px": 30,
    },
    "scroll": {"speed": 12, "dead_zone": 0.03},
    "swipe": {"enabled": True, "distance": 0.2, "max_time_s": 0.5, "cooldown_s": 1.0},
}


class SettingsError(ValueError):
    pass


def load_settings(path=SETTINGS_PATH):
    """Значения по умолчанию, поверх которых записано то, что есть в файле."""
    settings = copy.deepcopy(DEFAULTS)
    if path is None or not path.exists():
        return settings
    with open(path, "rb") as f:
        try:
            data = tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise SettingsError(f"{path.name}: ошибка в записи файла: {e}") from e

    for section, values in data.items():
        if section not in settings:
            raise SettingsError(f"{path.name}: неизвестный раздел [{section}]")
        for key, value in values.items():
            if key not in settings[section]:
                raise SettingsError(f"{path.name}: неизвестный параметр {key} в разделе [{section}]")
            settings[section][key] = value
    validate(settings, path.name)
    return settings


def validate(settings, source="settings.toml"):
    for gesture, action in settings["commands"].items():
        if gesture == "no_gesture":
            raise SettingsError(f"{source}: no_gesture означает «нет команды», ему нельзя назначить действие")
        if gesture not in CLASSES and gesture not in SWIPES:
            raise SettingsError(f"{source}: жеста {gesture} нет. Есть: {', '.join(CLASSES[:-1] + list(SWIPES))}")
        if action not in ACTIONS:
            raise SettingsError(f"{source}: у жеста {gesture} неизвестное действие {action}. Есть: {', '.join(sorted(ACTIONS))}")
        if gesture in SWIPES and action in {"cursor", "scroll", "toggle"}:
            raise SettingsError(f"{source}: свайпу нельзя назначить {action}, только разовую команду")

    cursor = settings["cursor"]
    if cursor["mode"] not in ("relative", "absolute"):
        raise SettingsError(f"{source}: mode в разделе [cursor] должен быть \"relative\" или \"absolute\"")
    if cursor["speed"] <= 0 or cursor["acceleration"] < 1:
        raise SettingsError(f"{source}: speed должна быть больше 0, acceleration — не меньше 1")
    left, top, right, bottom = cursor["active_zone"]
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise SettingsError(f"{source}: active_zone должна быть [лево, верх, право, низ] в пределах от 0 до 1")
    if settings["cursor"]["pinch_close"] >= settings["cursor"]["pinch_open"]:
        raise SettingsError(f"{source}: pinch_close должен быть меньше pinch_open")
    if not 0 <= settings["model"]["min_confidence"] <= 1:
        raise SettingsError(f"{source}: min_confidence должна быть от 0 до 1")
