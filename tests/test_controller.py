"""Проверка логики управления без камеры.

Запуск из корня проекта:
    python -m tests.test_controller

Вместо камеры контроллер получает настоящие руки из своих записей, 30 кадров в секунду.
Вместо мыши и клавиатуры — DryRunActions, который только запоминает действия.
"""

import copy
import tempfile
import traceback
from pathlib import Path

import numpy as np

from src.actions import DryRunActions
from src.controller import GestureController
from src.dataset import X_COLS, Y_COLS, landmarks_xy, load_own
from src.features import to_features
from src.hand_tracker import Hand
from src.recognizer import GestureRecognizer
from src.settings import DEFAULTS, SETTINGS_PATH, SettingsError, load_settings

FPS = 30
SCREEN = (1920, 1080)
RECOGNIZER = GestureRecognizer(Path("models/gesture_classifier.joblib"))


def pick_samples():
    """Для каждого жеста — запись, которую модель распознаёт увереннее всего."""
    own = load_own()
    proba = RECOGNIZER.model.predict_proba(to_features(landmarks_xy(own)))
    samples = {}
    for c in RECOGNIZER.classes:
        k = RECOGNIZER.classes.index(c)
        idx = np.flatnonzero(own["label"].to_numpy() == c)
        best = idx[np.argmax(proba[idx, k])]
        row = own.iloc[best]
        landmarks = np.c_[row[X_COLS].to_numpy(float), row[Y_COLS].to_numpy(float), np.zeros(21)]
        samples[c] = Hand(landmarks.astype(np.float32), row["handedness"], 1.0)
    aspect = float(own["aspect"].iloc[0])
    return samples, aspect


S, ASPECT = pick_samples()


def moved(hand, dx=0.0, dy=0.0):
    return Hand(hand.landmarks + np.array([dx, dy, 0], dtype=np.float32), hand.handedness, hand.score)


def pinched(hand):
    """Та же рука, но кончик большого пальца прижат к кончику указательного."""
    landmarks = hand.landmarks.copy()
    landmarks[4, :2] = landmarks[8, :2] + np.array([0.004, 0.0])
    return Hand(landmarks, hand.handedness, hand.score)


class Sim:
    def __init__(self, **overrides):
        settings = copy.deepcopy(DEFAULTS)
        for section, values in overrides.items():
            settings[section].update(values)
        self.actions = DryRunActions(verbose=False)
        self.ctrl = GestureController(settings, RECOGNIZER, self.actions, SCREEN)
        self.t = 0.0

    def run(self, hand, seconds):
        """hand — рука, None или функция от доли пройденного времени (0..1)."""
        n = int(round(seconds * FPS))
        for i in range(n):
            h = hand(i / max(n - 1, 1)) if callable(hand) else hand
            self.ctrl.update(h, self.t, ASPECT)
            self.t += 1 / FPS
        return self

    def entries(self, kind):
        return [e for e in self.actions.log if e[0] == kind]

    def commands(self):
        return [e[1] for e in self.entries("command")]


# ---------- Тесты ----------

def test_settings_file_matches_defaults():
    assert load_settings(SETTINGS_PATH) == DEFAULTS, "settings.toml и DEFAULTS в src/settings.py разошлись"


def test_bad_settings_are_reported():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "settings.toml"
        path.write_text('[commands]\nfist = "jump"\n', encoding="utf-8")
        try:
            load_settings(path)
        except SettingsError as e:
            assert "jump" in str(e)
        else:
            raise AssertionError("неизвестное действие должно давать ошибку")


def test_one_shot_command_fires_once():
    sim = Sim().run(S["fist"], 1.0)
    assert sim.commands() == ["play_pause"], sim.commands()
    sim.run(S["no_gesture"], 1.0).run(S["fist"], 1.0)
    assert sim.commands() == ["play_pause", "play_pause"], sim.commands()


def test_volume_repeats_while_held():
    sim = Sim().run(S["like"], 1.3)
    n = sim.commands().count("volume_up")
    assert 3 <= n <= 5, sim.commands()


def test_relaxed_hand_does_nothing():
    sim = Sim().run(S["no_gesture"], 3.0)
    assert sim.actions.log == [], sim.actions.log


def test_palm_toggles_control():
    sim = Sim().run(S["palm"], 1.6)
    assert not sim.ctrl.status.enabled, "неподвижная ладонь должна выключать управление"
    sim.run(S["fist"], 1.0)
    assert sim.commands() == [], "выключенное управление не должно выполнять команды"
    sim.run(S["no_gesture"], 0.5).run(S["palm"], 1.6)
    assert sim.ctrl.status.enabled
    sim.run(S["fist"], 1.0)
    assert sim.commands() == ["play_pause"], sim.commands()


def test_cursor_follows_hand():
    sim = Sim().run(S["one"], 0.5)
    assert sim.ctrl.status.mode == "cursor"
    sim.run(lambda f: moved(S["one"], dx=0.15 * f), 0.5).run(moved(S["one"], dx=0.15), 0.3)
    xs = [e[1] for e in sim.entries("move")]
    assert xs and xs[-1] > xs[0] + 200, "курсор должен уехать вправо вслед за рукой"
    sim.run(None, 0.6)
    assert sim.ctrl.status.mode == "idle", "без руки режим курсора должен закончиться"


def test_fast_movement_moves_cursor_farther():
    """Относительный курсор с ускорением: то же движение руки, сделанное быстро, уводит курсор дальше."""
    def travel(seconds):
        sim = Sim()
        sim.actions.position = (0, 540)
        sim.run(S["one"], 0.5).run(lambda f: moved(S["one"], dx=0.1 * f), seconds).run(moved(S["one"], dx=0.1), 0.3)
        return sim.actions.position[0]
    fast, slow = travel(0.15), travel(2.0)
    assert fast > 3 * slow, (fast, slow)


def test_hand_back_in_frame_does_not_jump_cursor():
    """Убрал руку и вернул в другом месте (как переставить мышь на коврике) — курсор стоит."""
    sim = Sim().run(S["one"], 0.5).run(S["one"], 0.5)
    before = sim.actions.position
    sim.run(None, 0.2).run(moved(S["one"], dx=0.2, dy=0.1), 0.5)
    after = sim.actions.position
    assert sim.ctrl.status.mode == "cursor"
    assert abs(after[0] - before[0]) < 10 and abs(after[1] - before[1]) < 10, (before, after)


def test_absolute_mode_maps_frame_zone_to_screen():
    sim = Sim(cursor={"mode": "absolute"}).run(S["one"], 0.5)
    left, top, right, bottom = DEFAULTS["cursor"]["active_zone"]
    cx, cy = S["one"].landmarks[[0, 5, 9, 13, 17], :2].mean(axis=0)
    # Сдвигаем руку так, чтобы центр ладони оказался в середине рамки
    sim.run(moved(S["one"], dx=(left + right) / 2 - cx, dy=(top + bottom) / 2 - cy), 1.0)
    x, y = sim.actions.position
    assert abs(x - SCREEN[0] / 2) < 40 and abs(y - SCREEN[1] / 2) < 40, (x, y)


def test_still_hand_does_not_shake_cursor():
    """Неподвижная рука с шумом, как у MediaPipe (1–2 пикселя камеры): курсор не должен дрожать."""
    rng = np.random.default_rng(0)
    sim = Sim().run(S["one"], 1.0)
    before = len(sim.entries("move"))

    def noisy(_):
        noise = rng.normal(0, 0.003, (21, 2)).astype(np.float32)
        return Hand(S["one"].landmarks + np.c_[noise, np.zeros(21, np.float32)], "Right", 1.0)

    sim.run(noisy, 2.0)
    xs = np.array([e[1:] for e in sim.entries("move")[before:]], dtype=float)
    spread = np.ptp(xs, axis=0).max() if len(xs) else 0.0
    # С настройками по умолчанию разброс около 4 пикселей, почти без сглаживания — около 22
    assert spread < 10, f"неподвижный курсор гуляет на {spread:.0f} пикселей"


def test_quick_pinch_is_left_click():
    sim = Sim().run(S["one"], 0.5).run(pinched(S["one"]), 0.3).run(S["one"], 0.3)
    assert len(sim.entries("click")) == 1, sim.actions.log[-5:]
    assert sim.entries("mouse_down") == [] and sim.entries("right_click") == []


def test_pinch_and_move_is_drag():
    sim = Sim().run(S["one"], 0.5).run(pinched(S["one"]), 0.1)
    sim.run(lambda f: pinched(moved(S["one"], dx=0.1 * f)), 0.4)
    assert len(sim.entries("mouse_down")) == 1 and sim.actions.pressed, "движение со щипком — перетаскивание"
    sim.run(moved(S["one"], dx=0.1), 0.3)
    assert len(sim.entries("mouse_up")) == 1 and not sim.actions.pressed
    assert sim.entries("click") == [] and sim.entries("right_click") == []


def test_long_pinch_is_right_click():
    sim = Sim().run(S["one"], 0.5).run(pinched(S["one"]), 1.2)
    assert len(sim.entries("right_click")) == 1, sim.actions.log[-5:]
    sim.run(S["one"], 0.3)
    assert sim.entries("click") == [] and sim.entries("mouse_down") == [], "после правого клика левого быть не должно"


def test_drag_is_released_when_hand_is_lost():
    sim = Sim().run(S["one"], 0.5).run(pinched(S["one"]), 0.1)
    sim.run(lambda f: pinched(moved(S["one"], dx=0.1 * f)), 0.4)
    assert sim.actions.pressed
    sim.run(None, 0.6)
    assert not sim.actions.pressed, "кнопка мыши не должна остаться зажатой"


def test_scroll_follows_hand_height():
    sim = Sim().run(S["peace"], 0.4)
    assert sim.ctrl.status.mode == "scroll"
    sim.run(lambda f: moved(S["peace"], dy=-0.15 * f), 1.0)
    up = sum(e[1] for e in sim.entries("scroll"))
    assert up > 0, "поднятая рука должна прокручивать вверх"
    sim.run(lambda f: moved(S["peace"], dy=-0.15 + 0.3 * f), 1.0)
    assert any(e[1] < 0 for e in sim.entries("scroll")), "опущенная рука должна прокручивать вниз"


def test_swipe_fires_once_and_return_is_ignored():
    sim = Sim().run(lambda f: moved(S["palm"], dx=-0.35 * f), 0.25)
    assert sim.commands() == ["next_slide"], sim.commands()
    sim.run(lambda f: moved(S["palm"], dx=-0.35 + 0.35 * f), 0.25)
    assert sim.commands() == ["next_slide"], "обратное движение не должно листать назад"
    assert sim.ctrl.status.enabled, "свайп не должен выключать управление"


def test_swipe_with_motion_blur():
    """Слабая камера: при быстром движении рука видна только в начале и в конце свайпа."""
    sim = Sim().run(S["palm"], 1 / FPS).run(None, 0.2).run(moved(S["palm"], dx=-0.3), 1 / FPS)
    assert sim.commands() == ["next_slide"], sim.commands()


def test_short_swipe_counts():
    """Свайп на пятую часть кадра — типичная длина по живому запуску."""
    sim = Sim().run(lambda f: moved(S["palm"], dx=0.22 * f), 0.35)
    assert sim.commands() == ["prev_slide"], sim.commands()


def test_fast_move_with_closed_hand_is_not_a_swipe():
    """Быстро завести в кадр кулак или палец вниз — это не свайп."""
    for gesture in ("fist", "dislike", "one"):
        sim = Sim().run(lambda f, g=gesture: moved(S[g], dx=-0.35 * f), 0.25)
        assert "next_slide" not in sim.commands(), (gesture, sim.commands())


def test_slow_hand_movement_is_not_a_swipe():
    """Медленно перенести руку через кадр — это не свайп."""
    sim = Sim().run(lambda f: moved(S["palm"], dx=-0.3 * f), 2.0)
    assert sim.commands() == [], sim.commands()


def test_dwell_click():
    sim = Sim(cursor={"dwell_click": True}).run(S["one"], 0.5)
    sim.run(lambda f: moved(S["one"], dx=0.1 * f), 0.3).run(moved(S["one"], dx=0.1), 1.6)
    assert len(sim.entries("click")) == 1, sim.actions.log[-5:]


def test_dwell_does_not_click_without_movement():
    sim = Sim(cursor={"dwell_click": True}).run(S["one"], 2.0)
    assert sim.entries("click") == [], "клик задержкой не должен срабатывать сразу после входа в режим"


def test_commands_can_be_remapped():
    sim = Sim(commands={"fist": "mute"}).run(S["fist"], 1.0)
    assert sim.commands() == ["mute"], sim.commands()


def main():
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok    {name}")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed} из {len(tests)} тестов прошли")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
