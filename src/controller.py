"""Логика управления: из жестов на кадрах — в команды.

Контроллер не знает про камеру и экран. Каждый кадр он получает руку (или None)
и время, а действия выполняет через объект actions. Поэтому его можно проверять
на записанных данных без камеры (tests/test_controller.py).

Режимы:
    idle    — ожидание: жесты запускают команды, ладонью можно сделать свайп;
    cursor  — курсор следует за рукой; щипок: коротко — левый клик, с движением —
              перетаскивание, долго на месте — правый клик;
    scroll  — прокрутка, пока держится жест прокрутки.
Управление можно выключить: тогда работает только жест включения.
"""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.actions import COMMAND_NAMES
from src.recognizer import OneEuroFilter, fingers_extended, hand_xy, palm_center, pinch_distance

ONE_SHOT = {"play_pause", "mute", "next_slide", "prev_slide"}
REPEATING = {"volume_up", "volume_down"}
OPEN_HAND = "palm"           # свайп делается открытой ладонью
TOGGLE_MAX_SPEED = 0.6       # ладонь для выключения должна быть почти неподвижной, долей кадра в секунду
SCROLL_FULL_SPEED_AT = 0.2   # отклонение руки (доля кадра) сверх мёртвой зоны, при котором прокрутка максимальна
MODE_NAMES = {"idle": "команды", "cursor": "курсор", "scroll": "прокрутка"}
# Относительный курсор (скорости — в долях ширины кадра в секунду)
STILL_SPEED = 0.01           # медленнее — считаем руку неподвижной, курсор стоит
ACCEL_FROM, ACCEL_TO = 0.05, 0.6   # между этими скоростями ускорение растёт от 1 до acceleration
HAND_GAP_S = 0.15            # рука пропадала дольше — следующий кадр начинает движение заново


@dataclass
class Status:
    """Состояние для окна программы."""
    enabled: bool = True
    mode: str = "idle"
    hand: bool = False
    gesture: str | None = None   # устойчивый жест, по которому работают команды
    label: str | None = None     # самый вероятный жест на текущем кадре
    confidence: float = 0.0
    pinch: bool = False
    toggle_progress: float = 0.0
    dwell_progress: float = 0.0
    press_progress: float = 0.0  # сколько осталось держать щипок до правого клика
    message: str = ""
    message_t: float = -math.inf


class GestureController:
    def __init__(self, settings, recognizer, actions, screen, debug=False):
        self.s = settings
        self.debug = debug
        self.recognizer = recognizer
        self.actions = actions
        self.screen_w, self.screen_h = screen
        self.commands = settings["commands"]
        self.toggle_gesture = next((g for g, a in self.commands.items() if a == "toggle"), None)
        self.cursor_filter = OneEuroFilter(settings["cursor"]["smoothing"], settings["cursor"]["responsiveness"])
        self.status = Status()

        self.candidate = None            # жест, который держится сейчас, но ещё не достаточно долго
        self.candidate_since = 0.0
        self.stable = None
        self.last_seen = -math.inf
        self.last_command_t = {}
        self.repeat_next = None
        self.toggle_start = None
        self.toggle_fired = False
        self.prev_center = None
        self.prev_t = None
        self.history = deque()           # (время, x центра ладони, открыта ли рука) для свайпов
        self.near_miss = None            # почти свайп, который не засчитан (для режима --debug)
        self.swipe_until = -math.inf
        self.last_pos = None
        self.cursor_pos = np.array([screen[0] / 2, screen[1] / 2], float)
        self.prev_hand = None            # прошлое положение руки для относительного курсора
        self.prev_t_hand = 0.0
        self.pinch_state = None          # состояние щипка, см. _pinch
        self.pinch_since = 0.0
        self.pinch_pos = None
        self.dwell_anchor = None
        self.dwell_since = 0.0
        self.dwell_done = True
        self.scroll_origin = 0.0
        self.scroll_last_t = 0.0
        self.scroll_acc = 0.0

    # ---------- Главный шаг ----------

    def update(self, hand, t, aspect):
        """Обрабатывает один кадр. hand — рука или None, aspect — ширина кадра / высота."""
        st = self.status
        st.hand = hand is not None
        if hand is None:
            if t - self.last_seen > self.s["timing"]["hand_lost_s"]:
                self._leave_mode()
                self.candidate = self.stable = st.gesture = st.label = None
                self.history.clear()
                self.toggle_start, st.toggle_progress = None, 0.0
            return st

        self.last_seen = t
        label, confidence = self.recognizer.predict(hand, aspect)
        st.label, st.confidence = label, confidence
        raw = label if confidence >= self.s["model"]["min_confidence"] else None
        changed = self._update_stable(raw, t)
        center = palm_center(hand)
        self._update_toggle(center, t)
        if not st.enabled:
            return st

        if st.mode == "cursor":
            self._cursor(hand, aspect, t)
        elif st.mode == "scroll":
            self._scroll(center, t)
        if st.mode == "idle":
            if changed:
                self._start_gesture(self.stable, center, t)
            else:
                self._hold_gesture(t)
            # Свайп делается открытой ладонью. Модель на смазанном кадре может её не узнать,
            # поэтому открытой считаем и руку, у которой по точкам вытянуты четыре пальца
            is_open = label == OPEN_HAND or fingers_extended(hand_xy(hand, aspect))
            self._swipe(center, is_open, t)
        return st

    def toggle(self, t):
        """Включить или выключить управление (жестом или клавишей в окне)."""
        st = self.status
        st.enabled = not st.enabled
        self._leave_mode()
        self._message("управление включено" if st.enabled else "управление выключено", t)

    # ---------- Устойчивый жест ----------

    def _update_stable(self, raw, t):
        """Жест становится устойчивым, если держится hold_s секунд. Возвращает True при смене."""
        if raw != self.candidate:
            self.candidate, self.candidate_since = raw, t
        if raw != self.stable and t - self.candidate_since >= self.s["timing"]["hold_s"]:
            self.stable = self.status.gesture = raw
            self.repeat_next = None
            return True
        return False

    def _update_toggle(self, center, t):
        st = self.status
        moving = False
        if self.prev_center is not None and t > self.prev_t:
            moving = np.linalg.norm(center - self.prev_center) / (t - self.prev_t) > TOGGLE_MAX_SPEED
        self.prev_center, self.prev_t = center, t

        if self.toggle_gesture is None or self.stable != self.toggle_gesture:
            self.toggle_start, self.toggle_fired, st.toggle_progress = None, False, 0.0
            return
        if self.toggle_start is None or moving:
            # Если ладонь двигается (например, это свайп), отсчёт начинается заново
            self.toggle_start = t
        progress = (t - self.toggle_start) / self.s["timing"]["toggle_hold_s"]
        if progress >= 1 and not self.toggle_fired:
            self.toggle_fired = True
            self.toggle(t)
        st.toggle_progress = 0.0 if self.toggle_fired else min(progress, 1.0)

    # ---------- Режим команд ----------

    def _start_gesture(self, gesture, center, t):
        action = self.commands.get(gesture, "none") if gesture else "none"
        if action in ONE_SHOT:
            self._command(action, t)
        elif action in REPEATING:
            self._command(action, t)
            self.repeat_next = t + self.s["timing"]["repeat_s"]
        elif action == "cursor":
            self._enter_cursor(t)
        elif action == "scroll":
            self.status.mode = "scroll"
            self.scroll_origin, self.scroll_last_t, self.scroll_acc = float(center[1]), t, 0.0
            self._message("прокрутка", t)

    def _hold_gesture(self, t):
        if self.repeat_next is not None and t >= self.repeat_next:
            self._command(self.commands[self.stable], t, check_cooldown=False)
            self.repeat_next += self.s["timing"]["repeat_s"]

    def _command(self, action, t, check_cooldown=True):
        last = self.last_command_t.get(action, -math.inf)
        if check_cooldown and action in ONE_SHOT and t - last < self.s["timing"]["command_cooldown_s"]:
            return
        self.actions.command(action)
        self.last_command_t[action] = t
        self._message(COMMAND_NAMES[action], t)

    def _swipe(self, center, is_open, t):
        sw = self.s["swipe"]
        if not sw["enabled"]:
            return
        self.history.append((t, float(center[0]), is_open))
        while self.history and t - self.history[0][0] > sw["max_time_s"]:
            self.history.popleft()
        # Хватает двух кадров: на слабой камере при быстром движении рука смазывается,
        # и MediaPipe находит её только в начале и в конце свайпа
        if t < self.swipe_until or len(self.history) < 2:
            return
        dx = self.history[-1][1] - self.history[0][1]
        open_share = float(np.mean([h[2] for h in self.history]))
        if abs(dx) >= sw["distance"] and open_share >= 0.5:
            # Кадр зеркальный, поэтому dx < 0 — рука ушла влево с точки зрения человека
            action = self.commands["swipe_left" if dx < 0 else "swipe_right"]
            if action != "none":
                self._command(action, t, check_cooldown=False)
            self.swipe_until = t + sw["cooldown_s"]
            self.history.clear()
            self.toggle_start = None
            self.near_miss = None
        elif self.debug:
            self._track_near_miss(dx, open_share, t)

    def _track_near_miss(self, dx, open_share, t):
        """Режим --debug: одна строка на каждое движение, похожее на свайп, но не засчитанное."""
        sw = self.s["swipe"]
        if abs(dx) >= 0.6 * sw["distance"]:
            if self.near_miss is None or abs(dx) > self.near_miss["dx"]:
                self.near_miss = {"dx": abs(dx), "open": open_share, "frames": len(self.history)}
            self.near_miss["t"] = t
        elif self.near_miss is not None and t - self.near_miss["t"] > 0.3:
            m = self.near_miss
            reasons = []
            if m["dx"] < sw["distance"]:
                reasons.append(f"сдвиг {m['dx']:.2f}, нужно {sw['distance']}")
            if m["open"] < 0.5:
                reasons.append(f"открытая ладонь только в {m['open']:.0%} кадров, нужно 50%")
            print(f"  свайп не засчитан ({m['frames']} кадров с рукой): {'; '.join(reasons)}")
            self.near_miss = None

    # ---------- Режим курсора ----------

    def _enter_cursor(self, t):
        self.status.mode = "cursor"
        self.cursor_filter.reset()
        self.last_pos = None
        self.pinch_state = None
        self.prev_hand = None
        # Относительный режим продолжает с того места, где сейчас курсор
        current = self.actions.current_position()
        self.cursor_pos = np.array(current if current is not None else (self.screen_w / 2, self.screen_h / 2), float)
        # Клик задержкой срабатывает только после того, как курсор хоть раз сдвинулся
        self.dwell_anchor, self.dwell_done = None, True
        self._message("режим курсора", t)

    def _cursor(self, hand, aspect, t):
        c = self.s["cursor"]
        st = self.status
        if self.prev_hand is not None and t - self.prev_t_hand > HAND_GAP_S:
            # Рука пропадала: иначе фильтр плавно «доедет» до нового места, и курсор уползёт
            self.cursor_filter.reset()
            self.prev_hand = None
        # Центр ладони почти не двигается при щипке, а среднее пяти точек дрожит меньше одной.
        # Фильтр работает в долях кадра, поэтому его настройки не зависят от размера экрана
        hand_pos = self.cursor_filter(palm_center(hand), t)
        if c["mode"] == "absolute":
            pos = self._absolute(hand_pos)
        else:
            pos = self._relative(hand_pos, aspect, t)

        self._pinch(pinch_distance(hand_xy(hand, aspect)), pos, t)
        # Пока пальцы сведены и ещё неясно, клик это или перетаскивание, курсор стоит на месте
        frozen = self.pinch_state in ("pending", "held")
        if not frozen and (self.last_pos is None or np.linalg.norm(pos - self.last_pos) >= c["min_move_px"]):
            self.actions.move(*pos)
            self.last_pos = pos
        if c["dwell_click"] and self.pinch_state is None:
            self._dwell(pos, t)
        else:
            st.dwell_progress = 0.0

    def _absolute(self, hand_pos):
        """Рамка в кадре растягивается на весь экран."""
        left, top, right, bottom = self.s["cursor"]["active_zone"]
        u = min(max((hand_pos[0] - left) / (right - left), 0.0), 1.0)
        v = min(max((hand_pos[1] - top) / (bottom - top), 0.0), 1.0)
        return np.array([u * (self.screen_w - 1), v * (self.screen_h - 1)])

    def _relative(self, hand_pos, aspect, t):
        """Как тачпад с ускорением: курсор сдвигается вслед за движением руки."""
        c = self.s["cursor"]
        if self.prev_hand is None or t - self.prev_t_hand > HAND_GAP_S:
            # Рука только появилась или пропадала: начинаем отсюда, без прыжка курсора
            self.prev_hand, self.prev_t_hand = hand_pos, t
            return self.cursor_pos.copy()
        # x в долях ширины кадра, y в долях высоты: переводим y в те же единицы, что и x
        delta = (hand_pos - self.prev_hand) * np.array([1.0, 1.0 / aspect])
        dt = t - self.prev_t_hand
        self.prev_hand, self.prev_t_hand = hand_pos, t
        speed = float(np.linalg.norm(delta)) / max(dt, 1e-3)
        if speed < STILL_SPEED:
            return self.cursor_pos.copy()
        # Ускорение: медленно — коэффициент speed, быстро — в acceleration раз больше
        ramp = min(max((speed - ACCEL_FROM) / (ACCEL_TO - ACCEL_FROM), 0.0), 1.0)
        gain = c["speed"] * (1 + (c["acceleration"] - 1) * ramp)
        self.cursor_pos = np.clip(
            self.cursor_pos + delta * self.screen_w * gain, 0, [self.screen_w - 1, self.screen_h - 1]
        )
        return self.cursor_pos.copy()

    def _pinch(self, distance, pos, t):
        """Щипок как на сенсорном экране: короткий — левый клик, с движением —
        перетаскивание, долгий на месте — правый клик.

        Состояния: None — пальцы разведены; pending — сведены, ждём, что будет дальше;
        drag — идёт перетаскивание; held — правый клик сделан, ждём, пока пальцы разведут.
        """
        c = self.s["cursor"]
        st = self.status
        if self.pinch_state is None:
            if distance < c["pinch_close"]:
                self.pinch_state, self.pinch_since = "pending", t
                self.pinch_pos = pos if self.last_pos is None else self.last_pos
                st.pinch = True
            return
        if distance > c["pinch_open"]:
            if self.pinch_state == "pending":
                self.actions.click()
                self._message("клик", t)
            elif self.pinch_state == "drag":
                self.actions.mouse_up()
            if self.pinch_state in ("pending", "held"):
                # Пока пальцы были сведены, курсор стоял: не даём ему потом прыгнуть
                self.cursor_pos = np.array(self.pinch_pos, float)
            self.pinch_state, st.pinch, st.press_progress = None, False, 0.0
            return
        if self.pinch_state == "pending":
            if np.linalg.norm(pos - self.pinch_pos) > c["drag_threshold_px"]:
                # Рука сдвинулась со сведёнными пальцами: нажимаем кнопку там, где начали
                self.actions.move(*self.pinch_pos)
                self.actions.mouse_down()
                self.pinch_state = "drag"
                self._message("перетаскивание", t)
            elif c["right_click"] and t - self.pinch_since >= c["long_press_s"]:
                self.actions.right_click()
                self.pinch_state = "held"
                self._message("правый клик", t)
        held = self.pinch_state == "pending" and c["right_click"]
        st.press_progress = min((t - self.pinch_since) / c["long_press_s"], 1.0) if held else 0.0

    def _dwell(self, pos, t):
        c = self.s["cursor"]
        st = self.status
        if self.dwell_anchor is None:
            self.dwell_anchor, self.dwell_since = pos, t
        elif np.linalg.norm(pos - self.dwell_anchor) > c["dwell_radius_px"]:
            self.dwell_anchor, self.dwell_since, self.dwell_done = pos, t, False
        progress = (t - self.dwell_since) / c["dwell_s"]
        if progress >= 1 and not self.dwell_done:
            self.dwell_done = True
            self.actions.click()
            self._message("клик", t)
        st.dwell_progress = 0.0 if self.dwell_done else min(progress, 1.0)

    # ---------- Режим прокрутки ----------

    def _scroll(self, center, t):
        if self.commands.get(self.stable) != "scroll":
            self.status.mode = "idle"
            return
        s = self.s["scroll"]
        dt = t - self.scroll_last_t
        self.scroll_last_t = t
        # Рука выше точки, где начали, — прокрутка вверх (положительная), ниже — вниз
        offset = self.scroll_origin - float(center[1])
        if abs(offset) > s["dead_zone"]:
            strength = min((abs(offset) - s["dead_zone"]) / SCROLL_FULL_SPEED_AT, 1.0)
            self.scroll_acc += math.copysign(strength * s["speed"] * dt, offset)
        ticks = int(self.scroll_acc)
        if ticks:
            self.actions.scroll(ticks)
            self.scroll_acc -= ticks

    # ---------- Общее ----------

    def _leave_mode(self):
        st = self.status
        if st.mode == "cursor":
            self.actions.release_all()
            st.pinch = False
            self.pinch_state = None
        st.mode = "idle"
        st.dwell_progress = st.press_progress = 0.0

    def _message(self, text, t):
        self.status.message, self.status.message_t = text, t
