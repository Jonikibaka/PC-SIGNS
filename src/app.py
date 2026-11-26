"""Управление компьютером жестами рук.

Запуск из корня проекта:
    python -m src.app             управление включено
    python -m src.app --dry-run   тестовый режим: только показывать, что было бы сделано

Окно программы: Esc — выход, пробел — включить или выключить управление.
Жесты и задержки настраиваются в settings.toml.
"""

import argparse
import time
from pathlib import Path

# src.camera должен импортироваться раньше cv2: он настраивает драйвер камеры
from src.camera import open_camera  # isort: skip

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.actions import DryRunActions, SystemActions, screen_size
from src.controller import MODE_NAMES, GestureController
from src.hand_tracker import HandTracker, draw_hand
from src.recognizer import INDEX_TIP, THUMB_TIP, GestureRecognizer, palm_center
from src.settings import SETTINGS_PATH, SettingsError, load_settings

WINDOW = "PC-SIGNS"
KEY_ESC, KEY_SPACE = 27, 32
MESSAGE_S = 1.5

# Цвета в BGR
WHITE, GRAY = (235, 235, 235), (150, 150, 150)
GREEN, BLUE, ORANGE, RED = (80, 200, 80), (214, 120, 42), (52, 104, 235), (60, 60, 230)


def parse_args():
    parser = argparse.ArgumentParser(description="Управление компьютером жестами рук")
    parser.add_argument("--dry-run", action="store_true", help="не нажимать клавиши и не двигать мышь, только показывать")
    parser.add_argument("--settings", type=Path, default=SETTINGS_PATH, help="файл настроек")
    parser.add_argument("--model", type=Path, help="файл модели вместо указанного в настройках")
    parser.add_argument("--camera", type=int, help="номер камеры вместо указанного в настройках")
    parser.add_argument("--debug", action="store_true", help="печатать, почему свайп засчитан или нет")
    return parser.parse_args()


def load_fonts():
    """Шрифт с кириллицей: Segoe UI из Windows или DejaVu Sans, который идёт с matplotlib."""
    for path in (Path("C:/Windows/Fonts/segoeui.ttf"), Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"):
        if path.exists():
            return {size: ImageFont.truetype(str(path), size) for size in (15, 22)}
    default = ImageFont.load_default()
    return {15: default, 22: default}


def draw_texts(frame, texts, fonts):
    """Рисует надписи через Pillow, потому что cv2.putText не умеет кириллицу."""
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for xy, text, size, color, anchor in texts:
        draw.text(xy, text, font=fonts[size], fill=color[::-1], anchor=anchor)
    frame[:] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def pixel(hand, index, w, h):
    x, y = hand.landmarks[index, :2]
    return int(x * w), int(y * h)


def draw_minimap(frame, position, screen, pressed, bottom):
    """Маленький экран в углу окна: куда поехал бы курсор в тестовом режиме."""
    h, w = frame.shape[:2]
    mw = 160
    mh = int(mw * screen[1] / screen[0])
    x0, y0 = w - mw - 10, bottom - mh - 10
    cv2.rectangle(frame, (x0, y0), (x0 + mw, y0 + mh), (30, 30, 30), -1)
    cv2.rectangle(frame, (x0, y0), (x0 + mw, y0 + mh), WHITE, 1)
    if position is not None:
        cx = x0 + int(position[0] / screen[0] * mw)
        cy = y0 + int(position[1] / screen[1] * mh)
        cv2.circle(frame, (cx, cy), 5, RED if pressed else WHITE, -1, cv2.LINE_AA)
    return x0, y0


def draw_overlay(frame, hand, st, settings, t, fps, fonts, dry_run, minimap=None):
    h, w = frame.shape[:2]
    cursor_mode = st.enabled and st.mode == "cursor"
    if hand is not None:
        draw_hand(frame, hand, (BLUE if cursor_mode else GREEN) if st.enabled else GRAY)
    if cursor_mode:
        if settings["cursor"]["mode"] == "absolute":
            left, top, right, bottom = settings["cursor"]["active_zone"]
            cv2.rectangle(frame, (int(left * w), int(top * h)), (int(right * w), int(bottom * h)), WHITE, 1, cv2.LINE_AA)
        if hand is not None:
            cv2.line(frame, pixel(hand, THUMB_TIP, w, h), pixel(hand, INDEX_TIP, w, h), RED if st.pinch else WHITE, 2, cv2.LINE_AA)
            # Курсор следует за центром ладони: показываем эту точку и кольца ожидания вокруг неё
            cx, cy = palm_center(hand)
            center = int(cx * w), int(cy * h)
            cv2.circle(frame, center, 5, WHITE, -1, cv2.LINE_AA)
            if st.dwell_progress > 0:
                cv2.ellipse(frame, center, (18, 18), -90, 0, 360 * st.dwell_progress, ORANGE, 3, cv2.LINE_AA)
            if st.press_progress > 0:
                cv2.ellipse(frame, center, (24, 24), -90, 0, 360 * st.press_progress, RED, 3, cv2.LINE_AA)

    show_message = bool(st.message) and t - st.message_t < MESSAGE_S
    panels = frame.copy()
    cv2.rectangle(panels, (0, 0), (w, 34), (0, 0, 0), -1)
    if show_message:
        cv2.rectangle(panels, (0, h - 44), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(panels, 0.55, frame, 0.45, 0, frame)

    state = "ВКЛ" if st.enabled else "ВЫКЛ"
    texts = [((10, 8), f"{state} · режим: {MODE_NAMES[st.mode]} · {fps:.0f} к/с", 15, GREEN if st.enabled else GRAY, "la")]
    if st.label is not None:
        sure = st.confidence >= settings["model"]["min_confidence"]
        texts.append(((w - 10, 8), f"{st.label} {st.confidence:.0%}", 15, WHITE if sure else GRAY, "ra"))
    elif not st.hand:
        texts.append(((w - 10, 8), "рука не найдена", 15, GRAY, "ra"))
    if dry_run:
        texts.append(((10, 42), "тестовый режим: команды не выполняются", 15, ORANGE, "la"))
    if st.toggle_progress > 0:
        y = h - 52 if show_message else h - 8
        cv2.rectangle(frame, (0, y - 6), (int(w * st.toggle_progress), y), ORANGE, -1)
        texts.append(((10, y - 30), "держи ладонь: " + ("выключение" if st.enabled else "включение"), 15, WHITE, "la"))
    if show_message:
        texts.append(((w // 2, h - 22), st.message, 22, WHITE, "mm"))
    if minimap is not None and cursor_mode:
        position, screen, pressed = minimap
        x0, y0 = draw_minimap(frame, position, screen, pressed, h - 44 if show_message else h)
        texts.append(((x0, y0 - 4), "курсор на экране", 15, WHITE, "lb"))
    draw_texts(frame, texts, fonts)


def main():
    args = parse_args()
    try:
        settings = load_settings(args.settings)
    except SettingsError as e:
        raise SystemExit(f"Ошибка в настройках: {e}")
    if args.model:
        settings["model"]["path"] = str(args.model)
    if args.camera is not None:
        settings["camera"]["index"] = args.camera

    recognizer = GestureRecognizer(Path(settings["model"]["path"]))
    actions = DryRunActions() if args.dry_run else SystemActions()
    screen = screen_size()
    controller = GestureController(settings, recognizer, actions, screen, debug=args.debug)
    print(f"Модель: {recognizer.name} ({settings['model']['path']}), экран {screen[0]}×{screen[1]}")
    print("Тестовый режим: команды только печатаются" if args.dry_run else "Управление включено")
    print("Ладонь на секунду — выключить/включить. В окне: Esc — выход, пробел — вкл/выкл")

    cap = open_camera(settings["camera"]["index"])
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW, 560, 420)
    if hasattr(cv2, "WND_PROP_TOPMOST"):
        # Окно поверх остальных, чтобы видеть, что распознаётся, пока работаешь в других программах
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
    fonts = load_fonts()
    fps, last_t = 0.0, time.monotonic()

    try:
        with HandTracker(num_hands=1, mirrored=True) as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Не удалось получить кадр с камеры")
                    break
                # Зеркальный кадр: рука вправо — курсор вправо, как в зеркале
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                hands = tracker.process(frame)
                t = time.monotonic()
                fps = 0.9 * fps + 0.1 / max(t - last_t, 1e-3)
                last_t = t

                hand = hands[0] if hands else None
                status = controller.update(hand, t, w / h)
                minimap = (actions.position, screen, actions.pressed) if args.dry_run else None
                draw_overlay(frame, hand, status, settings, t, fps, fonts, args.dry_run, minimap)
                cv2.imshow(WINDOW, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == KEY_ESC or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == KEY_SPACE:
                    controller.toggle(t)
    finally:
        # Не оставлять кнопку мыши зажатой, даже если программа упала
        actions.release_all()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
