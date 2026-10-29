"""Сбор собственного датасета: ключевые точки руки с веб-камеры.

Запуск из корня проекта:
    python -m src.collect_data --person p01

Управление:
    1-7        выбрать жест (порядок как в config.CLASSES)
    Пробел     начать или остановить запись
    Backspace  отменить текущую запись, она не сохранится
    Esc        выход

Каждая запись (от старта до стопа) дописывается в data/own_landmarks.csv.
"""

import argparse
import csv
import os
from collections import Counter
from datetime import datetime

# Без этой настройки Media Foundation на Windows открывает камеру по 10-20 секунд.
# Её нужно задать до импорта cv2.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2

from src.config import CLASSES, DATA_DIR, NUM_LANDMARKS
from src.hand_tracker import HandTracker, draw_hand

OUTPUT_CSV = DATA_DIR / "own_landmarks.csv"
COLUMNS = (
    ["user_id", "session", "label", "handedness", "hand_score", "width", "height"]
    + [f"{axis}{i}" for axis in "xyz" for i in range(NUM_LANDMARKS)]
)

WINDOW = "PC-SIGNS: data collection"
FONT = cv2.FONT_HERSHEY_SIMPLEX
KEY_ESC, KEY_SPACE, KEY_BACKSPACE = 27, 32, 8

# Цвета в BGR
WHITE, YELLOW, GREEN, RED = (230, 230, 230), (0, 220, 255), (80, 220, 80), (60, 60, 255)


def parse_args():
    parser = argparse.ArgumentParser(description="Сбор ключевых точек руки с веб-камеры")
    parser.add_argument("--person", required=True, help="код человека, например p01 (для деления выборки по людям)")
    parser.add_argument("--camera", type=int, default=0, help="номер камеры")
    parser.add_argument("--every", type=int, default=3, help="сохранять каждый N-й кадр с рукой")
    parser.add_argument("--target", type=int, default=300, help="сколько примеров каждого жеста набрать одному человеку")
    return parser.parse_args()


def open_camera(index):
    """Пробует открыть камеру через разные драйверы, пока один не отдаст кадр."""
    if os.name == "nt":
        backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]

    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened() and cap.read()[0]:
            print(f"Камера {index} открыта через {cap.getBackendName()}")
            return cap
        cap.release()

    raise SystemExit(
        f"Камера {index} не открылась. Возможные причины:\n"
        "  - камеру занимает другая программа (Zoom, Teams, Discord, вкладка браузера);\n"
        "  - Windows запрещает доступ: Параметры > Конфиденциальность > Камера >\n"
        "    'Разрешить классическим приложениям доступ к камере';\n"
        "  - камера под другим номером: попробуй --camera 1"
    )


def load_counts(path, person):
    """Сколько примеров каждого жеста этот человек уже записал."""
    counts = Counter()
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["user_id"] == person:
                    counts[row["label"]] += 1
    return counts


def append_rows(path, rows):
    is_new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(COLUMNS)
        writer.writerows(rows)


def hand_in_frame(hand):
    """Все ли точки внутри кадра. Если рука обрезана краем, MediaPipe достраивает точки наугад."""
    xy = hand.landmarks[:, :2]
    return bool(((xy >= 0) & (xy <= 1)).all())


def make_row(hand, label, person, session, width, height):
    # landmarks.T даёт порядок x0..x20, y0..y20, z0..z20, как в COLUMNS
    coords = [f"{v:.5f}" for v in hand.landmarks.T.flatten()]
    return [person, session, label, hand.handedness, f"{hand.score:.3f}", width, height, *coords]


def draw_ui(frame, label_idx, recording, take_size, counts, target, warning):
    h, w = frame.shape[:2]

    # Полупрозрачная панель со списком жестов и счётчиками
    panel_h = 20 + 26 * len(CLASSES)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (250, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, name in enumerate(CLASSES):
        y = 28 + 26 * i
        if i == label_idx:
            color = YELLOW
        elif counts[name] >= target:
            color = GREEN
        else:
            color = WHITE
        marker = ">" if i == label_idx else " "
        cv2.putText(frame, f"{marker}{i + 1} {name}", (8, y), FONT, 0.55, color, 1, cv2.LINE_AA)
        cv2.putText(frame, f"{counts[name]}/{target}", (170, y), FONT, 0.55, color, 1, cv2.LINE_AA)

    if recording:
        cv2.circle(frame, (w - 120, 28), 9, RED, -1, cv2.LINE_AA)
        cv2.putText(frame, f"REC {take_size}", (w - 105, 35), FONT, 0.65, RED, 2, cv2.LINE_AA)
    if warning:
        size = cv2.getTextSize(warning, FONT, 0.6, 1)[0]
        cv2.putText(frame, warning, (w - size[0] - 12, 65), FONT, 0.6, RED, 1, cv2.LINE_AA)

    hint = "1-7 gesture | SPACE rec/stop | BACKSPACE discard | ESC quit"
    cv2.putText(frame, hint, (8, h - 12), FONT, 0.45, WHITE, 1, cv2.LINE_AA)


def main():
    args = parse_args()
    session = datetime.now().strftime("%Y%m%d-%H%M%S")
    counts = load_counts(OUTPUT_CSV, args.person)

    cap = open_camera(args.camera)
    label_idx = 0
    recording = False
    take = []          # строки текущей записи, сохраняются при остановке
    hand_frames = 0    # кадры с рукой с начала записи, для прореживания

    with HandTracker(num_hands=1, mirrored=True) as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Не удалось получить кадр с камеры")
                break

            # Зеркалим кадр, чтобы смотреть на себя было привычно, как в зеркало.
            # Трекер создан с mirrored=True и сам поправит метки левой и правой руки.
            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            hands = tracker.process(frame)

            warning = "no hand"
            if hands:
                hand = hands[0]
                draw_hand(frame, hand, RED if recording else GREEN)
                if hand_in_frame(hand):
                    warning = None
                    if recording:
                        hand_frames += 1
                        if hand_frames % args.every == 0:
                            take.append(make_row(hand, CLASSES[label_idx], args.person, session, width, height))
                else:
                    warning = "hand cut off"

            draw_ui(frame, label_idx, recording, len(take), counts, args.target, warning)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == KEY_ESC or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if not recording and ord("1") <= key < ord("1") + len(CLASSES):
                label_idx = key - ord("1")
            elif key == KEY_SPACE:
                if recording:
                    append_rows(OUTPUT_CSV, take)
                    counts[CLASSES[label_idx]] += len(take)
                    print(f"{CLASSES[label_idx]}: сохранено {len(take)}")
                recording = not recording
                take, hand_frames = [], 0
            elif key == KEY_BACKSPACE and recording:
                print(f"{CLASSES[label_idx]}: запись отменена")
                recording = False
                take, hand_frames = [], 0

    # Если вышли посреди записи, сохраняем то, что успели набрать
    if recording and take:
        append_rows(OUTPUT_CSV, take)
        print(f"{CLASSES[label_idx]}: сохранено {len(take)}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
