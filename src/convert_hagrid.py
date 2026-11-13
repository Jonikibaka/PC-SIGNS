"""Перевод разметки HaGRID в таблицу ключевых точек.

Запуск из корня проекта:
    python -m src.convert_hagrid

Читает data/annotations.zip без распаковки и сохраняет data/hagrid_landmarks.csv.
Берутся только жесты из config.CLASSES. Если человек показывает жест одной рукой,
вторая рука на фото размечена как no_gesture и тоже попадает в таблицу.
"""

import argparse
import csv
import json
import zipfile
from collections import Counter
from pathlib import PurePosixPath

from src.config import CLASSES, DATA_DIR, NUM_LANDMARKS

ARCHIVE = DATA_DIR / "annotations.zip"
OUTPUT_CSV = DATA_DIR / "hagrid_landmarks.csv"
SPLITS = ("train", "val", "test")

# В HaGRID только координаты x и y, глубины z нет
COLUMNS = (
    ["split", "user_id", "image_id", "label"]
    + [f"{axis}{i}" for axis in "xy" for i in range(NUM_LANDMARKS)]
)


def parse_args():
    parser = argparse.ArgumentParser(description="Конвертация разметки HaGRID в CSV")
    parser.add_argument("--archive", default=ARCHIVE, help="путь к annotations.zip")
    parser.add_argument("--output", default=OUTPUT_CSV, help="куда сохранить CSV")
    return parser.parse_args()


def annotation_files(archive, classes):
    """Файлы разметки нужных классов: annotations/<split>/<class>.json."""
    for name in archive.namelist():
        path = PurePosixPath(name)
        # В архиве есть служебные копии из .ipynb_checkpoints, их пропускаем
        if len(path.parts) != 3 or path.suffix != ".json":
            continue
        split, gesture = path.parts[1], path.stem
        if split in SPLITS and gesture in classes:
            yield name, split


def hand_rows(image_id, record, split, classes, stats):
    """Строки таблицы для всех подходящих рук на одном изображении."""
    for label, points in zip(record["labels"], record["hand_landmarks"]):
        if label not in classes:
            stats["other_label"] += 1
            continue
        if len(points) != NUM_LANDMARKS:
            stats["no_landmarks"] += 1
            continue
        xs = [f"{p[0]:.5f}" for p in points]
        ys = [f"{p[1]:.5f}" for p in points]
        yield [split, record["user_id"], image_id, label, *xs, *ys]


def main():
    args = parse_args()
    classes = set(CLASSES)
    counts = Counter()
    stats = Counter()

    with zipfile.ZipFile(args.archive) as archive, open(args.output, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(COLUMNS)
        for name, split in sorted(annotation_files(archive, classes)):
            records = json.loads(archive.read(name))
            before = sum(counts.values())
            for image_id, record in records.items():
                for row in hand_rows(image_id, record, split, classes, stats):
                    writer.writerow(row)
                    counts[(split, row[3])] += 1
            print(f"{name}: {len(records)} изображений, {sum(counts.values()) - before} рук")

    print(f"\nСохранено в {args.output}")
    print(f"Пропущено рук без точек: {stats['no_landmarks']}, с другими жестами: {stats['other_label']}")
    print(f"\n{'жест':<12}" + "".join(f"{s:>9}" for s in SPLITS))
    for label in CLASSES:
        print(f"{label:<12}" + "".join(f"{counts[(s, label)]:>9}" for s in SPLITS))


if __name__ == "__main__":
    main()
