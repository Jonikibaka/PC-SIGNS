"""Подстройка модели под конкретного человека.

Запуск из корня проекта:
    python -m src.personalize --person p05

Берёт записи этого человека (data/own_landmarks.csv и data/own/*.csv), дообучает
на них общую модель и сохраняет models/gesture_classifier_<код>.joblib.
Чтобы общие знания не забылись, вместе с примерами человека модель снова видит
часть обучающих примеров HaGRID.
"""

import argparse
import copy
import math
from datetime import date

import joblib
import numpy as np

from src.config import CLASSES, MODELS_DIR, ROOT
from src.dataset import landmarks_xy, load_hagrid, load_own
from src.features import DEFAULT_AUGMENT, augment

BASE_MODEL = MODELS_DIR / "gesture_classifier.joblib"


def augmented_features(xy, copies, rng, params=DEFAULT_AUGMENT):
    """Признаки для обучения: несколько случайно искажённых копий каждого примера."""
    return np.concatenate([augment(xy, rng, **params).reshape(len(xy), -1) for _ in range(copies)])


def fine_tune(model, xy_person, y_person, X_replay, y_replay, rng, epochs=15):
    """Дообучает копию модели на примерах человека. Исходная модель не меняется.

    Примеры человека размножаются аугментацией, пока их не станет примерно столько же,
    сколько примеров для повторения (X_replay). Так модель заметно подстраивается
    под человека, но не забывает остальных.
    """
    copies = min(50, max(1, math.ceil(len(X_replay) / max(len(xy_person), 1))))
    X = np.concatenate([augmented_features(xy_person, copies, rng), X_replay])
    y = np.concatenate([np.tile(y_person, copies), y_replay])

    tuned = copy.deepcopy(model)
    scaler, mlp = tuned[0], tuned[-1]
    # scikit-learn не дообучает модель с ранней остановкой, а без неё
    # ему нужно стартовое «лучшее значение потерь»
    mlp.early_stopping = False
    mlp.best_loss_ = np.inf
    Xs = scaler.transform(X)
    for _ in range(epochs):
        order = rng.permutation(len(Xs))
        mlp.partial_fit(Xs[order], y[order])
    return tuned


def parse_args():
    parser = argparse.ArgumentParser(description="Подстройка модели под человека")
    parser.add_argument("--person", required=True, help="код человека из своих записей, например p05")
    parser.add_argument("--replay", type=int, default=5000, help="сколько примеров HaGRID повторять при дообучении")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    own = load_own()
    person = own[own["user_id"] == args.person]
    if person.empty:
        codes = ", ".join(sorted(own["user_id"].unique())) or "нет"
        raise SystemExit(f"Записей с кодом {args.person} нет. Есть коды: {codes}")
    missing = sorted(set(CLASSES) - set(person["label"]))
    if missing:
        print(f"Внимание: у {args.person} нет примеров жестов {', '.join(missing)}")

    base = joblib.load(BASE_MODEL)
    train = load_hagrid().query("split == 'train'")
    replay = train.sample(n=min(args.replay, len(train)), random_state=args.seed)
    X_replay = augmented_features(landmarks_xy(replay), 1, rng)

    tuned = fine_tune(
        base["model"], landmarks_xy(person), person["label"].to_numpy(),
        X_replay, replay["label"].to_numpy(), rng, epochs=args.epochs,
    )
    out = MODELS_DIR / f"gesture_classifier_{args.person}.joblib"
    joblib.dump(
        {
            # Метрики общей модели к подстроенной не относятся
            **{key: value for key, value in base.items() if key != "metrics"},
            "model": tuned,
            "name": f"{base['name']}, подстройка под {args.person}",
            "person": args.person,
            "trained": date.today().isoformat(),
            "personal_examples": len(person),
        },
        out,
        compress=3,
    )
    print(f"Подстроено по {len(person)} примерам {args.person}: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
