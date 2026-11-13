"""Обучение классификатора жестов.

Запуск из корня проекта:
    python -m src.train

Обучает несколько моделей на HaGRID train, выбирает лучшую по HaGRID val
и проверяет её на HaGRID test (новые люди) и на своих записях (другая камера).
Лучшая модель сохраняется в models/baseline_hagrid.joblib (точка отсчёта
для экспериментов; итоговую модель обучает src/experiments.py), отчёт —
в reports/training_results.md, графики — в reports/figures/.
"""

import argparse
import time
from datetime import date

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CLASSES, MODELS_DIR, ROOT
from src.dataset import landmarks_xy, load_hagrid, load_own
from src.features import DEFAULT_AUGMENT as AUGMENT
from src.features import augment, to_features
from src.plot_style import BLUE, INK, INK_2, ORANGE, REPORTS, SEQUENTIAL, fmt_int, pct, save

# Модель только на HaGRID — точка отсчёта. Итоговую модель обучает src/experiments.py
MODEL_PATH = MODELS_DIR / "baseline_hagrid.joblib"
# При 30 кадрах в секунду на всю обработку кадра есть около 33 мс, классификатору — не больше 10
MAX_LATENCY_MS = 10


def parse_args():
    parser = argparse.ArgumentParser(description="Обучение и сравнение классификаторов жестов")
    parser.add_argument("--copies", type=int, default=2, help="сколько аугментированных копий HaGRID train использовать")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def candidate_models(seed):
    return {
        "Логистическая регрессия": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        # Лес поменьше: иначе файл модели весит сотни мегабайт
        "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=seed),
        "Градиентный бустинг": HistGradientBoostingClassifier(max_iter=300, random_state=seed),
        # Сеть (256, 128) с пакетами по 200 примеров обучалась 20 минут при той же точности
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(128, 64), batch_size=512, early_stopping=True,
                n_iter_no_change=5, max_iter=60, random_state=seed,
            ),
        ),
    }


def evaluate(model, X, y):
    pred = model.predict(X)
    cm = confusion_matrix(y, pred, labels=CLASSES)
    recall = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    return {
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0),
        "recall": dict(zip(CLASSES, recall)),
        "cm": cm,
    }


def latency_ms(model, X, repeats=200):
    """Сколько миллисекунд занимает распознавание одного кадра."""
    rows = X[:repeats]
    start = time.perf_counter()
    for i in range(len(rows)):
        model.predict_proba(rows[i:i + 1])
    return (time.perf_counter() - start) / len(rows) * 1000


# ---------- Графики ----------

def plot_model_comparison(results):
    names = list(results)
    y = np.arange(len(names))[::-1]
    height = 0.36
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(names) + 1.2))
    for offset, key, color, label in ((height / 2, "test", BLUE, "HaGRID test"), (-height / 2, "own", ORANGE, "свои записи")):
        values = [results[n][key]["f1"] for n in names]
        ax.barh(y + offset, values, height=height, color=color, edgecolor="white", linewidth=1.5, label=label)
        for yi, v in zip(y, values):
            ax.text(v, yi + offset, f"  {pct(v)}", va="center", color=INK_2, fontsize=9)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1.12)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("macro-F1")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1, borderaxespad=0.2)
    fig.tight_layout()
    return save(fig, "fig8_model_comparison.png")


def plot_confusion(panels):
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.6), squeeze=False)
    for k, (ax, (title, cm)) in enumerate(zip(axes[0], panels.items())):
        share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                if cm[i].sum() == 0:
                    continue
                v = share[i, j]
                text = "0" if cm[i, j] == 0 else (f"{v:.0%}" if v >= 0.005 else "<1%")
                ax.text(j, i, text, ha="center", va="center", fontsize=8, color="white" if v > 0.55 else INK)
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
        ax.set_yticks(range(len(CLASSES)), CLASSES if k == 0 else [])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("предсказанный жест")
        if k == 0:
            ax.set_ylabel("настоящий жест")
        ax.set_title(title)
    fig.tight_layout()
    return save(fig, "fig9_confusion.png")


# ---------- Отчёт ----------

def num(value, digits=None):
    """Число с запятой вместо точки."""
    text = f"{value:.{digits}f}" if digits is not None else f"{value:g}"
    return text.replace(".", ",")


def top_confusions(cm, n=5):
    pairs = [(cm[i, j], CLASSES[i], CLASSES[j], cm[i, j] / max(cm[i].sum(), 1))
             for i in range(len(CLASSES)) for j in range(len(CLASSES)) if i != j and cm[i, j]]
    return sorted(pairs, reverse=True)[:n]


def write_report(info, results, best, figures):
    lines = [
        "# Обучение классификатора",
        "",
        "Создаётся скриптом `python -m src.train`.",
        "",
        "## Данные",
        "",
        f"- Обучение: HaGRID train, {fmt_int(info['train_rows'])} примеров "
        f"({info['copies']} аугментированные копии по {fmt_int(info['train_rows'] // info['copies'])}).",
        f"- Аугментация: отражение половины рук, растяжение по горизонтали в exp(±{num(AUGMENT['stretch'])}) раз, "
        f"поворот до ±{AUGMENT['rotate']}°, шум {num(AUGMENT['noise'])} длины ладони.",
        f"- Выбор модели: лучшая macro-F1 на HaGRID val ({fmt_int(info['val_rows'])} примеров) "
        f"среди моделей, которые распознают кадр быстрее {MAX_LATENCY_MS} мс.",
        f"- Проверка: HaGRID test, {fmt_int(info['test_rows'])} примеров (люди, которых не было в обучении), "
        f"и свои записи, {fmt_int(info['own_rows'])} примеров (другая камера, в обучении не участвовали).",
        "- Признаки: 21 точка (x, y), запястье в начале координат, масштаб по длине ладони — 42 числа.",
        "",
        "## Сравнение моделей",
        "",
        "| модель | обучение, с | один кадр, мс | val F1 | test accuracy | test F1 | свои accuracy | свои F1 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        mark = " **(выбрана)**" if name == best else ""
        lines.append(
            f"| {name}{mark} | {r['fit_s']:.0f} | {num(r['latency_ms'], 2)} | {pct(r['val']['f1'])} | "
            f"{pct(r['test']['accuracy'])} | {pct(r['test']['f1'])} | {pct(r['own']['accuracy'])} | {pct(r['own']['f1'])} |"
        )
    r = results[best]
    lines += [
        "",
        f"## Выбранная модель: {best}",
        "",
        "Полнота (recall) по жестам — какая доля примеров жеста распознана правильно:",
        "",
        "| жест | HaGRID test | свои записи |",
        "|---|---|---|",
    ]
    for c in CLASSES:
        lines.append(f"| {c} | {pct(r['test']['recall'][c])} | {pct(r['own']['recall'][c])} |")
    lines += ["", "Самые частые ошибки на своих записях:", "", "| настоящий | принят за | примеров | доля жеста |", "|---|---|---|---|"]
    for count, true, pred, share in top_confusions(r["own"]["cm"]):
        lines.append(f"| {true} | {pred} | {fmt_int(count)} | {pct(share)} |")
    lines += ["", "## Рисунки", ""]
    for name, caption in figures:
        lines += [f"![{name}](figures/{name})", "", f"Рисунок — {caption}", ""]

    path = REPORTS / "training_results.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  {path.relative_to(ROOT)}")


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    hg = load_hagrid()
    own = load_own()
    train, val, test = (hg[hg.split == s] for s in ("train", "val", "test"))

    xy_train = landmarks_xy(train)
    X_train = np.concatenate([augment(xy_train, rng, **AUGMENT).reshape(len(train), -1) for _ in range(args.copies)])
    y_train = np.concatenate([train["label"].to_numpy()] * args.copies)
    sets = {
        "val": (to_features(landmarks_xy(val)), val["label"].to_numpy()),
        "test": (to_features(landmarks_xy(test)), test["label"].to_numpy()),
        "own": (to_features(landmarks_xy(own)), own["label"].to_numpy()),
    }
    info = {"train_rows": len(X_train), "copies": args.copies, "val_rows": len(val), "test_rows": len(test), "own_rows": len(own)}
    print(f"Обучение на {fmt_int(len(X_train))} примерах")

    results, models = {}, {}
    for name, model in candidate_models(args.seed).items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_s = time.perf_counter() - start
        if hasattr(model, "n_jobs"):
            # В работе модель получает по одному кадру, и распараллеливание только тормозит
            model.set_params(n_jobs=1)
        r = {key: evaluate(model, X, y) for key, (X, y) in sets.items()}
        r["fit_s"] = fit_s
        r["latency_ms"] = latency_ms(model, sets["own"][0])
        results[name], models[name] = r, model
        print(f"  {name}: {fit_s:.0f} с, val F1 {r['val']['f1']:.3f}, test F1 {r['test']['f1']:.3f}, "
              f"свои F1 {r['own']['f1']:.3f}, {r['latency_ms']:.2f} мс/кадр")

    fast = {n: r for n, r in results.items() if r["latency_ms"] <= MAX_LATENCY_MS} or results
    best = max(fast, key=lambda n: fast[n]["val"]["f1"])
    print(f"Лучшая по val среди достаточно быстрых: {best}")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": models[best],
            "name": best,
            "classes": CLASSES,
            "features": "features.to_features: 21 точка (x, y), нормализация по запястью и длине ладони",
            "trained": date.today().isoformat(),
            "metrics": {k: {"accuracy": results[best][k]["accuracy"], "f1": results[best][k]["f1"]} for k in sets},
        },
        MODEL_PATH,
        compress=3,
    )
    print(f"Модель сохранена: {MODEL_PATH.relative_to(ROOT)} ({MODEL_PATH.stat().st_size / 1e6:.1f} МБ)")

    print("Графики:")
    figures = [
        (plot_model_comparison(results), "Сравнение моделей по macro-F1 на HaGRID test и на своих записях"),
        (
            plot_confusion({"HaGRID test": results[best]["test"]["cm"], "Свои записи": results[best]["own"]["cm"]}),
            f"Матрицы ошибок модели «{best}». Строки — настоящий жест, столбцы — предсказанный, доли по строкам",
        ),
    ]
    print("Отчёт:")
    write_report(info, results, best, figures)


if __name__ == "__main__":
    main()
