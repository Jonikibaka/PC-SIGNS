"""Эксперименты части 5б: свои записи в обучении, подстройка под человека, вклад аугментаций.

Запуск из корня проекта:
    python -m src.experiments          полный прогон, около 5–10 минут
    python -m src.experiments --quick  быстрая проверка кода на 10% HaGRID

Проверка везде по людям: модель не видела записей человека, на котором её проверяют.
Исключение — подстройка, где смысл как раз в том, чтобы показать модели часть его записей.
В конце полного прогона обучается итоговая модель на HaGRID и всех своих записях:
models/gesture_classifier.joblib. Результаты — reports/experiments.md и reports/figures/.
"""

import argparse
import time
from datetime import date

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.config import CLASSES, MODELS_DIR, ROOT
from src.dataset import landmarks_xy, load_hagrid, load_own
from src.features import DEFAULT_AUGMENT, to_features
from src.personalize import augmented_features, fine_tune
from src.plot_style import AQUA, BLUE, CATEGORICAL, GRID, INK_2, ORANGE, REPORTS, fmt_int, pct, save
from src.train import candidate_models

FINAL_MODEL = MODELS_DIR / "gesture_classifier.joblib"
K_VALUES = [0, 5, 10, 25, 50, 100]
ABLATIONS = {
    "все аугментации": DEFAULT_AUGMENT,
    "без отражения": {**DEFAULT_AUGMENT, "mirror": False},
    "без растяжения": {**DEFAULT_AUGMENT, "stretch": 0},
    "без поворота и шума": {**DEFAULT_AUGMENT, "rotate": 0, "noise": 0},
    "без аугментации": {"mirror": False, "stretch": 0, "rotate": 0, "noise": 0},
}


def parse_args():
    parser = argparse.ArgumentParser(description="Эксперименты с данными и подстройкой")
    parser.add_argument("--own-copies", type=int, default=10, help="сколько аугментированных копий своих записей добавлять в обучение")
    parser.add_argument("--repeats", type=int, default=3, help="сколько раз повторять подстройку для каждого k")
    parser.add_argument("--quick", action="store_true", help="10%% HaGRID и один повтор: только проверить, что код работает")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def fit(X, y, seed, label):
    model = candidate_models(seed)["MLP"]
    start = time.perf_counter()
    model.fit(X, y)
    print(f"    {label}: {fmt_int(len(X))} примеров, {time.perf_counter() - start:.0f} с")
    return model


def metrics(model, X, y):
    pred = model.predict(X)
    commands = y != "no_gesture"
    return {
        "f1": f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0),
        # доля жестов-команд, распознанных правильно
        "commands": float(np.mean(pred[commands] == y[commands])) if commands.any() else np.nan,
        # доля расслабленной руки, принятой за «нет жеста»; остальное — ложные срабатывания
        "no_gesture": float(np.mean(pred[~commands] == "no_gesture")) if (~commands).any() else np.nan,
    }


def split_by_time(y):
    """Первая половина записей каждого жеста — для подстройки, вторая — для проверки.

    Строки в файле идут в порядке записи, так что половины разделены во времени.
    """
    pools, test = {}, []
    for c in CLASSES:
        idx = np.flatnonzero(y == c)
        half = len(idx) // 2
        pools[c] = idx[:half]
        test.append(idx[half:])
    return pools, np.concatenate(test)


def take_block(pool, k, rng):
    """k подряд идущих записей: так выглядит короткая запись жеста при настройке."""
    if len(pool) <= k:
        return pool
    start = rng.integers(0, len(pool) - k + 1)
    return pool[start:start + k]


# ---------- Графики ----------

def plot_own_data(e1):
    people = list(dict.fromkeys(e1["person"]))
    variants = list(dict.fromkeys(e1["variant"]))
    colors = dict(zip(variants, [BLUE, ORANGE]))
    y = np.arange(len(people))[::-1]
    height = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.8 * len(people) + 1.4), sharey=True)
    titles = {"commands": "жесты-команды распознаны", "no_gesture": "расслабленная рука принята за «нет жеста»"}
    for ax, (metric, title) in zip(axes, titles.items()):
        for k, variant in enumerate(variants):
            rows = e1[e1["variant"] == variant].set_index("person").loc[people]
            offset = height / 2 - k * height
            ax.barh(y + offset, rows[metric], height=height, color=colors[variant], edgecolor="white", linewidth=1.5, label=variant)
            for yi, v in zip(y, rows[metric]):
                ax.text(v, yi + offset, f"  {pct(v, 0)}", va="center", color=INK_2, fontsize=9)
        ax.set_xlim(0, 1.18)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title)
    axes[0].set_yticks(y, people)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=2, handlelength=1, bbox_to_anchor=(0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return save(fig, "fig10_own_data.png")


def plot_personalization(e2):
    means = e2.groupby(["person", "k"], as_index=False)[["f1", "no_gesture"]].mean()
    people = list(dict.fromkeys(means["person"]))
    positions = {k: i for i, k in enumerate(K_VALUES)}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    titles = {"f1": "macro-F1 на остальных записях человека", "no_gesture": "расслабленная рука принята за «нет жеста»"}
    for ax, (metric, title) in zip(axes, titles.items()):
        for person, color in zip(people, CATEGORICAL):
            rows = means[means["person"] == person]
            ax.plot([positions[k] for k in rows["k"]], rows[metric], color=color, lw=2, marker="o",
                    markersize=6, markeredgecolor="white", markeredgewidth=1.5, label=person)
        ax.set_xticks(range(len(K_VALUES)), K_VALUES)
        ax.set_xlabel("своих примеров на каждый жест")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_ylim(min(0.5, means[metric].min() - 0.05), 1.02)
        ax.set_title(title)
    axes[0].legend(loc="lower right", title="человек", title_fontsize=9)
    fig.tight_layout()
    return save(fig, "fig11_personalization.png")


def plot_augmentation(e3):
    names = list(e3.index)
    series = [("hagrid", BLUE, "HaGRID test"), ("right", ORANGE, "свои записи, правая рука"), ("left", AQUA, "свои записи, левая рука")]
    series = [s for s in series if e3[s[0]].notna().any()]
    # Точность у всех вариантов около 99%, поэтому показываем долю ошибок:
    # так столбцы начинаются с нуля и разница видна без обрезания оси
    errors = 1 - e3[[s[0] for s in series]]
    y = np.arange(len(names))[::-1]
    height = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(8.5, 0.95 * len(names) + 1.2))
    for k, (col, color, label) in enumerate(series):
        offset = 0.4 - height / 2 - k * height
        ax.barh(y + offset, errors[col], height=height, color=color, edgecolor="white", linewidth=1.2, label=label)
        for yi, v in zip(y, errors[col]):
            ax.text(v, yi + offset, f"  {pct(v)}", va="center", color=INK_2, fontsize=8)
    ax.set_yticks(y, names)
    ax.set_xlim(0, errors.max().max() * 1.2)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: pct(v)))
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("доля ошибок на жестах-командах (меньше — лучше)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(series), handlelength=1, borderaxespad=0.2)
    fig.tight_layout()
    return save(fig, "fig12_augmentation.png")


# ---------- Отчёт ----------

def write_report(info, e1, e2, e3, final, figures):
    lines = [
        "# Эксперименты: свои записи, подстройка, аугментации",
        "",
        "Создаётся скриптом `python -m src.experiments`. Везде используется MLP из `src/train.py`.",
        "",
        f"Свои записи: {info['people_text']}. HaGRID train: {fmt_int(info['hagrid_rows'])} примеров (одна аугментированная копия).",
        "",
        "Обозначения: «команды» — доля правильно распознанных жестов-команд; «нет жеста» — доля примеров "
        "расслабленной руки, распознанных как no_gesture (остальное — ложные срабатывания).",
        "",
        "## 1. Свои записи в обучении",
        "",
        "Проверка «оставить одного»: модель учится на HaGRID и записях остальных людей, а проверяется на человеке, "
        f"которого не видела. Свои записи добавляются в {info['own_copies']} аугментированных копиях.",
        "",
        "| человек | модель | macro-F1 | команды | нет жеста | HaGRID test F1 |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in e1.iterrows():
        lines.append(f"| {r['person']} | {r['variant']} | {pct(r['f1'])} | {pct(r['commands'])} | {pct(r['no_gesture'])} | {pct(r['hagrid_f1'])} |")
    avg = e1.groupby("variant", sort=False)[["f1", "commands", "no_gesture"]].mean()
    lines += ["", "Среднее по людям:", "", "| модель | macro-F1 | команды | нет жеста |", "|---|---|---|---|"]
    for variant, r in avg.iterrows():
        lines.append(f"| {variant} | {pct(r['f1'])} | {pct(r['commands'])} | {pct(r['no_gesture'])} |")

    lines += [
        "",
        "## 2. Подстройка под человека",
        "",
        "Модель из эксперимента 1, которая не видела человека, дообучается на k его примерах каждого жеста "
        "(подряд идущие записи из первой половины по времени) и проверяется на второй половине его записей. "
        f"Для k > 0 результат усреднён по {info['repeats']} повторам.",
        "",
        "| k | " + " | ".join(f"{p}: F1 / нет жеста" for p in info["people"]) + " |",
        "|---|" + "---|" * len(info["people"]),
    ]
    means = e2.groupby(["k", "person"])[["f1", "no_gesture"]].mean()
    for k in K_VALUES:
        cells = [f"{pct(means.loc[(k, p), 'f1'])} / {pct(means.loc[(k, p), 'no_gesture'])}" for p in info["people"]]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 3. Вклад аугментаций",
        "",
        "Модель учится только на HaGRID с разными наборами аугментаций и проверяется на HaGRID test "
        "и на всех своих записях, отдельно для правой и левой руки. Метрика — доля правильно распознанных жестов-команд.",
        "",
        "| аугментация | HaGRID test | правая рука | левая рука | нет жеста (свои) |",
        "|---|---|---|---|---|",
    ]
    for name, r in e3.iterrows():
        left = pct(r["left"]) if pd.notna(r["left"]) else "—"
        lines.append(f"| {name} | {pct(r['hagrid'])} | {pct(r['right'])} | {left} | {pct(r['no_gesture'])} |")

    if final:
        lines += [
            "",
            "## Итоговая модель",
            "",
            f"Обучена на HaGRID train и всех своих записях ({info['people_text']}), сохранена в "
            f"`models/{FINAL_MODEL.name}`. HaGRID test: macro-F1 {pct(final['f1'])}, команды {pct(final['commands'])}, "
            f"нет жеста {pct(final['no_gesture'])}. Её качество на своих записях оценивает эксперимент 1: "
            "проверять модель на данных, на которых она училась, нельзя.",
        ]
    lines += ["", "## Рисунки", ""]
    for name, caption in figures:
        lines += [f"![{name}](figures/{name})", "", f"Рисунок — {caption}", ""]
    path = REPORTS / "experiments.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  {path.relative_to(ROOT)}")


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    repeats = 1 if args.quick else args.repeats

    hg = load_hagrid()
    own = load_own()
    people = sorted(own["user_id"].unique())
    if len(people) < 2:
        raise SystemExit("Для проверки по людям нужны записи хотя бы двух человек в data/own/ или data/own_landmarks.csv")
    train, test = hg[hg["split"] == "train"], hg[hg["split"] == "test"]
    if args.quick:
        train = train.sample(frac=0.1, random_state=args.seed)
        test = test.sample(frac=0.2, random_state=args.seed)

    y_hg = train["label"].to_numpy()
    xy_hg = landmarks_xy(train)
    X_hg = augmented_features(xy_hg, 1, rng)
    X_test, y_test = to_features(landmarks_xy(test)), test["label"].to_numpy()
    own_xy = {p: landmarks_xy(own[own["user_id"] == p]) for p in people}
    own_y = {p: own.loc[own["user_id"] == p, "label"].to_numpy() for p in people}
    own_X = {p: to_features(own_xy[p]) for p in people}
    people_text = ", ".join(f"{p} ({fmt_int(len(own_y[p]))})" for p in people)
    print(f"HaGRID train: {fmt_int(len(train))}, свои записи: {people_text}")

    # 1. Свои записи в обучении
    print("1. Свои записи в обучении")
    base = fit(X_hg, y_hg, args.seed, "только HaGRID")
    base_hagrid = metrics(base, X_test, y_test)["f1"]
    rows, lopo, replay = [], {}, {}
    for p in people:
        others = [q for q in people if q != p]
        X_o = np.concatenate([augmented_features(own_xy[q], args.own_copies, rng) for q in others])
        y_o = np.concatenate([np.tile(own_y[q], args.own_copies) for q in others])
        X_tr, y_tr = np.concatenate([X_hg, X_o]), np.concatenate([y_hg, y_o])
        lopo[p] = fit(X_tr, y_tr, args.seed, f"HaGRID + {', '.join(others)}")
        pick = rng.choice(len(X_tr), size=min(5000, len(X_tr)), replace=False)
        replay[p] = (X_tr[pick], y_tr[pick])
        rows.append({"person": p, "variant": "только HaGRID", **metrics(base, own_X[p], own_y[p]), "hagrid_f1": base_hagrid})
        rows.append({"person": p, "variant": "HaGRID + другие люди", **metrics(lopo[p], own_X[p], own_y[p]),
                     "hagrid_f1": metrics(lopo[p], X_test, y_test)["f1"]})
    e1 = pd.DataFrame(rows)

    # 2. Подстройка под человека
    print("2. Подстройка под человека")
    rows = []
    for p in people:
        pools, test_idx = split_by_time(own_y[p])
        X_eval, y_eval = own_X[p][test_idx], own_y[p][test_idx]
        for k in K_VALUES:
            for r in range(repeats if k else 1):
                if k == 0:
                    model = lopo[p]
                else:
                    pick = np.concatenate([take_block(pools[c], k, rng) for c in CLASSES])
                    model = fine_tune(lopo[p], own_xy[p][pick], own_y[p][pick], *replay[p], rng)
                rows.append({"person": p, "k": k, "repeat": r, **metrics(model, X_eval, y_eval)})
        print(f"    {p}: готово")
    e2 = pd.DataFrame(rows)

    # 3. Вклад аугментаций
    print("3. Вклад аугментаций")
    all_own_X = np.concatenate([own_X[p] for p in people])
    all_own_y = np.concatenate([own_y[p] for p in people])
    hand = own.set_index("user_id").loc[people, "handedness"].to_numpy()
    rows = {}
    for name, params in ABLATIONS.items():
        model = base if params == DEFAULT_AUGMENT else fit(augmented_features(xy_hg, 1, rng, params), y_hg, args.seed, name)
        right, left = hand == "Right", hand == "Left"
        rows[name] = {
            "hagrid": metrics(model, X_test, y_test)["commands"],
            "right": metrics(model, all_own_X[right], all_own_y[right])["commands"] if right.any() else np.nan,
            "left": metrics(model, all_own_X[left], all_own_y[left])["commands"] if left.any() else np.nan,
            "no_gesture": metrics(model, all_own_X, all_own_y)["no_gesture"],
        }
    e3 = pd.DataFrame.from_dict(rows, orient="index")

    # Итоговая модель
    final = None
    if args.quick:
        print("Итоговая модель в режиме --quick не обучается")
    else:
        print("Итоговая модель")
        X_own = np.concatenate([augmented_features(own_xy[p], args.own_copies, rng) for p in people])
        y_own = np.concatenate([np.tile(own_y[p], args.own_copies) for p in people])
        model = fit(np.concatenate([X_hg, X_own]), np.concatenate([y_hg, y_own]), args.seed, "HaGRID + все свои записи")
        final = metrics(model, X_test, y_test)
        joblib.dump(
            {
                "model": model,
                "name": "MLP",
                "classes": CLASSES,
                "features": "features.to_features: 21 точка (x, y), нормализация по запястью и длине ладони",
                "trained": date.today().isoformat(),
                "trained_on": f"HaGRID train + свои записи: {people_text}",
                "metrics": {"hagrid_test": final},
            },
            FINAL_MODEL,
            compress=3,
        )
        print(f"    сохранена: {FINAL_MODEL.relative_to(ROOT)}")

    print("Графики:")
    figures = [
        (plot_own_data(e1), "Влияние своих записей в обучении: проверка на человеке, которого модель не видела"),
        (plot_personalization(e2), "Подстройка под человека: качество в зависимости от числа его примеров на жест"),
        (plot_augmentation(e3), "Вклад аугментаций: доля ошибок на жестах-командах у модели, обученной только на HaGRID с разными наборами искажений"),
    ]
    info = {"people": people, "people_text": people_text, "hagrid_rows": len(train), "own_copies": args.own_copies, "repeats": repeats}
    print("Отчёт:")
    write_report(info, e1, e2, e3, final, figures)


if __name__ == "__main__":
    main()
