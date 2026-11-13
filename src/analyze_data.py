"""Анализ датасета: графики и таблицы для курсовой.

Запуск из корня проекта:
    python -m src.analyze_data

Графики сохраняются в reports/figures/, сводка с таблицами и подписями
к рисункам — в reports/dataset_summary.md.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from sklearn.manifold import TSNE

from src.config import CLASSES, ROOT
from src.dataset import landmarks_xy, load_hagrid, load_own
from src.features import FINGERTIPS, INDEX_MCP, MIDDLE_MCP, PINKY_MCP, WRIST, canonical_side, normalize
from src.hand_tracker import HAND_CONNECTIONS
from src.plot_style import (
    AQUA, BACKGROUND_MARK, BLUE, CATEGORICAL, COMMA, FIGURES, INK, INK_2, ORANGE, REPORTS,
    SEQUENTIAL, SOURCE_COLOR, SOURCE_NAME, fmt_int, fmt_thousands, pct, save,
)

SPLITS = ["train", "val", "test"]
SPLIT_COLOR = dict(zip(SPLITS, [BLUE, ORANGE, AQUA]))


def parse_args():
    parser = argparse.ArgumentParser(description="Графики и сводка по датасету")
    parser.add_argument("--tsne-per-class", type=int, default=500, help="сколько примеров HaGRID каждого жеста брать в t-SNE")
    parser.add_argument("--skip-tsne", action="store_true", help="не строить t-SNE (это самый долгий шаг)")
    return parser.parse_args()


def draw_skeleton(ax, pts, color, lw, z, dots=True):
    for a, b in HAND_CONNECTIONS:
        ax.plot(pts[[a, b], 0], pts[[a, b], 1], color=color, lw=lw, solid_capstyle="round", zorder=z)
    if dots:
        ax.scatter(pts[:, 0], pts[:, 1], s=12, color=color, edgecolors="white", linewidths=0.8, zorder=z + 0.5)


# ---------- Графики ----------

def plot_class_counts(hg, own):
    counts = (
        hg.pivot_table(index="label", columns="split", aggfunc="size", fill_value=0)
        .reindex(index=CLASSES, columns=SPLITS, fill_value=0)
    )
    has_own = len(own) > 0
    fig, axes = plt.subplots(
        1, 2 if has_own else 1, figsize=(10, 3.6), sharey=True, squeeze=False,
        gridspec_kw={"width_ratios": [3, 2]} if has_own else None,
    )
    y = np.arange(len(CLASSES))[::-1]

    def stacked(ax, table, colors, names):
        left = np.zeros(len(table))
        for col, color, name in zip(table.columns, colors, names):
            ax.barh(y, table[col], left=left, height=0.6, color=color, edgecolor="white", linewidth=1.5, label=name)
            left += table[col].to_numpy()
        for yi, total in zip(y, left):
            ax.text(total, yi, f"  {fmt_int(total)}", va="center", color=INK_2, fontsize=9)
        ax.set_xlim(0, left.max() * 1.22)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_thousands))
        ax.tick_params(axis="y", length=0)

    ax = axes[0, 0]
    stacked(ax, counts, [SPLIT_COLOR[s] for s in SPLITS], SPLITS)
    ax.set_yticks(y, CLASSES)
    ax.set_title("HaGRID", pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1, borderaxespad=0.2)
    ax.set_xlabel("примеров (рук)")

    if has_own:
        own_counts = own.pivot_table(index="label", columns="user_id", aggfunc="size", fill_value=0).reindex(index=CLASSES, fill_value=0)
        people = list(own_counts.columns)
        if len(people) > len(CATEGORICAL):
            # Девятый и следующие цвета не придумываем, а объединяем в «другие»
            keep = people[: len(CATEGORICAL) - 1]
            own_counts["другие"] = own_counts.drop(columns=keep).sum(axis=1)
            own_counts = own_counts[keep + ["другие"]]
            people = keep + ["другие"]
        ax = axes[0, 1]
        stacked(ax, own_counts, CATEGORICAL[: len(people)], people)
        if len(people) > 1:
            ax.set_title("Свои записи, по людям", pad=26)
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=min(len(people), 4), handlelength=1, borderaxespad=0.2)
        else:
            ax.set_title(f"Свои записи ({people[0]})", pad=26)
        ax.set_xlabel("примеров")

    fig.tight_layout()
    return save(fig, "fig1_class_counts.png"), counts


def plot_mean_skeletons(norm, labels):
    rng = np.random.default_rng(0)
    means = {
        src: {c: norm[src][labels[src] == c].mean(axis=0) for c in CLASSES if (labels[src] == c).any()}
        for src in norm
    }
    # Каждая панель центрируется по своему жесту, масштаб у всех панелей общий
    boxes = {}
    for c in CLASSES:
        pts = np.concatenate([by_class[c] for by_class in means.values() if c in by_class])
        boxes[c] = (pts.min(axis=0), pts.max(axis=0))
    half = max((hi - lo).max() for lo, hi in boxes.values()) / 2 + 0.3

    fig, axes = plt.subplots(2, 4, figsize=(10, 5.4))
    for ax, c in zip(axes.flat, CLASSES):
        center = (boxes[c][0] + boxes[c][1]) / 2
        idx = np.flatnonzero(labels["hagrid"] == c)
        for k in rng.choice(idx, size=min(25, len(idx)), replace=False):
            draw_skeleton(ax, norm["hagrid"][k], BACKGROUND_MARK, lw=0.7, z=1, dots=False)
        draw_skeleton(ax, means["hagrid"][c], BLUE, lw=2, z=3)
        if c in means["own"]:
            draw_skeleton(ax, means["own"][c], ORANGE, lw=2, z=4)
        ax.set_title(c, loc="center")
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] + half, center[1] - half)  # ось y в изображении направлена вниз
        ax.set_aspect("equal")
        ax.axis("off")

    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    legend_ax.legend(
        handles=[
            Line2D([0], [0], color=BLUE, lw=2, marker="o", markeredgecolor="white", label="HaGRID, среднее"),
            Line2D([0], [0], color=ORANGE, lw=2, marker="o", markeredgecolor="white", label="свои записи, среднее"),
            Line2D([0], [0], color=BACKGROUND_MARK, lw=1.5, label="отдельные примеры HaGRID"),
        ],
        loc="center left",
    )
    fig.tight_layout()
    return save(fig, "fig2_mean_skeletons.png")


def finger_extension(norm, labels):
    rows = {}
    for c in CLASSES:
        mask = labels == c
        if mask.any():
            rows[c] = {name: np.median(np.linalg.norm(norm[mask][:, tip], axis=1)) for name, tip in FINGERTIPS.items()}
    return pd.DataFrame.from_dict(rows, orient="index").reindex(CLASSES)


def plot_finger_extension(ext):
    vmax = max(t.max().max() for t in ext.values())
    fig, axes = plt.subplots(1, len(ext), figsize=(4.6 * len(ext) + 1, 3.8), squeeze=False)
    for k, (ax, (src, table)) in enumerate(zip(axes[0], ext.items())):
        values = table.to_numpy(float)
        im = ax.imshow(values, cmap=SEQUENTIAL, vmin=0, vmax=vmax, aspect="auto")
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                v = values[i, j]
                text = "—" if np.isnan(v) else f"{v:.2f}".replace(".", ",")
                color = "white" if v > 0.55 * vmax else INK
                ax.text(j, i, text, ha="center", va="center", fontsize=9, color=color)
        ax.set_xticks(range(len(table.columns)), table.columns, rotation=30, ha="right")
        # Строки у всех панелей одни и те же, подписываем только первую
        ax.set_yticks(range(len(table.index)), table.index if k == 0 else [])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(SOURCE_NAME[src].capitalize() if src == "own" else SOURCE_NAME[src])
    cbar = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.85, pad=0.02)
    cbar.set_label("расстояние кончика пальца от запястья,\nв длинах ладони", color=INK_2)
    cbar.outline.set_visible(False)
    cbar.ax.yaxis.set_major_formatter(COMMA)
    return save(fig, "fig3_finger_extension.png")


def hand_direction(xy):
    """Угол направления ладони (запястье → основание среднего пальца): 90° — вверх, −90° — вниз."""
    v = xy[:, MIDDLE_MCP] - xy[:, WRIST]
    return np.degrees(np.arctan2(-v[:, 1], v[:, 0]))


def plot_hand_direction(angles, labels):
    bins = np.arange(-180, 181, 15)
    centers = (bins[:-1] + bins[1:]) / 2
    sources = [s for s in ("hagrid", "own") if len(angles[s])]
    fig, axes = plt.subplots(len(sources), 2, figsize=(10, 2.4 * len(sources) + 0.6), sharex=True, sharey=True, squeeze=False)
    shares = {}
    for row, src in zip(axes, sources):
        groups = {"жесты-команды": labels[src] != "no_gesture", "no_gesture": labels[src] == "no_gesture"}
        for ax, (group, mask) in zip(row, groups.items()):
            a = angles[src][mask]
            hist, _ = np.histogram(a, bins=bins)
            share = hist / max(len(a), 1) * 100
            ax.bar(centers, share, width=12, color=SOURCE_COLOR[src])
            up = np.mean((a > 45) & (a < 135)) if len(a) else np.nan
            down = np.mean((a < -45) & (a > -135)) if len(a) else np.nan
            shares[(src, group)] = (up, down, len(a))
            ax.text(0.02, 0.95, f"вверх {up:.0%} · вниз {down:.0%}", transform=ax.transAxes, va="top", color=INK_2, fontsize=9)
            ax.yaxis.grid(True)
            ax.set_axisbelow(True)
            if src == sources[0]:
                ax.set_title(group)
        row[0].set_ylabel(f"{SOURCE_NAME[src]}\nдоля примеров, %")
    for ax in axes[-1]:
        ax.set_xticks([-180, -90, 0, 90, 180], ["влево", "вниз", "вправо", "вверх", "влево"])
        ax.set_xlabel("куда направлена ладонь (от запястья к пальцам)")
    fig.tight_layout()
    return save(fig, "fig4_hand_direction.png"), shares


def plot_palm_proportions(norm, labels):
    bins = np.arange(0.2, 1.5, 0.025)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    medians = {}
    for src in ("hagrid", "own"):
        pts = norm[src][labels[src] == "palm"]
        if not len(pts):
            continue
        ratio = np.linalg.norm(pts[:, INDEX_MCP] - pts[:, PINKY_MCP], axis=1)
        medians[src] = np.median(ratio)
        color = SOURCE_COLOR[src]
        ax.hist(ratio, bins=bins, density=True, histtype="stepfilled", color=color, alpha=0.1)
        ax.hist(ratio, bins=bins, density=True, histtype="step", color=color, lw=2, label=SOURCE_NAME[src])
        ax.axvline(medians[src], color=color, lw=1)
        ax.annotate(
            f"медиана {medians[src]:.2f}".replace(".", ","), (medians[src], 1), xycoords=("data", "axes fraction"),
            xytext=(4, -2), textcoords="offset points", va="top", color=INK_2, fontsize=9,
        )
    ax.xaxis.set_major_formatter(COMMA)
    ax.set_xlabel("ширина ладони / длина ладони (жест palm)")
    ax.set_ylabel("плотность")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return save(fig, "fig5_palm_proportions.png"), medians


def plot_samples_per_person(hg):
    per_person = hg.groupby("user_id").size()
    cap = 40
    clipped = per_person.clip(upper=cap)
    bins = np.arange(0.5, cap + 1.5, 1)
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(clipped, bins=bins, color=BLUE, rwidth=0.8)
    ax.set_xlabel(f"примеров (рук) на человека; последний столбец — {cap} и больше")
    ax.set_ylabel("людей")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_thousands))
    ax.text(
        0.98, 0.95, f"{fmt_int(len(per_person))} человек\nмедиана: {per_person.median():g}",
        transform=ax.transAxes, ha="right", va="top", color=INK_2, fontsize=9,
    )
    fig.tight_layout()
    return save(fig, "fig6_samples_per_person.png"), per_person


def plot_tsne(norm, labels, hg_split, per_class):
    rng = np.random.default_rng(0)
    parts, sources, classes = [], [], []
    for src, limit in (("hagrid", per_class), ("own", 200)):
        for c in CLASSES:
            mask = labels[src] == c
            if src == "hagrid":
                mask &= hg_split == "train"
            idx = np.flatnonzero(mask)
            if not len(idx):
                continue
            idx = rng.choice(idx, size=min(limit, len(idx)), replace=False)
            parts.append(norm[src][idx].reshape(len(idx), -1))
            sources += [src] * len(idx)
            classes += [c] * len(idx)
    features = np.concatenate(parts)
    sources, classes = np.array(sources), np.array(classes)
    print(f"  t-SNE по {len(features)} примерам...")
    emb = TSNE(n_components=2, perplexity=40, init="pca", random_state=0).fit_transform(features)

    fig, axes = plt.subplots(2, 4, figsize=(10, 5.4))
    for ax, c in zip(axes.flat, CLASSES):
        ax.scatter(emb[:, 0], emb[:, 1], s=2, color=BACKGROUND_MARK, linewidths=0, rasterized=True)
        for src, size in (("hagrid", 4), ("own", 9)):
            m = (classes == c) & (sources == src)
            ax.scatter(emb[m, 0], emb[m, 1], s=size, color=SOURCE_COLOR[src], linewidths=0.3, edgecolors="white", rasterized=True)
        ax.set_title(c, loc="center")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    legend_ax.legend(
        handles=[
            Line2D([0], [0], lw=0, marker="o", markersize=6, color=BLUE, label="HaGRID, этот жест"),
            Line2D([0], [0], lw=0, marker="o", markersize=6, color=ORANGE, label="свои записи, этот жест"),
            Line2D([0], [0], lw=0, marker="o", markersize=6, color=BACKGROUND_MARK, label="остальные жесты"),
        ],
        loc="center left",
    )
    fig.tight_layout()
    return save(fig, "fig7_tsne.png"), len(features)


# ---------- Сводка ----------

def md_table(df, index_name=""):
    header = "| " + " | ".join([index_name] + [str(c) for c in df.columns]) + " |"
    sep = "|" + "---|" * (len(df.columns) + 1)
    rows = ["| " + " | ".join([str(i)] + [str(v) for v in row]) + " |" for i, row in zip(df.index, df.to_numpy())]
    return "\n".join([header, sep, *rows])


def out_of_frame_share(df):
    x = df.filter(regex=r"^x\d+$").to_numpy(float)
    y = df.filter(regex=r"^y\d+$").to_numpy(float)
    return float((((x < 0) | (x > 1)) | ((y < 0) | (y > 1))).any(axis=1).mean()) if len(df) else float("nan")


def write_summary(hg, own, counts, ext, shares, palm_medians, per_person, figures):
    table = counts.copy()
    table["всего"] = table.sum(axis=1)
    table.columns = [f"HaGRID {c}" if c != "всего" else "HaGRID всего" for c in table.columns]
    if len(own):
        table["свои записи"] = own.groupby("label").size().reindex(CLASSES, fill_value=0)
    table.loc["всего"] = table.sum()
    table = table.map(fmt_int)

    users = {s: hg.loc[hg.split == s, "user_id"].nunique() for s in SPLITS}
    mean_per_person = f"{per_person.mean():.1f}".replace(".", ",")
    own_people = own.groupby("user_id").size() if len(own) else pd.Series(dtype=int)
    hand_share = own["handedness"].value_counts(normalize=True) if len(own) else pd.Series(dtype=float)

    lines = [
        "# Сводка по датасету",
        "",
        "Создаётся скриптом `python -m src.analyze_data`. Числа обновляются при каждом запуске.",
        "",
        "## Объём",
        "",
        md_table(table, "жест"),
        "",
        f"В HaGRID {fmt_int(sum(users.values()))} человек: train {fmt_int(users['train'])}, val {fmt_int(users['val'])}, "
        f"test {fmt_int(users['test'])}. Один и тот же человек не попадает в две выборки. "
        f"На человека приходится в среднем {mean_per_person} примера, медиана {per_person.median():g}.",
        "",
    ]
    if len(own):
        lines += [
            f"Свои записи: {len(own_people)} чел. ({', '.join(f'{p}: {fmt_int(n)}' for p, n in own_people.items())}). "
            f"Рука: " + ", ".join(f"{'правая' if h == 'Right' else 'левая'} {pct(v)}" for h, v in hand_share.items()) + ".",
            "",
        ]
    lines += [
        "## Качество точек",
        "",
        f"Доля примеров, где часть точек за краем кадра: HaGRID {pct(out_of_frame_share(hg))}, "
        f"свои записи {pct(out_of_frame_share(own))}. "
        "Скрипт и страница записи такие кадры больше не сохраняют, старые примеры пока оставлены.",
        "",
        "## Насколько вытянуты пальцы",
        "",
        "Медиана расстояния от кончика пальца до запястья, в длинах ладони (ладонь — от запястья до основания среднего пальца).",
        "",
    ]
    for src, t in ext.items():
        lines += [f"**{SOURCE_NAME[src]}**", "", md_table(t.map(lambda v: "—" if pd.isna(v) else f"{v:.2f}".replace(".", ",")), "жест"), ""]

    lines += ["## Куда направлена ладонь", "", "| источник | группа | вверх | вниз | примеров |", "|---|---|---|---|---|"]
    for (src, group), (up, down, n) in shares.items():
        lines.append(f"| {SOURCE_NAME[src]} | {group} | {pct(up)} | {pct(down)} | {fmt_int(n)} |")
    lines += [
        "",
        "## Пропорции ладони",
        "",
        "Медиана отношения ширины ладони (основания указательного пальца и мизинца) к её длине для жеста palm: "
        + ", ".join(f"{SOURCE_NAME[s]} {v:.2f}".replace(".", ",") for s, v in palm_medians.items())
        + ". У своих записей координаты пересчитаны с учётом размера кадра, у HaGRID размер кадров неизвестен.",
        "",
        "## Рисунки",
        "",
    ]
    for i, (name, caption) in enumerate(figures, start=1):
        lines += [f"![{name}](figures/{name})", "", f"Рисунок {i} — {caption}", ""]

    path = REPORTS / "dataset_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  {path.relative_to(ROOT)}")


def main():
    args = parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)

    hg = load_hagrid()
    own = load_own()
    print(f"HaGRID: {fmt_int(len(hg))} рук, свои записи: {fmt_int(len(own))}")

    xy = {"hagrid": landmarks_xy(hg), "own": landmarks_xy(own) if len(own) else np.empty((0, 21, 2))}
    norm = {src: canonical_side(normalize(v)) if len(v) else v for src, v in xy.items()}
    labels = {"hagrid": hg["label"].to_numpy(), "own": own["label"].to_numpy()}

    print("Графики:")
    figures = []
    name, counts = plot_class_counts(hg, own)
    figures.append((name, "Распределение примеров по жестам: HaGRID по выборкам train/val/test и собственные записи"))
    figures.append((
        plot_mean_skeletons(norm, labels),
        "Усреднённые скелеты жестов после нормализации (запястье в начале координат, масштаб по длине ладони). "
        "Левые руки отражены, чтобы совпадать с правыми",
    ))
    ext = {src: finger_extension(norm[src], labels[src]) for src in norm if len(norm[src])}
    figures.append((plot_finger_extension(ext), "Насколько вытянут каждый палец в разных жестах (медиана)"))
    angles = {src: hand_direction(v) if len(v) else np.empty(0) for src, v in xy.items()}
    name, shares = plot_hand_direction(angles, labels)
    figures.append((name, "Направление ладони: в HaGRID класс no_gesture — в основном опущенная рука, в своих записях — поднятая"))
    name, palm_medians = plot_palm_proportions(norm, labels)
    figures.append((name, "Пропорции ладони в жесте palm: влияние неизвестного размера кадров HaGRID"))
    name, per_person = plot_samples_per_person(hg)
    figures.append((name, "Сколько примеров HaGRID приходится на одного человека"))
    if not args.skip_tsne:
        name, n = plot_tsne(norm, labels, hg["split"].to_numpy(), args.tsne_per_class)
        figures.append((
            name,
            f"Двумерная проекция t-SNE нормализованных точек ({fmt_int(n)} примеров). "
            "Каждая панель выделяет один жест, остальные показаны серым",
        ))

    print("Сводка:")
    write_summary(hg, own, counts, ext, shares, palm_medians, per_person, figures)


if __name__ == "__main__":
    main()
