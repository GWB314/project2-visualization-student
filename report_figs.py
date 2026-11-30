"""Rebuild the assignment figures at print size for the report.

Every figure is rendered at roughly the width it will occupy in the PDF, so the
absolute font sizes inside tasks.py come out at their nominal point size. The
functions in tasks.py do the drawing; this script only arranges panels.
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from tasks import (plot_regions, plot_probabilities, plot_boundary_3d,
                   plot_probability_3d, draw_frame, REGION_COLOURS, SPECIES,
                   GRID_X3, GRID_X4)
from extension_replay import build_reference_split, load_saved_states, load_history

FIGS = Path("report/figs")
REPORT_EPOCHS = (0, 1, 5, 15, 50, 150, 300)


def build():
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=.3, stratify=y,
                                  random_state=42)
    scaler = StandardScaler().fit(X[train])
    xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160), np.linspace(-.1, 2.8, 120))
    grid = np.c_[xx.ravel(), yy.ravel()]

    fitted, accuracy = [], {}
    for name, model in (("logistic", LogisticRegression(max_iter=500)),
                        ("forest", RandomForestClassifier(n_estimators=100,
                                                          random_state=42))):
        model.fit(scaler.transform(X[train]), y[train])
        p = model.predict_proba(scaler.transform(grid))
        region = model.classes_[p.argmax(1)].reshape(xx.shape)
        accuracy[name] = model.score(scaler.transform(X[val]), y[val])
        fitted.append((name, region, p.reshape(*xx.shape, -1)))
    return iris, X, y, xx, yy, fitted, accuracy


def figure_regions(iris, X, y, xx, yy, fitted, accuracy):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), layout="constrained")
    for ax, (name, region, _) in zip(axes, fitted):
        plot_regions(ax, xx, yy, region, X, y)
        ax.set_title(f"{name} · validation {accuracy[name]:.1%}", fontsize=8.5)
    fig.savefig(FIGS / "fig1_regions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_probabilities(iris, xx, yy, fitted):
    fig, axes = plt.subplots(2, 3, figsize=(7.3, 4.6))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.88, bottom=0.09,
                        wspace=0.85, hspace=0.45)
    for row, (name, _, probabilities) in enumerate(fitted):
        plot_probabilities(axes[row], xx, yy, probabilities, iris.target_names)
        axes[row, 0].text(-0.55, 0.5, name, transform=axes[row, 0].transAxes,
                          rotation=90, va="center", ha="center", fontsize=8,
                          fontweight="bold")
    fig.savefig(FIGS / "fig2_probabilities.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_boundary(X3, y3, model3):
    fig = plt.figure(figsize=(3.5, 3.25))
    ax = fig.add_subplot(projection="3d")
    plot_boundary_3d(ax, model3, X3, y3)
    ax.set_title("binary model, $P(\\mathrm{virginica})=0.5$", fontsize=7.5)
    for text in ax.get_legend().get_texts():
        text.set_fontsize(5.5)
    fig.savefig(FIGS / "fig3_boundary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_probability3d(X3, y3, model3):
    fig = plt.figure(figsize=(3.5, 3.25))
    ax = fig.add_subplot(projection="3d")
    plot_probability_3d(ax, model3, X3, y3)
    ax.set_title("1,815 probes, coloured by $P(\\mathrm{virginica})$", fontsize=7.5)
    # The upright colorbar of the standalone figure collides with the z label at
    # this width, so the report version carries a horizontal one underneath.
    for extra in list(fig.axes[1:]):
        extra.remove()
    bar = fig.colorbar(ax.collections[0], ax=ax, orientation="horizontal",
                       fraction=0.05, pad=0.13, ticks=[0, 0.5, 1])
    bar.set_label("$P(\\mathrm{virginica})$", fontsize=7)
    bar.ax.tick_params(labelsize=6)
    fig.savefig(FIGS / "fig4_probability3d.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_replay():
    X, y, train, val, scaler = build_reference_split()
    weights, biases = load_saved_states()
    train_acc, val_acc = load_history()

    xx, yy = np.meshgrid(np.linspace(*GRID_X3, 160), np.linspace(*GRID_X4, 120))
    grid = scaler.transform(np.c_[xx.ravel(), yy.ravel()])

    fig, panels = plt.subplots(2, 4, figsize=(6.9, 4.1), layout="constrained")
    panels = panels.ravel()
    for index, epoch in enumerate(REPORT_EPOCHS):
        ax = panels[index]
        draw_frame(ax, (weights[epoch], biases[epoch]), grid, xx.shape, X, y)
        ax.set_title(f"epoch {epoch} · {val_acc[epoch]:.1%}", fontsize=7.5)
        if index % 4 == 0:
            ax.set_ylabel("petal width $x_4$ (cm)", fontsize=7)

    ax = panels[len(REPORT_EPOCHS)]
    epochs = np.arange(len(val_acc))
    ax.plot(epochs, train_acc, color="#4C72B0", linewidth=0.9, label="train")
    ax.plot(epochs, val_acc, color="#C44E52", linewidth=0.9, label="validation")
    ax.scatter(REPORT_EPOCHS, val_acc[list(REPORT_EPOCHS)], s=12,
               color="#C44E52", zorder=3)
    ax.set_xlabel("epoch", fontsize=7)
    ax.set_ylabel("accuracy", fontsize=7)
    ax.set_ylim(0.2, 1.03)
    ax.tick_params(labelsize=6)
    ax.set_title("recorded accuracy", fontsize=7.5)
    ax.legend(fontsize=6, loc="lower right", framealpha=0.9)
    ax.grid(alpha=0.25, linewidth=0.4)

    handles = [plt.Line2D([], [], marker="o", linestyle="none", markersize=3.5,
                          markerfacecolor=REGION_COLOURS[i], markeredgecolor="black",
                          label=SPECIES[i]) for i in range(3)]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.5,
               frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.savefig(FIGS / "fig5_replay.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    iris, X, y, xx, yy, fitted, accuracy = build()

    figure_regions(iris, X, y, xx, yy, fitted, accuracy)
    figure_probabilities(iris, xx, yy, fitted)

    mask = y > 0
    X3, y3 = iris.data[mask][:, [1, 2, 3]], y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
    figure_boundary(X3, y3, model3)
    figure_probability3d(X3, y3, model3)
    figure_replay()

    for path in sorted(FIGS.glob("*.png")):
        print(f"{path.name:26s} {path.stat().st_size / 1024:7.1f} KB")


if __name__ == "__main__":
    main()
