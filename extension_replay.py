"""Task #4 扩展：把训练过程中存下来的参数重放一遍。

npz 里有 301 组 (W, b)，这里挑 7 个 epoch 画出来，看分界面是怎么一点点转过去的，
再跟 csv 里记录的准确率对一下。

探针网格跟 main.py 用的是同一个，所以画出来能和 outputs/logistic_regions.png 直接比。
"""
from pathlib import Path
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame, REGION_COLOURS, SPECIES, GRID_X3, GRID_X4

EPOCHS = (0, 1, 5, 15, 50, 150, 300)


def build_reference_split():
    """把 main.py 的划分和 scaler 复原一遍，不然存下来的参数套不上去。"""
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=.3, stratify=y,
                                  random_state=42)
    scaler = StandardScaler().fit(X[train])
    return X, y, train, val, scaler


def load_saved_states(path=Path("data/learning_states.npz")):
    with np.load(path) as stored:
        return stored["weights"], stored["biases"]


def load_history(path=Path("data/learning_history.csv")):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return (np.array([float(r["train_accuracy"]) for r in rows]),
            np.array([float(r["val_accuracy"]) for r in rows]))


def main():
    out = Path("outputs")
    out.mkdir(exist_ok=True)

    X, y, train, val, scaler = build_reference_split()
    weights, biases = load_saved_states()
    train_acc, val_acc = load_history()

    xx, yy = np.meshgrid(np.linspace(*GRID_X3, 160), np.linspace(*GRID_X4, 120))
    raw_grid = np.c_[xx.ravel(), yy.ravel()]
    grid = scaler.transform(raw_grid)

    fig, panels = plt.subplots(2, 4, figsize=(11.5, 5.4), layout="constrained")
    panels = panels.ravel()

    for index, epoch in enumerate(EPOCHS):
        ax = panels[index]
        draw_frame(ax, (weights[epoch], biases[epoch]), grid, xx.shape, X, y)
        ax.set_title(f"epoch {epoch}   val {val_acc[epoch]:.1%}", fontsize=8)
        if index % 4 == 0:
            ax.set_ylabel("petal width $x_4$ (cm)", fontsize=8)

    # 第 8 格放准确率曲线，顺便把重放的几个点标出来
    ax = panels[len(EPOCHS)]
    epochs = np.arange(len(val_acc))
    ax.plot(epochs, train_acc, color="#4C72B0", linewidth=1.0, label="train")
    ax.plot(epochs, val_acc, color="#C44E52", linewidth=1.0, label="validation")
    shown = list(EPOCHS)
    ax.scatter(shown, val_acc[shown], s=16, color="#C44E52", zorder=3)
    for epoch in shown:
        ax.annotate(str(epoch), (epoch, val_acc[epoch]), fontsize=6,
                    textcoords="offset points", xytext=(0, 4), ha="center")
    ax.set_xlabel("epoch", fontsize=8)
    ax.set_ylabel("accuracy", fontsize=8)
    ax.set_ylim(0.2, 1.02)
    ax.tick_params(labelsize=7)
    ax.set_title("recorded accuracy", fontsize=8)
    ax.legend(fontsize=6.5, loc="lower right", framealpha=0.9)
    ax.grid(alpha=0.25, linewidth=0.5)

    handles = [plt.Line2D([], [], marker="o", linestyle="none", markersize=4,
                          markerfacecolor=REGION_COLOURS[i], markeredgecolor="black",
                          label=SPECIES[i]) for i in range(3)]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, -0.015))
    fig.suptitle("predicted regions replayed from saved parameters", fontsize=10)

    target = out / "replay_states.png"
    fig.savefig(target, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("SAVED", target)

    # 自检：用同一组 (W, b) 在验证集上重算一遍，看能不能对上 csv 里记的准确率
    print("epoch  panel-map val acc  csv val acc")
    for epoch in EPOCHS:
        scores = scaler.transform(X[val]) @ weights[epoch] + biases[epoch]
        correct = (scores.argmax(axis=1) == y[val]).mean()
        print(f"{epoch:5d}  {correct:17.3f}  {val_acc[epoch]:11.3f}")


if __name__ == "__main__":
    main()
