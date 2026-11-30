"""Complete the four original visualization tasks. Keep plotting separate from fitting.

One palette is shared by every panel (setosa blue, versicolor orange, virginica
green) so a species keeps the same colour from figure to figure.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SPECIES = ("setosa", "versicolor", "virginica")
REGION_COLOURS = ("#4C72B0", "#DD8452", "#55A868")
PROBABILITY_CMAPS = ("Blues", "Oranges", "Greens")

# Probe limits used by main.py for the 2-D grid; draw_frame needs them because it
# receives standardised probes and no scaler.
GRID_X3 = (0.6, 7.3)
GRID_X4 = (-0.1, 2.8)

X3_LABEL = "petal length $x_3$ (cm)"
X4_LABEL = "petal width $x_4$ (cm)"


def _decorate_2d(ax, xx, yy):
    """Axis limits come from the probe grid, so both classifiers share one frame."""
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xlabel(X3_LABEL, fontsize=8)
    ax.set_ylabel(X4_LABEL, fontsize=8)
    ax.tick_params(labelsize=7)


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # region holds class IDs on the same (row = x4, column = x3) grid as xx and yy,
    # so contourf takes it directly, without a transpose.
    levels = [-0.5, 0.5, 1.5, 2.5]
    ax.contourf(xx, yy, region, levels=levels, colors=list(REGION_COLOURS), alpha=0.28)
    ax.contour(xx, yy, region, levels=levels[1:-1], colors="white", linewidths=0.7)

    for species_id in range(3):
        rows = y == species_id
        ax.scatter(X[rows, 0], X[rows, 1], s=14, c=REGION_COLOURS[species_id],
                   edgecolors="black", linewidths=0.3, zorder=3)

    _decorate_2d(ax, xx, yy)
    ax.set_title("predicted regions and measured flowers", fontsize=9)
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=4,
                      markerfacecolor=REGION_COLOURS[i], markeredgecolor="black",
                      label=SPECIES[i]) for i in range(3)]
    ax.legend(handles=handles, loc="upper left", fontsize=6.5, framealpha=0.9)


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # probabilities has shape (rows, columns, 3); column i belongs to class_names[i].
    levels = np.linspace(0.0, 1.0, 11)
    for index, ax in enumerate(axes):
        panel = probabilities[:, :, index]
        filled = ax.contourf(xx, yy, panel, levels=levels,
                             cmap=PROBABILITY_CMAPS[index], vmin=0.0, vmax=1.0)
        ax.contour(xx, yy, panel, levels=[0.5], colors="black",
                   linewidths=0.7, linestyles="--")
        _decorate_2d(ax, xx, yy)
        ax.set_title(f"$P$({class_names[index]})", fontsize=9)
        bar = plt.colorbar(filled, ax=ax, fraction=0.046, pad=0.02, ticks=[0, 0.5, 1])
        bar.ax.tick_params(labelsize=6)
        bar.set_label("probability", fontsize=7)


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # The supplied binary model is fitted in raw feature units, so no scaler here.
    w2, w3, w4 = model.coef_[0]
    intercept = model.intercept_[0]

    # Fix x2 and x3 on a grid, then solve s = 0 for x4: the ties form one plane.
    x2 = np.linspace(X[:, 0].min() - 0.05, X[:, 0].max() + 0.05, 31)
    x3 = np.linspace(X[:, 1].min() - 0.05, X[:, 1].max() + 0.05, 31)

    # The plane rises above the flowers at the short-petal end and drops below them
    # at the long-petal end, and matplotlib does not clip a surface to the axis box.
    # Rather than masking a rectangular sheet and leaving a stepped edge, the plane
    # is built as the band of x3 that keeps x4 inside the plotted z range.
    z_min, z_max = 0.9, 2.6
    edge_a = -(z_max * w4 + w2 * x2 + intercept) / w3
    edge_b = -(z_min * w4 + w2 * x2 + intercept) / w3
    lower = np.clip(np.minimum(edge_a, edge_b), x3.min(), x3.max())
    upper = np.clip(np.maximum(edge_a, edge_b), x3.min(), x3.max())

    along = np.linspace(0.0, 1.0, 41)
    band_x2 = np.repeat(x2[:, None], along.size, axis=1)
    band_x3 = lower[:, None] + (upper - lower)[:, None] * along[None, :]
    band_x4 = -(w2 * band_x2 + w3 * band_x3 + intercept) / w4
    ax.plot_surface(band_x2, band_x3, band_x4, color="0.55", alpha=0.45,
                    linewidth=0, antialiased=True, rstride=1, cstride=1)

    for species_id, colour in ((1, REGION_COLOURS[1]), (2, REGION_COLOURS[2])):
        rows = y == species_id
        ax.scatter(X[rows, 0], X[rows, 1], X[rows, 2], s=13, c=colour,
                   edgecolors="black", linewidths=0.25, depthshade=False)

    ax.set_xlim(x2.min(), x2.max())
    ax.set_ylim(x3.min(), x3.max())
    ax.set_zlim(z_min, z_max)
    ax.set_xlabel("sepal width $x_2$ (cm)", fontsize=8, labelpad=-2)
    ax.set_ylabel("petal length $x_3$ (cm)", fontsize=8, labelpad=-2)
    ax.set_zlabel("petal width $x_4$ (cm)", fontsize=8, labelpad=-2)
    ax.tick_params(labelsize=6, pad=-1)
    ax.set_title("$P$(virginica) $=0.5$ plane through the measured flowers", fontsize=9)
    ax.view_init(elev=30, azim=-40)

    handles = [Line2D([], [], marker="o", linestyle="none", markersize=4,
                      markerfacecolor=REGION_COLOURS[i], markeredgecolor="black",
                      label=SPECIES[i]) for i in (1, 2)]
    handles.append(Patch(facecolor="0.55", alpha=0.5, label="$P$(virginica) $=0.5$"))
    ax.legend(handles=handles, loc="upper left", fontsize=6.5, framealpha=0.9)


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    n_x2, n_x3, n_x4 = 11, 15, 11
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), n_x2)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), n_x3)
    x4 = np.linspace(X[:, 2].min(), X[:, 2].max(), n_x4)
    grid_x2, grid_x3, grid_x4 = np.meshgrid(x2, x3, x4, indexing="ij")
    probes = np.stack([grid_x2.ravel(), grid_x3.ravel(), grid_x4.ravel()], axis=1)

    # model.classes_ is [1, 2], so column 1 of predict_proba is P(virginica).
    probability = model.predict_proba(probes)[:, 1]

    cloud = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2], c=probability,
                       cmap="viridis", vmin=0.0, vmax=1.0, s=7, alpha=0.55,
                       linewidths=0, depthshade=False)
    # Outlined circles mark the measured flowers, as on slide 53.
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], facecolors="none", edgecolors="black",
               s=14, linewidths=0.45, depthshade=False)

    ax.set_xlabel("sepal width $x_2$ (cm)", fontsize=8, labelpad=-2)
    ax.set_ylabel("petal length $x_3$ (cm)", fontsize=8, labelpad=-2)
    ax.set_zlabel("petal width $x_4$ (cm)", fontsize=8, labelpad=-2)
    ax.tick_params(labelsize=6, pad=-1)
    ax.set_title(f"{probes.shape[0]} probes coloured by $P$(virginica)", fontsize=9)
    ax.view_init(elev=30, azim=-40)

    bar = plt.colorbar(cloud, ax=ax, fraction=0.03, pad=0.09, ticks=[0, 0.5, 1])
    bar.ax.tick_params(labelsize=6)
    bar.set_label("$P$(virginica)", fontsize=7)


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # state is one saved (W, b) pair; grid holds standardised probes and shape is
    # the probe grid's 2-D shape. Nothing is fitted here: only the argmax of Wx+b.
    weights, biases = state
    labels = (grid @ weights + biases).argmax(axis=1).reshape(shape)

    # The probe grid is affine in the raw measurements, so evenly spaced raw axes
    # give each label cell its true position without inverting the scaler.
    x3 = np.linspace(GRID_X3[0], GRID_X3[1], shape[1])
    x4 = np.linspace(GRID_X4[0], GRID_X4[1], shape[0])
    ax.contourf(x3, x4, labels, levels=[-0.5, 0.5, 1.5, 2.5],
                colors=list(REGION_COLOURS), alpha=0.28)
    ax.scatter(X[:, 0], X[:, 1], s=4, c=[REGION_COLOURS[i] for i in y],
               edgecolors="none", zorder=3)
    ax.set_xlim(GRID_X3)
    ax.set_ylim(GRID_X4)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
