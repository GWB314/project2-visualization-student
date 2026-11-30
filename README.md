# Project 2 · Classifier visualization

Use Matplotlib to show what fitted classifiers predict on the Iris dataset. The supplied `main.py` prepares the data, fits the models and calls the plotting functions. Complete the four required functions in `tasks.py`, then add an explained extension of your choice.

The four task links below open the original pages from the lecture. Iris is included with scikit-learn.

| Section | Lecture pages |
| --- | --- |
| Task #1 · Compare classifiers | 43–49 |
| Task #2 · Draw a 3D boundary | 50–52 |
| Task #3 · Draw 3D probabilities | 53; page 54 shows an optional overlay |
| Task #4 · Explain an extension | 55–57; page 54 gives another extension example |
| Checks and submission | 58 |

## Run the starter

Open a terminal in `project2-visualization-student`, then run:

```bash
python -m pip install -r requirements.txt
python main.py
```

The starter loads Iris through scikit-learn and runs the supplied model pipeline. It reports six unfinished plotting calls and produces no completed assignment figures yet. Task #1 calls each of its two plotting functions for two classifiers, so four required functions produce six calls.

After implementing the required functions, run:

```bash
python main.py --completed
```

This flag fails if a required plotting call still raises `NotImplementedError`. Inspect the generated figures yourself. Check the axes, colors and explanations against the figures after running it.

## Task #1

Compare **at least two classifiers** for three species using two features. The starter supplies logistic regression and random forest. Keep the same training/validation split, feature coordinates and plotting limits when comparing them.

The inputs are petal length `x₃` and petal width `x₄`, in centimeters. `X[:, 0]` contains petal length and `X[:, 1]` contains petal width. The supplied stratified split uses 105 training rows and 45 validation rows. The scaler is fitted to the training rows and reused for validation and probe coordinates.

Complete these functions in `tasks.py`.

- `plot_regions(ax, xx, yy, region, X, y)` draws the predicted class regions and the observed flowers.
- `plot_probabilities(axes, xx, yy, probabilities, class_names)` draws one probability panel per species, with a common 0–1 scale and meaningful colorbars.

With the supplied pair of classifiers, the outputs are `outputs/logistic_regions.png`, `outputs/logistic_probabilities.png`, `outputs/forest_regions.png` and `outputs/forest_probabilities.png`. Compare both the visible prediction patterns and the validation results. Match probability columns to species using the model's class order.

[Lecture · slides 43–49](task-sources/Task-1.pdf) · [Open tasks.py](tasks.py)

## Task #2

Draw a 3D view of the binary classifier's decision boundary. Complete `plot_boundary_3d(ax, model, X, y)` with the observed flowers and the plane where `P(virginica) = 0.5`.

The feature order is sepal width `x₂`, petal length `x₃`, then petal width `x₄`, all in centimeters. The supplied binary model uses versicolor and virginica and is fitted to all 100 non-setosa flowers in raw units. Explain its geometry with these same three feature axes. Describe these outputs as views of the fitted model’s geometry.

The output is `outputs/boundary_3d.png`.

[Lecture · slides 50–52](task-sources/Task-2.pdf) · [Open tasks.py](tasks.py)

## Task #3

Show how the same binary classifier's probability changes throughout the three-feature space. Complete `plot_probability_3d(ax, model, X, y)`.

A colored 3D probe grid is one valid approach. Color each probe by a named species probability, label all three feature axes and use a fixed 0–1 probability scale. Probability slices may accompany the required 3D view. The binary model's `classes_` is `[1, 2]`, corresponding to versicolor and virginica, so read its probability columns in that order.

The output is `outputs/probability_3d.png`. Page 54 demonstrates an optional overlay combining the decision plane and probability probes.

[Lecture · slide 53](task-sources/Task-3.pdf) · [Open tasks.py](tasks.py) · [Read the supplied model and data pipeline](main.py)

## Task #4

Add an explained extension that helps the reader answer a question about the classifier. Examples include combining the 3D boundary and probability view, or replaying saved classifier states as an animation.

`draw_frame(ax, state, grid, shape, X, y)` is an optional hook for a saved-state extension. Choose the functions and output filenames appropriate to your own extension. Include its output and explain what you implemented and what it makes visible.

Include your extension output alongside the six core figures and identify your contribution in the report.

For a saved-state replay, use the [saved weights and biases](data/learning_states.npz) and [accuracy history](data/learning_history.csv). Each of the 301 rows in the history records one epoch. At epoch `e`, `weights[e]` has shape `(2, 3)` and `biases[e]` has shape `(3,)`. The states take standardized petal measurements in the order `[petal length, petal width]`. Use the scaler fitted on the supplied training split.

[Lecture · slides 54–57](task-sources/Task-4.pdf) · [Open tasks.py](tasks.py)

## Report and submission

Submit your implementation, the figures for Tasks #1–3, the output for Task #4 and a report connecting your explanations to those figures.

A strong report explains the axes, units and colors, states the evaluation setup, compares the classifiers, discusses an overlap or error, explains the 3D views and identifies the student's contribution. A synthetic probe is a chosen model input. The 3D model uses all 100 binary samples for fitting, while the 2D comparison evaluates the held-out 45 flowers.

Assessment remains **code 30 + report 70**, with the agreed interview factor.

## Reproducing this submission

Everything above is the course description. This section describes what was
actually implemented, in the order it has to be run.

**Environment.** Python 3.13.14 in a local `.venv` (excluded from the repository):
`python -m venv .venv`, then `.venv/Scripts/python.exe -m pip install -r
requirements.txt`. The figures in `report/` were produced with NumPy 2.5.5,
Matplotlib 3.11.2 and scikit-learn 1.9.1, all inside the ranges pinned by
`requirements.txt`.

**What changed.** Four functions and the optional hook in `tasks.py` were
implemented. `main.py`, `requirements.txt`, `data/` and `task-sources/` are
untouched, so the figures are exactly what the supplied pipeline asks for. Two
scripts were added: `extension_replay.py` (Task #4) and `report_figs.py` (print-size
composites for the report, no new drawing logic).

```bash
.venv/Scripts/python.exe main.py --completed     # six figures, exit status 0
.venv/Scripts/python.exe extension_replay.py     # Task #4 output, plus a cross-check
.venv/Scripts/python.exe report_figs.py          # report/figs/*.png
```

`main.py --completed` prints the validation accuracy of both classifiers and exits
with status 0 only when no required plotting call is still unimplemented. It takes
about 7 s here.

**Outputs.**

| File | Task | Content |
| --- | --- | --- |
| `outputs/logistic_regions.png` | #1 | decision regions, petal length × petal width |
| `outputs/forest_regions.png` | #1 | same frame, random forest |
| `outputs/logistic_probabilities.png` | #1 | three 0–1 probability panels |
| `outputs/forest_probabilities.png` | #1 | same, with the forest's stepped values |
| `outputs/boundary_3d.png` | #2 | $P(\text{virginica})=0.5$ plane through 100 flowers |
| `outputs/probability_3d.png` | #3 | 1,815 probes coloured by $P(\text{virginica})$ |
| `outputs/replay_states.png` | #4 | seven saved states replayed, plus the accuracy curve |
| `report/figs/*.png` | — | composites sized for the PDF, built from the same functions |
| `report/main.tex` | — | the report, compiled with XeLaTeX on Overleaf |

**Task #4.** `extension_replay.py` reads `data/learning_states.npz` and
`data/learning_history.csv`, rebuilds the 105/45 split and the scaler exactly as
`main.py` does, and applies seven saved `(W, b)` pairs to the same 160 × 120 petal
grid. Nothing is retrained. The script prints a check that the predictions from each
saved state reproduce the validation accuracy recorded in the CSV, epoch by epoch;
`draw_frame` in `tasks.py` is the hook that draws one state.

**One thing to watch.** The 2-D figures are held-out results over 45 flowers; the
3-D figures are views of a model fitted on all 100 non-setosa flowers. The report
states this in both places, and any figure caption copied out of context should keep
the distinction.
