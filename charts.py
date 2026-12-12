"""Part C, Task 5: three chart functions. Each returns a matplotlib Figure and never saves a file.

Every title states the finding with its number, so the chart still says something when read alone.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
ACCENT, MUTED, INK = "#E40000", "#B9BEC7", "#1F2933"     # one highlight colour, everything else quiet


def _closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK)
    ax.title.set_color(INK)


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities; the slowest city is highlighted."""
    means = _closed(tickets).groupby("city")["resolution_hours"].mean().reindex(METROS)
    slowest = means.idxmax()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(means.index, means.values, color=[ACCENT if c == slowest else MUTED for c in means.index])
    ax.bar_label(bars, labels=["%.1f h" % v for v in means.values], padding=3, color=INK)
    ax.set_ylim(0, means.max() * 1.18)
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s is slowest: %.1f h mean resolution vs %.1f h in %s"
                 % (slowest, means.max(), means.min(), means.idxmin()), fontsize=11)
    _style(ax)
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    """Distribution of resolution time: a long right tail pulls the mean above the median."""
    hours = _closed(tickets)["resolution_hours"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(hours, bins=40, color=MUTED, edgecolor="white")
    ax.axvline(hours.median(), color=INK, linestyle="--", linewidth=1.2, label="median")
    ax.axvline(hours.mean(), color=ACCENT, linewidth=1.6, label="mean")
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Closed tickets")
    ax.set_title("Right-skewed: median %.1f h, mean %.1f h, %d of %d tickets over 48 h"
                 % (hours.median(), hours.mean(), int((hours > 48).sum()), len(hours)), fontsize=11)
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric feature-table columns.

    The title names the strongest link to churn among the clean features, and flags the leak column
    (retention_offer_declined is recorded during cancellation, so it cannot be used to predict it).
    """
    numeric = features.select_dtypes(include=[np.number])
    corr = numeric.corr()
    to_churn = corr["churned"].drop("churned")
    leak = "retention_offer_declined"
    clean = to_churn.drop(leak, errors="ignore")
    best = clean.abs().idxmax()
    fig, ax = plt.subplots(figsize=(8.5, 7))
    image = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = list(corr.columns)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = corr.values[i, j]
            ax.text(j, i, "%.2f" % v, ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 0.6 else INK)
    fig.colorbar(image, ax=ax, shrink=0.75, label="Pearson r")
    ax.set_title("Best clean churn signal: %s (r = %.2f); %s r = %.2f is a leak"
                 % (best, clean[best], leak, to_churn[leak]), fontsize=10)
    ax.title.set_color(INK)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    t = pd.read_csv("data/clean/tickets.csv")
    f = pd.read_csv("outputs/subscriber_features.csv")
    for fn, data in [(chart_city_bar, t), (chart_resolution_hist, t), (chart_corr_heatmap, f)]:
        print(fn.__name__, "->", fn(data).axes[0].get_title())
