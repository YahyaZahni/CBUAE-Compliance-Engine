"""Figures of the README, drawn from the result files (aggregate results only).

  python -m cbuae_conformity.figures          # -> outputs/figures/*.png
"""
import logging

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402

from .config import ROOT, workspace  # noqa: E402

OUT = ROOT / "outputs" / "figures"
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)         # not every font has a semibold weight
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"      # fixed order, safe for colour-blind readers
INK, SOFT, GRID, OTHER = "#191919", "#666666", "#e4e4e4", "#a8a8a8"
SYSTEM = {"engine": BLUE, "quarterly audit": ORANGE, "rules only": AQUA, "audit, look-back": YELLOW}
PX = 0.75                                                                    # points per pixel at 96 dpi
CLEAR = {"facecolor": "white", "edgecolor": "none", "pad": 1}                # keeps a label readable where it crosses a grid line
plt.rcParams.update({"font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 9.5, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": PX, "xtick.major.size": 0, "ytick.major.size": 0,
                     "lines.linewidth": 2 * PX, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "legend.frameon": False,
                     "savefig.dpi": 200, "figure.facecolor": "white"})


def _save(fig, name, title, note, top):
    """Title and note are left-aligned with the figure; `top` is the share of its height left to the axes."""
    fig.tight_layout(rect=(0, 0, 1, top))
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.10 / h, title, fontsize=12, fontweight="semibold", va="top")
    fig.text(0.012, 1 - 0.36 / h, note, fontsize=9, color=SOFT, va="top", linespacing=1.35)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def _bar(ax, y, value, color, height):
    """Horizontal bar with a square start and a rounded end (4 px)."""
    fig = ax.figure
    box = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    rx, ry = 4 / 96 / box.width * (x1 - x0), 4 / 96 / box.height * abs(y1 - y0)
    rx, a, b = min(rx, value), y - height / 2, y + height / 2
    if value > 0:
        p = [(0, a), (value - rx, a), (value, a), (value, a + ry), (value, b - ry), (value, b), (value - rx, b), (0, b), (0, a)]
        c = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
        ax.add_patch(PathPatch(Path(p, c), facecolor=color, linewidth=0))


def _legend(fig, items, y, x=0.012):
    """One row of line keys above the axes, in text colour."""
    h = [plt.Line2D([], [], color=c, linewidth=2 * PX if kind == "line" else 7 * PX, solid_capstyle="round" if kind == "line" else "butt") for _, c, kind in items]
    fig.legend(h, [n for n, _, _ in items], loc="upper left", bbox_to_anchor=(x, y), ncol=len(items), fontsize=9, labelcolor=INK, handlelength=1.4,
               columnspacing=1.6, borderaxespad=0, borderpad=0)


def policy_reading():
    d = pd.read_csv(workspace().step(3) / "coverage_metrics.csv")
    d = d[(d.split == "test") & (d.edit != "all")].assign(who=lambda x: np.where(x.method.str.startswith("llm"), "LLM", "Keyword baseline"))
    if d.who.nunique() < 2:
        raise FileNotFoundError(2, "", "answers of an LLM")
    t = d.pivot(index="edit", columns="who", values="accuracy")
    n = d.drop_duplicates("edit").set_index("edit").n.astype(int)
    rows = [("none", "Left unchanged"), ("relocated", "Reworded and moved to another section"), ("removed", "Removed"),
            ("hollow", "Hollow: named, but without an obligation")]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.set(xlim=(0, 1.0), ylim=(len(rows) - 0.5, -0.5), yticks=range(len(rows)), xticks=np.arange(0, 1.01, 0.25))
    ax.set_yticklabels([f"{label} ({n[k]})" for k, label in rows], color=INK)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="y", visible=False)
    ax.spines[["left", "bottom"]].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.76))
    for k, (e, _) in enumerate(rows):
        for who, c, off in (("LLM", BLUE, -0.175), ("Keyword baseline", ORANGE, 0.175)):
            _bar(ax, k + off, t[who][e], c, 0.31)
            ax.annotate(f"{t[who][e]:.0%}", (t[who][e], k + off), (4, 0), textcoords="offset points", va="center", fontsize=9, annotation_clip=False)
    _legend(fig, [("LLM (Claude Sonnet)", BLUE, "bar"), ("Keyword baseline (TF-IDF)", ORANGE, "bar")], 0.80)
    _save(fig, "policy_reading", "The LLM recognises reworded clauses, but misses some topics that were taken out",
          "Share of policy topics judged correctly, by what was done to the topic. 21 test versions, 336 topics (number of topics in brackets)", 0.76)


def least_privilege():
    d = pd.read_csv(workspace("public").step(4) / "ac06_metrics_by_run.csv")
    d = d[d.seed.isna() | d.seed.eq("mean of seeds")].set_index("method")
    rows = {"role peers": "Same role holds it", "function peers": "Same function holds it", "GNN without peer shares": "GNN, graph only",
            "best peer group": "Any peer group holds it", "GNN": "GNN (used by the engine)", "peer shares without graph": "Learned from peer shares, no graph"}
    rows = sorted(rows.items(), key=lambda r: d.f1[r[0]])
    a = pd.read_csv(workspace("public").step(4) / "amazon_real_decisions.csv")
    a = a[~a.past_denials_used].set_index("method")
    names = {m: ("GNN" if m.startswith("GNN") else "Best peer group" if m == "best peer group" else "Resource popularity" if m == "resource popularity"
                 else {"ROLE_DEPTNAME peers": "Same department", "MGR_ID peers": "Same manager", "ROLE_FAMILY peers": "Same role family",
                       "ROLE_TITLE peers": "Same title"}.get(m, m)) for m in a.index}
    a = a.sort_values("pr_auc")
    fig, (l, r) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    for k, (m, _) in enumerate(rows):
        c = BLUE if m == "GNN" else OTHER
        l.plot([d.f1_low[m], d.f1_high[m]], [k, k], color=c)
        l.plot(d.f1[m], k, "o", color=c, markersize=9 * PX, markeredgecolor="white", markeredgewidth=2 * PX)
        l.annotate(f"{d.f1[m]:.2f}", (d.f1[m], k), (0, 7), textcoords="offset points", ha="center", fontsize=9)
    l.set(xlim=(0.6, 1.0), ylim=(-0.6, len(rows) - 0.3), yticks=range(len(rows)), xlabel="F1 with 95% interval")
    l.set_yticklabels([x for _, x in rows], color=INK)
    l.set_title("Composed institution, 8 test weeks", fontsize=9.5, loc="left", color=INK)
    for k, m in enumerate(a.index):
        c = BLUE if m.startswith("GNN") else OTHER
        r.plot([a.pr_auc[m] - a.pr_auc_sd[m], a.pr_auc[m] + a.pr_auc_sd[m]], [k, k], color=c)
        r.plot(a.pr_auc[m], k, "o", color=c, markersize=9 * PX, markeredgecolor="white", markeredgewidth=2 * PX)
        r.annotate(f"{a.pr_auc[m]:.3f}", (a.pr_auc[m], k), (0, 7), textcoords="offset points", ha="center", fontsize=9)
    base = a.share_denied.iloc[0]
    r.axvline(base, color=SOFT, linewidth=1.5 * PX, linestyle=(0, (6, 4)), zorder=1.5)
    r.annotate(f"chance {base:.3f}", (base, len(a) - 0.45), (5, 0), textcoords="offset points", va="center", fontsize=9, color=SOFT, bbox=CLEAR)
    r.set(xlim=(0.04, 0.13), ylim=(-0.6, len(a) - 0.1), yticks=range(len(a)), xlabel="PR-AUC, mean and spread over 5 folds")
    r.set_yticklabels([names[m] for m in a.index], color=INK)
    r.set_title("Real decisions of managers (Amazon)", fontsize=9.5, loc="left", color=INK)
    for ax in (l, r):
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
    _save(fig, "least_privilege", "The GNN only matches a simple peer comparison on the composed data, and is ahead on real decisions",
          "Finding unjustified access (AC-06). Right: 32,769 real access requests, scored without knowing past denials; this is hard for every method", 0.85)


def new_network():
    d = pd.read_csv(workspace("public").step(5) / "other_network.csv")
    same = pd.read_csv(workspace("public").step(5) / "flow_test_metrics.csv")
    same = same[(same.model == "XGBoost") & (same.test_flows_from == "both networks")].roc_auc.iloc[0]
    steps = sorted(d.labelled_flows_per_application.unique())
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for (a, b, c) in (("cic-ids2018", "unsw-nb15", BLUE), ("unsw-nb15", "cic-ids2018", ORANGE)):
        g = d[d.trained_on == a].set_index("labelled_flows_per_application").roc_auc
        ax.plot(range(len(steps)), g[steps], color=c, marker="o", markersize=8 * PX, markeredgecolor="white", markeredgewidth=2 * PX)
        for k in (0, len(steps) - 1):
            up = (a == "cic-ids2018") == (k > 0)
            ax.annotate(f"{g[steps[k]]:.2f}", (k, g[steps[k]]), (0, 8 if up else -15), textcoords="offset points", ha="center", fontsize=9, bbox=CLEAR, zorder=2)
    ax.axhline(same, color=SOFT, linewidth=1.5 * PX, linestyle=(0, (6, 4)), zorder=1.5)
    ax.annotate(f"same networks, later days: {same:.3f}", (0, same), (-14, -12), textcoords="offset points", fontsize=9, color=SOFT)
    ax.set(ylim=(0.45, 1.03), xlim=(-0.25, len(steps) - 0.75), xticks=range(len(steps)), ylabel="ROC-AUC", xlabel="Labelled flows per application taken from the new network")
    ax.set_xticklabels(steps)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", visible=False)
    _legend(fig, [("trained on CIC-IDS2018, used on UNSW-NB15", BLUE, "line"), ("trained on UNSW-NB15, used on CIC-IDS2018", ORANGE, "line")], 0.80)
    _save(fig, "new_network", "The traffic classifier does not carry over to another network without local examples",
          "Telling cleartext from encrypted flows by the shape of the traffic; 0.5 is chance", 0.76)


def time_to_identify():
    d = pd.read_csv(workspace("public").step(7) / "time_to_identify_curve.csv")
    n = pd.read_csv(workspace("public").step(7) / "time_to_identify.csv").set_index(["system", "criteria"]).nonconformities["engine"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    panels = (("rules decide", f"Criteria a rule can decide ({n['rules decide']} nonconformities)"),
              ("models needed", f"Least privilege and hidden cleartext ({n['models needed']})"))
    for ax, (scope, title) in zip(axes, panels):
        for name in ("audit, look-back", "quarterly audit", "rules only", "engine"):
            g = d[(d.system == name) & (d.criteria == scope)]
            ax.plot(g.day, g.share_found, color=SYSTEM[name])
        ax.set(xlim=(0, 100), ylim=(-0.01, 1.03), xticks=range(0, 101, 20), yticks=np.arange(0, 1.01, 0.25), xlabel="Days since the nonconformity began")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_title(title, fontsize=9.5, loc="left", color=INK)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", visible=False)
    axes[0].annotate("weekly rules and the\nengine coincide", (9, 0.97), (24, -34), textcoords="offset points", fontsize=9, color=SOFT, bbox=CLEAR,
                     arrowprops={"arrowstyle": "-", "color": OTHER, "linewidth": PX})
    for ax, name, x, y in ((axes[0], "audit, look-back", 62, 0.68), (axes[0], "quarterly audit", 99, 0.44), (axes[1], "engine", 99, 0.91),
                           (axes[1], "rules only", 99, 0.21), (axes[1], "quarterly audit", 99, 0.045)):
        ax.text(x, y, name, ha="right", va="center", fontsize=9, bbox=CLEAR)
    _legend(fig, [(k, SYSTEM[k], "line") for k in SYSTEM], 0.835)
    _save(fig, "time_to_identify", "Weekly assessment finds within a week what a quarterly audit takes weeks or months to find",
          "Share of nonconformities reported within a number of days. Composed institution, 26 weeks, audits at the end of weeks 13 and 26", 0.79)


def explanations():
    d = pd.read_csv(workspace("public").step(8) / "explanation_test_flows.csv")
    series = [("TreeSHAP, most important first", "TreeSHAP, most important first", BLUE), ("overall importance of the model", "the model's overall ranking", ORANGE),
              ("random order", "random order", AQUA)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for key, _, c in series:
        g = d[d.order == key].set_index("features_replaced").mean_score
        ax.plot(g.index, g, color=c, marker="o", markersize=8 * PX, markeredgecolor="white", markeredgewidth=2 * PX)
    ax.axhline(0, color=SOFT, linewidth=1.5 * PX, linestyle=(0, (6, 4)), zorder=1.5)
    ax.annotate("0: as likely encrypted as cleartext", (25, 0), (0, 5), textcoords="offset points", ha="right", fontsize=9, color=SOFT)
    ax.set(xlabel="Traffic features replaced by those of an encrypted flow", ylabel="Log-odds of cleartext", xlim=(-0.6, 25.6), xticks=(0, 5, 10, 15, 20, 25))
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", visible=False)
    _legend(fig, [(n, c, "line") for _, n, c in series], 0.80)
    _save(fig, "explanations", "Taking away what TreeSHAP names changes the verdict fastest",
          "Mean score of 300 flows the classifier holds for cleartext, after replacing the k most important features", 0.76)


FIGURES = (policy_reading, least_privilege, new_network, time_to_identify, explanations)

if __name__ == "__main__":
    for f in FIGURES:
        try:
            f()
            print("wrote", (OUT / f"{f.__name__}.png").relative_to(ROOT))
        except FileNotFoundError as e:
            print(f"{f.__name__} not redrawn, results missing: {e.filename}")
