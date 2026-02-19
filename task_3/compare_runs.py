"""
compare_runs.py
===============
Load two cached runs (e.g. test vs test-degraded) and plot:
  1. baseline_comparison.png  – fixed baseline vs our runs (fused accuracy only)
  2. modality_comparison.png  – per-modality + fused for both runs

Usage:
    python compare_runs.py <hash_test> <hash_degraded>

Example:
    python compare_runs.py abc1234567 def9876543
"""

import os, pickle, argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.metrics import confusion_matrix
from BoWLate import *

MODALITIES = ["sift", "lbp", "color", "gabor"]

# ── Fixed baseline results ─────────────────────────────────────────────────────
BASELINE = {
    "Test":          19.20,
    "Test Degraded": 12.00,
}

# ── Cache helpers ──────────────────────────────────────────────────────────────

def load_cache(name, h, cache_dir="cache"):
    path = os.path.join(cache_dir, f"{name}_{h}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def descs_to_bow(descs, vocab, k):
    if descs is None or len(descs) == 0:
        return np.zeros(k, np.float32)
    words = cdist(descs.astype(np.float64), vocab.astype(np.float64)).argmin(axis=1)
    return np.bincount(words, minlength=k).astype(np.float32)


# ── Evaluate one run ───────────────────────────────────────────────────────────

def evaluate(h, cache_dir="cache"):
    pipelines             = load_cache("pipelines",  h, cache_dir)
    test_feats, test_lbls = load_cache("test_feats", h, cache_dir)
    k = list(pipelines.values())[0].k

    test_bows = {}
    for name, pipe in pipelines.items():
        raw = np.array([descs_to_bow(f[name], pipe.vocab, k) for f in test_feats], dtype=np.float32)
        test_bows[name] = pipe.tfidf.transform(raw).toarray()

    accs = {}
    for name, pipe in pipelines.items():
        pred = pipe.clf.predict(test_bows[name])
        cm   = confusion_matrix(test_lbls, pred).astype(float)
        accs[name] = np.diag(cm / cm.sum(axis=1, keepdims=True)).mean()

    proba = sum(pipe.clf.predict_proba(test_bows[n]) for n, pipe in pipelines.items())
    cm_f  = confusion_matrix(test_lbls, np.argmax(proba, axis=1)).astype(float)
    accs["fused"] = np.diag(cm_f / cm_f.sum(axis=1, keepdims=True)).mean()

    # Top-10 accuracy: correct label is within top-10 predicted classes
    top10_k = min(10, proba.shape[1])
    top10_indices = np.argsort(proba, axis=1)[:, -top10_k:]
    accs["fused_top10"] = np.mean([test_lbls[i] in top10_indices[i] for i in range(len(test_lbls))])

    return accs


# ── Plot 1: Baseline vs our fused results (grouped by condition) ───────────────

def plot_baseline(accs_test, accs_deg, out="baseline_comparison.png"):
    COLOR_BASE = "#F4A8A8"   # light red
    COLOR_OURS = "#A8C8F0"   # light blue

    group_labels = ["Test", "Test Degraded"]
    base_vals    = [BASELINE["Test"], BASELINE["Test Degraded"]]
    ours_vals    = [accs_test["fused"] * 100, accs_deg["fused"] * 100]

    x     = np.arange(len(group_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    bars_b = ax.bar(x - width/2, base_vals, width, label="Baseline", color=COLOR_BASE, edgecolor="white", alpha=0.95)
    bars_o = ax.bar(x + width/2, ours_vals, width, label="Ours",     color=COLOR_OURS, edgecolor="white", alpha=0.95)

    for bars, vals in [(bars_b, base_vals), (bars_o, ours_vals)]:
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                    f"{val:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(group_labels, fontsize=12)
    ax.set_ylabel("Fused Accuracy (%)", fontsize=11)
    ax.set_title("Baseline vs Our System — Fused Accuracy", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(base_vals + ours_vals) * 1.25)
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.show()
    print(f"Saved → {out}")


# ── Plot 2: Per-modality + fused for test vs degraded ─────────────────────────

def plot_modalities(accs_test, accs_deg, out="modality_comparison.png"):
    keys  = MODALITIES + ["fused"]
    x     = np.arange(len(keys))
    width = 0.35

    vals_t = [accs_test[k] * 100 for k in keys]
    vals_d = [accs_deg[k]  * 100 for k in keys]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars_t = ax.bar(x - width/2, vals_t, width, label="Test",          color="#4C72B0", alpha=0.88, edgecolor="white")
    bars_d = ax.bar(x + width/2, vals_d, width, label="Test Degraded", color="#A8C8F0", alpha=0.88, edgecolor="white")

    for bars, vals in [(bars_t, vals_t), (bars_d, vals_d)]:
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() if m != "fused" else "FUSED\n(late)" for m in keys], fontsize=10)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title("Per-Modality & Fused Accuracy — Test vs Degraded", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(vals_t + vals_d) * 1.25)
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.axvspan(len(keys) - 1.5, len(keys) - 0.5, color="gold", alpha=0.08, zorder=0)

    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.show()
    print(f"Saved → {out}")


# ── Plot 3: Top-1 vs Top-10 fused accuracy ────────────────────────────────────

def plot_top10(accs_test, accs_deg, out="top10_comparison.png"):
    labels = ["Test", "Test Degraded"]
    values = [accs_test["fused_top10"] * 100, accs_deg["fused_top10"] * 100]
    colors = ["#4C72B0", "#A8C8F0"]

    x = np.array([0, 0.4])   # very close together
    fig, ax = plt.subplots(figsize=(5, 5))
    bars = ax.bar(x, values, color=colors, edgecolor="white", width=0.35, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_xlim(-0.35, 0.85)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                f"{val:.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylabel("Top-10 Fused Accuracy (%)", fontsize=11)
    ax.set_title("Fused — Top-10 Accuracy", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.show()
    print(f"Saved → {out}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("hash_test",     help="Cache hash for the normal test run")
    parser.add_argument("hash_degraded", help="Cache hash for the degraded test run")
    parser.add_argument("--cache-dir", default="cache")
    args = parser.parse_args()

    print("Evaluating test run...")
    accs_test = evaluate(args.hash_test, args.cache_dir)

    print("Evaluating degraded run...")
    accs_deg  = evaluate(args.hash_degraded, args.cache_dir)

    print("\n=== Results ===")
    print(f"{'':>8} | {'Test':>8} | {'Degraded':>10}")
    print("-" * 34)
    for k in MODALITIES + ["fused"]:
        print(f"{k:>8} | {accs_test[k]*100:>7.2f}% | {accs_deg[k]*100:>9.2f}%")

    plot_baseline(accs_test, accs_deg)
    plot_modalities(accs_test, accs_deg)
    plot_top10(accs_test, accs_deg)


if __name__ == "__main__":
    main()