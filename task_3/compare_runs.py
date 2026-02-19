"""
compare_runs.py
===============
Compare two cached pipeline runs side-by-side.

Usage:
    python compare_runs.py <hash1> <hash2> [--cache-dir CACHE_DIR] [--labels "Run A" "Run B"]

Example:
    python compare_runs.py abc1234567 def9876543 --labels "Baseline" "Augmented"
"""

import os
import sys
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.metrics import confusion_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from BoWLate import *

# ── helpers ────────────────────────────────────────────────────────────────────

MODALITIES = ["sift", "lbp", "color", "gabor"]


def cache_path(name, h, cache_dir):
    return os.path.join(cache_dir, f"{name}_{h}.pkl")


def load(name, h, cache_dir):
    path = cache_path(name, h, cache_dir)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cache file not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def descs_to_bow_raw(descs, vocab, k):
    if descs is None or len(descs) == 0:
        return np.zeros(k, np.float32)
    words = cdist(descs.astype(np.float64), vocab.astype(np.float64)).argmin(axis=1)
    return np.bincount(words, minlength=k).astype(np.float32)


# ── evaluation ─────────────────────────────────────────────────────────────────

def evaluate(h, cache_dir):
    print(f"\n{'='*60}")
    print(f"  Loading run: {h}")
    print(f"{'='*60}")

    pipelines  = load("pipelines",  h, cache_dir)   # dict name→ModalityPipeline
    test_feats, test_labels = load("test_feats", h, cache_dir)

    k = list(pipelines.values())[0].k

    # Build test BoW for each modality (re-apply stored TF-IDF transformer)
    test_bows = {}
    for name, pipe in pipelines.items():
        raw = np.array(
            [descs_to_bow_raw(f[name], pipe.vocab, k) for f in test_feats],
            dtype=np.float32,
        )
        test_bows[name] = pipe.tfidf.transform(raw).toarray()

    # Per-modality accuracy
    accs = {}
    for name, pipe in pipelines.items():
        pred  = pipe.clf.predict(test_bows[name])
        cm    = confusion_matrix(test_labels, pred)
        acc   = np.diag(cm.astype(float) / cm.sum(axis=1, keepdims=True)).mean()
        accs[name] = acc
        print(f"  [{name:>6}]  {acc*100:.2f}%")

    # Late-fusion accuracy
    proba_sum = None
    for name, pipe in pipelines.items():
        p = pipe.clf.predict_proba(test_bows[name])
        proba_sum = p if proba_sum is None else proba_sum + p
    fused_pred = np.argmax(proba_sum, axis=1)
    cm_fused   = confusion_matrix(test_labels, fused_pred)
    acc_fused  = np.diag(cm_fused.astype(float) / cm_fused.sum(axis=1, keepdims=True)).mean()
    accs["fused"] = acc_fused
    print(f"  [{'fused':>6}]  {acc_fused*100:.2f}%")

    return accs, cm_fused, list(pipelines.values())[0].clf.classes_ if hasattr(list(pipelines.values())[0].clf, 'classes_') else None


# ── plotting ───────────────────────────────────────────────────────────────────

def plot_comparison(results, labels, out_path="comparison.png"):
    """
    results : list of accuracy dicts  [{modality: acc, ..., 'fused': acc}, ...]
    labels  : list of run labels      ["Run A", "Run B"]
    """
    keys   = MODALITIES + ["fused"]
    n_runs = len(results)
    x      = np.arange(len(keys))
    width  = 0.35 if n_runs == 2 else 0.6 / n_runs

    colors_a = ["#4C72B0", "#4C72B0", "#4C72B0", "#4C72B0", "#4C72B0"]   # run A
    colors_b = ["#64B5CD", "#64B5CD", "#64B5CD", "#64B5CD", "#64B5CD"]   # run B
    palettes = [colors_a, colors_b]

    fig, ax = plt.subplots(figsize=(10, 5))

    offsets = np.linspace(-(n_runs - 1) / 2, (n_runs - 1) / 2, n_runs) * width

    for ri, (run_acc, label) in enumerate(zip(results, labels)):
        values = [run_acc[k] * 100 for k in keys]
        bars   = ax.bar(
            x + offsets[ri], values, width,
            label=label,
            color=palettes[ri % 2][:len(keys)],
            edgecolor="white", linewidth=0.6,
            alpha=0.88,
        )
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{val:.1f}%",
                ha="center", va="bottom", fontsize=8, fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() if m != "fused" else "FUSED\n(late)" for m in keys],
                       fontsize=10)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title("Per-Modality & Fused Accuracy — Run Comparison", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    # Highlight fused columns
    ax.axvspan(len(keys) - 1 - 0.5, len(keys) - 0.5, color="gold", alpha=0.08, zorder=0)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.show()
    print(f"\nSaved → {out_path}")


# ── entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Compare two cached pipeline runs.")
    parser.add_argument("hash1", help="First cache hash")
    parser.add_argument("hash2", help="Second cache hash")
    parser.add_argument("--cache-dir", default="cache", help="Cache directory (default: cache)")
    parser.add_argument("--labels", nargs=2, default=None,
                        metavar=("LABEL1", "LABEL2"),
                        help='Human-readable labels, e.g. --labels "Baseline" "Augmented"')
    parser.add_argument("--out", default="comparison.png", help="Output image path")
    args = parser.parse_args()

    hashes = [args.hash1, args.hash2]
    labels = args.labels if args.labels else [f"Run [{h[:6]}]" for h in hashes]

    results = []
    for h in hashes:
        accs, _, _ = evaluate(h, args.cache_dir)
        results.append(accs)

    print("\n=== Summary ===")
    header = f"{'Modality':>8} | " + " | ".join(f"{lb:>12}" for lb in labels)
    print(header)
    print("-" * len(header))
    for k in MODALITIES + ["fused"]:
        row = f"{k:>8} | " + " | ".join(f"{r[k]*100:>11.2f}%" for r in results)
        print(row)

    plot_comparison(results, labels, out_path=args.out)


if __name__ == "__main__":
    main()