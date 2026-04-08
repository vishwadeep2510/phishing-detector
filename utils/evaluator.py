# utils/evaluator.py
# Computes metrics matching Table III in Al Barwani et al. (2026)
# Accuracy, Recall, Precision, F1-score, FPR

from sklearn.metrics import (accuracy_score, recall_score,
                              precision_score, f1_score,
                              confusion_matrix)


def compute_metrics(y_true: list, y_pred: list) -> dict:
    """
    Compute all metrics from the paper's Table III.

    Args:
        y_true: ground truth labels (1=phishing, 0=legitimate)
        y_pred: predicted labels    (1=phishing, 0=legitimate)

    Returns:
        dict with accuracy, recall, precision, f1, fpr
    """
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    accuracy  = accuracy_score(y_true, y_pred)
    recall    = recall_score(y_true, y_pred, zero_division=0)
    precision = precision_score(y_true, y_pred, zero_division=0)
    f1        = f1_score(y_true, y_pred, zero_division=0)

    # FPR = FP / (FP + TN) — key metric from the paper
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "accuracy":  round(accuracy,  4),
        "recall":    round(recall,    4),
        "precision": round(precision, 4),
        "f1":        round(f1,        4),
        "fpr":       round(fpr,       4),
        "tp": int(tp), "fp": int(fp),
        "tn": int(tn), "fn": int(fn),
    }


def print_metrics(metrics: dict, label: str = "") -> None:
    """Pretty-print metrics table matching the paper's format."""
    tag = f" ({label})" if label else ""
    print(f"\n{'─'*45}")
    print(f"  Results{tag}")
    print(f"{'─'*45}")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  F1-score  : {metrics['f1']:.4f}")
    print(f"  FPR       : {metrics['fpr']:.4f}")
    print(f"{'─'*45}")
    print(f"  TP:{metrics['tp']}  FP:{metrics['fp']}  "
          f"TN:{metrics['tn']}  FN:{metrics['fn']}")
    print(f"{'─'*45}")


def compare_metrics(without_rag: dict, with_rag: dict) -> None:
    """
    Print side-by-side comparison matching Figure 2 in the paper.
    Shows improvement from adding RAG context.
    """
    print(f"\n{'═'*55}")
    print(f"  COMPARISON: Without RAG vs With RAG")
    print(f"{'═'*55}")
    print(f"  {'Metric':<12} {'Without RAG':>14} {'With RAG':>14} {'Change':>10}")
    print(f"  {'─'*50}")

    for key in ["accuracy", "recall", "precision", "f1", "fpr"]:
        wo  = without_rag[key]
        w   = with_rag[key]
        # For FPR, lower is better; for everything else higher is better
        if key == "fpr":
            arrow = "↓ better" if w < wo else ("↑ worse" if w > wo else "─")
        else:
            arrow = "↑ better" if w > wo else ("↓ worse" if w < wo else "─")
        diff = w - wo
        sign = "+" if diff >= 0 else ""
        print(f"  {key.upper():<12} {wo:>14.4f} {w:>14.4f} "
              f"  {sign}{diff:.4f} {arrow}")

    print(f"{'═'*55}")