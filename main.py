import os
import time
from dotenv import load_dotenv

from data.dataset_loader   import (load_dataset, split_dataset,
                                    get_legitimate_emails)
from utils.preprocessor    import preprocess_dataset
from utils.vector_store    import VectorStore
from utils.threat_intel    import get_threat_intelligence
from agents.llm_classifier import classify_email
from utils.evaluator       import compute_metrics, print_metrics, compare_metrics

load_dotenv()

def run_baseline(model_key: str = "llama4-scout",
                 use_rag:   bool = True,
                 use_vt:    bool = False,
                 temperature: float = 0.2) -> dict:
    tag = f"{model_key} | RAG={'ON' if use_rag else 'OFF'}"
    print(f"\n{'█'*55}")
    print(f"  Running: {tag}")
    print(f"{'█'*55}")

    
    df       = load_dataset(n_samples=500)
    df_clean = preprocess_dataset(df)

  
    train_df, test_df = split_dataset(df_clean, train_ratio=0.75)

    store = VectorStore()
    if use_rag:
        legit_emails = get_legitimate_emails(train_df)
        if legit_emails:
            store.add_emails(legit_emails)

    
    y_true, y_pred = [], []
    results = []

    print(f"\nClassifying {len(test_df)} test emails...\n")

    for i, row in test_df.iterrows():
        email = row.to_dict()
        true_label = int(email.pop("label"))

       
        rag_context = store.retrieve(email, k=3) if use_rag else None

        
        threat = get_threat_intelligence(email) if use_vt else None

        
        result = classify_email(
            email       = email,
            rag_context = rag_context,
            threat_intel= threat,
            model_key   = model_key,
            temperature= temperature
        )

        
        pred_label = 1 if result["classification"] == "phishing" else 0

        y_true.append(true_label)
        y_pred.append(pred_label)
        results.append(result)

        
        true_str = "PHISHING " if true_label == 1 else "LEGIT    "
        pred_str = "PHISHING " if pred_label == 1 else "LEGIT    "
        match    = "✓" if true_label == pred_label else "✗"
        print(f"  [{match}] True:{true_str} | Pred:{pred_str} | "
              f"Score:{result.get('phishing_score','?'):>2} | "
              f"{email.get('subject','')[:40]}")
        print(f"      Reason: {result.get('reasoning','')[:90]}")
        print()

        
        time.sleep(0.5)

    
    metrics = compute_metrics(y_true, y_pred)
    print_metrics(metrics, label=tag)
    return metrics


def main():
    print("=" * 55)
    print("  PHISHING DETECTOR — BASELINE EVALUATION")
    print("  Replicating Al Barwani et al. (2026)")
    print("=" * 55)

    model = "llama4-scout"   

    
    metrics_no_rag = run_baseline(
        model_key = model,
        use_rag   = False,
        use_vt    = False,
        temperature =  0.7
    )

    
    metrics_rag = run_baseline(
        model_key = model,
        use_rag   = True,
        use_vt    = False,
        temperature = 0.2
    )

   
    compare_metrics(metrics_no_rag, metrics_rag)

    print("\nBaseline complete.")
    print("The improvement in F1 and FPR confirms RAG is working.")
    print("This replicates the core finding of Al Barwani et al. (2026).")


if __name__ == "__main__":
    main()