# test_pipeline.py — verifies all 5 modules work together

from data.dataset_loader import (load_sample_dataset, split_dataset,
                                  get_legitimate_emails)
from utils.preprocessor import preprocess_dataset
from utils.embedder import embed_email
from utils.vector_store import VectorStore
from utils.threat_intel import get_threat_intelligence

print("=" * 55)
print("PIPELINE INTEGRATION TEST")
print("=" * 55)

# 1. Load and preprocess
print("\n[1] Loading dataset...")
df = load_sample_dataset()

print("\n[2] Preprocessing...")
df_clean = preprocess_dataset(df)
print(df_clean[["subject", "label"]].to_string())

# 2. Split
print("\n[3] Splitting dataset...")
train_df, test_df = split_dataset(df_clean, train_ratio=0.75)

# 3. Build RAG knowledge base from legitimate training emails
print("\n[4] Building FAISS index from legitimate emails...")
legit_emails = get_legitimate_emails(train_df)
store = VectorStore()
store.add_emails(legit_emails)

# 4. Test retrieval on a phishing email
print("\n[5] Testing RAG retrieval...")
test_email = test_df.iloc[0].to_dict()
similar = store.retrieve(test_email, k=3)
print(f"  Query: '{test_email['subject']}'")
print(f"  Retrieved {len(similar)} similar legitimate emails:")
for i, e in enumerate(similar):
    print(f"    {i+1}. '{e['subject']}'")

# 5. Test threat intel
print("\n[6] Testing threat intelligence (no VT key = fallback)...")
threat = get_threat_intelligence(test_email)
print(f"  {threat['summary']}")

print("\n" + "=" * 55)
print("All pipeline components working!")
print("Ready for Phase 3 Part 2 — the LLM classifier.")
print("=" * 55)