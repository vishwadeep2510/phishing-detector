import numpy as np
from sentence_transformers import SentenceTransformer

# Singleton — load model once, reuse everywhere
_model = None

def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print("Loading all-MiniLM-L6-v2 embedding model...")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        print("  Model loaded. Embedding dimension: 384")
    return _model


def email_to_text(email: dict) -> str:
    """
    Concatenate subject, sender, body into one string.
    This is the concat() operation in Equation 7.
    """
    subject = email.get("subject", "")
    sender  = email.get("sender", "")
    body    = email.get("body", "")
    # Truncate body to 512 tokens worth of text to stay within model limits
    body_truncated = " ".join(body.split()[:400])
    return f"subject: {subject} sender: {sender} body: {body_truncated}"


def embed_email(email: dict) -> np.ndarray:
    """
    Generate L2-normalized embedding for a single email.
    Returns a (384,) float32 numpy array.
    """
    model = get_model()
    text = email_to_text(email)
    vector = model.encode(text, normalize_embeddings=True)
    return vector.astype(np.float32)


def embed_batch(emails: list[dict],
                batch_size: int = 64,
                show_progress: bool = True) -> np.ndarray:
    """
    Generate embeddings for a list of email dicts.
    Returns a (N, 384) float32 numpy array.
    """
    model = get_model()
    texts = [email_to_text(e) for e in emails]
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=show_progress
    )
    return vectors.astype(np.float32)