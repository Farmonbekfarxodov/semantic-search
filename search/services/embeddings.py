import os
import threading

from django.conf import settings
from sentence_transformers import SentenceTransformer

from search.services.pdf_parser import normalize_uzbek_text

_model: SentenceTransformer | None = None
_model_lock = threading.Lock()


def get_embedding_model() -> SentenceTransformer:
    """Return a process-wide singleton SentenceTransformer model."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                model_name = getattr(
                    settings,
                    "EMBEDDING_MODEL",
                    "intfloat/multilingual-e5-small",
                )
                cache_folder = os.environ.get("HF_HOME") or None
                try:
                    _model = SentenceTransformer(
                        model_name,
                        device="cpu",
                        cache_folder=cache_folder,
                        local_files_only=True,
                    )
                except OSError:
                    _model = SentenceTransformer(
                        model_name,
                        device="cpu",
                        cache_folder=cache_folder,
                    )
    return _model


def encode_passages(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Encode document passages with E5 'passage: ' prefix and L2 normalization."""
    if not texts:
        return []
    model = get_embedding_model()
    prefixed = [f"passage: {text}" for text in texts]
    vectors = model.encode(
        prefixed,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def encode_query(query: str) -> list[float]:
    """Normalize query and encode with E5 'query: ' prefix and L2 normalization."""
    normalized = normalize_uzbek_text(query)
    model = get_embedding_model()
    vector = model.encode(
        f"query: {normalized}",
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vector.tolist()
