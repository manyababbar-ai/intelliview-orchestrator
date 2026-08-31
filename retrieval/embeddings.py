from functools import lru_cache
from sentence_transformers import SentenceTransformer, CrossEncoder

_MODEL_NAME = "all-MiniLM-L6-v2"
_CROSS_ENCODER_NAME = "BAAI/bge-reranker-v2-m3"

_model: SentenceTransformer | None = None
_cross_encoder: CrossEncoder | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def get_cross_encoder() -> CrossEncoder:
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder(_CROSS_ENCODER_NAME)
    return _cross_encoder


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        raise ValueError("No texts provided for embedding")
    model = get_model()
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings.tolist()


@lru_cache(maxsize=256)
def embed_single_cached(text: str) -> tuple[float, ...]:
    return tuple(embed_texts([text])[0])