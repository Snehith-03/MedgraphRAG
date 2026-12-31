"""Text -> vector. Small local model, no API calls, no cost."""
import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # 384-dim, ~90 MB


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME):
        from sentence_transformers import SentenceTransformer  # imported here: slow import
        self.model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        """Returns an (n, 384) array of unit-length vectors.
        Unit length means dot product == cosine similarity."""
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
