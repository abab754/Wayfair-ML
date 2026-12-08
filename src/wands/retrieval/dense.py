import json
import os

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from wands.utils.paths import MODEL_DIR, PROCESSED_DIR

DEFAULT_MODEL = "all-MiniLM-L6-v2"
INDEX_DIR = MODEL_DIR / "dense_index"

# Force CPU on macOS to avoid MPS crashes
_DEVICE = "cpu" if os.environ.get("CUDA_VISIBLE_DEVICES") == "" else None


class DenseRetriever:
    def __init__(self, model_name=DEFAULT_MODEL):
        df = pd.read_parquet(PROCESSED_DIR / "products.parquet")
        self.product_ids = df["product_id"].tolist()

        self.model = SentenceTransformer(model_name, device=_DEVICE or "cpu")

        if self._load_cached_index():
            return

        texts = df["search_text"].fillna("").tolist()
        print(f"Encoding {len(texts)} products with {model_name}...")
        embeddings = self.model.encode(
            texts, show_progress_bar=True, batch_size=128,
            convert_to_numpy=True, device="cpu",
        )
        embeddings = embeddings.astype("float32")
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        del embeddings

    def _load_cached_index(self) -> bool:
        index_path = INDEX_DIR / "faiss.index"
        ids_path = INDEX_DIR / "product_ids.json"
        if index_path.exists() and ids_path.exists():
            print(f"Loading cached FAISS index from {index_path}...")
            self.index = faiss.read_index(str(index_path))
            with open(ids_path) as f:
                cached_ids = json.load(f)
            if cached_ids == self.product_ids:
                print(f"Loaded cached index with {self.index.ntotal} vectors.")
                return True
            print("Product IDs changed, rebuilding index...")
        return False

    def save_index(self):
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(INDEX_DIR / "faiss.index"))
        with open(INDEX_DIR / "product_ids.json", "w") as f:
            json.dump(self.product_ids, f)
        print(f"Saved FAISS index to {INDEX_DIR}")

    def search(self, query, k=10):
        q_vec = self.model.encode([query], device="cpu")
        q_vec = np.array(q_vec, dtype="float32")
        faiss.normalize_L2(q_vec)

        _, indices = self.index.search(q_vec, k)
        return [self.product_ids[i] for i in indices[0]]

    def get_scores(self, query, product_ids):
        """Return cosine similarity scores for specific product IDs."""
        q_vec = self.model.encode([query], device="cpu")
        q_vec = np.array(q_vec, dtype="float32")
        faiss.normalize_L2(q_vec)

        pid_to_idx = {pid: i for i, pid in enumerate(self.product_ids)}
        valid_pids = [pid for pid in product_ids if pid in pid_to_idx]
        indices = [pid_to_idx[pid] for pid in valid_pids]
        vecs = np.array([self.index.reconstruct(i) for i in indices], dtype="float32")
        scores = (q_vec @ vecs.T).flatten()
        return {pid: float(scores[j]) for j, pid in enumerate(valid_pids)}
