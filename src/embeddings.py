"""Train Word2Vec and apply pretrained GloVe to the corpus vocabulary."""

import os
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
from gensim.models import KeyedVectors, Word2Vec


def stable_hash(word):
    """Use the same word hash across Python sessions."""
    return crc32(word.encode("utf-8"))


class EmbeddingExperiment:
    """Manage the models and compare words on a shared vocabulary."""

    def __init__(self, data_dir, vector_size=50, window=5, min_count=3, epochs=20):
        self.data_dir = Path(data_dir).resolve()
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.vectors = {}
        self.shared_vectors = {}

    def train_word2vec(self, sentences):
        model_dir = self.data_dir / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        for name, sg in [("CBOW", 0), ("Skip-gram", 1)]:
            # Keep the same settings so only the architecture changes.
            model = Word2Vec(
                sentences=sentences,
                vector_size=self.vector_size,
                window=self.window,
                min_count=self.min_count,
                epochs=self.epochs,
                sg=sg,
                seed=42,
                workers=1,
                hashfxn=stable_hash,
            )
            model.save(str(model_dir / f"{name.lower()}.model"))
            self.vectors[name] = model.wv
        return self.model_summary()

    def load_glove(self):
        cache_dir = self.data_dir / "embeddings"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["GENSIM_DATA_DIR"] = str(cache_dir)
        import gensim.downloader as api

        # Also set BASE_DIR if the downloader was imported earlier.
        api.BASE_DIR = str(cache_dir)
        name = "glove-wiki-gigaword-50"
        path = cache_dir / name / f"{name}.gz"
        if not path.is_file():
            path = Path(api.load(name, return_path=True))
        # GloVe is already trained; loading does not train it again.
        self.vectors["GloVe"] = KeyedVectors.load_word2vec_format(
            str(path), binary=False
        )
        return self.model_summary()

    def model_summary(self):
        return pd.DataFrame([
            {
                "Model": name,
                "Training data": "Wikipedia + Gigaword" if name == "GloVe"
                else "Technology posts",
                "Vocabulary size": len(vectors),
                "Dimensions": vectors.vector_size,
            }
            for name, vectors in self.vectors.items()
        ])

    def build_shared_vocabulary(self, corpus_words):
        # Search the same candidate words in every model.
        self.shared_words = sorted(
            word for word in corpus_words
            if all(word in vectors for vectors in self.vectors.values())
        )
        if len(self.shared_words) < 2:
            raise ValueError("At least two shared words are needed.")
        self.shared_vectors = {}
        for name, vectors in self.vectors.items():
            subset = KeyedVectors(vector_size=vectors.vector_size)
            subset.add_vectors(self.shared_words, vectors[self.shared_words])
            self.shared_vectors[name] = subset

        words = list(corpus_words)
        return pd.DataFrame([
            {
                "Model": name,
                "Corpus words": len(words),
                "Words with vectors": sum(word in vectors for word in words),
                "Coverage (%)": round(
                    100 * sum(word in vectors for word in words) / len(words), 2
                ),
                "Shared search vocabulary": len(self.shared_words),
            }
            for name, vectors in self.vectors.items()
        ])

    def choose_words(self, candidates, count=3):
        # Skip missing words instead of raising a KeyError.
        selected = [word for word in candidates if word in self.shared_words]
        if len(selected) < count:
            selected += [
                word for word in self.shared_words if word not in selected
            ][:count - len(selected)]
        return selected[:count]

    def vector_preview(self, word):
        return pd.DataFrame([
            {
                "Model": name,
                "Word": word,
                "Dimensions": vectors.vector_size,
                **{f"Value {i + 1}": float(value)
                   for i, value in enumerate(vectors[word][:5])},
            }
            for name, vectors in self.shared_vectors.items()
        ])

    def similar_words(self, words, topn=5):
        rows = []
        for word in words:
            for name, vectors in self.shared_vectors.items():
                # Cosine similarity compares the direction of two vectors.
                neighbors = vectors.most_similar(
                    word, topn=min(topn, len(vectors) - 1)
                )
                for rank, (neighbor, score) in enumerate(neighbors, start=1):
                    rows.append({
                        "Query": word, "Model": name, "Rank": rank,
                        "Related word": neighbor, "Cosine similarity": score,
                    })
        return pd.DataFrame(rows)

    def neighbor_comparison(self, results):
        # Put each model's neighbors next to each other.
        return results.pivot(
            index=["Query", "Rank"], columns="Model", values="Related word"
        ).reset_index().rename_axis(columns=None)

    def plot_words(self, words):
        import matplotlib.pyplot as plt
        from sklearn.decomposition import PCA

        fig, axes = plt.subplots(1, len(self.shared_vectors), figsize=(15, 4))
        for ax, (name, vectors) in zip(np.atleast_1d(axes), self.shared_vectors.items()):
            # Fit a separate 2D projection for each model.
            points = PCA(n_components=2, svd_solver="full").fit_transform(vectors[words])
            ax.scatter(points[:, 0], points[:, 1], color="#2563eb")
            for word, (x, y) in zip(words, points):
                ax.annotate(
                    word, (x, y), xytext=(4, 4), textcoords="offset points",
                    fontsize=9,
                )
            ax.set_title(name)
            ax.set_xlabel("PC 1")
            ax.set_ylabel("PC 2")
            ax.grid(alpha=0.2)
            ax.margins(0.25)
        fig.suptitle("Technology words: separate PCA views", y=1.02)
        fig.tight_layout()
        # Try nearby positions to keep labels readable and inside each panel.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in np.atleast_1d(axes):
            occupied = []
            for label in ax.texts:
                for offset in [
                    (4, 4), (4, -12), (4, 16), (-55, 4), (-55, -12),
                    (4, -24), (-55, 16), (4, 28), (-55, -24), (-55, 28),
                ]:
                    label.set_position(offset)
                    box = label.get_window_extent(renderer).expanded(1.05, 1.1)
                    inside = ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1)
                    if inside and not any(box.overlaps(other) for other in occupied):
                        break
                occupied.append(box)
        return fig
