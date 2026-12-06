# Word Embeddings on Technology Texts

MLP workshop: collect and prepare real text, train Word2Vec, apply GloVe and compare related words.

## Team members

- Juan Camilo Chirivi Buelvas

## Dataset and use case

We use the training subset of **20 Newsgroups**, keeping five computing categories: graphics, Windows, PC hardware, Mac hardware and X Window. These are historical discussion posts, not current technology news. We remove headers, signatures and quoted replies, then normalize and tokenize the text.

The use case is to explore words that appear in similar contexts in technology discussions. Category labels describe the corpus; this project does not train a classifier.

- Source and loader: https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset
- Original collection and usage terms: https://kdd.ics.uci.edu/databases/20newsgroups/20newsgroups.data.html
- Original collection attribution: Tom Mitchell, Carnegie Mellon University. The original collection page allows educational use free of charge with attribution. We use the by-date version distributed through scikit-learn; we do not claim that scikit-learn's software license licenses the posts.

## Models

- **Word2Vec CBOW and Skip-gram:** trained on our cleaned technology sentences. Both use 50 dimensions, window 5, minimum count 3 and 20 epochs.
- **GloVe:** pretrained `glove-wiki-gigaword-50`, trained on Wikipedia and Gigaword. We load its vectors for words from our corpus; we do not retrain GloVe.
- Similarity searches use the same shared corpus vocabulary in all models. Different training data still prevents a controlled algorithm-only comparison.

GloVe source: https://nlp.stanford.edu/projects/glove/

Gensim metadata: https://github.com/piskvorky/gensim-data/blob/master/list.json

The Gensim metadata lists the GloVe vectors under the [Open Data Commons Public Domain Dedication and License](https://opendatacommons.org/licenses/pddl/). Attribution: Jeffrey Pennington, Richard Socher and Christopher D. Manning (2014), *GloVe: Global Vectors for Word Representation*.

## Project files

| Path | Purpose |
|---|---|
| `notebooks/Lab-Solution.ipynb` | Complete workshop and explanations |
| `src/corpus.py` | `TechnologyCorpus`: download and prepare text |
| `src/embeddings.py` | `EmbeddingExperiment`: models and comparisons |
| `data/corpus/` | Downloaded corpus cache |
| `data/embeddings/` | Downloaded GloVe vectors |
| `data/models/` | Saved Word2Vec models |
| `requirements.txt` | Python packages |

The three data subfolders are created when needed. Downloads and generated models are ignored by Git. NLTK's regex tokenizer needs no extra tokenizer download.

## Run in Jupyter

1. Copy these files into the existing project, keeping `src`, `data` and `notebooks` beside each other. Your original workshop notebook can stay in `notebooks`.
2. Use Python 3.11 or 3.12 and select the project's environment as the notebook kernel.
3. Open `notebooks/Lab-Solution.ipynb` and run from the top. The notebook includes `%pip install` using `requirements.txt`. Restart the kernel after installation if needed, then run from the top again.
4. The first run needs internet to download the corpus and GloVe. The source corpus archive is about 14 MB; compressed GloVe is about 69 MB. Disk and memory use are larger after extraction/loading. The corpus loader may fetch the full archive but selects only the five computing categories for this work.
5. Read the result tables, plots and Markdown discussion. Existing outputs are a reference; rerun the notebook to create local caches and models.

You can also install from a terminal opened at the project root:

```bash
python -m pip install -r requirements.txt
python -m notebook
```

