"""Download and prepare a small technology corpus."""

import re
from collections import Counter
from pathlib import Path

import pandas as pd
from nltk.tokenize import RegexpTokenizer
from sklearn.datasets import fetch_20newsgroups


class TechnologyCorpus:
    """Keep the text collection and its preparation in one place."""

    CATEGORIES = [
        "comp.graphics",
        "comp.os.ms-windows.misc",
        "comp.sys.ibm.pc.hardware",
        "comp.sys.mac.hardware",
        "comp.windows.x",
    ]

    def __init__(self, data_dir):
        self.data_dir = Path(data_dir) / "corpus"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.documents = []
        self.sentences = []
        self.frequencies = Counter()

    def load(self):
        # Download once and keep the cache inside data/corpus.
        self.dataset = fetch_20newsgroups(
            subset="train",
            categories=self.CATEGORIES,
            remove=("headers", "footers", "quotes"),
            data_home=str(self.data_dir),
            shuffle=True,
            random_state=42,
        )
        self.documents = self.dataset.data
        labels = [self.dataset.target_names[i] for i in self.dataset.target]
        return (
            pd.Series(labels, name="Category")
            .value_counts()
            .rename_axis("Category")
            .reset_index(name="Documents")
            .sort_values("Category")
            .reset_index(drop=True)
        )

    def prepare(self):
        # This tokenizer needs no extra NLTK downloads.
        tokenizer = RegexpTokenizer(r"\b[a-z]{2,}\b")
        self.sentences = []
        kept_documents = 0
        removed_attachment_lines = 0
        for document in self.documents:
            # Remove full uuencoded attachment lines before lowercasing.
            attachment_pattern = r"(?m)^M[ -`]{50,}\r?$"
            removed_attachment_lines += len(re.findall(attachment_pattern, document))
            text = re.sub(attachment_pattern, " ", document).lower()
            # Remove web addresses and email addresses.
            text = re.sub(r"https?://\S+|www\.\S+|\S+@\S+", " ", text)
            document_sentences = []
            # Use simple sentence boundaries and keep word order.
            for sentence in re.split(r"[.!?\n]+", text):
                tokens = tokenizer.tokenize(sentence)
                if len(tokens) >= 2:
                    document_sentences.append(tokens)
            if document_sentences:
                kept_documents += 1
                self.sentences.extend(document_sentences)

        if not self.sentences:
            raise ValueError("No usable text remains after cleaning.")
        self.frequencies = Counter(
            word for sentence in self.sentences for word in sentence
        )
        return pd.DataFrame({
            "Measure": [
                "Loaded documents", "Usable documents", "Training sentences",
                "Tokens", "Unique words", "Encoded attachment lines removed",
            ],
            "Value": [
                len(self.documents), kept_documents, len(self.sentences),
                sum(self.frequencies.values()), len(self.frequencies),
                removed_attachment_lines,
            ],
        })
