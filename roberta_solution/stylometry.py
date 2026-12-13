"""Prompt-aware sparse features for LLM authorship attribution.

Training and prediction must apply the same text views and TF-IDF vocabularies.
Prompt grouping at prediction time is heuristic because test prompt IDs are hidden.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


FUNCTION_WORDS = frozenset(
    "a an the and or but if while although because as so than that which who whom whose this these "
    "those it its they them their he him his she her we us our you your i me my in on at to from with "
    "without for of by over under between through into about against during before after is are was were "
    "be been being am have has had do does did can could will would should may might must not no nor "
    "none never each every both either other another such same own all any some more most less also just "
    "only even still yet already always often sometimes usually rarely very too here there when where why "
    "how what whether therefore thus hence however nevertheless now then since until above below within "
    "upon toward across around off out up down".split()
)
TOKEN_RE = re.compile(r"\w+|[^\w\s]")
WORD_RE = re.compile(r"[^\W\d_]+")


def function_view(text: str) -> str:
    """Keep function words and punctuation; replace content words with a marker."""
    tokens = TOKEN_RE.findall(text)
    return " ".join(token.lower() if token.lower() in FUNCTION_WORDS else "CONTENT"
                    if token.isalnum() else token for token in tokens)


def shape_view(text: str) -> str:
    """Keep a coarse upper/lower-case word-shape pattern instead of word identity."""
    return WORD_RE.sub(lambda match: "X" if match.group(0)[0].isupper() else "x", text)


def make_group_labels(texts, k=3, similarity_cut=0.12):
    """Infer prompt groups with a content-word TF-IDF k-NN graph.

    This is a proxy for the hidden prompt_id: connect a row to its top-k text
    neighbors when cosine similarity clears ``similarity_cut``, then take graph
    connected components. Low lexical overlap can split a true prompt group;
    transitive edges can merge unrelated groups, so inspect group recovery on a
    prompt-disjoint validation split before changing either parameter.
    """
    if len(texts) < 2:
        return np.zeros(len(texts), dtype=int)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 1), sublinear_tf=True,
                                 dtype=np.float32, min_df=1)
    topic_vectors = vectorizer.fit_transform(texts)
    similarities = (topic_vectors @ topic_vectors.T).toarray()
    np.fill_diagonal(similarities, 0.0)
    neighbor_count = min(k, len(texts) - 1)
    neighbors = np.argpartition(-similarities, neighbor_count - 1, axis=1)[:, :neighbor_count]
    rows = np.repeat(np.arange(len(texts)), neighbor_count)
    cols = neighbors.reshape(-1)
    weights = similarities[rows, cols]
    keep = weights >= similarity_cut
    graph = sparse.csr_matrix((np.ones(keep.sum()), (rows[keep], cols[keep])), shape=(len(texts), len(texts)))
    _, groups = connected_components(graph, directed=False)
    return groups


def center_features(features, groups, min_size=2, max_size=18):
    """Subtract each eligible group's mean TF-IDF vector.

    Responses to one prompt share topic vocabulary. Removing the group mean is
    intended to leave more author-specific residual style. Singletons and groups
    larger than ``max_size`` are left unchanged to avoid unreliable centering.
    """
    features = sparse.csr_matrix(features)
    groups = np.asarray(groups)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    keep = np.flatnonzero((counts >= min_size) & (counts <= max_size))
    if not len(keep):
        return features
    group_columns = np.full(len(counts), -1)
    group_columns[keep] = np.arange(len(keep))
    rows = np.flatnonzero(group_columns[inverse] >= 0)
    membership = sparse.csr_matrix((np.ones(len(rows)), (rows, group_columns[inverse][rows])),
                                   shape=(features.shape[0], len(keep)))
    means = sparse.diags(1.0 / counts[keep]) @ (membership.T @ features)
    return (features - membership @ means).tocsr()


@dataclass
class StylometryStack:
    """Sparse TF-IDF classifier with prompt-aware centering and assignment.

    ``views`` selects the feature blocks. If auxiliary rows are supplied, each
    must contain ``text``, ``model``, and ``prompt_id`` columns; their sample
    weight controls their influence relative to official competition rows.
    """
    views: tuple[str, ...] = ("char", "word", "funcon")
    C: float = 4.0
    group_cut: float = 0.12
    group_k: int = 3
    classifier_kind: str = "logistic"

    def fit(self, texts, labels, train_groups, auxiliary_frame=None, auxiliary_weight=0.0,
            fit_classifier=True, center_training=True):
        """Fit feature vocabularies and classifier, optionally including public rows."""
        official_count = len(texts)
        combined_texts = list(texts)
        combined_labels = list(labels)
        combined_groups = [f"official::{group}" for group in train_groups]
        sample_weights = np.ones(official_count, dtype=np.float32)
        if auxiliary_frame is not None and auxiliary_weight > 0:
            # Namespace prompt IDs so identical IDs from separate sources never collide.
            combined_texts.extend(auxiliary_frame["text"].tolist())
            combined_labels.extend(auxiliary_frame["model"].tolist())
            combined_groups.extend(f"pool::{group}" for group in auxiliary_frame["prompt_id"].tolist())
            sample_weights = np.concatenate([
                sample_weights,
                np.full(len(auxiliary_frame), auxiliary_weight, dtype=np.float32),
            ])
        self.vectorizers = {}
        feature_blocks = []
        for name in self.views:
            # Each block captures a different scale of style: character, lexical,
            # or function-word patterns. The same settings are used at inference.
            settings = {
                "char": dict(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=300_000,
                             sublinear_tf=True, lowercase=False),
                "word": dict(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=200_000,
                             sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]"),
                "funcon": dict(analyzer="word", ngram_range=(1, 3), min_df=3, max_features=100_000,
                                sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]"),
                "shape": dict(analyzer="char", ngram_range=(2, 6), min_df=3, max_features=100_000,
                              sublinear_tf=True, lowercase=False),
                "punct": dict(analyzer="char", ngram_range=(1, 4), min_df=3, max_features=50_000,
                              sublinear_tf=True, lowercase=False),
            }[name]
            vectorizer = TfidfVectorizer(dtype=np.float32, **settings)
            transformed = [function_view(text) if name == "funcon" else
                           shape_view(text) if name == "shape" else
                           re.sub(r"[A-Za-z0-9]+", " ", text) if name == "punct" else text for text in combined_texts]
            self.vectorizers[name] = (vectorizer, None)
            feature_blocks.append(normalize(vectorizer.fit_transform(transformed)))
        features = sparse.hstack(feature_blocks, format="csr")
        if center_training:
            features = center_features(features, combined_groups)
        self._training_features = features
        self._training_labels = np.asarray(combined_labels)
        self._official_count = official_count
        self._auxiliary_count = len(combined_labels) - official_count
        if fit_classifier:
            self.set_auxiliary_weight(auxiliary_weight if self._auxiliary_count else 0.0)
        return self

    def set_auxiliary_weight(self, weight):
        """Refit the classifier with official rows at weight 1 and pool rows at ``weight``."""
        sample_weights = np.concatenate([
            np.ones(self._official_count, dtype=np.float32),
            np.full(self._auxiliary_count, weight, dtype=np.float32),
        ])
        if self.classifier_kind == "linearsvc":
            self.classifier = LinearSVC(C=self.C, max_iter=3000, class_weight="balanced", dual="auto")
        elif self.classifier_kind == "ridge":
            self.classifier = RidgeClassifier(alpha=1.0 / self.C, class_weight="balanced")
        else:
            self.classifier = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced")
        self.classifier.fit(self._training_features, self._training_labels, sample_weight=sample_weights)
        self.classes_ = self.classifier.classes_
        return self

    def release_training_features(self):
        """Free the large sparse training matrix after the classifier is fitted."""
        self._training_features = None

    def _transform(self, texts):
        """Apply fitted view transformations without changing the learned vocabularies."""
        blocks = []
        for name, (vectorizer, _) in self.vectorizers.items():
            transformed = [function_view(text) if name == "funcon" else
                           shape_view(text) if name == "shape" else
                           re.sub(r"[A-Za-z0-9]+", " ", text) if name == "punct" else text for text in texts]
            blocks.append(normalize(vectorizer.transform(transformed)))
        return sparse.hstack(blocks, format="csr")

    def predict(self, texts):
        """Return labels, inferred groups, and decision scores.

        Hungarian assignment assumes a recovered prompt group contains at most
        one answer from each model. Keep this assumption visible when evaluating
        hidden-test predictions; incomplete or merged groups may make it harmful.
        """
        groups = make_group_labels(texts, self.group_k, self.group_cut)
        features = center_features(self._transform(texts), groups)
        scores = self.classifier.decision_function(features)
        predictions = self.classes_[scores.argmax(axis=1)].copy()
        for group in np.unique(groups):
            rows = np.flatnonzero(groups == group)
            if 1 < len(rows) <= len(self.classes_):
                chosen_rows, chosen_classes = linear_sum_assignment(-scores[rows])
                assigned = predictions[rows].copy()
                assigned[chosen_rows] = self.classes_[chosen_classes]
                predictions[rows] = assigned
        return predictions, groups, scores
