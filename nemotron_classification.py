"""
Nemotron Model Reasoning Challenge — task_type text classification.

Uses train_with_task_type.csv (prompt + answer -> task_type label).
Implements multiple representation + classifier pipelines, times training and
inference, logs metrics, and writes comparison figures under ./figures/.

"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, normalize
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer


# -----------------------------------------------------------------------------
# Paths & constants
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "train_with_task_type.csv"
FIG_DIR = ROOT / "figures"
RESULTS_PATH = ROOT / "results" / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
# Three pipelines highlighted in the assignment report / scatter plots
FORMAL_COMPARE = (
    "TF-IDF + MultinomialNB",
    "TF-IDF + LinearSVC",
    "Word2Vec (PyTorch) mean-pool + RandomForest",
)


@dataclass
class RunResult:
    name: str
    accuracy: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    train_seconds: float
    predict_seconds: float
    n_train: int
    n_test: int


def basic_preprocess(df: pd.DataFrame) -> tuple[pd.Series, np.ndarray]:
    """Combine prompt and answer; light normalization for robust matching."""
    prompt = df["prompt"].fillna("").astype(str)
    answer = df["answer"].fillna("").astype(str)
    text = (prompt + "\n" + answer).str.replace(r"\s+", " ", regex=True).str.strip()
    y = df["task_type"].astype(str).values
    return text, y


def tokenize_simple(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def build_bpe_tokenizer(texts: Iterable[str], vocab_size: int = 8000) -> Tokenizer:
    """Train a small BPE tokenizer (Hugging Face `tokenizers` library)."""
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<unk>", "[CLS]", "[SEP]"],
        min_frequency=2,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def texts_to_bpe_strings(tokenizer: Tokenizer, texts: Sequence[str]) -> list[str]:
    out: list[str] = []
    for t in texts:
        enc = tokenizer.encode(t)
        out.append(" ".join(enc.tokens))
    return out


# -----------------------------------------------------------------------------
# PyTorch skip-gram Word2Vec (negative sampling) — avoids gensim C++ build on Py3.14
# -----------------------------------------------------------------------------
class SkipGramNegSampling(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, embed_dim)
        self.out_embed = nn.Embedding(vocab_size, embed_dim)
        nn.init.xavier_uniform_(self.in_embed.weight)
        nn.init.xavier_uniform_(self.out_embed.weight)

    def forward(
        self, center: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor
    ) -> torch.Tensor:
        # center: (B,), pos: (B, k), neg: (B, m)
        v = self.in_embed(center)  # (B, d)
        pos_u = self.out_embed(pos)  # (B, k, d)
        neg_u = self.out_embed(neg)  # (B, m, d)
        pos_sc = (pos_u * v.unsqueeze(1)).sum(-1)
        neg_sc = (neg_u * v.unsqueeze(1)).sum(-1)
        loss = -F.logsigmoid(pos_sc).mean() - F.logsigmoid(-neg_sc).mean()
        return loss


def build_vocab(
    token_lists: Sequence[Sequence[str]], min_count: int, max_vocab: int
) -> tuple[dict[str, int], list[str]]:
    freq: dict[str, int] = {}
    for toks in token_lists:
        for w in toks:
            freq[w] = freq.get(w, 0) + 1
    words = [w for w, c in freq.items() if c >= min_count]
    words.sort(key=lambda w: (-freq[w], w))
    words = words[:max_vocab]
    stoi = {w: i for i, w in enumerate(words)}
    return stoi, words


def sample_skipgram_pairs(
    token_lists: list[list[str]],
    stoi: dict[str, int],
    window: int,
    rng: np.random.Generator,
    max_pairs_per_epoch: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample (center, context) pairs by shuffling document order each pass so
    training sees the full corpus, not only the first few prompts.
    """
    centers: list[int] = []
    contexts: list[int] = []
    for di in rng.permutation(len(token_lists)):
        toks = token_lists[di]
        idxs = [stoi[w] for w in toks if w in stoi]
        if len(idxs) < 2:
            continue
        for i, c in enumerate(idxs):
            lo = max(0, i - window)
            hi = min(len(idxs), i + window + 1)
            for j in range(lo, hi):
                if j == i:
                    continue
                centers.append(c)
                contexts.append(idxs[j])
                if len(centers) >= max_pairs_per_epoch:
                    c_arr = np.array(centers, dtype=np.int64)
                    p_arr = np.array(contexts, dtype=np.int64)
                    order = rng.permutation(len(c_arr))
                    return c_arr[order], p_arr[order]
    if not centers:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    c_arr = np.array(centers, dtype=np.int64)
    p_arr = np.array(contexts, dtype=np.int64)
    order = rng.permutation(len(c_arr))
    return c_arr[order], p_arr[order]


def train_pytorch_word2vec(
    token_lists: list[list[str]],
    embed_dim: int = 128,
    epochs: int = 4,
    window: int = 5,
    min_count: int = 3,
    max_vocab: int = 20000,
    batch_size: int = 4096,
    neg_samples: int = 8,
    lr: float = 0.025,
    max_pairs_per_epoch: int = 500_000,
    device: str | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Train skip-gram with negative sampling; return input embedding weights
    (vocab_size, embed_dim) and stoi mapping.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    stoi, _ = build_vocab(token_lists, min_count=min_count, max_vocab=max_vocab)
    if len(stoi) < 10:
        raise RuntimeError("Vocabulary too small; check tokenization / min_count.")
    vocab_size = len(stoi)
    model = SkipGramNegSampling(vocab_size, embed_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(RANDOM_STATE)

    for ep in range(epochs):
        c_arr, p_arr = sample_skipgram_pairs(
            token_lists, stoi, window, rng, max_pairs_per_epoch=max_pairs_per_epoch
        )
        if len(c_arr) == 0:
            break
        n = len(c_arr)
        perm = rng.permutation(n)
        model.train()
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            center = torch.from_numpy(c_arr[idx]).to(device)
            pos = torch.from_numpy(p_arr[idx]).unsqueeze(1).to(device)
            neg = torch.randint(0, vocab_size, (len(idx), neg_samples), device=device)
            # ensure negatives are not the center word
            neg = torch.where(neg == center.unsqueeze(1), (neg + 1) % vocab_size, neg)
            opt.zero_grad()
            loss = model(center, pos, neg)
            loss.backward()
            opt.step()

    emb = model.in_embed.weight.detach().cpu().numpy()
    return emb, stoi


def mean_pool_doc_vectors(
    token_lists: list[list[str]], emb: np.ndarray, stoi: dict[str, int]
) -> np.ndarray:
    """Mean-pooled word vectors; OOV words skipped."""
    dim = emb.shape[1]
    out = np.zeros((len(token_lists), dim), dtype=np.float32)
    for i, toks in enumerate(token_lists):
        idxs = [stoi[w] for w in toks if w in stoi]
        if idxs:
            out[i] = emb[idxs].mean(axis=0)
    return out


def time_predict(clf, X) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    pred = clf.predict(X)
    return pred, time.perf_counter() - t0


def evaluate_run(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_s: float,
    pred_s: float,
    n_train: int,
    n_test: int,
) -> RunResult:
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return RunResult(
        name=name,
        accuracy=float(acc),
        precision_weighted=float(p),
        recall_weighted=float(r),
        f1_weighted=float(f1),
        train_seconds=float(train_s),
        predict_seconds=float(pred_s),
        n_train=n_train,
        n_test=n_test,
    )


def plot_comparisons(results: list[RunResult], formal_names: tuple[str, ...]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    formal = [r for r in results if r.name in formal_names]
    if len(formal) < 2:
        formal = results[:3]

    names = [r.name for r in formal]
    x = np.arange(len(names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - 1.5 * width, [r.accuracy for r in formal], width, label="Accuracy")
    ax.bar(x - 0.5 * width, [r.precision_weighted for r in formal], width, label="Precision (weighted)")
    ax.bar(x + 0.5 * width, [r.recall_weighted for r in formal], width, label="Recall (weighted)")
    ax.bar(x + 1.5 * width, [r.f1_weighted for r in formal], width, label="F1 (weighted)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Formal pipeline comparison — classification metrics")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "metrics_bar_formal.png", dpi=150)
    plt.close(fig)

    # Speed bar chart (train vs inference)
    fig2, ax2 = plt.subplots(figsize=(11, 5))
    w2 = 0.35
    ax2.bar(x - w2 / 2, [r.train_seconds for r in formal], w2, label="Train (s)")
    ax2.bar(x + w2 / 2, [r.predict_seconds for r in formal], w2, label="Inference (s)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=15, ha="right")
    ax2.set_ylabel("Seconds")
    ax2.set_title("Computational speed — training vs inference")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(FIG_DIR / "speed_bar_formal.png", dpi=150)
    plt.close(fig2)

    # Scatter: weighted F1 vs inference time (all runs).
    # Legend instead of in-chart labels so names do not overlap when F1 ties at 1.0.
    cmap = plt.get_cmap("tab10")
    fig3, ax3 = plt.subplots(figsize=(9, 6))
    for i, r in enumerate(results):
        color = cmap(i % 10)
        ax3.scatter(
            r.predict_seconds,
            r.f1_weighted,
            s=95,
            alpha=0.9,
            color=color,
            edgecolors="0.2",
            linewidths=0.6,
            label=r.name,
            zorder=3,
        )
    ax3.set_xlabel("Inference time (seconds)")
    ax3.set_ylabel("Weighted F1")
    ax3.set_title("Accuracy–efficiency trade-off (all pipelines)")
    ax3.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        fontsize=7,
        framealpha=0.95,
        borderaxespad=0,
    )
    fig3.subplots_adjust(right=0.62)
    fig3.savefig(
        FIG_DIR / "scatter_f1_vs_inference.png",
        dpi=150,
        bbox_inches="tight",
        pad_inches=0.15,
    )
    plt.close(fig3)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing {DATA_PATH}. Place train_with_task_type.csv in the project root."
        )

    df = pd.read_csv(DATA_PATH)
    texts, y = basic_preprocess(df)
    labels = sorted(np.unique(y).tolist())
    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    y_idx = np.array([label_to_idx[t] for t in y], dtype=np.int64)

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        texts.values,
        y_idx,
        test_size=TEST_SIZE,
        stratify=y_idx,
        random_state=RANDOM_STATE,
    )
    n_train, n_test = len(y_train), len(y_test)
    y_train_labels = np.array([labels[i] for i in y_train])
    y_test_labels = np.array([labels[i] for i in y_test])

    results: list[RunResult] = []
    token_train = [tokenize_simple(t) for t in X_train_text]
    token_test = [tokenize_simple(t) for t in X_test_text]
    token_all = token_train + token_test

    # ----- 1) TF-IDF + Multinomial Naive Bayes -----
    pipe_nb = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=50_000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("clf", MultinomialNB(alpha=0.1)),
        ]
    )
    t0 = time.perf_counter()
    pipe_nb.fit(X_train_text, y_train)
    train_nb = time.perf_counter() - t0
    pred_nb, infer_nb = time_predict(pipe_nb, X_test_text)
    results.append(
        evaluate_run(
            "TF-IDF + MultinomialNB",
            y_test_labels,
            np.array([labels[i] for i in pred_nb]),
            train_nb,
            infer_nb,
            n_train,
            n_test,
        )
    )

    # ----- 2) TF-IDF + Linear SVM -----
    pipe_svm = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=50_000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LinearSVC(
                    C=1.0,
                    max_iter=3000,
                    dual=False,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    t0 = time.perf_counter()
    pipe_svm.fit(X_train_text, y_train)
    train_svm = time.perf_counter() - t0
    pred_svm, infer_svm = time_predict(pipe_svm, X_test_text)
    results.append(
        evaluate_run(
            "TF-IDF + LinearSVC",
            y_test_labels,
            np.array([labels[i] for i in pred_svm]),
            train_svm,
            infer_svm,
            n_train,
            n_test,
        )
    )

    # ----- 3) TF-IDF truncated SVD + MLP (neural network) -----
    pipe_mlp = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=50_000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("svd", TruncatedSVD(n_components=400, random_state=RANDOM_STATE)),
            ("scale", MaxAbsScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(256, 128),
                    max_iter=80,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=5,
                    random_state=RANDOM_STATE,
                    alpha=1e-4,
                ),
            ),
        ]
    )
    t0 = time.perf_counter()
    pipe_mlp.fit(X_train_text, y_train)
    train_mlp = time.perf_counter() - t0
    pred_mlp, infer_mlp = time_predict(pipe_mlp, X_test_text)
    results.append(
        evaluate_run(
            "TF-IDF + TruncatedSVD + MLPClassifier",
            y_test_labels,
            np.array([labels[i] for i in pred_mlp]),
            train_mlp,
            infer_mlp,
            n_train,
            n_test,
        )
    )

    # ----- 4) TF-IDF + SVD + Decision Tree -----
    pipe_dt = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=30_000,
                    ngram_range=(1, 1),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("svd", TruncatedSVD(n_components=200, random_state=RANDOM_STATE)),
            (
                "clf",
                DecisionTreeClassifier(
                    max_depth=24,
                    min_samples_leaf=4,
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    t0 = time.perf_counter()
    pipe_dt.fit(X_train_text, y_train)
    train_dt = time.perf_counter() - t0
    pred_dt, infer_dt = time_predict(pipe_dt, X_test_text)
    results.append(
        evaluate_run(
            "TF-IDF + TruncatedSVD + DecisionTree",
            y_test_labels,
            np.array([labels[i] for i in pred_dt]),
            train_dt,
            infer_dt,
            n_train,
            n_test,
        )
    )

    # ----- 5) TF-IDF + SVD + k-NN -----
    pipe_knn_tfidf = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=40_000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("svd", TruncatedSVD(n_components=120, random_state=RANDOM_STATE)),
            ("scale", MaxAbsScaler()),
            (
                "clf",
                KNeighborsClassifier(n_neighbors=7, metric="cosine", weights="distance"),
            ),
        ]
    )
    t0 = time.perf_counter()
    pipe_knn_tfidf.fit(X_train_text, y_train)
    train_knn_tf = time.perf_counter() - t0
    pred_knn_tf, infer_knn_tf = time_predict(pipe_knn_tfidf, X_test_text)
    results.append(
        evaluate_run(
            "TF-IDF + TruncatedSVD + kNN (cosine)",
            y_test_labels,
            np.array([labels[i] for i in pred_knn_tf]),
            train_knn_tf,
            infer_knn_tf,
            n_train,
            n_test,
        )
    )

    # ----- 6) PyTorch Word2Vec mean-pool + Random Forest -----
    t_w2v = time.perf_counter()
    emb_matrix, stoi = train_pytorch_word2vec(
        token_train,
        embed_dim=128,
        epochs=4,
        window=5,
        min_count=3,
        max_vocab=18_000,
        batch_size=8192,
        neg_samples=10,
        lr=0.02,
        max_pairs_per_epoch=400_000,
    )
    X_tr_w2v = mean_pool_doc_vectors(token_train, emb_matrix, stoi)
    X_te_w2v = mean_pool_doc_vectors(token_test, emb_matrix, stoi)
    X_tr_w2v = normalize(X_tr_w2v)
    X_te_w2v = normalize(X_te_w2v)
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        class_weight="balanced_subsample",
    )
    t0 = time.perf_counter()
    rf.fit(X_tr_w2v, y_train)
    train_rf = time.perf_counter() - t0
    pred_rf, infer_rf = time_predict(rf, X_te_w2v)
    train_w2v_total = time.perf_counter() - t_w2v
    results.append(
        evaluate_run(
            "Word2Vec (PyTorch) mean-pool + RandomForest",
            y_test_labels,
            np.array([labels[i] for i in pred_rf]),
            train_w2v_total,
            infer_rf,
            n_train,
            n_test,
        )
    )

    # ----- 7) Same embeddings + k-NN -----
    knn_w = KNeighborsClassifier(n_neighbors=11, metric="euclidean", weights="distance")
    t0 = time.perf_counter()
    knn_w.fit(X_tr_w2v, y_train)
    train_knn_w = time.perf_counter() - t0
    pred_knn_w, infer_knn_w = time_predict(knn_w, X_te_w2v)
    results.append(
        evaluate_run(
            "Word2Vec (PyTorch) mean-pool + kNN",
            y_test_labels,
            np.array([labels[i] for i in pred_knn_w]),
            train_knn_w,
            infer_knn_w,
            n_train,
            n_test,
        )
    )

    # ----- 8) BPE (tokenizers) + TF-IDF + MultinomialNB -----
    bpe = build_bpe_tokenizer(X_train_text, vocab_size=8000)
    X_train_bpe = texts_to_bpe_strings(bpe, X_train_text)
    X_test_bpe = texts_to_bpe_strings(bpe, X_test_text)
    pipe_bpe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=25_000,
                    ngram_range=(1, 2),
                    min_df=2,
                    analyzer="word",
                    token_pattern=r"\S+",
                ),
            ),
            ("clf", MultinomialNB(alpha=0.15)),
        ]
    )
    t0 = time.perf_counter()
    pipe_bpe.fit(X_train_bpe, y_train)
    train_bpe = time.perf_counter() - t0
    pred_bpe, infer_bpe = time_predict(pipe_bpe, X_test_bpe)
    results.append(
        evaluate_run(
            "BPE (HF tokenizers) + TF-IDF + MultinomialNB",
            y_test_labels,
            np.array([labels[i] for i in pred_bpe]),
            train_bpe,
            infer_bpe,
            n_train,
            n_test,
        )
    )

    # ----- Console report -----
    print("\n=== Nemotron task_type classification ===\n")
    for r in results:
        print(f"{r.name}")
        print(
            f"  acc={r.accuracy:.4f}  P={r.precision_weighted:.4f}  "
            f"R={r.recall_weighted:.4f}  F1={r.f1_weighted:.4f}"
        )
        print(
            f"  train={r.train_seconds:.3f}s  infer={r.predict_seconds:.4f}s  "
            f"(n_train={r.n_train}, n_test={r.n_test})\n"
        )

    print("--- Detailed report: TF-IDF + LinearSVC ---\n")
    print(
        classification_report(
            y_test_labels,
            np.array([labels[i] for i in pred_svm]),
            digits=4,
        )
    )

    # Persist JSON + figures
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    plot_comparisons(results, FORMAL_COMPARE)
    print(f"Saved metrics to {RESULTS_PATH}")
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
