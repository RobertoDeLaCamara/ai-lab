"""Visualization helpers for common plots across experiments.

All functions return a matplotlib Figure so callers can save or display as needed.
MLflow integration: use `mlflow.log_figure(fig, "plots/name.png")` to log directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch
    from matplotlib.figure import Figure


def _get_plt():
    """Lazy import matplotlib to avoid loading it when not needed."""
    try:
        import matplotlib.pyplot as plt

        return plt
    except ImportError as e:
        raise ImportError(
            "matplotlib is required for visualization. Install with: uv add matplotlib"
        ) from e


def loss_curve(
    train_losses: Sequence[float],
    val_losses: Sequence[float] | None = None,
    title: str = "Loss curve",
    xlabel: str = "Epoch",
    ylabel: str = "Loss",
) -> Figure:
    """Plot training (and optionally validation) loss over epochs.

    Args:
        train_losses: Training loss per epoch.
        val_losses: Validation loss per epoch (optional).
        title: Plot title.
        xlabel: X-axis label.
        ylabel: Y-axis label.

    Returns:
        matplotlib Figure.
    """
    plt = _get_plt()
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, "b-", label="Train", linewidth=2)
    if val_losses is not None:
        ax.plot(epochs, val_losses, "r--", label="Validation", linewidth=2)
        ax.legend()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def confusion_matrix(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str] | None = None,
    title: str = "Confusion Matrix",
    cmap: str = "Blues",
    normalize: bool = False,
) -> Figure:
    """Plot a confusion matrix.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        class_names: Names for each class (optional).
        title: Plot title.
        cmap: Colormap name.
        normalize: If True, show percentages instead of counts.

    Returns:
        matplotlib Figure.
    """
    plt = _get_plt()
    from sklearn.metrics import confusion_matrix as sk_cm

    cm = sk_cm(y_true, y_pred)
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
        fmt = ".2%"
    else:
        fmt = "d"

    n_classes = cm.shape[0]
    if class_names is None:
        class_names = [str(i) for i in range(n_classes)]

    fig, ax = plt.subplots(figsize=(max(6, n_classes * 0.8), max(5, n_classes * 0.7)))
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Text annotations
    thresh = cm.max() / 2.0
    for i in range(n_classes):
        for j in range(n_classes):
            val = cm[i, j]
            text = f"{val:{fmt}}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
            )

    fig.tight_layout()
    return fig


def attention_heatmap(
    attention_weights: torch.Tensor | np.ndarray,
    x_labels: Sequence[str] | None = None,
    y_labels: Sequence[str] | None = None,
    title: str = "Attention weights",
    cmap: str = "viridis",
    head_idx: int | None = None,
) -> Figure:
    """Plot attention weights as a heatmap.

    Args:
        attention_weights: 2D tensor/array of shape (seq_len_q, seq_len_k) or
            3D (n_heads, seq_len_q, seq_len_k). If 3D, specify head_idx or averages.
        x_labels: Labels for keys (columns).
        y_labels: Labels for queries (rows).
        title: Plot title.
        cmap: Colormap name.
        head_idx: If attention_weights is 3D, which head to show. None = average.

    Returns:
        matplotlib Figure.
    """
    plt = _get_plt()

    # Convert torch tensor to numpy if needed
    if hasattr(attention_weights, "detach"):
        attention_weights = attention_weights.detach().cpu().numpy()

    # Handle multi-head attention
    if attention_weights.ndim == 3:
        if head_idx is not None:
            attention_weights = attention_weights[head_idx]
            title = f"{title} (head {head_idx})"
        else:
            attention_weights = attention_weights.mean(axis=0)
            title = f"{title} (averaged over heads)"

    seq_q, seq_k = attention_weights.shape
    fig, ax = plt.subplots(figsize=(max(6, seq_k * 0.5), max(5, seq_q * 0.4)))
    im = ax.imshow(attention_weights, cmap=cmap, aspect="auto")
    ax.figure.colorbar(im, ax=ax)

    if x_labels is not None:
        ax.set_xticks(range(len(x_labels)))
        ax.set_xticklabels(x_labels, rotation=45, ha="right")
    if y_labels is not None:
        ax.set_yticks(range(len(y_labels)))
        ax.set_yticklabels(y_labels)

    ax.set_xlabel("Key position")
    ax.set_ylabel("Query position")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def embedding_scatter(
    embeddings: torch.Tensor | np.ndarray,
    labels: Sequence[int | str] | None = None,
    method: str = "tsne",
    title: str = "Embedding space",
    perplexity: int = 30,
    n_neighbors: int = 15,
    **kwargs,
) -> Figure:
    """Reduce embeddings to 2D and scatter plot, optionally colored by labels.

    Args:
        embeddings: 2D array of shape (n_samples, n_features).
        labels: Optional labels for coloring points.
        method: 'tsne' or 'umap'.
        title: Plot title.
        perplexity: t-SNE perplexity (ignored for UMAP).
        n_neighbors: UMAP n_neighbors (ignored for t-SNE).
        **kwargs: Extra arguments passed to the reducer.

    Returns:
        matplotlib Figure.
    """
    plt = _get_plt()

    if hasattr(embeddings, "detach"):
        embeddings = embeddings.detach().cpu().numpy()

    if method == "tsne":
        from sklearn.manifold import TSNE

        reducer = TSNE(n_components=2, perplexity=perplexity, random_state=42, **kwargs)
    elif method == "umap":
        try:
            import umap
        except ImportError as e:
            raise ImportError(
                "umap-learn is required for UMAP. Install with: uv add umap-learn"
            ) from e
        reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, random_state=42, **kwargs)
    else:
        raise ValueError(f"method must be 'tsne' or 'umap', got {method!r}")

    coords = reducer.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(8, 6))
    if labels is not None:
        unique_labels = list(set(labels))
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        for i, lbl in enumerate(unique_labels):
            mask = np.array([item == lbl for item in labels])
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                c=[colors[i]],
                label=str(lbl),
                alpha=0.7,
                s=20,
            )
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    else:
        ax.scatter(coords[:, 0], coords[:, 1], alpha=0.7, s=20)

    ax.set_xlabel(f"{method.upper()} 1")
    ax.set_ylabel(f"{method.upper()} 2")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def metrics_bar(
    metrics: dict[str, float],
    title: str = "Metrics",
    ylabel: str = "Value",
    color: str = "steelblue",
    ylim: tuple[float, float] | None = None,
) -> Figure:
    """Bar chart for a dictionary of metrics.

    Args:
        metrics: {metric_name: value} dictionary.
        title: Plot title.
        ylabel: Y-axis label.
        color: Bar color.
        ylim: Optional (min, max) for y-axis.

    Returns:
        matplotlib Figure.
    """
    plt = _get_plt()
    fig, ax = plt.subplots(figsize=(max(6, len(metrics) * 0.8), 5))
    names = list(metrics.keys())
    values = list(metrics.values())

    bars = ax.bar(names, values, color=color, edgecolor="black", linewidth=0.5)

    # Add value labels on bars
    for bar, val in zip(bars, values, strict=True):
        height = bar.get_height()
        ax.annotate(
            f"{val:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(ylim)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    return fig
