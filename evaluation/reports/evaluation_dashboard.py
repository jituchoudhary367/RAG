"""
evaluation_dashboard.py
-----------------------
Matplotlib-based dashboard that renders evaluation report visualisations:

1. Radar chart  – aggregate metric overview
2. Bar chart    – per-metric mean ± std
3. Score distribution histograms (one per metric)
4. Heatmap      – per-query scores
5. Pass/Fail pie chart

All charts can be saved to disk (PNG/PDF) or rendered interactively.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

_METRICS = [
    ("Recall@K",          "retrieval.recall_at_k"),
    ("MRR",               "retrieval.mrr"),
    ("NDCG@K",            "retrieval.ndcg"),
    ("Faithfulness",      "generation.faithfulness"),
    ("Answer Relevancy",  "generation.answer_relevancy"),
    ("Context Precision", "generation.context_precision"),
]


def _get_nested(obj, path: str):
    """Retrieve a nested attribute using dot-notation path."""
    for attr in path.split("."):
        obj = getattr(obj, attr, None)
        if obj is None:
            return None
    return obj


class EvaluationDashboard:
    """
    Build and save a multi-panel evaluation dashboard.

    Parameters
    ----------
    output_dir:
        Directory where PNG files are saved.  Created if it does not exist.
    dpi:
        Resolution for saved figures.
    style:
        Matplotlib style string (default ``"seaborn-v0_8-whitegrid"``).
    """

    def __init__(
        self,
        output_dir: str = "evaluation/output",
        dpi: int = 150,
        style: str = "seaborn-v0_8-whitegrid",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.dpi = dpi
        self.style = style
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render(self, report, show: bool = False) -> List[Path]:
        """
        Render all dashboard panels and save to disk.

        Parameters
        ----------
        report:
            :class:`EvaluationReport` instance.
        show:
            When True, call ``plt.show()`` after each figure.

        Returns
        -------
        List[Path]
            Paths of saved PNG files.
        """
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError("pip install matplotlib") from exc

        plt.style.use(self.style)
        saved: List[Path] = []

        saved.append(self._radar_chart(report, plt, show))
        saved.append(self._bar_chart(report, plt, show))
        saved.append(self._histograms(report, plt, show))
        saved.append(self._heatmap(report, plt, show))
        saved.append(self._pie_chart(report, plt, show))

        logger.info("Dashboard: saved %d figures to '%s'.", len(saved), self.output_dir)
        return saved

    # ------------------------------------------------------------------
    # Private panel builders
    # ------------------------------------------------------------------

    def _radar_chart(self, report, plt, show: bool) -> Path:
        import math
        import matplotlib.pyplot as plt as _plt
        import numpy as np

        labels = [m[0] for m in _METRICS]
        a = report.aggregate
        values = [
            _get_nested(a, m[1].replace("retrieval.", "").replace("generation.", "")) or 0.0
            for m in _METRICS
        ]

        angles = np.linspace(0, 2 * math.pi, len(labels), endpoint=False).tolist()
        values += [values[0]]
        angles += [angles[0]]
        labels_plot = labels + [labels[0]]

        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"polar": True})
        ax.plot(angles, values, "o-", linewidth=2, color="#5B5EA6")
        ax.fill(angles, values, alpha=0.25, color="#5B5EA6")
        ax.set_thetagrids(
            [a * 180 / math.pi for a in angles[:-1]], labels
        )
        ax.set_ylim(0, 1)
        ax.set_title(
            f"Aggregate Metrics — {report.run_id}", size=13, pad=20
        )
        path = self.output_dir / f"{report.run_id}_radar.png"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        return path

    def _bar_chart(self, report, plt, show: bool) -> Path:
        import numpy as np

        labels = [m[0] for m in _METRICS]
        a = report.aggregate
        means_stds = [
            (
                getattr(a, m[1].split(".")[-1]) or 0.0,
                getattr(a, m[1].split(".")[-1] + "_std") or 0.0,
            )
            for m in _METRICS
        ]
        means = [ms[0] for ms in means_stds]
        stds  = [ms[1] for ms in means_stds]

        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(x, means, yerr=stds, capsize=5,
                      color="#5B5EA6", alpha=0.8, ecolor="#333")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Score")
        ax.set_title(f"Per-Metric Scores (mean ± std) — {report.run_id}")
        for bar, mean in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.03,
                f"{mean:.3f}",
                ha="center", va="bottom", fontsize=9,
            )
        path = self.output_dir / f"{report.run_id}_bar.png"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        return path

    def _histograms(self, report, plt, show: bool) -> Path:
        import numpy as np

        n = len(_METRICS)
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        axes = axes.flatten()

        for i, (label, path_str) in enumerate(_METRICS):
            scores = [
                _get_nested(r, path_str)
                for r in report.results
                if _get_nested(r, path_str) is not None
            ]
            ax = axes[i]
            if scores:
                ax.hist(scores, bins=20, range=(0, 1), color="#5B5EA6", alpha=0.8, edgecolor="white")
                ax.axvline(np.mean(scores), color="#E05C5C", linewidth=1.5, linestyle="--",
                           label=f"μ={np.mean(scores):.3f}")
                ax.legend(fontsize=8)
            ax.set_title(label, fontsize=10)
            ax.set_xlabel("Score")
            ax.set_ylabel("Frequency")
            ax.set_xlim(0, 1)

        fig.suptitle(f"Score Distributions — {report.run_id}", fontsize=13)
        fig.tight_layout()
        path = self.output_dir / f"{report.run_id}_histograms.png"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        return path

    def _heatmap(self, report, plt, show: bool) -> Path:
        import numpy as np

        results = report.results
        labels = [m[0] for m in _METRICS]
        paths  = [m[1] for m in _METRICS]
        query_labels = [r.query_id for r in results]

        matrix = np.array(
            [
                [(_get_nested(r, p) or 0.0) for p in paths]
                for r in results
            ],
            dtype=np.float64,
        )

        fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.5), max(6, len(results) * 0.4 + 2)))
        im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, fraction=0.03)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_yticks(range(len(query_labels)))
        ax.set_yticklabels(query_labels, fontsize=8)
        ax.set_title(f"Per-Query Score Heatmap — {report.run_id}")

        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                ax.text(col, row, f"{matrix[row, col]:.2f}",
                        ha="center", va="center", fontsize=7,
                        color="black" if 0.3 < matrix[row, col] < 0.85 else "white")

        fig.tight_layout()
        path = self.output_dir / f"{report.run_id}_heatmap.png"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        return path

    def _pie_chart(self, report, plt, show: bool) -> Path:
        sizes  = [report.passed, report.failed, report.errors]
        labels = ["Pass", "Fail", "Error"]
        colors = ["#5CB85C", "#D9534F", "#F0AD4E"]
        non_zero = [(s, l, c) for s, l, c in zip(sizes, labels, colors) if s > 0]

        fig, ax = plt.subplots(figsize=(5, 5))
        if non_zero:
            ax.pie(
                [s for s, _, _ in non_zero],
                labels=[l for _, l, _ in non_zero],
                colors=[c for _, _, c in non_zero],
                autopct="%1.1f%%",
                startangle=140,
            )
        ax.set_title(f"Query Status — {report.run_id}")
        path = self.output_dir / f"{report.run_id}_pie.png"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        return path
