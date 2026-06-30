"""
evaluate.py — Run the full RAG evaluation pipeline and generate a metrics report.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --dataset evaluation/datasets/test_queries.json --top-k 10
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.logging import configure_logging, get_logger
from config.settings import get_settings

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ORION RAG — Evaluation Pipeline")
    parser.add_argument(
        "--dataset",
        type=str,
        default="evaluation/datasets/test_queries.json",
        help="Path to test queries JSON",
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        default="evaluation/datasets/ground_truth.json",
        help="Path to ground truth JSON",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", type=str, default="evaluation/reports/latest_report.json")
    return parser.parse_args()


async def run_evaluation(dataset_path: str, ground_truth_path: str, top_k: int) -> dict:
    """Execute evaluation and return metrics dictionary."""
    dataset_file = Path(dataset_path)
    gt_file = Path(ground_truth_path)

    if not dataset_file.exists():
        logger.warning("dataset_not_found", path=dataset_path)
        return {}

    with open(dataset_file) as f:
        queries = json.load(f)

    ground_truth = {}
    if gt_file.exists():
        with open(gt_file) as f:
            ground_truth = json.load(f)

    logger.info("evaluation_start", n_queries=len(queries), top_k=top_k)

    # TODO: Run each query through the orchestrator and collect metrics
    # from core.orchestrator import RAGOrchestrator, QueryRequest
    # from evaluation.retrieval.recall_at_k import recall_at_k
    # from evaluation.retrieval.mrr import mean_reciprocal_rank
    # from evaluation.generation.faithfulness import faithfulness_score
    # from evaluation.generation.answer_relevancy import answer_relevancy_score

    metrics = {
        "n_queries": len(queries),
        "top_k": top_k,
        "recall_at_k": 0.0,
        "mrr": 0.0,
        "ndcg": 0.0,
        "faithfulness": 0.0,
        "answer_relevancy": 0.0,
        "context_precision": 0.0,
        "status": "placeholder — wire orchestrator to enable full evaluation",
    }

    logger.info("evaluation_complete", **{k: v for k, v in metrics.items() if isinstance(v, float)})
    return metrics


async def main() -> None:
    args = parse_args()
    metrics = await run_evaluation(args.dataset, args.ground_truth, args.top_k)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n📊 Evaluation Report")
    print("=" * 40)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<25}: {v:.4f}")
        else:
            print(f"  {k:<25}: {v}")
    print(f"\n✓ Report saved to: {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
