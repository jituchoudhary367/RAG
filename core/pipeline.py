"""
Pipeline — defines the base interface and step abstractions for the RAG pipeline.
Every phase (Retrieval, Reranking, Generation, etc.) implements PipelineStep.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from config.logging import get_logger

logger = get_logger(__name__)

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class PipelineStep(ABC, Generic[InputT, OutputT]):
    """
    Abstract base class for a single RAG pipeline step.
    Each step receives typed input, processes it, and returns typed output.
    """

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    async def run(self, input_data: InputT) -> OutputT:
        """Execute this pipeline step."""
        ...

    async def __call__(self, input_data: InputT) -> OutputT:
        start = time.perf_counter()
        logger.debug("pipeline_step_start", step=self.name)
        try:
            result = await self.run(input_data)
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.info("pipeline_step_complete", step=self.name, elapsed_ms=round(elapsed_ms, 2))
            return result
        except Exception as e:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.error("pipeline_step_failed", step=self.name, error=str(e), elapsed_ms=round(elapsed_ms, 2))
            raise


class Pipeline(Generic[InputT, OutputT]):
    """
    Executes a sequence of PipelineSteps in order.
    The output of each step is passed as input to the next.
    """

    def __init__(self, steps: list[PipelineStep]) -> None:
        self.steps = steps

    async def run(self, input_data: Any) -> Any:
        """Execute all steps sequentially."""
        data = input_data
        for step in self.steps:
            data = await step(data)
        return data

    def __repr__(self) -> str:
        step_names = " → ".join(s.name for s in self.steps)
        return f"Pipeline({step_names})"
