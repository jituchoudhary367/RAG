"""
Node Parser
===========
LlamaIndex-compatible node parser that wraps both SemanticChunker and
SectionChunker and converts the resulting :class:`Chunk` objects to
LlamaIndex ``TextNode`` objects (when llama-index is installed) or to
plain :class:`Chunk` objects otherwise.

Also exposes a standalone ``HierarchicalNodeParser`` that creates
parent → child node relationships for multi-granularity retrieval
(useful for "small-to-big" retrieval patterns).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)

try:
    from llama_index.core.schema import TextNode, NodeRelationship, RelatedNodeInfo
    from llama_index.core.node_parser import NodeParser as _LINodeParser
    _LLAMA_INDEX_AVAILABLE = True
except ImportError:  # pragma: no cover
    _LLAMA_INDEX_AVAILABLE = False
    logger.info("llama-index not installed – returning native Chunk objects.")

try:
    import tiktoken
    _TIKTOKEN_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TIKTOKEN_AVAILABLE = False

from indexing.chunkers.semantic_chunker import SemanticChunker, SemanticChunkerConfig
from indexing.chunkers.section_chunker import SectionChunker, SectionChunkerConfig
from indexing.schemas.chunk import Chunk, ChunkMetadata


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

class ChunkStrategy(Enum):
    SEMANTIC = auto()
    SECTION = auto()
    HYBRID = auto()     # section first, then semantic within each section


@dataclass
class NodeParserConfig:
    strategy: ChunkStrategy = ChunkStrategy.HYBRID
    semantic_config: SemanticChunkerConfig = field(default_factory=SemanticChunkerConfig)
    section_config: SectionChunkerConfig = field(default_factory=SectionChunkerConfig)
    # Hierarchical settings
    parent_max_tokens: int = 1024
    child_max_tokens: int = 256
    include_metadata: bool = True
    include_prev_next_rel: bool = True    # chain nodes for context window expansion


# ------------------------------------------------------------------
# Token counter
# ------------------------------------------------------------------

def _count_tokens(text: str, encoding: str = "cl100k_base") -> int:
    if _TIKTOKEN_AVAILABLE:
        try:
            enc = tiktoken.get_encoding(encoding)
            return len(enc.encode(text))
        except Exception:
            pass
    return max(1, len(text) // 4)


# ------------------------------------------------------------------
# LlamaIndex conversion helpers
# ------------------------------------------------------------------

def _chunk_to_text_node(chunk: Chunk, prev_id: Optional[str] = None, next_id: Optional[str] = None) -> Any:
    """Convert a Chunk to a LlamaIndex TextNode."""
    if not _LLAMA_INDEX_AVAILABLE:
        return chunk

    relationships: dict = {}

    if prev_id:
        relationships[NodeRelationship.PREVIOUS] = RelatedNodeInfo(node_id=prev_id)
    if next_id:
        relationships[NodeRelationship.NEXT] = RelatedNodeInfo(node_id=next_id)

    return TextNode(
        id_=chunk.chunk_id,
        text=chunk.chunk_text,
        metadata={
            "doc_id": chunk.doc_id,
            "chunk_index": chunk.chunk_index,
            "section": chunk.section,
            "token_count": chunk.token_count,
            "parent_doc": chunk.parent_doc,
            "chunk_type": chunk.chunk_type,
            **chunk.metadata.to_dict(),
        },
        relationships=relationships,
    )


def _add_parent_relationship(child_node: Any, parent_id: str) -> None:
    if _LLAMA_INDEX_AVAILABLE and hasattr(child_node, "relationships"):
        child_node.relationships[NodeRelationship.PARENT] = RelatedNodeInfo(
            node_id=parent_id
        )


# ------------------------------------------------------------------
# Core node parser
# ------------------------------------------------------------------

class RAGNodeParser:
    """
    Parse a UnifiedDocument into nodes for a RAG index.

    Supports three strategies:
    - ``SEMANTIC``: pure semantic boundary detection.
    - ``SECTION``:  structural heading-based splitting.
    - ``HYBRID``:   section split first, semantic split within sections > max_tokens.

    When llama-index is installed, outputs ``TextNode`` objects.
    Otherwise outputs :class:`Chunk` objects.

    Usage
    -----
    ::

        parser = RAGNodeParser(NodeParserConfig(strategy=ChunkStrategy.HYBRID))
        nodes = parser.parse(unified_doc)
    """

    def __init__(self, config: Optional[NodeParserConfig] = None) -> None:
        self.cfg = config or NodeParserConfig()
        self._semantic = SemanticChunker(self.cfg.semantic_config)
        self._section = SectionChunker(self.cfg.section_config)

    # ------------------------------------------------------------------
    def parse(self, doc: Any) -> list[Any]:
        """Parse a UnifiedDocument and return a list of nodes/chunks."""
        strategy = self.cfg.strategy

        if strategy == ChunkStrategy.SEMANTIC:
            chunks = self._semantic.chunk(doc)
        elif strategy == ChunkStrategy.SECTION:
            chunks = self._section.chunk(doc)
        else:  # HYBRID
            chunks = self._hybrid_chunk(doc)

        if not chunks:
            logger.warning("No chunks produced for doc '%s'.", getattr(doc, "source_path", "?"))
            return []

        return self._to_nodes(chunks)

    def parse_batch(self, docs: list[Any]) -> list[Any]:
        nodes = []
        for doc in docs:
            nodes.extend(self.parse(doc))
        return nodes

    # ------------------------------------------------------------------
    def _hybrid_chunk(self, doc: Any) -> list[Chunk]:
        """
        Split by sections, then apply semantic chunking inside each
        section that exceeds the semantic config's max_tokens.
        """
        section_chunks = self._section.chunk(doc)
        if not section_chunks:
            return self._semantic.chunk(doc)

        final: list[Chunk] = []
        semantic_max = self.cfg.semantic_config.max_tokens

        for sec_chunk in section_chunks:
            if sec_chunk.token_count > semantic_max:
                # Sub-chunk semantically
                sub_chunks = self._semantic.chunk_text(
                    text=sec_chunk.chunk_text,
                    doc_id=sec_chunk.doc_id,
                    parent_doc=sec_chunk.parent_doc,
                    section=sec_chunk.section,
                    metadata=sec_chunk.metadata,
                )
                final.extend(sub_chunks)
            else:
                final.append(sec_chunk)

        # Re-number chunk_index across the full doc
        for i, chunk in enumerate(final):
            chunk.chunk_index = i

        return final

    # ------------------------------------------------------------------
    def _to_nodes(self, chunks: list[Chunk]) -> list[Any]:
        if not _LLAMA_INDEX_AVAILABLE:
            return chunks

        nodes = []
        ids = [c.chunk_id for c in chunks]

        for i, chunk in enumerate(chunks):
            prev_id = ids[i - 1] if (self.cfg.include_prev_next_rel and i > 0) else None
            next_id = ids[i + 1] if (self.cfg.include_prev_next_rel and i < len(chunks) - 1) else None
            nodes.append(_chunk_to_text_node(chunk, prev_id, next_id))

        return nodes


# ------------------------------------------------------------------
# Hierarchical node parser
# ------------------------------------------------------------------

class HierarchicalNodeParser:
    """
    Build a two-level hierarchy:
      • Parent nodes (larger context, used for answer generation)
      • Child nodes  (smaller granularity, used for retrieval)

    Each child carries a reference to its parent via LlamaIndex
    ``NodeRelationship.PARENT``.

    Usage
    -----
    ::

        parser = HierarchicalNodeParser()
        parents, children = parser.parse(unified_doc)
        # Index children for retrieval; fetch parent for generation.
    """

    def __init__(self, config: Optional[NodeParserConfig] = None) -> None:
        self.cfg = config or NodeParserConfig()
        # Parents use larger max_tokens
        parent_sec_cfg = SectionChunkerConfig(max_tokens=self.cfg.parent_max_tokens)
        self._parent_parser = SectionChunker(parent_sec_cfg)

        # Children use smaller max_tokens inside each parent
        child_sem_cfg = SemanticChunkerConfig(max_tokens=self.cfg.child_max_tokens)
        self._child_chunker = SemanticChunker(child_sem_cfg)

    def parse(self, doc: Any) -> tuple[list[Any], list[Any]]:
        """
        Returns (parent_nodes, child_nodes).
        """
        parent_chunks = self._parent_parser.chunk(doc)
        parent_nodes: list[Any] = []
        child_nodes: list[Any] = []
        child_index = 0

        for parent_chunk in parent_chunks:
            p_node = _chunk_to_text_node(parent_chunk)
            parent_nodes.append(p_node)

            children = self._child_chunker.chunk_text(
                text=parent_chunk.chunk_text,
                doc_id=parent_chunk.doc_id,
                parent_doc=parent_chunk.parent_doc,
                section=parent_chunk.section,
                metadata=parent_chunk.metadata,
            )

            for child_chunk in children:
                child_chunk.chunk_index = child_index
                c_node = _chunk_to_text_node(child_chunk)
                _add_parent_relationship(c_node, parent_chunk.chunk_id)
                child_nodes.append(c_node)
                child_index += 1

        logger.info(
            "HierarchicalNodeParser: %d parent nodes, %d child nodes for doc '%s'.",
            len(parent_nodes), len(child_nodes),
            getattr(doc, "source_path", "?"),
        )
        return parent_nodes, child_nodes
