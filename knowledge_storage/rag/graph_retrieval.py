"""Graph-based neighborhood retrieval over NetworkX knowledge graphs."""

from __future__ import annotations

import logging
import re
from typing import Optional

import networkx as nx
from pydantic import BaseModel, Field

from knowledge.evidence.evidence_store import EvidenceStore
from knowledge.graph.graph_builder import KnowledgeGraphBuilder
from knowledge.graph.graph_store import GraphStore
from rag.retrieval import RetrievedEvidenceChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class GraphNodeContext(BaseModel):
    """Related knowledge graph node."""

    id: str
    node_type: str
    label: str
    description: str = ""
    document_id: str = ""


class GraphEdgeContext(BaseModel):
    """Typed relationship edge connecting graph nodes."""

    source: str
    source_label: str
    relationship_type: str
    target: str
    target_label: str
    description: str = ""


class GraphContext(BaseModel):
    """Subgraph concepts, relationships, and resolved original evidence passages."""

    nodes: list[GraphNodeContext] = Field(default_factory=list)
    edges: list[GraphEdgeContext] = Field(default_factory=list)
    evidence_chunks: list[RetrievedEvidenceChunk] = Field(default_factory=list)


class GraphRetriever:
    """Retrieves related concepts and evidence from NetworkX knowledge graphs."""

    def __init__(self, graph_store: GraphStore, evidence_store: EvidenceStore) -> None:
        self._graph_store = graph_store
        self._evidence_store = evidence_store

    def retrieve(
        self,
        question: str,
        document_set_id: str,
        seed_entity_ids: Optional[list[str]] = None,
        hops: int = 1,
        max_nodes: int = 15,
    ) -> GraphContext:
        """Traverse NetworkX graph around seed entities or lexical matches."""
        graph = self._graph_store.load(document_set_id)
        if graph.number_of_nodes() == 0:
            return GraphContext()

        seeds = [nid for nid in (seed_entity_ids or []) if nid in graph]
        if not seeds:
            seeds = self._lexical_seeds(graph, question, limit=5)
        if not seeds:
            return GraphContext()

        collected_nodes: dict[str, dict] = {}
        collected_edges: dict[tuple[str, str], dict] = {}

        for seed_id in seeds:
            neighborhood = KnowledgeGraphBuilder.query_neighbors(graph, seed_id, hops=hops)
            for node in neighborhood["nodes"]:
                if len(collected_nodes) >= max_nodes and node["id"] not in collected_nodes:
                    continue
                collected_nodes[node["id"]] = node
            for edge in neighborhood["edges"]:
                if edge["source"] in collected_nodes and edge["target"] in collected_nodes:
                    collected_edges[(edge["source"], edge["target"])] = edge

        nodes: list[GraphNodeContext] = []
        chunk_ids_to_resolve: list[str] = []

        for nid in sorted(collected_nodes):
            attrs = collected_nodes[nid]
            nodes.append(
                GraphNodeContext(
                    id=nid,
                    node_type=str(attrs.get("node_type", "concept")),
                    label=str(attrs.get("label", nid)),
                    description=str(attrs.get("description", "")),
                    document_id=str(attrs.get("document_id", "")),
                )
            )
            for ev in attrs.get("evidence_references", []):
                cid = ev.get("chunk_id")
                if cid:
                    chunk_ids_to_resolve.append(str(cid))

        edges: list[GraphEdgeContext] = []
        for (src, dst) in sorted(collected_edges):
            attrs = collected_edges[(src, dst)]
            src_label = str(collected_nodes.get(src, {}).get("label", src))
            dst_label = str(collected_nodes.get(dst, {}).get("label", dst))
            edges.append(
                GraphEdgeContext(
                    source=src,
                    source_label=src_label,
                    relationship_type=str(attrs.get("relationship_type", "RELATED_TO")),
                    target=dst,
                    target_label=dst_label,
                    description=str(attrs.get("description", "")),
                )
            )
            for ev in attrs.get("evidence_references", []):
                cid = ev.get("chunk_id")
                if cid:
                    chunk_ids_to_resolve.append(str(cid))

        resolved_records = self._evidence_store.get_many_by_chunk_ids(chunk_ids_to_resolve)
        evidence_chunks = [
            RetrievedEvidenceChunk(evidence=rec, score=0.5, matched_via="graph")
            for rec in resolved_records
        ]

        logger.info(
            "GraphRetriever collected %d nodes, %d edges, %d evidence chunks.",
            len(nodes),
            len(edges),
            len(evidence_chunks),
        )
        return GraphContext(nodes=nodes, edges=edges, evidence_chunks=evidence_chunks)

    @staticmethod
    def _lexical_seeds(graph: nx.DiGraph, question: str, limit: int = 5) -> list[str]:
        q_tokens = set(_TOKEN_RE.findall(question.lower()))
        if not q_tokens:
            return []
        scored: list[tuple[int, str]] = []
        for nid, attrs in graph.nodes(data=True):
            text = f"{attrs.get('label', '')} {attrs.get('description', '')}".lower()
            overlap = len(q_tokens & set(_TOKEN_RE.findall(text)))
            if overlap > 0:
                scored.append((overlap, str(nid)))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [nid for _, nid in scored[:limit]]

