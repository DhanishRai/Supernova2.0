"""Durable NetworkX graph persistence with optional MongoDB snapshot references."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Optional

import networkx as nx

from knowledge.mongo.models import GraphSnapshotRecord
from knowledge.mongo.repositories import GraphSnapshotRepository

logger = logging.getLogger(__name__)


class GraphStore:
    """Persists and reloads NetworkX DiGraphs with optional MongoDB snapshot metadata."""

    def __init__(
        self,
        storage_dir: Optional[str | Path] = None,
        snapshot_repo: Optional[GraphSnapshotRepository] = None,
    ) -> None:
        self._storage_dir: Path = Path(
            storage_dir if storage_dir is not None else os.getenv("GRAPH_STORAGE_DIR", "./data/graphs")
        )
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        self._snapshot_repo = snapshot_repo
        self._cache: dict[str, nx.DiGraph] = {}

    def save(self, document_set_id: str, graph: nx.DiGraph) -> GraphSnapshotRecord:
        """Persist a NetworkX graph to JSON and optionally record a MongoDB snapshot."""
        self._cache[document_set_id] = graph.copy()
        path = self._graph_path(document_set_id)
        data = nx.node_link_data(graph, edges="links")
        serialized = json.dumps(data, indent=2, sort_keys=True)
        path.write_text(serialized, encoding="utf-8")

        checksum = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        snapshot = GraphSnapshotRecord(
            snapshot_id=f"snap_{document_set_id}_{checksum[:12]}",
            document_set_id=document_set_id,
            storage_path=str(path),
            node_count=graph.number_of_nodes(),
            edge_count=graph.number_of_edges(),
            checksum=checksum,
        )
        if self._snapshot_repo is not None:
            self._snapshot_repo.save_snapshot(snapshot)

        logger.info(
            "Saved graph snapshot '%s' (%d nodes, %d edges) to %s.",
            snapshot.snapshot_id,
            snapshot.node_count,
            snapshot.edge_count,
            path,
        )
        return snapshot

    def load(self, document_set_id: str, bypass_cache: bool = False) -> nx.DiGraph:
        """Load a NetworkX DiGraph after startup/restart, returning empty DiGraph if absent."""
        if not bypass_cache and document_set_id in self._cache:
            return self._cache[document_set_id].copy()

        target_path = self._resolve_snapshot_path(document_set_id)
        if target_path.exists():
            raw = json.loads(target_path.read_text(encoding="utf-8"))
            graph = nx.node_link_graph(raw, directed=True, multigraph=False, edges="links")
            self._cache[document_set_id] = graph
            return graph.copy()

        return nx.DiGraph(document_set_id=document_set_id)

    def exists(self, document_set_id: str) -> bool:
        """Check whether a graph snapshot exists on disk or in cache."""
        if document_set_id in self._cache:
            return True
        return self._resolve_snapshot_path(document_set_id).exists()

    def _resolve_snapshot_path(self, document_set_id: str) -> Path:
        if self._snapshot_repo is not None:
            latest = self._snapshot_repo.get_latest_for_document_set(document_set_id)
            if latest is not None and Path(latest.storage_path).exists():
                return Path(latest.storage_path)
        return self._graph_path(document_set_id)

    def _graph_path(self, document_set_id: str) -> Path:
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in document_set_id)
        return self._storage_dir / f"{safe_id}.json"

