"""Pure-Python in-memory MongoDB adapter interchangeable with PyMongo Database."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Iterator, Optional


@dataclass
class MockUpdateResult:
    """Mimics pymongo.results.UpdateResult."""

    matched_count: int
    modified_count: int
    upserted_id: Optional[str] = None


@dataclass
class MockDeleteResult:
    """Mimics pymongo.results.DeleteResult."""

    deleted_count: int


class MockCursor:
    """Mimics pymongo.cursor.Cursor with sort, limit, and iteration."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs

    def sort(self, key: str, direction: int = 1) -> "MockCursor":
        reverse = direction < 0
        self._docs.sort(key=lambda d: str(d.get(key, "")), reverse=reverse)
        return self

    def limit(self, count: int) -> "MockCursor":
        self._docs = self._docs[:count]
        return self

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._docs)


class MockMongoCollection:
    """In-memory collection supporting the PyMongo subset used by repositories."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._docs: list[dict[str, Any]] = []

    def find_one(
        self,
        filter_dict: dict[str, Any],
        projection: Optional[dict[str, int]] = None,
        sort: Optional[list[tuple[str, int]]] = None,
    ) -> Optional[dict[str, Any]]:
        matches = [d for d in self._docs if self._matches(d, filter_dict)]
        if not matches:
            return None
        if sort:
            for field, direction in reversed(sort):
                matches.sort(key=lambda d: str(d.get(field, "")), reverse=direction < 0)
        return self._project(matches[0], projection)

    def find(
        self,
        filter_dict: Optional[dict[str, Any]] = None,
        projection: Optional[dict[str, int]] = None,
    ) -> MockCursor:
        filt = filter_dict or {}
        matches = [self._project(d, projection) for d in self._docs if self._matches(d, filt)]
        return MockCursor(matches)

    def update_one(
        self,
        filter_dict: dict[str, Any],
        update_doc: dict[str, Any],
        upsert: bool = False,
    ) -> MockUpdateResult:
        updates = copy.deepcopy(update_doc.get("$set", update_doc))
        for idx, doc in enumerate(self._docs):
            if self._matches(doc, filter_dict):
                self._docs[idx] = {**doc, **updates}
                return MockUpdateResult(matched_count=1, modified_count=1)

        if upsert:
            new_doc = {**copy.deepcopy(filter_dict), **updates}
            new_doc.setdefault("_id", f"mock_{len(self._docs) + 1}")
            self._docs.append(new_doc)
            return MockUpdateResult(matched_count=0, modified_count=0, upserted_id=str(new_doc["_id"]))
        return MockUpdateResult(matched_count=0, modified_count=0)

    def insert_one(self, document: dict[str, Any]) -> str:
        doc = copy.deepcopy(document)
        doc.setdefault("_id", f"mock_{len(self._docs) + 1}")
        self._docs.append(doc)
        return str(doc["_id"])

    def delete_many(self, filter_dict: dict[str, Any]) -> MockDeleteResult:
        before = len(self._docs)
        self._docs = [d for d in self._docs if not self._matches(d, filter_dict)]
        return MockDeleteResult(deleted_count=before - len(self._docs))

    @staticmethod
    def _matches(doc: dict[str, Any], filter_dict: dict[str, Any]) -> bool:
        return all(doc.get(k) == v for k, v in filter_dict.items())

    @staticmethod
    def _project(doc: dict[str, Any], projection: Optional[dict[str, int]]) -> dict[str, Any]:
        copied = copy.deepcopy(doc)
        if projection and projection.get("_id") == 0:
            copied.pop("_id", None)
        return copied


class MockMongoDatabase:
    """In-memory MongoDB database adapter interchangeable with pymongo.database.Database."""

    def __init__(self, name: str = "mock_knowledge_rag") -> None:
        self.name = name
        self._collections: dict[str, MockMongoCollection] = {}

    def __getitem__(self, collection_name: str) -> MockMongoCollection:
        if collection_name not in self._collections:
            self._collections[collection_name] = MockMongoCollection(collection_name)
        return self._collections[collection_name]

