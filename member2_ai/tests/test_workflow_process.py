"""Offline tests for bounded, Windows-spawn-compatible worker supervision."""

from __future__ import annotations

import os
import time

from member2_ai.orchestrator.process_runner import run_isolated_worker
from member2_ai.orchestrator.state import ProcessingStatus, WorkflowResult


def _echo(payload):
    return {"received": payload, "answer": 42}


def _sleep_forever(payload):
    time.sleep(30)
    return {"unexpected": True}


def _crash(payload):
    os._exit(17)


def _raise_error(payload):
    raise RuntimeError("controlled worker failure")


def _unserializable_result(payload):
    return {"bad": {1, 2, 3}}


def _workflow_result(payload):
    return WorkflowResult(
        document_ids=["doc-1"],
        processing_status=ProcessingStatus.COMPLETED,
        node_statuses={
            "extraction": "completed",
            "synthesis": "completed",
            "knowledge_graph": "completed",
            "gap_analysis": "completed",
            "consolidation": "completed",
        },
    ).model_dump(mode="json")


def test_worker_success_round_trips_json_payload_and_result():
    outcome = run_isolated_worker(
        _echo,
        {"chunks": [{"document_id": "doc-1", "chunk_id": "c1", "page": 1, "text": "offline"}]},
        timeout_seconds=5,
    )

    assert outcome.status == "completed"
    assert outcome.value["answer"] == 42
    assert outcome.value["received"]["chunks"][0]["chunk_id"] == "c1"
    assert outcome.worker_reaped


def test_worker_serializes_workflow_result_schema():
    outcome = run_isolated_worker(_workflow_result, {}, timeout_seconds=5)

    assert outcome.status == "completed"
    result = WorkflowResult.model_validate(outcome.value)
    assert result.processing_status == ProcessingStatus.COMPLETED
    assert result.node_statuses["consolidation"] == "completed"
    assert outcome.worker_reaped


def test_worker_timeout_terminates_and_reaps_child():
    outcome = run_isolated_worker(_sleep_forever, {}, timeout_seconds=0.5, termination_grace_seconds=0.5)

    assert outcome.status == "timed_out"
    assert outcome.error_type == "TimeoutError"
    assert outcome.worker_pid is not None
    assert outcome.worker_reaped


def test_worker_crash_is_reported_without_hanging():
    outcome = run_isolated_worker(_crash, {}, timeout_seconds=5)

    assert outcome.status == "worker_crashed"
    assert outcome.exitcode == 17
    assert outcome.worker_reaped


def test_worker_exception_returns_structured_error():
    outcome = run_isolated_worker(_raise_error, {}, timeout_seconds=5)

    assert outcome.status == "worker_error"
    assert outcome.error_type == "RuntimeError"
    assert outcome.error_message == "controlled worker failure"
    assert outcome.worker_reaped


def test_worker_result_serialization_failure_is_structured():
    outcome = run_isolated_worker(_unserializable_result, {}, timeout_seconds=5)

    assert outcome.status == "serialization_error"
    assert outcome.error_type == "TypeError"
    assert outcome.worker_reaped


def test_non_json_input_is_rejected_before_starting_worker():
    outcome = run_isolated_worker(_echo, {"bad": object()}, timeout_seconds=5)

    assert outcome.status == "serialization_error"
    assert outcome.worker_pid is None
    assert outcome.worker_reaped
