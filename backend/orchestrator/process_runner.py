"""Bounded, spawn-safe process supervision for synchronous workflow work."""

from __future__ import annotations

import json
import multiprocessing
import pickle
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

WorkerStatus = Literal[
    "completed",
    "worker_error",
    "serialization_error",
    "timed_out",
    "worker_crashed",
    "worker_start_error",
    "worker_termination_error",
]


@dataclass(frozen=True)
class WorkerOutcome:
    status: WorkerStatus
    value: Any = None
    error_type: str | None = None
    error_message: str | None = None
    exitcode: int | None = None
    worker_pid: int | None = None
    worker_reaped: bool = True


def _safe_message(exc: BaseException) -> str:
    message = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED]", str(exc))
    message = re.sub(r"(?i)(api[_ -]?key\s*[:=]\s*)\S+", r"\1[REDACTED]", message)
    return " ".join(message.split())[:500] or "Worker failed without an error message."


def _send_envelope(connection, envelope: dict[str, Any]) -> None:
    try:
        encoded = json.dumps(envelope, allow_nan=False, separators=(",", ":"))
    except Exception as exc:
        encoded = json.dumps(
            {
                "status": "serialization_error",
                "error_type": type(exc).__name__,
                "error_message": _safe_message(exc),
            },
            separators=(",", ":"),
        )
    connection.send_bytes(encoded.encode("utf-8"))


def _worker_entry(connection, target: Callable[[dict[str, Any]], Any], payload: dict[str, Any]) -> None:
    try:
        try:
            value = target(payload)
        except BaseException as exc:
            _send_envelope(
                connection,
                {
                    "status": "worker_error",
                    "error_type": type(exc).__name__,
                    "error_message": _safe_message(exc),
                },
            )
            return
        _send_envelope(connection, {"status": "completed", "value": value})
    finally:
        connection.close()


def _terminate_and_reap(process, grace_seconds: float) -> bool:
    """Stop a worker and confirm it has exited before returning to the caller."""
    if not process.is_alive():
        process.join()
        return True

    process.terminate()
    process.join(timeout=grace_seconds)
    if process.is_alive():
        process.kill()
        process.join(timeout=grace_seconds)
    return not process.is_alive()


def _join_or_terminate(process, grace_seconds: float) -> bool:
    """Let a completed worker exit normally, then enforce cleanup if it hangs."""
    process.join(timeout=grace_seconds)
    if process.is_alive():
        return _terminate_and_reap(process, grace_seconds)
    return True


def run_isolated_worker(
    target: Callable[[dict[str, Any]], Any],
    payload: dict[str, Any],
    *,
    timeout_seconds: float,
    termination_grace_seconds: float = 1.0,
    poll_interval_seconds: float = 0.05,
) -> WorkerOutcome:
    """Run an importable target under Windows ``spawn`` with a hard deadline.

    Only JSON-serializable payloads cross into the worker. Results and structured
    errors cross back as JSON bytes. A timeout always terminates and reaps the
    child before this function returns.
    """
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be > 0.")
    if termination_grace_seconds < 0:
        raise ValueError("termination_grace_seconds must be >= 0.")
    if poll_interval_seconds <= 0:
        raise ValueError("poll_interval_seconds must be > 0.")

    try:
        json.dumps(payload, allow_nan=False)
        pickle.dumps(target)
    except Exception as exc:
        return WorkerOutcome(
            status="serialization_error",
            error_type=type(exc).__name__,
            error_message=_safe_message(exc),
        )

    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_worker_entry, args=(sender, target, payload), daemon=False)
    try:
        process.start()
    except Exception as exc:
        receiver.close()
        sender.close()
        return WorkerOutcome(
            status="worker_start_error",
            error_type=type(exc).__name__,
            error_message=_safe_message(exc),
        )
    sender.close()
    worker_pid = process.pid
    deadline = time.monotonic() + timeout_seconds

    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                reaped = _terminate_and_reap(process, termination_grace_seconds)
                return WorkerOutcome(
                    status="timed_out" if reaped else "worker_termination_error",
                    error_type="TimeoutError" if reaped else "WorkerTerminationError",
                    error_message=(
                        f"Worker exceeded {timeout_seconds:.2f}s and was terminated."
                        if reaped
                        else "Worker could not be reaped after terminate and kill."
                    ),
                    exitcode=process.exitcode,
                    worker_pid=worker_pid,
                    worker_reaped=reaped,
                )

            if receiver.poll(min(poll_interval_seconds, remaining)):
                try:
                    envelope = json.loads(receiver.recv_bytes().decode("utf-8"))
                except EOFError:
                    reaped = _terminate_and_reap(process, termination_grace_seconds)
                    return WorkerOutcome(
                        status="worker_crashed" if reaped else "worker_termination_error",
                        error_type="WorkerCrashedError" if reaped else "WorkerTerminationError",
                        error_message=(
                            f"Worker exited without a result (exit code {process.exitcode})."
                            if reaped
                            else "Worker closed its result channel and could not be reaped."
                        ),
                        exitcode=process.exitcode,
                        worker_pid=worker_pid,
                        worker_reaped=reaped,
                    )
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    reaped = _terminate_and_reap(process, termination_grace_seconds)
                    return WorkerOutcome(
                        status="serialization_error" if reaped else "worker_termination_error",
                        error_type=type(exc).__name__ if reaped else "WorkerTerminationError",
                        error_message=_safe_message(exc) if reaped else "Worker result could not be decoded and the child could not be reaped.",
                        exitcode=process.exitcode,
                        worker_pid=worker_pid,
                        worker_reaped=reaped,
                    )

                reaped = _join_or_terminate(process, termination_grace_seconds)
                if not reaped:
                    return WorkerOutcome(
                        status="worker_termination_error",
                        error_type="WorkerTerminationError",
                        error_message="Worker sent a result but could not be reaped.",
                        exitcode=process.exitcode,
                        worker_pid=worker_pid,
                        worker_reaped=False,
                    )
                if process.exitcode not in (0, None):
                    return WorkerOutcome(
                        status="worker_crashed",
                        error_type="WorkerCrashedError",
                        error_message=f"Worker exited with code {process.exitcode} after sending a result.",
                        exitcode=process.exitcode,
                        worker_pid=worker_pid,
                    )
                status = envelope.get("status")
                if status not in ("completed", "worker_error", "serialization_error"):
                    return WorkerOutcome(
                        status="serialization_error",
                        error_type="InvalidWorkerEnvelopeError",
                        error_message="Worker returned an invalid result envelope.",
                        exitcode=process.exitcode,
                        worker_pid=worker_pid,
                    )
                return WorkerOutcome(
                    status=status,
                    value=envelope.get("value"),
                    error_type=envelope.get("error_type"),
                    error_message=envelope.get("error_message"),
                    exitcode=process.exitcode,
                    worker_pid=worker_pid,
                )

            if not process.is_alive():
                process.join()
                if receiver.poll():
                    continue
                return WorkerOutcome(
                    status="worker_crashed",
                    error_type="WorkerCrashedError",
                    error_message=f"Worker exited without a result (exit code {process.exitcode}).",
                    exitcode=process.exitcode,
                    worker_pid=worker_pid,
                )
    finally:
        receiver.close()
        if process.is_alive():
            _terminate_and_reap(process, termination_grace_seconds)
        if not process.is_alive():
            process.close()
