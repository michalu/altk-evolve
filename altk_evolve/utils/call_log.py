"""Per-call audit log of what goes into and comes out of guideline generation.

Set ``EVOLVE_CALL_LOG_DIR`` and every trajectory that is processed gets its own folder::

    <EVOLVE_CALL_LOG_DIR>/<UTC timestamp>_<trace id>_<operation id>/
        00_input_trajectory.json     the trajectory handed to processing (messages, tools, outcome, metadata)
        01_prompt_<purpose>.txt      each prompt sent to the LLM, in the order sent (readable, role by role)
        01_response_<purpose>.txt    the model's raw text for that prompt, before any parsing or repair
        02_prompt_<purpose>.txt      ... segmentation, guideline generation, conflict resolution, etc.
        99_generated.json            the entities (guidelines) that came out, plus processor diagnostics

The folder is meant to be read by a person or pasted whole into another LLM to judge the output.
Prompts are logged after any ``llm_pre_call`` hook has run, so they are exactly what left the process.
A response file carries the number of the prompt it answers. When a call is retried, each attempt's
text is appended to the same file under a divider, so a malformed first reply is not lost.

Unset, every function here is a no-op. Nothing here may fail the production path, so every write
is guarded and a failure is only logged.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import re
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)

ENV_VAR = "EVOLVE_CALL_LOG_DIR"

_current: contextvars.ContextVar["_CallLog | None"] = contextvars.ContextVar("evolve_call_log", default=None)


def _root() -> Path | None:
    value = os.getenv(ENV_VAR, "").strip()
    return Path(value).expanduser() if value else None


def _slug(value: object, limit: int = 40) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-")[:limit] or "none"


class _CallLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._count = 0
        self._last: tuple[int, str] | None = None
        self._written: set[str] = set()
        self._lock = threading.Lock()

    def next_index(self, purpose: str) -> int:
        with self._lock:
            self._count += 1
            self._last = (self._count, purpose)
            return self._count

    def write_response(self, text: str) -> None:
        """Attach a raw reply to the most recent prompt; later attempts are appended."""
        with self._lock:
            if self._last is None:
                return
            index, purpose = self._last
            name = f"{index:02d}_response_{_slug(purpose)}.txt"
            first = name not in self._written
            self._written.add(name)
        try:
            with (self.path / name).open("a", encoding="utf-8") as handle:
                handle.write(text if first else f"\n\n===== next attempt =====\n{text}")
        except Exception:
            logger.warning("Could not write call log file %s", self.path / name, exc_info=True)

    def write_json(self, name: str, data: Any) -> None:
        try:
            (self.path / name).write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        except Exception:
            logger.warning("Could not write call log file %s", self.path / name, exc_info=True)

    def write_text(self, name: str, text: str) -> None:
        try:
            (self.path / name).write_text(text, encoding="utf-8")
        except Exception:
            logger.warning("Could not write call log file %s", self.path / name, exc_info=True)

    def result(self, result: Any) -> None:
        """Record the entities a processing run generated, without the bulky per-entity manifest."""
        try:
            entities = []
            for entity in result.entities:
                metadata = {k: v for k, v in (entity.metadata or {}).items() if k != "processing"}
                entities.append({"type": entity.type, "content": entity.content, "metadata": metadata})
            self.write_json(
                "99_generated.json",
                {
                    "operation_id": result.operation_id,
                    "entity_count": len(entities),
                    "entities": entities,
                    "diagnostics": result.diagnostics,
                    "skipped_processors": result.skipped_processors,
                },
            )
        except Exception:
            logger.warning("Could not record generated entities in the call log", exc_info=True)


class _NullLog:
    def result(self, result: Any) -> None:
        pass


@contextmanager
def call(trajectory: Any, operation_id: str) -> Iterator[_CallLog | _NullLog]:
    """Open a log folder for one processing run; prompts logged inside it land there."""
    root = _root()
    log: _CallLog | None = None
    if root is not None:
        try:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            trace = _slug(getattr(trajectory, "trace_id", None) or "no-trace", 36)
            path = root / f"{stamp}_{trace}_{_slug(operation_id, 8)}"
            path.mkdir(parents=True, exist_ok=True)
            log = _CallLog(path)
            log.write_json("00_input_trajectory.json", trajectory.model_dump(mode="json"))
        except Exception:
            logger.warning("Could not open call log under %s", root, exc_info=True)
            log = None
    token = _current.set(log)
    try:
        yield log if log is not None else _NullLog()
    finally:
        _current.reset(token)


@contextmanager
def resume(log: _CallLog | _NullLog | None) -> Iterator[None]:
    """Re-enter a run's log, e.g. for the persist step that follows generation and resolves conflicts."""
    token = _current.set(log if isinstance(log, _CallLog) else None)
    try:
        yield
    finally:
        _current.reset(token)


def log_prompt(purpose: str, model: str | None, messages: list[dict]) -> None:
    """Record one prompt about to be sent to an LLM; no-op outside a logged processing run."""
    log = _current.get()
    if log is None:
        return
    try:
        parts = [f"purpose: {purpose}", f"model: {model}", ""]
        for message in messages:
            content = message.get("content")
            if not isinstance(content, str):
                content = json.dumps(content, indent=2, ensure_ascii=False, default=str)
            parts.append(f"===== {message.get('role', '?')} =====")
            parts.append(content)
            parts.append("")
        log.write_text(f"{log.next_index(purpose):02d}_prompt_{_slug(purpose)}.txt", "\n".join(parts))
    except Exception:
        logger.warning("Could not record prompt in the call log", exc_info=True)


def log_response(raw: object) -> None:
    """Record the model's raw reply to the last prompt; no-op outside a logged processing run.

    Call it with the text exactly as the model returned it, before ``clean_llm_response`` or parsing,
    so repairs and rejections can be told apart from what the model actually wrote.
    """
    log = _current.get()
    if log is None:
        return
    try:
        log.write_response("" if raw is None else str(raw))
    except Exception:
        logger.warning("Could not record response in the call log", exc_info=True)
