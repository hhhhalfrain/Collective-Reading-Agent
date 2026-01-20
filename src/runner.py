# -*- coding: utf-8 -*-
# runner.py

from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import httpx
from openai import OpenAI


# ============================================================
# I/O helpers
# ============================================================

def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ============================================================
# Robust JSON parsing and scoring utilities
# ============================================================

def extract_json_object(text: str) -> Dict[str, Any]:
    """
    Robust JSON object extraction from model output.

    Strategy:
    1) Try to parse the full string.
    2) Fallback: locate the first '{' and parse from there.
    """
    text = (text or "").strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    m = re.search(r"\{.*", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"Failed to extract JSON object from text: {text[:200]}...")
    return json.loads(m.group(0))


def clamp_score(x: float, lo: float = 1.0, hi: float = 5.0) -> float:
    return max(lo, min(hi, x))


def clamp_int_score(x: Any, lo: int = 1, hi: int = 5) -> int:
    """
    Clamp arbitrary input to an integer score in [lo, hi].

    Conversion:
    - Cast to float, clamp, then round to nearest integer.
    """
    try:
        v = float(x)
    except Exception:
        v = 3.0
    v = max(float(lo), min(float(hi), v))
    return int(round(v))


def round_score(x: Any, decimals: int) -> float:
    """Robust rounding for scores; falls back to 3.0 on failure."""
    try:
        v = float(x)
    except Exception:
        v = 3.0
    return float(round(v, int(decimals)))


def clamp_round_score(x: Any, decimals: int, lo: float = 1.0, hi: float = 5.0) -> float:
    """
    Clamp then round.

    Used for discussion rounds where scores may move in small increments.
    """
    try:
        v = float(x)
    except Exception:
        v = 3.0
    v = clamp_score(v, lo=lo, hi=hi)
    return float(round(v, int(decimals)))


def _short_uid(uid: str, n: int = 8) -> str:
    return (uid or "")[:n]


def _truncate(s: str, n: int = 260) -> str:
    s = str(s or "")
    return s if len(s) <= n else (s[:n] + " ...")


# ============================================================
# Progress tracking
# ============================================================

class ProgressTracker:
    """
    Stage-level progress tracker.

    Maintains total and completed task counts per stage, enabling
    basic progress reporting for long-running multi-stage pipelines.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._totals: Dict[str, int] = {}
        self._done: Dict[str, int] = {}

    def set_total(self, stage: str, total: int) -> None:
        with self._lock:
            self._totals[stage] = int(total)
            self._done.setdefault(stage, 0)

    def tick(self, stage: str) -> Tuple[int, int, int]:
        """
        Increment the completed counter for a stage.

        Returns:
            (done, total, remaining)
        """
        with self._lock:
            self._done[stage] = self._done.get(stage, 0) + 1
            total = self._totals.get(stage, 0)
            done = self._done[stage]
            rem = max(0, total - done)
            return done, total, rem

    def snapshot(self, stage: str) -> Tuple[int, int, int]:
        """Return (done, total, remaining) without modifying counts."""
        with self._lock:
            total = self._totals.get(stage, 0)
            done = self._done.get(stage, 0)
            rem = max(0, total - done)
            return done, total, rem


# ============================================================
# JSONL trace writer
# ============================================================

class JSONLTraceWriter:
    """
    Thread-safe JSONL writer for complete trace logging.
    Each call appends one JSON record to the file.
    """

    def __init__(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._f = open(path, "a", encoding="utf-8")

    def write(self, record: Dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


def log_llm_summary_console(
    logger: logging.Logger,
    tracker: Optional[ProgressTracker],
    trace: Dict[str, Any],
    elapsed_s: float,
    user_len: int,
    assistant_len: int,
    parsed_json: Optional[Dict[str, Any]],
    success: bool,
    error_msg: Optional[str] = None,
    error_type: Optional[str] = None,
    error_status_code: Optional[int] = None,
) -> None:
    """
    Compact console summary for a single LLM call.

    Logs:
    - book / agent / method / stage / chapter
    - stage progress (if available)
    - runtime and in/out token proxies (char length)
    - top-level JSON keys and error metadata (if any)
    """
    book = trace.get("book")
    agent = _short_uid(str(trace.get("agent", "")))
    method = trace.get("method")
    stage = trace.get("stage")
    chapter = trace.get("chapter")

    done = total = rem = None
    if tracker and stage:
        d, t, r = tracker.snapshot(stage)
        done, total, rem = d, t, r

    keys = list(parsed_json.keys())[:8] if isinstance(parsed_json, dict) else []
    ok = "OK" if success else "ERR"

    err_part = ""
    if not success:
        pieces = []
        if error_status_code is not None:
            pieces.append(f"status={error_status_code}")
        if error_type:
            pieces.append(str(error_type))
        if error_msg:
            pieces.append(_truncate(error_msg))
        if pieces:
            err_part = " | err=" + " | ".join(pieces)

    logger.info(
        "[%s] book=%s | agent=%s | method=%s | stage=%s | ch=%s | "
        "stage_progress=%s/%s (rem %s) | %.2fs | in_chars=%d out_chars=%d | parsed_keys=%s%s",
        ok,
        book,
        agent,
        method,
        stage,
        str(chapter),
        str(done) if done is not None else "-",
        str(total) if total is not None else "-",
        str(rem) if rem is not None else "-",
        elapsed_s,
        user_len,
        assistant_len,
        keys,
        err_part,
    )


# ============================================================
# Adaptive concurrency controller
# ============================================================

class AdaptiveConcurrencyController:
    """
    Sliding-window adaptive concurrency controller.

    Maintains a window of recent calls (success flag + latency)
    and updates a suggested concurrency level:

    - If avg latency > high_latency_s or error_rate >= error_rate_high:
        concurrency is halved (but not below min_workers).
    - If avg latency < low_latency_s and window has zero errors:
        concurrency is increased by 1 (but not above max_workers).

    The controller is stateful: it tracks a "current" concurrency level
    which evolves over time rather than resetting at each query.
    """

    def __init__(
        self,
        min_workers: int = 1,
        max_workers: int = 8,
        window_size: int = 10,
        high_latency_s: float = 100.0,
        low_latency_s: float = 60.0,
        error_rate_high: float = 0.1,
    ) -> None:
        self.min_workers = max(1, int(min_workers))
        self.max_workers = max(self.min_workers, int(max_workers))

        self.window_size = max(1, int(window_size))
        self.high_latency_s = float(high_latency_s)
        self.low_latency_s = float(low_latency_s)
        self.error_rate_high = float(error_rate_high)

        self._lock = threading.Lock()
        self._recent = deque(maxlen=self.window_size)  # items: (success: bool, elapsed_s: float)
        self._current_workers: Optional[int] = None

    def reset(self) -> None:
        """Clear the sliding window and reset internal state."""
        with self._lock:
            self._recent.clear()
            self._current_workers = None

    def register_call(self, success: bool, elapsed_s: float) -> None:
        """Record a single call outcome."""
        with self._lock:
            self._recent.append((bool(success), float(elapsed_s)))

    def window_stats(self) -> Tuple[int, float, float, int]:
        """
        Returns:
            n (int): window size
            avg_latency (float)
            error_rate (float)
            error_count (int)
        """
        with self._lock:
            n = len(self._recent)
            if n == 0:
                return 0, 0.0, 0.0, 0
            total_lat = 0.0
            err = 0
            for ok, dt in self._recent:
                total_lat += float(dt)
                if not ok:
                    err += 1
            avg = total_lat / n
            err_rate = err / n
            return n, avg, err_rate, err

    def suggest_workers(self, default_workers: int) -> int:
        """
        Suggest an updated concurrency level based on recent statistics.

        Args:
            default_workers: baseline concurrency before adaptation.

        Returns:
            int: suggested concurrency in [min_workers, max_workers].
        """
        default_workers = int(default_workers)
        if default_workers <= 0:
            default_workers = self.min_workers

        with self._lock:
            if self._current_workers is None:
                self._current_workers = max(self.min_workers, min(default_workers, self.max_workers))
            else:
                self._current_workers = max(
                    self.min_workers,
                    min(self._current_workers, self.max_workers),
                )

            n = len(self._recent)
            if n == 0:
                return self._current_workers

            total_lat = 0.0
            err = 0
            for ok, dt in self._recent:
                total_lat += float(dt)
                if not ok:
                    err += 1

            avg_lat = total_lat / n
            err_rate = err / n

            if (avg_lat > self.high_latency_s) or (err_rate >= self.error_rate_high):
                halved = self._current_workers // 2
                if halved <= 0:
                    halved = 1
                self._current_workers = max(self.min_workers, halved)
            elif (avg_lat < self.low_latency_s) and (err == 0):
                self._current_workers = min(self.max_workers, self._current_workers + 1)

            self._current_workers = max(self.min_workers, min(self._current_workers, self.max_workers))
            return self._current_workers


# ============================================================
# Thread-local LLM client with logging and retry
# ============================================================

class ThreadLocalLLM:
    """
    Thread-local OpenAI-compatible client with:

    - Lazy per-thread client creation.
    - Console summary logging and JSONL trace logging.
    - Network-aware retry with exponential backoff and jitter.
    - Optional adaptive concurrency monitoring.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_sec: int,
        logger: logging.Logger,
        retry_max_attempts: int = 6,
        retry_base_sleep_sec: float = 1.0,
        retry_max_sleep_sec: float = 30.0,
        retry_jitter: float = 0.2,
        retry_status_codes: Optional[List[int]] = None,
        fail_fast: bool = True,
        monitor: Optional[AdaptiveConcurrencyController] = None,
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout_sec = timeout_sec
        self.logger = logger
        self.local = threading.local()

        # Per-book context
        self.tracker: Optional[ProgressTracker] = None
        self.writer: Optional[JSONLTraceWriter] = None

        # Retry configuration
        self.retry_max_attempts = max(1, int(retry_max_attempts))
        self.retry_base_sleep_sec = float(retry_base_sleep_sec)
        self.retry_max_sleep_sec = float(retry_max_sleep_sec)
        self.retry_jitter = float(retry_jitter)
        self.retry_status_codes = retry_status_codes or [
            408, 409, 425, 429, 500, 502, 503, 504, 522, 524
        ]
        self.fail_fast = bool(fail_fast)

        # Optional adaptive concurrency monitor
        self.monitor = monitor

    def set_run_context(self, tracker: ProgressTracker, writer: JSONLTraceWriter) -> None:
        self.tracker = tracker
        self.writer = writer

    def _get_client(self) -> OpenAI:
        """Get or create the thread-local OpenAI-compatible client."""
        if not hasattr(self.local, "client"):
            http = httpx.Client(timeout=httpx.Timeout(self.timeout_sec), trust_env=True)
            self.local.http = http
            self.local.client = OpenAI(base_url=self.base_url, api_key=self.api_key, http_client=http)
        return self.local.client

    @staticmethod
    def _get_status_code(err: Exception) -> Optional[int]:
        sc = getattr(err, "status_code", None)
        if isinstance(sc, int):
            return sc
        resp = getattr(err, "response", None)
        sc2 = getattr(resp, "status_code", None)
        if isinstance(sc2, int):
            return sc2
        return None

    def _should_retry(self, err: Exception) -> bool:
        """Heuristic for whether an error is transient and should be retried."""
        if isinstance(
            err,
            (
                httpx.TimeoutException,
                httpx.NetworkError,
                httpx.TransportError,
                httpx.ReadError,
                httpx.ConnectError,
            ),
        ):
            return True

        sc = self._get_status_code(err)
        if sc is not None:
            return sc in set(self.retry_status_codes)

        msg = (str(err) or "").lower()
        transient_keywords = [
            "timed out",
            "timeout",
            "connection reset",
            "connection aborted",
            "temporary failure",
            "remote protocol",
            "server disconnected",
            "read error",
            "connect error",
            "tls",
        ]
        return any(k in msg for k in transient_keywords)

    def _sleep_backoff(self, attempt_index: int) -> float:
        base = self.retry_base_sleep_sec * (2 ** attempt_index)
        base = min(base, self.retry_max_sleep_sec)
        if self.retry_jitter > 0:
            base *= (1.0 + random.uniform(-self.retry_jitter, self.retry_jitter))
        return max(0.0, base)

    def chat_json(
        self,
        system: str,
        user: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
        trace: Dict[str, Any],
        retries: int = 2,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """
        Call the chat completion API and parse the response as JSON.

        Returns:
            (assistant_raw_text, parsed_json_or_none)

        Retry policy:
        - Up to self.retry_max_attempts attempts.
        - Exponential backoff for network errors and selected HTTP codes.
        - All attempts (success or failure) are recorded in JSONL.
        """
        assistant_raw: Optional[str] = None
        parsed: Optional[Dict[str, Any]] = None
        last_err: Optional[Exception] = None

        max_attempts = self.retry_max_attempts

        for attempt in range(max_attempts):
            t0 = time.perf_counter()
            try:
                client = self._get_client()
                resp = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                )
                assistant_raw = resp.choices[0].message.content
                dt = time.perf_counter() - t0

                try:
                    parsed = extract_json_object(assistant_raw)
                except Exception:
                    parsed = None

                if self.monitor is not None:
                    self.monitor.register_call(True, dt)

                stage = trace.get("stage")
                if self.tracker and stage:
                    self.tracker.tick(stage)

                log_llm_summary_console(
                    logger=self.logger,
                    tracker=self.tracker,
                    trace=trace,
                    elapsed_s=dt,
                    user_len=len(user),
                    assistant_len=len(assistant_raw or ""),
                    parsed_json=parsed,
                    success=True,
                )

                if self.writer:
                    self.writer.write(
                        {
                            "trace": trace,
                            "elapsed_s": round(dt, 6),
                            "attempt": attempt + 1,
                            "max_attempts": max_attempts,
                            "system": system,
                            "user": user,
                            "assistant_raw": assistant_raw,
                            "assistant_parsed": parsed,
                        }
                    )

                return assistant_raw, parsed

            except Exception as e:
                dt = time.perf_counter() - t0
                last_err = e
                is_last = attempt == max_attempts - 1

                if self.monitor is not None:
                    self.monitor.register_call(False, dt)

                if self.writer:
                    self.writer.write(
                        {
                            "trace": trace,
                            "elapsed_s": round(dt, 6),
                            "attempt": attempt + 1,
                            "max_attempts": max_attempts,
                            "error": str(e),
                            "error_type": type(e).__name__,
                            "error_status_code": self._get_status_code(e),
                            "traceback": traceback.format_exc(),
                            "system": system,
                            "user": user,
                            "assistant_raw": assistant_raw,
                            "assistant_parsed": parsed,
                        }
                    )

                log_llm_summary_console(
                    logger=self.logger,
                    tracker=self.tracker,
                    trace=trace,
                    elapsed_s=dt,
                    user_len=len(user),
                    assistant_len=len(assistant_raw or ""),
                    parsed_json=parsed,
                    success=False,
                    error_msg=str(e),
                    error_type=type(e).__name__,
                    error_status_code=self._get_status_code(e),
                )

                if is_last:
                    stage = trace.get("stage")
                    if self.tracker and stage:
                        self.tracker.tick(stage)

                    if self.fail_fast:
                        raise RuntimeError(
                            f"LLM call failed after {attempt + 1}/{max_attempts} attempts: {e}"
                        ) from e
                    return "", None

                if not self._should_retry(e):
                    if self.fail_fast:
                        raise RuntimeError(f"Non-retriable LLM error: {e}") from e
                    return "", None

                sleep_s = self._sleep_backoff(attempt)
                time.sleep(sleep_s)

        if self.fail_fast and last_err:
            raise RuntimeError(f"LLM call failed: {last_err}") from last_err
        return "", None

    @property
    def logger(self) -> logging.Logger:
        return self._logger

    @logger.setter
    def logger(self, value: logging.Logger) -> None:
        self._logger = value


# ============================================================
# Prompt construction
# ============================================================

def sys_json_only() -> str:
    return (
        "You are a strict JSON generator. "
        "Return ONLY a valid JSON object and nothing else. "
        "No markdown. No explanations. No extra text."
    )


def _persona_block(persona_text: Optional[str]) -> str:
    if not persona_text:
        return ""
    return "".join(
        [
            "READER PERSONA (this is YOU — stay in-character):\n",
            f"{persona_text}\n\n",
            "Persona grounding (MANDATORY):\n",
            "- Treat the persona as your identity + taste filter.\n",
            "- Speak with this persona's voice (not generic/academic).\n\n",
        ]
    )


def _discussion_block(discussion_tail: List[str]) -> str:
    disc = "\n".join([f"- {m}" for m in discussion_tail]) if discussion_tail else "(none)"
    return "".join(
        [
            "GROUP CHAT LOG (latest messages):\n",
            f"{disc}\n\n",
            "Discussion rules (MANDATORY):\n",
            "- Read the chat log and react to specific points (paraphrase).\n",
            "- Keep the chat clean: respectful, no personal attacks, no slurs, no spam.\n\n",
        ]
    )


def _counterpoint_block() -> str:
    return "".join(
        [
            "Dissent & counterpoint rules (MANDATORY when the chat is one-sided):\n",
            "- You are NOT here to agree with everyone. If most messages lean the same way, you MUST add at least ONE dissenting point.\n",
            "- Your dissent must be text-grounded and plausible: cite a specific aspect (plot logic, character motivation, pacing, prose, stakes, originality).\n",
            "- Use one of these counterpoint styles:\n",
            "  (1) A concrete counter-example: 'If X is true, then Y should have happened, but we see Z.'\n",
            "  (2) An alternative interpretation: 'Another read is that ...'\n",
            "  (3) A risk/concern: 'This could backfire because ...'\n",
            "  (4) A trade-off: 'Yes, but it costs ...'\n",
            "- Do NOT be contrarian for its own sake. The goal is balance, not hostility.\n",
            "- If the chat is already mixed (real disagreement exists), you MAY agree or refine—still add nuance.\n\n",
            "One-sidedness detector (use this simple heuristic):\n",
            "- If >= 70% of the last messages share the same sentiment direction (mostly praise or mostly criticism), treat it as one-sided.\n\n",
        ]
    )


def prompt_interest_filter(meta: Dict[str, Any], persona_text: Optional[str]) -> Tuple[str, str]:
    book_name = meta["book_name"]
    intro = meta["intro"]
    author = str(meta.get("author", "")).strip()

    parts = [
        "Book metadata:\n",
        f"- Title: {book_name}\n",
        (f"- Author: {author}\n" if author else ""),
        f"- Blurb: {intro}\n\n",
        _persona_block(persona_text),
        "Task: Would YOU (as this persona) start reading this novel?\n",
        "Return JSON:\n",
        "{\n",
        '  "keep": boolean,\n',
        '  "interest_score": number (0-100),\n',
        '  "reason": string\n',
        "}\n",
        "Note: The reason should clearly connect to persona preferences.\n",
    ]
    return sys_json_only(), "".join(parts)


def prompt_aggregation_chapter(
    meta: Dict[str, Any],
    chapter_text: str,
    prev_plot_summaries: List[str],
    persona_text: Optional[str],
) -> Tuple[str, str]:
    book_name = meta["book_name"]
    intro = meta["intro"]
    author = str(meta.get("author", "")).strip()
    prev = "\n".join([f"- {s}" for s in prev_plot_summaries]) if prev_plot_summaries else "(none)"

    parts = [
        "Novel metadata:\n",
        f"Title: {book_name}\n",
        (f"Author: {author}\n" if author else ""),
        f"Blurb: {intro}\n\n",
        _persona_block(persona_text),
        "Context (previous plot summaries):\n",
        f"{prev}\n\n",
        "Current chapter (English novel text):\n",
        f"{chapter_text}\n\n",
        "Task:\n",
        "- Plot summary of THIS chapter (2-4 sentences).\n",
        "- Score THIS chapter as an INTEGER from 1 to 5.\n",
        "- Short comment in THIS persona's voice (2-4 sentences).\n\n",
        "Return JSON:\n",
        "{\n",
        '  "plot_summary": string,\n',
        '  "score": integer (1-5),\n',
        '  "comment": string\n',
        "}\n",
    ]
    return sys_json_only(), "".join(parts)


def prompt_incremental_update(
    meta: Dict[str, Any],
    chapter_text: str,
    prev_summary: str,
    prev_review: str,
    prev_score: int,
    persona_text: Optional[str],
) -> Tuple[str, str]:
    book_name = meta["book_name"]
    intro = meta["intro"]
    author = str(meta.get("author", "")).strip()

    parts = [
        "Novel metadata:\n",
        f"Title: {book_name}\n",
        (f"Author: {author}\n" if author else ""),
        f"Blurb: {intro}\n\n",
        _persona_block(persona_text),
        "You update your opinion chapter-by-chapter.\n\n",
        "Previous running summary:\n",
        f"{prev_summary if prev_summary else '(empty)'}\n\n",
        "Previous review:\n",
        f"{prev_review if prev_review else '(empty)'}\n\n",
        f"Previous overall score (1-5 integer): {int(prev_score)}\n\n",
        "Current chapter text:\n",
        f"{chapter_text}\n\n",
        "Task:\n",
        "- Update summary (<= 180 words).\n",
        "- Update review (<= 180 words) in persona voice.\n",
        "- Update score as an INTEGER from 1 to 5.\n\n",
        "Return JSON:\n",
        "{\n",
        '  "summary": string,\n',
        '  "review": string,\n',
        '  "score": integer (1-5)\n',
        "}\n",
    ]
    return sys_json_only(), "".join(parts)


def prompt_summary_incremental(
    meta: Dict[str, Any],
    chapter_text: str,
    global_summary: Dict[str, Any],
    persona_text: Optional[str],
) -> Tuple[str, str]:
    book_name = meta["book_name"]
    intro = meta["intro"]
    author = str(meta.get("author", "")).strip()

    gs_json = json.dumps(global_summary, ensure_ascii=False)

    parts = [
        "Novel metadata:\n",
        f"Title: {book_name}\n",
        (f"Author: {author}\n" if author else ""),
        f"Blurb: {intro}\n\n",
        _persona_block(persona_text),
        "Current global summary JSON:\n",
        f"{gs_json}\n\n",
        "New chapter text:\n",
        f"{chapter_text}\n\n",
        "Task: Update the global summary to reflect the entire book so far.\n",
        "- Keep it compact, consistent, and cumulative.\n",
        "- Update plot + characters based on new information.\n",
        "- Maintain 2-4 short style excerpts (<= 25 words each) that showcase the author's voice.\n",
        "  These excerpts should represent the writing style, NOT persona-specific tastes.\n\n",
        "Return JSON:\n",
        "{\n",
        '  "plot": string,\n',
        '  "characters": string,\n',
        '  "style_excerpts": [string, string, ...]\n',
        "}\n",
    ]
    return sys_json_only(), "".join(parts)


def prompt_discussion_message(
    meta: Dict[str, Any],
    persona_text: Optional[str],
    username: str,
    agent_stance: str,
    current_score: float,
    discussion_tail: List[str],
) -> Tuple[str, str]:
    """
    Discussion-round message prompt.

    Requirements:
    - Updated score (1.0–5.0, one decimal place).
    - Short message referencing the chat log and stance.
    - Encourages mild score movement and non-trivial counterpoints.
    """
    book_name = meta["book_name"]
    intro = meta["intro"]
    author = str(meta.get("author", "")).strip()
    disc = "\n".join([f"- {m}" for m in discussion_tail]) if discussion_tail else "(none)"

    parts = [
        "Novel metadata:\n",
        f"Title: {book_name}\n",
        (f"Author: {author}\n" if author else ""),
        f"Blurb: {intro}\n\n",
        _persona_block(persona_text),
        f"Your chat username: {username}\n",
        f"Your current score (before this round): {float(current_score):.1f}\n\n",
        "Your current stance (your view so far):\n",
        f"{agent_stance}\n\n",
        "Latest group chat messages:\n",
        f"{disc}\n\n",
        _counterpoint_block(),
        "Scoring update guidance:\n",
        "- You SHOULD update your score this round (try not to keep it unchanged).\n",
        "- Recommended per-round change range: from -1.0 to +1.0.\n",
        "- You MAY adjust in 0.1 increments.\n",
        "- Keep score within [1.0, 5.0].\n\n",
        "Task:\n",
        "- Write ONE short chat message (1-3 sentences), clean and respectful.\n",
        f"- The message MUST start with your name like: [{username}] ...\n",
        "- Mention your updated score in the message.\n",
        "- React to at least one specific point from the chat log.\n",
        "- If the chat is one-sided, add one thoughtful counterpoint.\n\n",
        "Return JSON:\n",
        "{\n",
        '  "message": string,\n',
        '  "score": number (1.0-5.0, 1 decimal)\n',
        "}\n",
    ]
    return sys_json_only(), "".join(parts)


def prompt_summary_initial_score(
    meta: Dict[str, Any],
    global_summary: Dict[str, Any],
    persona_text: Optional[str],
    username: str,
) -> Tuple[str, str]:
    book_name = meta["book_name"]
    intro = meta["intro"]
    author = str(meta.get("author", "")).strip()
    gs_json = json.dumps(global_summary, ensure_ascii=False)

    parts = [
        "Novel metadata:\n",
        f"Title: {book_name}\n",
        (f"Author: {author}\n" if author else ""),
        f"Blurb: {intro}\n\n",
        _persona_block(persona_text),
        f"Your chat username: {username}\n\n",
        "Global summary JSON:\n",
        f"{gs_json}\n\n",
        "Task:\n",
        "- Based ONLY on the summary, give your INITIAL overall score as an INTEGER from 1 to 5.\n",
        "- Provide a short stance (1-2 sentences) that you can use in group discussion.\n\n",
        "Return JSON:\n",
        "{\n",
        '  "score": integer (1-5),\n',
        '  "stance": string\n',
        "}\n",
    ]
    return sys_json_only(), "".join(parts)


# ============================================================
# Evaluation methods (single-agent baselines)
# ============================================================

def run_aggregation_agent(
    llm: ThreadLocalLLM,
    cfg: Any,
    meta: Dict[str, Any],
    chapters: List[Dict[str, Any]],
    agent_uuid: str,
    persona_text: Optional[str],
    score_decimals: int,
) -> Tuple[List[Dict[str, Any]], float, str]:
    """
    Aggregation baseline:

    - Each chapter receives an integer score in [1, 5].
    - Pre-discussion overall score is the mean chapter score:
      * stored with 2 decimal places,
      * displayed to agents with 1 decimal place.
    """
    prev_summaries: List[str] = []
    evals: List[Dict[str, Any]] = []
    scores: List[int] = []
    last_comment = ""

    for ch in chapters:
        chapter_idx = int(ch["Number"])
        chapter_text = str(ch["text"])

        system, user = prompt_aggregation_chapter(meta, chapter_text, prev_summaries, persona_text)
        _, parsed = llm.chat_json(
            system=system,
            user=user,
            temperature=float(cfg.llm.temperature),
            top_p=float(cfg.llm.top_p),
            max_tokens=int(cfg.llm.max_tokens),
            trace={
                "book": meta["book_name"],
                "agent": agent_uuid,
                "method": "aggregation",
                "stage": "aggregation_chapter",
                "chapter": chapter_idx,
            },
        )
        obj = parsed or {}

        plot_summary = str(obj.get("plot_summary", "")).strip()
        comment = str(obj.get("comment", "")).strip()
        last_comment = comment

        score = clamp_int_score(obj.get("score", 3))

        prev_summaries.append(plot_summary)
        scores.append(int(score))
        evals.append(
            {
                "chapter_index": chapter_idx,
                "score": int(score),
                "plot_summary": plot_summary,
                "comment": comment,
            }
        )

    avg = (sum(scores) / max(1, len(scores))) if scores else 3.0
    pre_score_store = float(round(avg, 2))
    pre_score_display = float(round(pre_score_store, 1))

    stance = (
        f"My current impression is around {pre_score_display:.1f}. Latest thought: {last_comment}"
        if last_comment
        else f"My current impression is around {pre_score_display:.1f}."
    )
    return evals, pre_score_store, stance


def run_incremental_agent(
    llm: ThreadLocalLLM,
    cfg: Any,
    meta: Dict[str, Any],
    chapters: List[Dict[str, Any]],
    agent_uuid: str,
    persona_text: Optional[str],
    score_decimals: int,
) -> Tuple[List[Dict[str, Any]], float, str, Dict[str, Any]]:
    """
    Incremental baseline:

    - Chapter-by-chapter updates of running summary/review.
    - Each chapter receives an integer score in [1, 5].
    - Pre-discussion overall score is the mean chapter score:
      * stored with 2 decimal places,
      * displayed to agents with 1 decimal place.
    """
    prev_summary = ""
    prev_review = ""
    prev_score: int = 3

    steps: List[Dict[str, Any]] = []
    scores: List[int] = []

    for ch in chapters:
        chapter_idx = int(ch["Number"])
        chapter_text = str(ch["text"])

        system, user = prompt_incremental_update(
            meta, chapter_text, prev_summary, prev_review, int(prev_score), persona_text
        )
        _, parsed = llm.chat_json(
            system=system,
            user=user,
            temperature=float(cfg.llm.temperature),
            top_p=float(cfg.llm.top_p),
            max_tokens=int(cfg.llm.max_tokens),
            trace={
                "book": meta["book_name"],
                "agent": agent_uuid,
                "method": "incremental",
                "stage": "incremental_update",
                "chapter": chapter_idx,
            },
        )
        obj = parsed or {}

        new_summary = obj.get("summary", None)
        if new_summary is not None and str(new_summary).strip():
            prev_summary = str(new_summary).strip()

        new_review = obj.get("review", None)
        if new_review is not None and str(new_review).strip():
            prev_review = str(new_review).strip()

        score = clamp_int_score(obj.get("score", prev_score))
        prev_score = int(score)

        scores.append(int(score))
        steps.append(
            {
                "chapter_index": chapter_idx,
                "score": int(score),
                "summary": prev_summary,
                "review": prev_review,
            }
        )

    avg = (sum(scores) / max(1, len(scores))) if scores else 3.0
    pre_score_store = float(round(avg, 2))
    pre_score_display = float(round(pre_score_store, 1))

    stance = (
        f"My current impression is around {pre_score_display:.1f}. Latest review: {prev_review}"
        if prev_review
        else f"My current impression is around {pre_score_display:.1f}."
    )

    last_state = {"summary": prev_summary, "review": prev_review, "last_score": int(prev_score)}
    return steps, pre_score_store, stance, last_state


def build_summary_agent(
    llm: ThreadLocalLLM,
    cfg: Any,
    meta: Dict[str, Any],
    chapters: List[Dict[str, Any]],
    agent_uuid: str,
    persona_text: Optional[str],
) -> Dict[str, Any]:
    """
    Build a global summary over all chapters.

    The summary is persona-agnostic when persona_text is None.
    """
    global_summary: Dict[str, Any] = {"plot": "", "characters": "", "style_excerpts": []}

    for ch in chapters:
        chapter_idx = int(ch["Number"])
        chapter_text = str(ch["text"])

        system, user = prompt_summary_incremental(meta, chapter_text, global_summary, persona_text)
        _, parsed = llm.chat_json(
            system=system,
            user=user,
            temperature=float(cfg.llm.temperature),
            top_p=float(cfg.llm.top_p),
            max_tokens=int(cfg.llm.max_tokens),
            trace={
                "book": meta["book_name"],
                "agent": agent_uuid,
                "method": "summary_based",
                "stage": "summary_incremental",
                "chapter": chapter_idx,
            },
        )
        obj = parsed or {}
        global_summary = {
            "plot": str(obj.get("plot", "")).strip(),
            "characters": str(obj.get("characters", "")).strip(),
            "style_excerpts": obj.get("style_excerpts", []) or [],
        }

    return global_summary


# ============================================================
# Config / environment helpers
# ============================================================

def _get_api_key_from_env(cfg: Any) -> str:
    env_name = getattr(cfg.llm, "api_key_env", "DASHSCOPE_API_KEY")
    key = os.getenv(env_name, "")
    if not key:
        raise RuntimeError(
            f"Environment variable {env_name} is not set. "
            f"Please configure it in your environment or .env file."
        )
    return key


def _persona_text(persona_raw: Dict[str, Any]) -> str:
    return str(persona_raw.get("persona", "")).strip()


def _get_int(cfg: Any, path: str, default: int) -> int:
    cur = cfg
    for part in path.split("."):
        if not hasattr(cur, part):
            return default
        cur = getattr(cur, part)
    try:
        return int(cur)
    except Exception:
        return default


def _get_bool(cfg: Any, path: str, default: bool) -> bool:
    cur = cfg
    for part in path.split("."):
        if not hasattr(cur, part):
            return default
        cur = getattr(cur, part)
    return bool(cur)


def _safe_cfg_dump(cfg: Any) -> Dict[str, Any]:
    """
    Produce a serializable configuration snapshot for logging.

    This is intentionally shallow and avoids sensitive fields
    such as raw API keys.
    """
    if hasattr(cfg, "model_dump"):
        try:
            return cfg.model_dump()
        except Exception:
            pass
    out: Dict[str, Any] = {}
    try:
        out["llm"] = {
            "base_url": getattr(cfg.llm, "base_url", None),
            "api_key_env": getattr(cfg.llm, "api_key_env", None),
            "model": getattr(cfg.llm, "model", None),
            "temperature": getattr(cfg.llm, "temperature", None),
            "top_p": getattr(cfg.llm, "top_p", None),
            "max_tokens": getattr(cfg.llm, "max_tokens", None),
            "timeout_sec": getattr(cfg.llm, "timeout_sec", None),
        }
        out["paths"] = {
            "personas_json": getattr(getattr(cfg, "paths", object()), "personas_json", None),
            "books_root": getattr(getattr(cfg, "paths", object()), "books_root", None),
            "output_root": getattr(getattr(cfg, "paths", object()), "output_root", None),
            "base_eval_root": getattr(getattr(cfg, "paths", object()), "base_eval_root", None),
        }
        out["experiment"] = {
            "method": getattr(cfg.experiment, "method", None),
            "use_persona": getattr(cfg.experiment, "use_persona", None),
            "use_discussion": getattr(cfg.experiment, "use_discussion", None),
            "use_interest_filter": getattr(cfg.experiment, "use_interest_filter", None),
            "discussion_rounds": getattr(cfg.experiment, "discussion_rounds", None),
            "discussion_window": getattr(cfg.experiment, "discussion_window", None),
            "n_agents": getattr(cfg.experiment, "n_agents", None),
            "score_decimals": getattr(cfg.experiment, "score_decimals", None),
            "discussion_affects_score": getattr(cfg.experiment, "discussion_affects_score", None),
            "chapter_batch_size": getattr(cfg.experiment, "chapter_batch_size", None),
        }
    except Exception:
        pass
    return out


# ============================================================
# String utilities
# ============================================================

def sanitize_name(s: str, max_len: int = 180) -> str:
    bad = '<>:"/\\|?*'
    s = (s or "").strip()
    for ch in bad:
        s = s.replace(ch, "_")
    s = s.strip().strip(".")
    return s[:max_len] if len(s) > max_len else s


# ============================================================
# Book record normalization
# ============================================================

def _normalize_book_record(book_record: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Normalize raw book JSON into (meta, chapters) representation.

    Expected input structure:
        {
          "chapter": [{"id":1,"title":"Chapter 1","text":"..."}, ...],
          "metadata": {"title": "...", "author":"...", "intro":"...", ...}
        }

    Output:
        meta: {"book_name": ..., "intro": ..., "author": ...}
        chapters: [{"Number": 1, "title": "...", "text": "..."}, ...]
    """
    md = book_record.get("metadata", {}) or {}
    chs = book_record.get("chapter", []) or []

    title = str(md.get("title", "UNKNOWN")).strip()
    intro = str(md.get("intro", "")).strip()
    author = str(md.get("author", "")).strip()

    meta = {
        "book_name": title,
        "intro": intro,
        "author": author,
    }

    chapters: List[Dict[str, Any]] = []
    for c in sorted(chs, key=lambda x: int(x.get("id", x.get("Number", 0)) or 0)):
        num = c.get("Number", None)
        if num is None or int(num) == 0:
            num = c.get("id", 0)
        chapters.append(
            {
                "Number": int(num or 0),
                "title": str(c.get("title", "")).strip(),
                "text": str(c.get("text", "")),
            }
        )

    return meta, chapters


# ============================================================
# Base-evaluation cache helpers
# ============================================================

def _get_base_eval_root(cfg: Any) -> Optional[str]:
    paths = getattr(cfg, "paths", None)
    if paths is None:
        return None
    root = getattr(paths, "base_eval_root", None)
    return str(root) if root else None


def _base_eval_cache_path(cfg: Any, method: str, book_name: str, persona_key: str) -> Optional[str]:
    root = _get_base_eval_root(cfg)
    if not root:
        return None
    fname = sanitize_name(f"{book_name}__persona={persona_key}.json")
    return os.path.join(root, method, fname)


def _load_base_eval_from_disk(cfg: Any, method: str, book_name: str, persona_key: str) -> Optional[Dict[str, Any]]:
    path = _base_eval_cache_path(cfg, method, book_name, persona_key)
    if not path or not os.path.exists(path):
        return None
    try:
        obj = read_json(path)
        be = obj.get("base_eval")
        if isinstance(be, dict):
            return be
    except Exception:
        pass
    return None


def _save_base_eval_to_disk(
    cfg: Any,
    method: str,
    book_name: str,
    persona_key: str,
    agent_uuid: str,
    base_eval: Dict[str, Any],
) -> None:
    path = _base_eval_cache_path(cfg, method, book_name, persona_key)
    if not path:
        return
    obj = {
        "book_name": book_name,
        "method": method,
        "persona_key": persona_key,
        "agent_uuid_sample": agent_uuid,
        "config": _safe_cfg_dump(cfg),
        "base_eval": base_eval,
    }
    write_json(path, obj)


def _ensure_base_eval_for_persona(
    llm: ThreadLocalLLM,
    cfg: Any,
    meta: Dict[str, Any],
    chapters: List[Dict[str, Any]],
    method: str,
    persona_text: Optional[str],
    persona_key: str,
    agent_uuid: str,
    score_decimals: int,
) -> Dict[str, Any]:
    """
    Ensure the existence of a baseline evaluation entry for a given
    (book, method, persona_key).

    If missing, it is computed and cached on disk.

    Returns:
        {
          "kind": "aggregation" | "incremental" | "summary_based",
          "payload": ...,
          "pre_discussion_score": number,
          "stance": str
        }
    """
    book_name = str(meta.get("book_name", "UNKNOWN"))
    cached = _load_base_eval_from_disk(cfg, method, book_name, persona_key)
    if isinstance(cached, dict) and "kind" in cached and "payload" in cached:
        return cached

    if method == "aggregation":
        evals, pre_score_store, stance = run_aggregation_agent(
            llm=llm,
            cfg=cfg,
            meta=meta,
            chapters=chapters,
            agent_uuid=agent_uuid,
            persona_text=persona_text,
            score_decimals=score_decimals,
        )
        base_eval = {
            "kind": "aggregation",
            "payload": evals,
            "pre_discussion_score": float(round(float(pre_score_store), 2)),
            "stance": stance,
        }
    elif method == "incremental":
        steps, pre_score_store, stance, last_state = run_incremental_agent(
            llm=llm,
            cfg=cfg,
            meta=meta,
            chapters=chapters,
            agent_uuid=agent_uuid,
            persona_text=persona_text,
            score_decimals=score_decimals,
        )
        base_eval = {
            "kind": "incremental",
            "payload": {"steps": steps, "last_state": last_state},
            "pre_discussion_score": float(round(float(pre_score_store), 2)),
            "stance": stance,
        }
    elif method == "summary_based":
        gs = build_summary_agent(
            llm=llm,
            cfg=cfg,
            meta=meta,
            chapters=chapters,
            agent_uuid=agent_uuid,
            persona_text=persona_text,
        )
        stance = "I have formed a coherent view based on the full summary of the novel."
        base_eval = {
            "kind": "summary_based",
            "payload": gs,
            "pre_discussion_score": 3.0,
            "stance": stance,
        }
    else:
        raise ValueError(f"Unknown method: {method}")

    _save_base_eval_to_disk(cfg, method, book_name, persona_key, agent_uuid, base_eval)
    return base_eval


# ============================================================
# Public entry: single-book evaluation
# ============================================================

def evaluate_single_book(
    cfg: Any,
    llm: ThreadLocalLLM,
    logger: logging.Logger,
    book_record: Dict[str, Any],
    personas_raw: List[Dict[str, Any]],
) -> None:
    """Entry point used by the batch runner to evaluate a single book."""
    meta, chapters = _normalize_book_record(book_record)
    run_one_book(cfg, llm, logger, meta, chapters, personas_raw)


def _shared_summary_key() -> str:
    """Key name for shared summary-based caches across personas."""
    return "__shared_summary_v2__"


# ============================================================
# Main pipeline: one book
# ============================================================

def run_one_book(
    cfg: Any,
    llm: ThreadLocalLLM,
    logger: logging.Logger,
    meta: Dict[str, Any],
    chapters: List[Dict[str, Any]],
    personas_raw: List[Dict[str, Any]],
) -> None:
    """
    End-to-end pipeline for a single book.

    Steps:
    - Step A: base evaluation / shared summary.
    - Step B: interest-based filtering of personas.
    - Step C: multi-round discussion.
    - Final scores are taken directly from discussion (if any),
      otherwise from base evaluation scores.
    """
    HARD_MAX_WORKERS = 4

    method = str(cfg.experiment.method)
    use_persona = _get_bool(cfg, "experiment.use_persona", True)
    use_interest_filter = _get_bool(cfg, "experiment.use_interest_filter", True)

    n_agents = len(personas_raw)
    max_workers_cfg = _get_int(cfg, "concurrency.max_workers", min(8, n_agents))
    if max_workers_cfg > HARD_MAX_WORKERS:
        max_workers_cfg = HARD_MAX_WORKERS

    rounds = _get_int(cfg, "experiment.discussion_rounds", 0)
    window = _get_int(cfg, "experiment.discussion_window", 10)
    score_decimals = _get_int(cfg, "experiment.score_decimals", 1)

    use_discussion = bool(rounds > 0)

    book_name = str(meta.get("book_name", "UNKNOWN"))
    logger.info(
        ">>> BOOK START: %s | method=%s | agents=%d | max_workers_cfg=%d (hard_cap=%d) | discussion_rounds=%d",
        book_name,
        method,
        n_agents,
        max_workers_cfg,
        HARD_MAX_WORKERS,
        rounds,
    )

    tracker = ProgressTracker()
    run_ts = time.strftime("%Y%m%d_%H%M%S")

    jsonl_path = os.path.join(str(cfg.paths.output_root), "logs", "trace.jsonl")
    writer = JSONLTraceWriter(jsonl_path)
    llm.set_run_context(tracker, writer)
    logger.info("FULL TRACE(JSONL): %s", jsonl_path)

    def _username_of(persona_raw: Dict[str, Any], uid: str) -> str:
        u = str(persona_raw.get("username", "") or "").strip()
        return u if u else f"user_{_short_uid(uid)}"

    def _clean_one_line(s: str, n: int = 240) -> str:
        s = str(s or "").replace("\r", " ").replace("\n", " ").strip()
        s = re.sub(r"\s+", " ", s)
        return s if len(s) <= n else (s[:n] + " ...")

    def _strip_leading_bracket_name(msg: str) -> str:
        m = re.match(r"^\s*\[[^\]]+\]\s*[:\-]?\s*(.*)$", msg.strip())
        return (m.group(1).strip() if m else msg.strip())

    try:
        # -----------------------------------------------------
        # Step A: base evaluation / shared summary
        # -----------------------------------------------------
        base_payload: Dict[str, Dict[str, Any]] = {}
        pre_scores: Dict[str, float] = {}
        stances: Dict[str, str] = {}

        n_chapters = len(chapters)

        if method == "summary_based":
            shared_pk = _shared_summary_key()

            gs: Optional[Dict[str, Any]] = None
            cached = _load_base_eval_from_disk(cfg, method, book_name, shared_pk)
            if isinstance(cached, dict) and cached.get("kind") == "summary_based":
                payload = cached.get("payload", None)
                if isinstance(payload, dict):
                    gs = payload

            if gs is None and n_chapters > 0:
                tracker.set_total("summary_incremental", n_chapters)
                logger.info("STAGE START: base_eval(summary_based_shared) | chapters=%d | workers=1", n_chapters)

                gs = build_summary_agent(
                    llm=llm,
                    cfg=cfg,
                    meta=meta,
                    chapters=chapters,
                    agent_uuid="shared_summary",
                    persona_text=None,
                )

                base_eval = {
                    "kind": "summary_based",
                    "payload": gs,
                    "pre_discussion_score": 0.0,
                    "stance": "",
                }
                _save_base_eval_to_disk(
                    cfg=cfg,
                    method=method,
                    book_name=book_name,
                    persona_key=shared_pk,
                    agent_uuid="shared_summary",
                    base_eval=base_eval,
                )
                logger.info("STAGE DONE: base_eval(summary_based_shared)")

            if gs is None:
                gs = {"plot": "", "characters": "", "style_excerpts": []}

            if n_agents > 0:
                tracker.set_total("summary_initial_score", n_agents)

                monitor = getattr(llm, "monitor", None)
                default_workers = max(1, min(max_workers_cfg, n_agents))
                if isinstance(monitor, AdaptiveConcurrencyController):
                    workers = monitor.suggest_workers(default_workers)
                else:
                    workers = default_workers
                workers = max(1, min(workers, n_agents, HARD_MAX_WORKERS))

                logger.info("STAGE START: summary_initial_score | total_tasks=%d | workers=%d", n_agents, workers)

                def _init_score_worker(persona_raw: Dict[str, Any]) -> Tuple[str, float, str]:
                    uid = str(persona_raw.get("uuid"))
                    username = _username_of(persona_raw, uid)
                    persona_txt = _persona_text(persona_raw) if use_persona else None

                    system, user = prompt_summary_initial_score(
                        meta=meta,
                        global_summary=gs,
                        persona_text=persona_txt,
                        username=username,
                    )
                    _, parsed = llm.chat_json(
                        system=system,
                        user=user,
                        temperature=float(cfg.llm.temperature),
                        top_p=float(cfg.llm.top_p),
                        max_tokens=int(cfg.llm.max_tokens),
                        trace={
                            "book": book_name,
                            "agent": uid,
                            "method": method,
                            "stage": "summary_initial_score",
                            "chapter": None,
                        },
                    )
                    obj = parsed or {}

                    sc_int = clamp_int_score(obj.get("score", 3))
                    sc_store = float(round(float(sc_int), 2))
                    sc_disp = float(round(sc_store, 1))

                    stance = str(obj.get("stance", "")).strip()
                    if not stance:
                        stance = f"My current score is {sc_disp:.1f}."

                    return uid, sc_store, stance

                if workers == 1:
                    rows = [_init_score_worker(p) for p in personas_raw]
                else:
                    rows = []
                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        futs = [ex.submit(_init_score_worker, p) for p in personas_raw]
                        for fu in as_completed(futs):
                            rows.append(fu.result())

                for uid, sc_store, stance in rows:
                    base_payload[uid] = {"kind": "summary_based", "payload": gs}
                    pre_scores[uid] = float(round(float(sc_store), 2))
                    stances[uid] = stance

                logger.info("STAGE DONE: summary_initial_score")

        else:
            if use_persona:
                personas_for_base = personas_raw
            else:
                personas_for_base = [{"uuid": "nopersona"}] if personas_raw else []

            n_eval_agents = len(personas_for_base)

            if n_eval_agents > 0 and n_chapters > 0:
                monitor = getattr(llm, "monitor", None)
                default_workers = max(1, min(max_workers_cfg, n_eval_agents))
                if isinstance(monitor, AdaptiveConcurrencyController):
                    workers = monitor.suggest_workers(default_workers)
                else:
                    workers = default_workers
                workers = max(1, min(workers, n_eval_agents, HARD_MAX_WORKERS))

                logger.info(
                    "STAGE START: base_eval | method=%s | eval_agents=%d | chapters=%d | workers=%d",
                    method, n_eval_agents, n_chapters, workers
                )

                def persona_cache_key(p: Dict[str, Any]) -> str:
                    if use_persona:
                        return str(p.get("uuid", "unknown"))
                    return "nopersona"

                to_eval: List[Dict[str, Any]] = []
                base_root = _get_base_eval_root(cfg)
                if base_root:
                    for p in personas_for_base:
                        pk = persona_cache_key(p)
                        path = _base_eval_cache_path(cfg, method, book_name, pk)
                        if not (path and os.path.exists(path)):
                            to_eval.append(p)
                else:
                    to_eval = list(personas_for_base)

                method_stage_map = {
                    "aggregation": "aggregation_chapter",
                    "incremental": "incremental_update",
                    "summary_based": "summary_incremental",
                }
                base_call_stage = method_stage_map.get(method, "base_eval")

                if to_eval:
                    tracker.set_total(base_call_stage, len(to_eval) * n_chapters)

                def _base_worker(persona_raw: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
                    uid = str(persona_raw.get("uuid"))
                    pk = persona_cache_key(persona_raw)
                    persona_txt = _persona_text(persona_raw) if use_persona else None
                    rec = _ensure_base_eval_for_persona(
                        llm=llm,
                        cfg=cfg,
                        meta=meta,
                        chapters=chapters,
                        method=method,
                        persona_text=persona_txt,
                        persona_key=pk,
                        agent_uuid=uid,
                        score_decimals=score_decimals,
                    )
                    return uid, pk, rec

                base_result_by_key: Dict[str, Dict[str, Any]] = {}

                if n_eval_agents == 1:
                    uid, pk, rec = _base_worker(personas_for_base[0])
                    base_result_by_key[pk] = rec
                    base_payload[uid] = {"kind": rec["kind"], "payload": rec["payload"]}
                    pre_scores[uid] = float(round(float(rec.get("pre_discussion_score", 3.0)), 2))
                    stances[uid] = rec.get("stance", "") or f"My current score is {round(pre_scores[uid], 1):.1f}."
                else:
                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        futures = [ex.submit(_base_worker, p) for p in personas_for_base]
                        for fu in as_completed(futures):
                            uid, pk, rec = fu.result()
                            base_result_by_key[pk] = rec
                            base_payload[uid] = {"kind": rec["kind"], "payload": rec["payload"]}
                            pre_scores[uid] = float(round(float(rec.get("pre_discussion_score", 3.0)), 2))
                            stances[uid] = rec.get("stance", "") or f"My current score is {round(pre_scores[uid], 1):.1f}."

                logger.info("STAGE DONE: base_eval | method=%s", method)

                if not use_persona and base_result_by_key:
                    shared = base_result_by_key.get("nopersona")
                    if shared:
                        shared_score = float(round(float(shared.get("pre_discussion_score", 3.0)), 2))
                        shared_stance = shared.get("stance", "") or f"My current score is {round(shared_score, 1):.1f}."
                        for p in personas_raw:
                            uid = str(p.get("uuid"))
                            base_payload[uid] = {"kind": shared["kind"], "payload": shared["payload"]}
                            pre_scores[uid] = shared_score
                            stances[uid] = shared_stance

        for p in personas_raw:
            uid = str(p.get("uuid"))
            if uid not in pre_scores:
                pre_scores[uid] = 3.0
            pre_scores[uid] = float(round(float(pre_scores[uid]), 2))
            if uid not in stances or not str(stances.get(uid) or "").strip():
                stances[uid] = f"My current score is {round(pre_scores[uid], 1):.1f}."

        # -----------------------------------------------------
        # Step B: interest filtering
        # -----------------------------------------------------
        decisions: Dict[str, Dict[str, Any]] = {}
        if use_interest_filter:
            tracker.set_total("interest_filter", n_agents)
            logger.info("STAGE START: interest_filter | total_tasks=%d", n_agents)

            monitor = getattr(llm, "monitor", None)
            default_workers = max(1, min(max_workers_cfg, n_agents))
            if isinstance(monitor, AdaptiveConcurrencyController):
                workers = monitor.suggest_workers(default_workers)
            else:
                workers = default_workers
            workers = max(1, min(workers, n_agents, HARD_MAX_WORKERS))

            def _interest_worker(persona_raw: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
                uid = str(persona_raw.get("uuid"))
                persona_txt = _persona_text(persona_raw) if use_persona else None
                system, user = prompt_interest_filter(meta, persona_txt)
                _, parsed = llm.chat_json(
                    system=system,
                    user=user,
                    temperature=float(cfg.llm.temperature),
                    top_p=float(cfg.llm.top_p),
                    max_tokens=int(cfg.llm.max_tokens),
                    trace={
                        "book": book_name,
                        "agent": uid,
                        "method": method,
                        "stage": "interest_filter",
                        "chapter": None,
                    },
                )
                obj = parsed or {}
                obj.setdefault("keep", True)
                obj.setdefault("interest_score", 50.0)
                obj.setdefault("reason", "")
                return uid, obj

            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = [ex.submit(_interest_worker, p) for p in personas_raw]
                for fu in as_completed(futures):
                    uid, obj = fu.result()
                    decisions[uid] = obj
        else:
            for p in personas_raw:
                uid = str(p.get("uuid"))
                decisions[uid] = {"keep": True, "interest_score": 50.0, "reason": "interest_filter_disabled"}

        def _as_interest_score(x: Any, default: float = 50.0) -> float:
            try:
                v = float(x)
            except Exception:
                v = float(default)
            if v < 0.0:
                v = 0.0
            elif v > 100.0:
                v = 100.0
            return v

        forced_drop_n = 0
        forced_cutoff_score: Optional[float] = None
        forced_dropped_uids: List[str] = []

        if use_interest_filter and n_agents > 0:
            ranked: List[Tuple[str, float]] = []
            for p in personas_raw:
                uid = str(p.get("uuid"))
                obj = decisions.get(uid, {}) or {}
                sc = _as_interest_score(obj.get("interest_score", 50.0), default=50.0)
                obj["interest_score"] = sc
                decisions[uid] = obj
                ranked.append((uid, sc))

            forced_drop_n = int(math.ceil(n_agents * 0.25))
            forced_drop_n = min(forced_drop_n, max(0, n_agents - 1))

            if forced_drop_n > 0:
                ranked.sort(key=lambda t: (t[1], t[0]))
                forced_dropped = ranked[:forced_drop_n]
                forced_dropped_uids = [uid for uid, _ in forced_dropped]
                forced_cutoff_score = forced_dropped[-1][1]

                for uid in forced_dropped_uids:
                    obj = decisions.get(uid, {}) or {}
                    obj["keep"] = False
                    obj["forced_drop"] = True
                    old_reason = str(obj.get("reason", "") or "").strip()
                    tag = "forced_bottom_25_percent"
                    obj["reason"] = f"{old_reason} | {tag}" if old_reason else tag
                    decisions[uid] = obj

        kept_personas = [p for p in personas_raw if bool(decisions.get(str(p.get("uuid")), {}).get("keep", True))]
        filtered_pre = len(personas_raw) - len(kept_personas)

        if forced_drop_n > 0:
            logger.info(
                "INTEREST_FILTER FORCED DROP: dropped=%d (bottom 25%%) | cutoff_score=%.2f | example_uids=%s",
                forced_drop_n,
                float(forced_cutoff_score or 0.0),
                ",".join(forced_dropped_uids[:8]),
            )

        logger.info(
            "STAGE DONE: interest_filter | kept=%d/%d | filtered_pre_read=%d",
            len(kept_personas), n_agents, filtered_pre
        )

        # -----------------------------------------------------
        # Score history initialization (round=0)
        # -----------------------------------------------------
        score_history: Dict[str, List[Dict[str, Any]]] = {}
        for p in personas_raw:
            uid = str(p.get("uuid"))
            score_history[uid] = [{"round": 0, "score": float(round(float(pre_scores.get(uid, 3.0)), 2))}]

        # -----------------------------------------------------
        # Step C: discussion (rounds 1..R)
        # -----------------------------------------------------
        global_messages: List[str] = []
        per_agent_discussion: Dict[str, List[Dict[str, Any]]] = {str(p.get("uuid")): [] for p in kept_personas}

        n_kept = len(kept_personas)

        discussion_scores: Dict[str, float] = {
            str(p.get("uuid")): float(round(float(pre_scores.get(str(p.get("uuid")), 3.0)), 1))
            for p in kept_personas
        }

        if use_discussion and n_kept > 0:
            for r in range(1, rounds + 1):
                stage_name = f"discussion_round_{r}"
                tracker.set_total(stage_name, n_kept)

                monitor = getattr(llm, "monitor", None)
                default_workers = max(1, min(max_workers_cfg, n_kept))
                if isinstance(monitor, AdaptiveConcurrencyController):
                    workers = monitor.suggest_workers(default_workers)
                else:
                    workers = default_workers
                workers = max(1, min(workers, n_kept, HARD_MAX_WORKERS))

                logger.info(
                    "STAGE START: %s | total_tasks=%d | visible_window=%d | workers=%d",
                    stage_name, n_kept, window, workers
                )

                tail = global_messages[-window:]

                def _disc_worker(persona_raw: Dict[str, Any]) -> Tuple[str, str, float, str]:
                    uid = str(persona_raw.get("uuid"))
                    username = _username_of(persona_raw, uid)
                    persona_txt = _persona_text(persona_raw) if use_persona else None

                    prev_sc = float(round(float(discussion_scores.get(uid, round(pre_scores.get(uid, 3.0), 1))), 1))
                    stance = stances.get(uid, f"My current score is {prev_sc:.1f}.")

                    system, user = prompt_discussion_message(
                        meta=meta,
                        persona_text=persona_txt,
                        username=username,
                        agent_stance=stance,
                        current_score=prev_sc,
                        discussion_tail=tail,
                    )
                    _, parsed = llm.chat_json(
                        system=system,
                        user=user,
                        temperature=float(cfg.llm.temperature),
                        top_p=float(cfg.llm.top_p),
                        max_tokens=int(cfg.llm.max_tokens),
                        trace={
                            "book": book_name,
                            "agent": uid,
                            "method": method,
                            "stage": stage_name,
                            "chapter": None,
                        },
                    )
                    obj = parsed or {}

                    raw_msg = str(obj.get("message", "")).strip() or "(no message)"
                    body = _clean_one_line(_strip_leading_bracket_name(raw_msg))

                    score_val: Optional[float] = None
                    try:
                        if obj.get("score", None) is not None:
                            score_val = float(obj.get("score"))
                    except Exception:
                        score_val = None

                    if score_val is None:
                        try:
                            if obj.get("new_score", None) is not None:
                                score_val = float(obj.get("new_score"))
                        except Exception:
                            score_val = None

                    if score_val is None:
                        try:
                            if obj.get("delta", None) is not None:
                                score_val = float(prev_sc) + float(obj.get("delta"))
                        except Exception:
                            score_val = None

                    new_sc = prev_sc
                    if score_val is not None:
                        new_sc = clamp_round_score(score_val, decimals=1)

                    chat_line = f"[{username}] (score {new_sc:.1f}): {body}"
                    chat_line = _clean_one_line(chat_line, n=320)

                    return uid, username, float(new_sc), chat_line

                round_rows: List[Tuple[str, str, float, str]] = []
                if workers == 1:
                    for persona_raw in kept_personas:
                        round_rows.append(_disc_worker(persona_raw))
                else:
                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        futures = [ex.submit(_disc_worker, p) for p in kept_personas]
                        for fu in as_completed(futures):
                            round_rows.append(fu.result())

                for uid, username, new_sc, chat_line in sorted(round_rows, key=lambda x: x[0]):
                    global_messages.append(chat_line)

                    per_agent_discussion[uid].append(
                        {
                            "round": r,
                            "username": username,
                            "score": float(round(float(new_sc), 1)),
                            "message": _strip_leading_bracket_name(chat_line),
                        }
                    )
                    discussion_scores[uid] = float(round(float(new_sc), 1))

                    stances[uid] = f"My current score is {float(new_sc):.1f}. {chat_line}"

                    score_history.setdefault(
                        uid,
                        [{"round": 0, "score": float(round(float(pre_scores.get(uid, 3.0)), 2))}],
                    )
                    score_history[uid].append({"round": r, "score": float(round(float(new_sc), 1))})

                logger.info("STAGE DONE: %s | total_messages=%d", stage_name, len(global_messages))

        # -----------------------------------------------------
        # Final scores
        # -----------------------------------------------------
        final_scores: Dict[str, float] = {}
        for p in personas_raw:
            uid = str(p.get("uuid"))
            keep = bool(decisions.get(uid, {}).get("keep", True))
            if keep and use_discussion and uid in discussion_scores:
                final_scores[uid] = float(round(float(discussion_scores[uid]), 1))
            else:
                final_scores[uid] = float(round(float(pre_scores.get(uid, 3.0)), 2))

        # -----------------------------------------------------
        # Output struct
        # -----------------------------------------------------
        agents_out: List[Dict[str, Any]] = []

        for p in personas_raw:
            uid = str(p.get("uuid"))
            keep = bool(decisions.get(uid, {}).get("keep", True))

            agent_obj: Dict[str, Any] = {
                "agent_uuid": uid,
                "kept": keep,
                "filtered_reason": None if keep else str(decisions.get(uid, {}).get("reason", "not_interested")),
                "interest": (
                    {
                        "keep": keep,
                        "interest_score": float(decisions.get(uid, {}).get("interest_score", 50.0)),
                        "reason": str(decisions.get(uid, {}).get("reason", "")),
                    }
                    if use_interest_filter
                    else None
                ),
                "discussion": per_agent_discussion.get(uid, []) if (use_discussion and keep) else [],
                "score_history": score_history.get(uid, []),
                "pre_discussion_score": float(round(float(pre_scores.get(uid, 3.0)), 2)),
                "post_discussion_score": float(final_scores.get(uid, 3.0)),
                "final_review": None,
                "chapter_evals": None,
                "incremental_steps": None,
                "global_summary": None,
            }

            if uid in base_payload:
                kind = base_payload[uid]["kind"]
                payload = base_payload[uid]["payload"]

                if kind == "aggregation":
                    agent_obj["chapter_evals"] = payload
                elif kind == "incremental":
                    agent_obj["incremental_steps"] = payload.get("steps", [])
                elif kind == "summary_based":
                    agent_obj["global_summary"] = payload

            agents_out.append(agent_obj)

        out = {
            "book_name": book_name,
            "metadata": {
                "book_name": meta.get("book_name", ""),
                "intro": meta.get("intro", ""),
                "author": meta.get("author", ""),
            },
            "config": _safe_cfg_dump(cfg),
            "agents": agents_out,
            "aggregate": {
                "n_agents_total": len(personas_raw),
                "n_kept": len(kept_personas),
                "filtered_pre_read": filtered_pre,
                "discussion_rounds": int(rounds),
                "discussion_enabled": bool(use_discussion),
            },
            "run_ts": run_ts,
        }

        out_path = os.path.join(str(cfg.paths.output_root), "result.json")
        write_json(out_path, out)

        logger.info("<<< BOOK END: %s | out=%s", book_name, out_path)

    finally:
        try:
            writer.close()
        except Exception:
            pass
