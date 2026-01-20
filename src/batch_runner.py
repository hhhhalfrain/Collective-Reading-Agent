# -*- coding: utf-8 -*-
"""
batch_runner.py

Batch orchestration for multi-book, multi-configuration LLM evaluation with:
- Experiment-level resumability
- Endpoint slot pooling (per-endpoint capacity for book-level tasks)
- Optional chapter batching

This script is intended to be configuration-driven at the top level to support
reproducible experiments. The entry point remains:

    if __name__ == "__main__":
        main()

Sensitive infrastructure details (LLM endpoints) are expected to be provided
via environment variables rather than hard-coded in the repository.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv

from src.runner import (
    setup_logger,
    ThreadLocalLLM,
    AdaptiveConcurrencyController,
    evaluate_single_book,
)

from src.batch_runner_utils import (
    safe_mkdir,
    read_json,
    atomic_write_json,
    sanitize_name,
    build_endpoint_pool,
    batch_merge_chapters,
    build_experiments_grid,
    prepare_experiment_dir,
    make_book_run_id,
)


# ============================================================
# Configuration section
# ============================================================

load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

BOOKS_MERGED_JSON = PROJECT_ROOT / "data" / "books" / "merged_books_fixed.json"
PERSONAS_JSON = PROJECT_ROOT / "data" / "personas" / "personas_16.json"

# Batch identifier: used as a stable directory name for this set of runs
BATCH_ID = "qwen-test"
BATCH_ROOT = PROJECT_ROOT / "runs" / "batch" / BATCH_ID
OUTPUTS_ROOT = BATCH_ROOT / "outputs"
BASE_EVAL_ROOT = BATCH_ROOT / "base_eval"

# LLM endpoints (sensitive). Provide as comma-separated list:
#   QWEN_BASE_URLS="https://host1/v1,https://host2/v1"
QWEN_BASE_URLS = [
    url.strip()
    for url in os.getenv("QWEN_BASE_URLS", "").split(",")
    if url.strip()
]

# Per-endpoint capacity for concurrent "book-level" tasks
QWEN_TASKS_PER_ENDPOINT = 5

# Optional per-endpoint overrides (left as None by default)
QWEN_TASKS_PER_ENDPOINT_LIST = None  # e.g., [2, 2, 1, 3, 2]
QWEN_TASKS_PER_ENDPOINT_MAP = None   # e.g., {"https://host1/v1": 2, "https://host2/v1": 3}

# Global worker upper bound (across all endpoints)
MAX_EXPERIMENT_WORKERS = 999999

# Optional stagger (seconds) applied to the first experiment per book per endpoint
START_STAGGER_SEC = 0

# Chapter batching: batch size <= 1 means "no batching"
CHAPTER_BATCH_SIZE = 1

# LLM configuration (model, decoding, and retry policy)
LLM_MODEL = "qwen3-32b"
API_KEY_ENV = "QWEN_API_KEY"

LLM_TEMPERATURE = 0
LLM_TOP_P = 1
LLM_MAX_TOKENS = 10000
LLM_TIMEOUT_SEC = 1500

RETRY_MAX_ATTEMPTS = 1000
RETRY_BASE_SLEEP_SEC = 1.0
RETRY_MAX_SLEEP_SEC = 30.0
RETRY_JITTER = 0.2
FAIL_FAST = True

# Maximum per-book agent-level concurrency; internally tuned via AdaptiveConcurrencyController
PER_BOOK_AGENT_WORKERS = 8

# Experiment grid configuration
# aggregate, incremental, summary_based
METHODS = ["incremental"]
USE_PERSONA_OPTS = [False, True]
# Not implemented in CRA
USE_INTEREST_FILTER_OPTS = [False]

# Only the maximum discussion round count is used; rounds > 0 implies use_discussion=True
DISCUSSION_ROUNDS_OPTS = [0]
DISCUSSION_WINDOW_OPTS = [8]
N_AGENTS_OPTS = [1]
SCORE_DECIMALS_OPTS = [1]
DISCUSSION_AFFECTS_SCORE_OPTS = [True]

# Slice of books [LBOOK:RBOOK]; None means "all"
LBOOK, RBOOK = 0, 100


# ============================================================
# Runner config adapter
# ============================================================

def build_cfg(
    output_root: Path,
    base_url: str,
    method: str,
    use_persona: bool,
    use_discussion: bool,
    use_interest: bool,
    discussion_rounds: int,
    discussion_window: int,
    n_agents: int,
    score_decimals: int,
    discussion_affects_score: bool,
    chapter_batch_size: int,
) -> Any:
    """
    Build the configuration object expected by src.runner.evaluate_single_book.
    The runner uses attribute access rather than raw dicts.
    """
    return SimpleNamespace(
        llm=SimpleNamespace(
            base_url=str(base_url),
            api_key_env=API_KEY_ENV,
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            top_p=LLM_TOP_P,
            max_tokens=LLM_MAX_TOKENS,
            timeout_sec=LLM_TIMEOUT_SEC,
            retry_max_attempts=RETRY_MAX_ATTEMPTS,
            retry_base_sleep_sec=RETRY_BASE_SLEEP_SEC,
            retry_max_sleep_sec=RETRY_MAX_SLEEP_SEC,
            retry_jitter=RETRY_JITTER,
            fail_fast=FAIL_FAST,
        ),
        experiment=SimpleNamespace(
            method=method,
            use_persona=use_persona,
            use_discussion=use_discussion,
            use_interest_filter=use_interest,
            discussion_rounds=discussion_rounds,
            discussion_window=discussion_window,
            n_agents=n_agents,
            score_decimals=score_decimals,
            discussion_affects_score=discussion_affects_score,
            chapter_batch_size=int(chapter_batch_size),
        ),
        concurrency=SimpleNamespace(
            max_workers=PER_BOOK_AGENT_WORKERS,
        ),
        paths=SimpleNamespace(
            output_root=str(output_root),
            base_eval_root=str(BASE_EVAL_ROOT),
        ),
    )


# ============================================================
# Book-level task: run all experiments for a single book
# ============================================================

def run_all_experiments_for_book(
    book_index: int,
    base_url: str,
    books: List[Dict[str, Any]],
    personas_raw: List[Dict[str, Any]],
    experiments: List[Tuple],
    chapter_batch_size: int,
) -> Tuple[int, str, int, int]:
    """
    For a single book:
    - bind it to one LLM endpoint (base_url),
    - run all experiment configurations sequentially,
    - use per-experiment _DONE.json to support resumability.

    Returns:
        (book_index, book_title, n_ran, n_skipped)
    """
    from src.batch_runner_utils import atomic_write_json  # local import to keep signature focused

    book_record = books[book_index]
    meta = (book_record.get("metadata", {}) or {})
    book_title = str(meta.get("title", "UNKNOWN")).strip() or f"BOOK_{book_index+1}"

    n_ran = 0
    n_skipped = 0

    # Pre-merge chapters once per book (inplace=False to avoid mutating the global list)
    processed_book = batch_merge_chapters(
        book_record,
        batch_size=int(chapter_batch_size),
        inplace=False,
    )

    for exp_local_idx, (m, up, ud, ui, rr, ww, na, sd, das) in enumerate(experiments):
        run_id = make_book_run_id(
            book_title=book_title,
            method=m,
            use_persona=up,
            use_discussion=ud,
            use_interest=ui,
            discussion_rounds=rr,
            discussion_window=ww,
            n_agents=na,
            score_decimals=sd,
            discussion_affects_score=das,
            chapter_batch_size=chapter_batch_size,
        )

        exp_root = OUTPUTS_ROOT / run_id
        should_run, done_path, running_path = prepare_experiment_dir(exp_root)

        if not should_run:
            n_skipped += 1
            continue

        # Optional stagger: only for the first experiment per book, scaled by endpoint index
        if START_STAGGER_SEC > 0 and exp_local_idx == 0:
            try:
                url_idx = QWEN_BASE_URLS.index(str(base_url))
            except ValueError:
                url_idx = 0
            time.sleep(url_idx * float(START_STAGGER_SEC))

        logger = setup_logger(
            str(exp_root / "logs"),
            also_file=True,
            logger_name=f"llm_trace_{run_id}",
        )

        api_key = os.getenv(API_KEY_ENV, "")
        if not api_key:
            raise RuntimeError(f"Environment variable {API_KEY_ENV} is not set.")

        monitor = AdaptiveConcurrencyController(
            min_workers=1,
            max_workers=int(PER_BOOK_AGENT_WORKERS),
        )

        llm = ThreadLocalLLM(
            base_url=str(base_url),
            api_key=api_key,
            model=LLM_MODEL,
            timeout_sec=int(LLM_TIMEOUT_SEC),
            logger=logger,
            retry_max_attempts=int(RETRY_MAX_ATTEMPTS),
            retry_base_sleep_sec=float(RETRY_BASE_SLEEP_SEC),
            retry_max_sleep_sec=float(RETRY_MAX_SLEEP_SEC),
            retry_jitter=float(RETRY_JITTER),
            fail_fast=bool(FAIL_FAST),
            monitor=monitor,
        )

        personas_used = personas_raw[: int(na)]

        atomic_write_json(
            running_path,
            {
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "run_id": run_id,
                "book_index": book_index,
                "book_title": book_title,
                "base_url": str(base_url),
                "grid": {
                    "method": m,
                    "use_persona": up,
                    "use_discussion": ud,
                    "use_interest_filter": ui,
                    "discussion_rounds": rr,
                    "discussion_window": ww,
                    "n_agents": na,
                    "score_decimals": sd,
                    "discussion_affects_score": das,
                    "chapter_batch_size": int(chapter_batch_size),
                },
                "books": 1,
                "agents": len(personas_used),
            },
        )

        logger.info(
            "EXP START | run_id=%s | book=%s | base_url=%s | n_agents=%d | rounds=%d | window=%d "
            "| score_decimals=%d | das=%s | chapter_batch_size=%d",
            run_id,
            book_title,
            str(base_url),
            len(personas_used),
            rr,
            ww,
            sd,
            str(das),
            int(chapter_batch_size),
        )

        cfg = build_cfg(
            output_root=exp_root,
            base_url=base_url,
            method=m,
            use_persona=up,
            use_discussion=ud,
            use_interest=ui,
            discussion_rounds=rr,
            discussion_window=ww,
            n_agents=na,
            score_decimals=sd,
            discussion_affects_score=das,
            chapter_batch_size=chapter_batch_size,
        )

        evaluate_single_book(cfg, llm, logger, processed_book, personas_used)

        atomic_write_json(
            done_path,
            {
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "run_id": run_id,
                "book_index": book_index,
                "book_title": book_title,
            },
        )
        try:
            if running_path.exists():
                running_path.unlink()
        except Exception:
            # Best-effort cleanup only
            pass

        logger.info("EXP END | run_id=%s | book=%s", run_id, book_title)
        n_ran += 1

    return book_index, book_title, n_ran, n_skipped


# ============================================================
# Main orchestration
# ============================================================

def main() -> None:
    safe_mkdir(BATCH_ROOT)
    safe_mkdir(OUTPUTS_ROOT)
    safe_mkdir(BASE_EVAL_ROOT)

    books = read_json(BOOKS_MERGED_JSON)
    if LBOOK is not None and RBOOK is not None:
        books = books[LBOOK:RBOOK]

    personas_raw = read_json(PERSONAS_JSON)

    experiments = build_experiments_grid(
        methods=METHODS,
        use_persona_opts=USE_PERSONA_OPTS,
        use_interest_filter_opts=USE_INTEREST_FILTER_OPTS,
        discussion_rounds_opts=DISCUSSION_ROUNDS_OPTS,
        discussion_window_opts=DISCUSSION_WINDOW_OPTS,
        n_agents_opts=N_AGENTS_OPTS,
        score_decimals_opts=SCORE_DECIMALS_OPTS,
        discussion_affects_score_opts=DISCUSSION_AFFECTS_SCORE_OPTS,
        chapter_batch_size=CHAPTER_BATCH_SIZE,
    )

    endpoint_pool, slots_by_url = build_endpoint_pool(
        base_urls=QWEN_BASE_URLS,
        default_slots=int(QWEN_TASKS_PER_ENDPOINT),
        slots_list=QWEN_TASKS_PER_ENDPOINT_LIST,
        slots_map=QWEN_TASKS_PER_ENDPOINT_MAP,
    )

    n_books = len(books)
    total_slots = int(endpoint_pool.qsize())
    max_workers = min(int(MAX_EXPERIMENT_WORKERS), int(total_slots), int(n_books))

    print(f"[BATCH] batch_root={BATCH_ROOT}")
    print(f"[BATCH] outputs_root={OUTPUTS_ROOT}")
    print(f"[BATCH] base_eval_root={BASE_EVAL_ROOT}")
    print(f"[BATCH] books={n_books} personas={len(personas_raw)}")
    print(f"[BATCH] experiments_per_book={len(experiments)}")
    print(f"[BATCH] chapter_batch_size={CHAPTER_BATCH_SIZE}")
    print(f"[BATCH] qwen_endpoints={len(QWEN_BASE_URLS)}")
    print(f"[BATCH] endpoint_slots={slots_by_url}")
    print(f"[BATCH] total_slots={total_slots} | max_workers={max_workers}")

    def _run_book_with_endpoint_slot(book_idx: int) -> Tuple[int, str, int, int]:
        """
        Acquire an endpoint token, run the book-level task, then return the token.
        This enforces per-endpoint capacity constraints.
        """
        base_url = endpoint_pool.get()
        try:
            return run_all_experiments_for_book(
                book_index=book_idx,
                base_url=base_url,
                books=books,
                personas_raw=personas_raw,
                experiments=experiments,
                chapter_batch_size=CHAPTER_BATCH_SIZE,
            )
        finally:
            endpoint_pool.put(base_url)

    done_books = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_book_with_endpoint_slot, idx) for idx in range(n_books)]

        for fu in as_completed(futs):
            try:
                book_idx, book_title, n_ran, n_skipped = fu.result()
            except Exception as e:
                done_books += 1
                print(f"[{done_books}/{n_books}] BOOK FUTURE FAILED: {type(e).__name__}: {e}")
                continue

            done_books += 1
            print(
                f"[{done_books}/{n_books}] BOOK DONE {book_title} | "
                f"exps_ran={n_ran} | exps_skipped={n_skipped}"
            )

    print(f"[BATCH] ALL BOOKS DONE. Raw outputs under: {OUTPUTS_ROOT}")
    print(f"[BATCH] Base eval cache under: {BASE_EVAL_ROOT}")


if __name__ == "__main__":
    main()
