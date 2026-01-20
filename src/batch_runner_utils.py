# -*- coding: utf-8 -*-
"""
Utility helpers for batch_runner:
- filesystem helpers
- JSON helpers
- endpoint slot pool
- chapter batching
- experiment grid enumeration
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from queue import Queue
from typing import Any, Dict, List, Tuple


# -------------------------
# Basic filesystem / JSON
# -------------------------

def safe_mkdir(p: Path) -> None:
    """Create directory (and parents) if it does not exist."""
    p.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Any:
    """Read a JSON file with UTF-8 encoding."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    """
    Atomically write JSON by first writing to a temporary file
    and then moving it into place.
    """
    safe_mkdir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def sanitize_name(s: str, max_len: int = 180) -> str:
    """Sanitize string to be used as a filename component."""
    bad = '<>:"/\\|?*'
    s = (s or "").strip()
    for ch in bad:
        s = s.replace(ch, "_")
    s = s.strip().strip(".")
    return s[:max_len] if len(s) > max_len else s


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return default


# -------------------------
# Endpoint slot pool
# -------------------------

def build_endpoint_pool(
    base_urls: List[str],
    default_slots: int,
    slots_list: List[int] | None = None,
    slots_map: Dict[str, int] | None = None,
) -> Tuple[Queue, Dict[str, int]]:
    """
    Build a pool of endpoint tokens.

    Each endpoint contributes N tokens, where N is:
    - from slots_list if provided (per-index),
    - else from slots_map if provided (per-URL),
    - else default_slots.

    Tokens are interleaved to avoid synchronized bursts on a single endpoint.
    """
    if not base_urls:
        raise RuntimeError(
            "QWEN_BASE_URLS is empty. Provide LLM endpoints via environment variable QWEN_BASE_URLS."
        )

    slots_by_url: Dict[str, int] = {}

    if slots_list is not None:
        if len(slots_list) != len(base_urls):
            raise RuntimeError(
                f"QWEN_TASKS_PER_ENDPOINT_LIST length ({len(slots_list)}) "
                f"must equal QWEN_BASE_URLS length ({len(base_urls)})."
            )
        for u, s in zip(base_urls, slots_list):
            slots_by_url[u] = max(0, int(s))
    elif slots_map is not None:
        for u in base_urls:
            s = slots_map.get(u, default_slots)
            slots_by_url[u] = max(0, int(s))
    else:
        for u in base_urls:
            slots_by_url[u] = max(0, int(default_slots))

    pool: Queue = Queue()

    max_k = 0
    for u in base_urls:
        max_k = max(max_k, int(slots_by_url.get(u, 0)))

    # Interleaved filling: u0,u1,u2,u0,u1,u2,...
    for i in range(max_k):
        for u in base_urls:
            if i < int(slots_by_url.get(u, 0)):
                pool.put(u)

    if pool.qsize() <= 0:
        raise RuntimeError("All endpoint slots are zero. Check QWEN_TASKS_PER_ENDPOINT configuration.")

    return pool, slots_by_url


# -------------------------
# Chapter batching
# -------------------------

def batch_merge_chapters(book_record: Dict[str, Any], batch_size: int, inplace: bool = True) -> Dict[str, Any]:
    """
    Merge chapters into larger batches.

    - Supports both 'chapter' and 'chapters' keys.
    - Preserves basic metadata and adds bookkeeping fields such as
      '_chapters_original_count' and '_chapters_batched_count'.
    """
    if not isinstance(book_record, dict):
        return book_record
    if batch_size is None or int(batch_size) <= 1:
        return book_record

    chap_key = None
    if isinstance(book_record.get("chapters"), list):
        chap_key = "chapters"
    elif isinstance(book_record.get("chapter"), list):
        chap_key = "chapter"
    else:
        return book_record

    if book_record.get("_chapter_batched") and book_record.get("_chapter_batch_size") == int(batch_size):
        return book_record

    chapters = book_record.get(chap_key, [])
    if not chapters:
        return book_record

    def chap_key_fn(c: Any, idx: int) -> Tuple[int, int]:
        if isinstance(c, dict) and ("Number" in c):
            return (_safe_int(c.get("Number", idx + 1), idx + 1), idx)
        return (idx + 1, idx)

    chapters_sorted = sorted(
        [(c, i) for i, c in enumerate(chapters)],
        key=lambda x: chap_key_fn(x[0], x[1]),
    )
    chapters_sorted = [c for c, _ in chapters_sorted]

    merged: List[Dict[str, Any]] = []
    n = len(chapters_sorted)
    bs = int(batch_size)

    for b_idx, start in enumerate(range(0, n, bs), start=1):
        group = chapters_sorted[start : start + bs]

        nums = []
        for c in group:
            if isinstance(c, dict):
                nums.append(_safe_int(c.get("Number", 0), 0))
        nums = [x for x in nums if x > 0]

        if nums:
            lo, hi = min(nums), max(nums)
            rng_str = f"{lo}-{hi}" if lo != hi else f"{lo}"
        else:
            rng_str = f"{start+1}-{min(start+bs, n)}"

        parts: List[str] = []
        for c in group:
            if not isinstance(c, dict):
                continue
            cnum = c.get("Number", "")
            ctext = str(c.get("text", "") or "")
            head = f"[Chapter {cnum}]".strip()
            if head:
                parts.append(head)
            if ctext:
                parts.append(ctext)

        merged.append(
            {
                "Number": int(b_idx),
                "title": f"Chapters {rng_str}",
                "text": "\n\n".join(parts).strip(),
            }
        )

    target = book_record if inplace else dict(book_record)
    target[chap_key] = merged

    # Normalize both keys for downstream consumers.
    target["chapters"] = merged
    target["chapter"] = merged

    target["_chapter_batched"] = True
    target["_chapter_batch_size"] = int(batch_size)
    target["_chapters_original_count"] = int(len(chapters))
    target["_chapters_batched_count"] = int(len(merged))
    target["_chap_key_used"] = chap_key
    return target


# -------------------------
# Run id builders
# -------------------------

def make_run_id(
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
) -> str:
    """Build an experiment run identifier that is stable and filesystem-safe."""
    return sanitize_name(
        f"m={method}"
        f"__persona={int(use_persona)}"
        f"__disc={int(use_discussion)}"
        f"__interest={int(use_interest)}"
        f"__r={discussion_rounds}"
        f"__w={discussion_window}"
        f"__na={n_agents}"
        f"__sd={score_decimals}"
        f"__das={int(discussion_affects_score)}"
        f"__cbs={int(chapter_batch_size)}"
    )


def make_book_run_id(
    book_title: str,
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
) -> str:
    """Run identifier with an explicit book tag."""
    book_tag = sanitize_name(book_title, max_len=80) or "UNKNOWN_BOOK"
    core = make_run_id(
        method=method,
        use_persona=use_persona,
        use_discussion=use_discussion,
        use_interest=use_interest,
        discussion_rounds=discussion_rounds,
        discussion_window=discussion_window,
        n_agents=n_agents,
        score_decimals=score_decimals,
        discussion_affects_score=discussion_affects_score,
        chapter_batch_size=chapter_batch_size,
    )
    return sanitize_name(f"book={book_tag}__{core}")


# -------------------------
# Experiment grid
# -------------------------

def build_experiments_grid(
    methods: List[str],
    use_persona_opts: List[bool],
    use_interest_filter_opts: List[bool],
    discussion_rounds_opts: List[int],
    discussion_window_opts: List[int],
    n_agents_opts: List[int],
    score_decimals_opts: List[int],
    discussion_affects_score_opts: List[bool],
    chapter_batch_size: int,
) -> List[Tuple]:
    """
    Enumerate the experiment grid.

    Design choice:
    - Only the maximum value of discussion_rounds_opts is used.
    - use_discussion is implied by (rounds > 0).
    """
    exps: List[Tuple] = []
    seen = set()

    rr_max = max([int(x) for x in (discussion_rounds_opts or [0])])
    rr_list = [rr_max]

    for m in methods:
        for up in use_persona_opts:
            up = bool(up)
            for ui in use_interest_filter_opts:
                ui_eff = bool(ui) if up else False

                for rr in rr_list:
                    rr = int(rr)
                    ud = bool(rr > 0)

                    for ww in discussion_window_opts:
                        ww = int(ww)
                        for na in n_agents_opts:
                            na = int(na)
                            for sd in score_decimals_opts:
                                sd = int(sd)
                                for das in discussion_affects_score_opts:
                                    das = bool(das)

                                    key = (m, up, ud, ui_eff, rr, ww, na, sd, das)
                                    if key in seen:
                                        continue
                                    seen.add(key)
                                    exps.append((m, up, ud, ui_eff, rr, ww, na, sd, das))
    return exps


# -------------------------
# Resumability helpers
# -------------------------

def prepare_experiment_dir(exp_root: Path) -> Tuple[bool, Path, Path]:
    """
    Prepare an experiment directory.

    Returns (should_run, done_path, running_path):

    - If _DONE.json exists: should_run=False (skip)
    - If directory exists but has no _DONE.json: it is removed and recreated
    """
    done_path = exp_root / "_DONE.json"
    running_path = exp_root / "_RUNNING.json"

    if done_path.exists():
        return False, done_path, running_path

    if exp_root.exists():
        shutil.rmtree(exp_root, ignore_errors=True)

    safe_mkdir(exp_root)
    safe_mkdir(exp_root / "logs")
    return True, done_path, running_path
