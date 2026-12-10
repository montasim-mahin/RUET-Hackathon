# Night Watch — Real-Time Banking Fraud Rule Engine

**RUET CSE Fest 2K27 · Byte City AI Hackathon (Mission 01 — Online Preliminary)**

A deterministic, high-concurrency, real-time banking fraud rule engine with a **4-Stage Self-Healing LLM Rule Compiler** powered by Google Gemini (`gemini-3.5-flash` primary, `gemini-3.8-flash` backup).

## Architecture Overview

1. **Strict Raw-JSON Validator (`app/validator.py`)**
   - Parses raw request bytes directly (bypassing FastAPI's default 422) to return exact spec-compliant `400` error codes (`MALFORMED_JSON`, `MISSING_FIELD`, `INVALID_FIELD`, `UNKNOWN_TYPE`, `UNKNOWN_SESSION`, `UNKNOWN_ACCOUNT`).
   - Enforces strict JSON integer checking (`bool` is never accepted as `int`), strict `+06:00` whole-second timestamps, and atomic no-state-mutation on invalid requests.
2. **Per-Session Sequencer & OOO Reorder Buffer (`app/sequencer.py`)**
   - 100% isolated `SessionState` per `session_id` with per-session `asyncio.Lock` (zero cross-session contention; single-worker async `uvicorn --workers 1`).
   - Per-missing-`seq` monotonic deadline timer (`gap_timeout_ms`) — prevents chained timeouts when multiple consecutive events drop, and returns `409 STALE_SEQ` for late arrivals.
   - Canonical idempotency excluding `received_at` while preserving strict JSON types (`True != 1`), returning exact stored responses on duplicates and `409 PAYLOAD_MISMATCH` on conflicting payloads.
   - 6.5s compile-time budget guard with seamless background `active_compile_task` await on subsequent events (zero 8s timeouts).
3. **4-Stage Self-Healing Rule Compiler (`app/compiler.py`)**
   - **LLM is used ONLY at compile time (`SESSION_START` / `RULES_UPDATE`), never on live transactions** — completely immune to prompt injection in `memo` fields and sub-millisecond `/decide` runtime latency.
   - **Stage A:** Safe regex outcome extractor (strips quoted strings first to avoid memo keyword interference).
   - **Stage B:** `gemini-3.5-flash` (`temperature=0.0`, `thinking_budget=0`, JSON mode) with full 93-keyword table, Disambiguation Matrix, Undefined Fact Protocol (`unknown.*`), and disk-persisted SHA-256 rule-text cache.
   - **Stage C:** Deterministic AST Verifier (depth, operators, types, exact keyword whitelist, window-number cross-check, quoted-string preservation) + parallel consensus sampling for complex rules + targeted auto-repair.
4. **Exact 8 Built-in Facts & 49 Features Engine (`app/features.py`)**
   - Table-driven implementation of every built-in fact and all 49 `f.*` features from `Night_Watch_Rule_Language.pdf` §2, including inclusive `[t - W, t]` windows, Dhaka timezone (`+06:00`), strict-type distinctness, `null` on missing grouping keys, no-fallback `f.last_*`, and exact 6 include-current features.
5. **Strict-Type AST Evaluator & 7-Step Banking Pipeline (`app/evaluator.py`, `app/pipeline.py`)**
   - Strict JSON type comparison (`bool != int`), NFC Unicode lowercasing for `contains_any` (Bangla-safe), configurable multi-rule resolution, exact `facts` echoing, Dhaka-hour `HOLD` capacity, permanent `FREEZE`, `INTERNAL` transfer crediting, and `ANALYST_VERDICT` handling.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

## Running Tests

```bash
pytest -v -s
```
