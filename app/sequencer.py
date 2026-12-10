from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.compiler import CompilationError, RuleCompiler
from app.evaluator import CompiledRuleset
from app.features import HistoryEntry
from app.pipeline import ACK_RESPONSE, BankLedgerState, process_event_in_pipeline
from app.validator import ValidationError, parse_raw_json, validate_event


def canonical_payload(event: dict[str, Any]) -> str:
    """Canonical JSON excluding `received_at`, distinguishing bool from int and ignoring key order."""
    filtered = {k: v for k, v in event.items() if k != "received_at"}
    return json.dumps(filtered, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass
class ProcessedRecord:
    canonical: str
    status: int
    body: dict[str, Any]


@dataclass
class BufferedEvent:
    event: dict[str, Any]
    ts: datetime
    canonical: str
    future: asyncio.Future[tuple[int, dict[str, Any]]]


@dataclass
class SessionState:
    session_id: str
    gap_timeout_ms: int
    ledger: BankLedgerState
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    next_expected_seq: int = 1
    processed: dict[int, ProcessedRecord] = field(default_factory=dict)
    buffer: dict[int, BufferedEvent] = field(default_factory=dict)
    skipped_seqs: set[int] = field(default_factory=set)
    missing_deadlines: dict[int, float] = field(default_factory=dict)
    timer_task: asyncio.Task[None] | None = None
    active_compile_task: asyncio.Task[CompiledRuleset] | None = None


class SessionManager:
    def __init__(
        self,
        compiler: RuleCompiler,
        compile_wait_timeout_s: float = 6.5,
    ) -> None:
        self.compiler = compiler
        self.compile_wait_timeout_s = compile_wait_timeout_s
        self.sessions: dict[str, SessionState] = {}

    def _get_session_accounts(self, session_id: str) -> set[str] | None:
        s = self.sessions.get(session_id)
        if s is None:
            return None
        return set(s.ledger.balances.keys())

    async def handle_raw_request(self, raw_body: bytes) -> tuple[int, dict[str, Any]]:
        # 1. Strict raw validation BEFORE duplicate/stale checks; 400 mutates NO state
        try:
            event = parse_raw_json(raw_body)
            ts = validate_event(event, set(self.sessions.keys()), self._get_session_accounts)
        except ValidationError as err:
            return err.status, {"error": err.code}

        session_id: str = event["session_id"]
        seq: int = event["seq"]
        etype: str = event["type"]
        canon = canonical_payload(event)

        # 2. SESSION_START handling
        if etype == "SESSION_START":
            if session_id in self.sessions:
                session = self.sessions[session_id]
                async with session.lock:
                    rec = session.processed.get(seq)
                    if rec is not None:
                        if rec.canonical == canon:
                            return rec.status, rec.body
                        return 409, {"error": "PAYLOAD_MISMATCH"}
                    return 409, {"error": "STALE_SEQ"}

            cfg = event["config"]
            balances = {acc["account_id"]: acc["balance"] for acc in cfg["accounts"]}
            default_rule = cfg["rules"].get("default", {"decision": "APPROVE", "reason": "NONE"})
            empty_ruleset = CompiledRuleset(
                version=cfg["rules"].get("version", "empty"),
                default_decision=default_rule.get("decision", "APPROVE"),
                default_reason=default_rule.get("reason", "NONE"),
                rules=[],
            )
            ledger = BankLedgerState(
                hold_capacity_per_hour=cfg["hold_capacity_per_hour"],
                balances=balances,
                ruleset=empty_ruleset,
            )
            session = SessionState(
                session_id=session_id,
                gap_timeout_ms=cfg["gap_timeout_ms"],
                ledger=ledger,
            )
            self.sessions[session_id] = session

            async with session.lock:
                status, body = await self._execute_session_start(session, event, ts)
                session.processed[seq] = ProcessedRecord(canonical=canon, status=status, body=body)
                session.next_expected_seq = 2
                return status, body

        # 3. All other events for an existing session
        session = self.sessions[session_id]
        wait_future: asyncio.Future[tuple[int, dict[str, Any]]] | None = None

        async with session.lock:
            # 3a. Already processed -> idempotency check
            if seq in session.processed:
                rec = session.processed[seq]
                if rec.canonical == canon:
                    return rec.status, rec.body
                return 409, {"error": "PAYLOAD_MISMATCH"}

            # 3b. Already buffered -> share Future if same payload
            if seq in session.buffer:
                buf = session.buffer[seq]
                if buf.canonical == canon:
                    wait_future = buf.future
                else:
                    return 409, {"error": "PAYLOAD_MISMATCH"}

            # 3c. Stale / skipped seq
            elif seq in session.skipped_seqs or seq < session.next_expected_seq:
                return 409, {"error": "STALE_SEQ"}

            # 3d. Exact next expected seq -> execute & drain consecutive buffered events
            elif seq == session.next_expected_seq:
                session.missing_deadlines.pop(seq, None)
                status, body = await self._execute_in_order(session, event, ts, canon)
                await self._drain_ready(session)
                self._reschedule_timer(session)
                return status, body

            # 3e. Future seq -> buffer and set per-missing-seq deadlines
            else:
                loop = asyncio.get_running_loop()
                fut: asyncio.Future[tuple[int, dict[str, Any]]] = loop.create_future()
                session.buffer[seq] = BufferedEvent(
                    event=event, ts=ts, canonical=canon, future=fut
                )
                session.missing_deadlines.pop(seq, None)

                now = time.monotonic()
                timeout_s = session.gap_timeout_ms / 1000.0
                for m in range(session.next_expected_seq, seq):
                    if (
                        m not in session.buffer
                        and m not in session.processed
                        and m not in session.skipped_seqs
                        and m not in session.missing_deadlines
                    ):
                        session.missing_deadlines[m] = now + timeout_s

                self._reschedule_timer(session)
                wait_future = fut

        # Await outside session.lock so arriving missing events can acquire the lock
        assert wait_future is not None
        return await wait_future

    async def _await_pending_compile(self, session: SessionState) -> None:
        task = session.active_compile_task
        if task is None:
            return
        try:
            compiled = await asyncio.wait_for(asyncio.shield(task), timeout=6.0)
            session.ledger.ruleset = compiled
            session.active_compile_task = None
        except asyncio.TimeoutError:
            # Never exceed 8s HTTP timeout; keep task running for subsequent events
            pass
        except CompilationError:
            session.active_compile_task = None

    async def _compile_with_budget(
        self, session: SessionState, raw_ruleset: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        compile_task: asyncio.Task[CompiledRuleset] = asyncio.create_task(
            self.compiler.compile_ruleset(raw_ruleset)
        )
        try:
            compiled = await asyncio.wait_for(
                asyncio.shield(compile_task), timeout=self.compile_wait_timeout_s
            )
            session.ledger.ruleset = compiled
            return 200, dict(ACK_RESPONSE)
        except asyncio.TimeoutError:
            # Never timeout at 8s, never return 422 on slow compile: finish in background
            session.active_compile_task = compile_task
            return 200, dict(ACK_RESPONSE)
        except CompilationError:
            return 422, {"error": "COMPILATION_FAILED"}

    async def _execute_session_start(
        self, session: SessionState, event: dict[str, Any], ts: datetime
    ) -> tuple[int, dict[str, Any]]:
        raw_ruleset = event["config"]["rules"]
        status, body = await self._compile_with_budget(session, raw_ruleset)
        # SESSION_START always takes its seq turn and records in history
        session.ledger.events_by_seq[event["seq"]] = event
        session.ledger.history.append(HistoryEntry(seq=event["seq"], ts=ts, event=event))
        return status, body

    async def _execute_in_order(
        self,
        session: SessionState,
        event: dict[str, Any],
        ts: datetime,
        canon: str,
    ) -> tuple[int, dict[str, Any]]:
        seq = event["seq"]
        etype = event["type"]

        # Wait for any background compile before processing rules-dependent events or another update
        if session.active_compile_task is not None and (
            etype == "RULES_UPDATE" or etype in ("TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY")
        ):
            await self._await_pending_compile(session)

        if etype == "RULES_UPDATE":
            status, body = await self._compile_with_budget(session, event["rules"])
            session.ledger.events_by_seq[seq] = event
            session.ledger.history.append(HistoryEntry(seq=seq, ts=ts, event=event))
        else:
            body = process_event_in_pipeline(session.ledger, event, ts)
            status = 200

        session.processed[seq] = ProcessedRecord(canonical=canon, status=status, body=body)
        session.next_expected_seq = seq + 1
        return status, body

    async def _drain_ready(self, session: SessionState) -> None:
        while True:
            nxt = session.next_expected_seq
            if nxt in session.skipped_seqs:
                session.next_expected_seq += 1
                continue
            buf = session.buffer.pop(nxt, None)
            if buf is None:
                break
            session.missing_deadlines.pop(nxt, None)
            res = await self._execute_in_order(session, buf.event, buf.ts, buf.canonical)
            if not buf.future.done():
                buf.future.set_result(res)

    def _reschedule_timer(self, session: SessionState) -> None:
        if session.timer_task is not None and not session.timer_task.done():
            session.timer_task.cancel()
            session.timer_task = None

        if not session.missing_deadlines:
            return

        earliest = min(session.missing_deadlines.values())
        delay = max(0.0, earliest - time.monotonic())
        session.timer_task = asyncio.create_task(self._gap_timer_fire(session, delay))

    async def _gap_timer_fire(self, session: SessionState, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return

        async with session.lock:
            now = time.monotonic()
            expired = [m for m, dl in session.missing_deadlines.items() if dl <= now + 0.005]
            for m in expired:
                session.missing_deadlines.pop(m, None)
                if m not in session.processed and m not in session.buffer:
                    session.skipped_seqs.add(m)

            await self._drain_ready(session)
            self._reschedule_timer(session)
