from __future__ import annotations


# === test_kv_cache_memory.py ===
import asyncio
import copy
import json

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, ContextConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.context.memory import SharedKVCacheMemory32K
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame


class PrefixRecordingLLM:
    """Records the exact `messages` list on every fast and slow call to verify 100% prefix reuse."""

    def __init__(self):
        self.calls: list[tuple[str, list[dict]]] = []
        self.last_usage = {}
        self.last_ttft_ms = 5.0
        self._fast_i = 0
        self._ref_i = 0

    async def stream_fast_action(self, messages):
        self.calls.append(("fast", copy.deepcopy(messages)))
        self._fast_i += 1
        self.last_usage = {"prompt_tokens": 1000 * self._fast_i}
        yield 'click 240 175\ntype "hello"\ndone "typed"\n' if self._fast_i == 1 else 'press return\ndone "submitted"\n'

    async def reflect_low_thinking(self, messages) -> LLMCallResult:
        self.calls.append(("reflect", copy.deepcopy(messages)))
        self._ref_i += 1
        if self._ref_i == 1:
            body = json.dumps({
                "task_completed": False,
                "should_continue": True,
                "next_action_plan": "Press return to submit search",
                "reason": "Typed query, need to press return",
                "confidence": 0.91,
            })
        else:
            body = json.dumps({
                "task_completed": True,
                "should_continue": False,
                "next_action_plan": "",
                "reason": "Search submitted and results visible",
                "confidence": 0.97,
            })
        return LLMCallResult(content=body, reasoning_content="low-think check", elapsed_ms=10.0, usage={"prompt_tokens": 1500 * self._ref_i})

    async def aclose(self):
        return None


def test_fast_and_slow_calls_achieve_100_percent_kv_cache_prefix_match_and_persist_history(tmp_path):
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    llm = PrefixRecordingLLM()
    history = HistoryStore(tmp_path, session_id="prefix-test")

    def frame_provider(seq: int) -> ScreenFrame:
        return ScreenFrame(jpeg_bytes=f"fake-jpeg-{seq}".encode(), width=896, height=560, seq=seq)

    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), history=history, frame_provider=frame_provider)
    res = asyncio.run(rt.submit_text("search hello", wait=True))

    assert res["status"] == "completed"
    assert len(llm.calls) == 4  # fast1 -> reflect1 -> fast2 -> reflect2
    assert [kind for kind, _ in llm.calls] == ["fast", "reflect", "fast", "reflect"]

    # Every call N must contain call N-1's EXACT message prefix byte-for-byte + assistant reply!
    for i in range(1, len(llm.calls)):
        prev_msgs = llm.calls[i - 1][1]
        curr_msgs = llm.calls[i][1]
        assert curr_msgs[: len(prev_msgs)] == prev_msgs, f"Prefix diverged between call {i-1} and {i}"
        assert curr_msgs[len(prev_msgs)]["role"] == "assistant"
        assert curr_msgs[-1]["role"] == "user"
        # Strict role alternation: system, user, assistant, user, assistant, ...
        roles = [m["role"] for m in curr_msgs]
        assert roles[0] == "system"
        assert all(roles[k] == ("user" if k % 2 == 1 else "assistant") for k in range(1, len(roles)))

    assert rt.memory.prefix_epoch == 0  # Zero cache invalidations during this run
    assert rt.memory.stats()["initial_frame_pinned"] is True

    # Verify history.txt and timestamped frame files were persisted on disk
    hist_text = history.history_path.read_text(encoding="utf-8")
    assert "[SCREENSHOT:initial]" in hist_text
    assert "[SCREENSHOT:after_step_1]" in hist_text
    assert "[FAST_ACTION step=1" in hist_text
    assert "[LOW_THINK_REFLECT step=1" in hist_text
    assert len(list(history.frames_dir.glob("*.jpg"))) >= 3


def test_short_window_10_screenshots_zero_eviction_100_percent_prefix_hit():
    """Proves pure window-size management guarantees 100% KV-cache prefix hit across
    10+ multimodal turns inside 32K (never prematurely stripping images at step 4)."""
    mem = SharedKVCacheMemory32K("Immutable system prompt", ContextConfig(max_tokens=32768, reserve_output_tokens=2048))
    init_frame = ScreenFrame(jpeg_bytes=b"init", width=896, height=582, seq=1)
    mem.append_user("Initial goal", frame=init_frame, pinned=True)
    mem.append_assistant("click 100 100")

    prev = mem.messages()
    for i in range(2, 12):
        f = ScreenFrame(jpeg_bytes=f"f{i}".encode(), width=896, height=582, seq=i)
        evicted = mem.append_user(f"Step {i} post-action frame", frame=f)
        assert evicted is False
        curr = mem.messages()
        assert curr[: len(prev)] == prev, f"Short-window prefix broke at step {i}"
        mem.append_assistant(f"click {i} {i}")
        prev = mem.messages()

    stats = mem.stats()
    assert stats["prefix_epoch"] == 0
    assert stats["evicted_turns"] == 0
    assert stats["attached_images"] == 11
    assert stats["initial_frame_pinned"] is True


def test_hysteresis_block_rollover_with_compaction_summary_and_background_prefill(tmp_path):
    # 1. Default window is 128K, auto-clamped cleanly if server advertises 32K
    mem_128k = SharedKVCacheMemory32K("Immutable system prompt", ContextConfig())
    assert mem_128k.effective_max_tokens == 131072
    assert mem_128k.set_server_max_model_len(32768) == 32768

    # 2. Small budget rollover keeps Message 0 (system) + compaction summary + recent fast/slow tail
    mem = SharedKVCacheMemory32K(
        "Immutable system prompt",
        ContextConfig(
            max_tokens=4096,
            reserve_output_tokens=512,
            evict_high_ratio=0.85,
            rollover_idle_ratio=0.80,
            evict_target_ratio=0.50,
            pin_prefix_tokens=0,
            keep_initial_frame=False,
            compact_evicted_summary=True,
            image_token_estimate=512,
        ),
    )
    for i in range(1, 18):
        f = ScreenFrame(jpeg_bytes=f"f{i}".encode(), width=640, height=480, seq=i)
        mem.append_user(f"Step {i} unique_fact_{i} " + ("detail " * 25), frame=f)
        mem.append_assistant(f"click {i} {i}")

    msgs = mem.messages()
    roles = [m["role"] for m in msgs]
    assert roles[0] == "system"
    assert msgs[0]["content"] == "Immutable system prompt"
    assert all(roles[k] == ("user" if k % 2 == 1 else "assistant") for k in range(1, len(roles)))
    stats = mem.stats()
    assert stats["has_compaction_summary"] is True
    assert stats["evicted_turns"] > 0
    assert stats["needs_prefill"] is True
    assert stats["estimated_tokens"] <= stats["input_budget"]

    # 3. Verify background warm re-prefill triggers automatically after model output finishes!
    prefill_calls = []

    class PrefillTrackingLLM(PrefixRecordingLLM):
        async def detect_max_model_len(self):
            return 131072

        async def prefill_cache(self, messages):
            prefill_calls.append(copy.deepcopy(messages))
            return 12.5

    async def _run():
        cfg = AppConfig(
            vad=VADConfig(backend="energy"),
            context=ContextConfig(
                max_tokens=4096,
                reserve_output_tokens=512,
                evict_high_ratio=0.90,
                rollover_idle_ratio=0.25,  # Trigger idle rollover right after task finishes
                evict_target_ratio=0.15,
                prefill_on_rollover=True,
            ),
        )
        llm = PrefillTrackingLLM()
        hist = HistoryStore(tmp_path, session_id="prefill-test")
        rt = SkyDiveRuntime(
            cfg,
            llm=llm,
            asr=MockASR(),
            history=hist,
            frame_provider=lambda seq: ScreenFrame(jpeg_bytes=f"img-{seq}".encode(), width=896, height=560, seq=seq),
        )
        res = await rt.submit_text("search hello", wait=True)
        assert res["status"] == "completed"
        if rt._prefill_task is not None:
            await rt._prefill_task
        assert len(prefill_calls) == 1
        assert prefill_calls[0][0]["role"] == "system"
        assert rt.memory.stats()["prefill_count"] == 1
        assert rt.memory.stats()["needs_prefill"] is False
        assert "search hello" in hist.search("search hello")
        await rt.aclose()

    asyncio.run(_run())


def test_interrupt_during_fast_or_slow_preserves_100_percent_kv_cache_prefix(tmp_path):
    calls: list[tuple[str, list[dict]]] = []

    class SlowReflectInterruptLLM:
        def __init__(self):
            self.last_usage = {}
            self.last_ttft_ms = 2.0
            self.reflect_started = asyncio.Event()
            self.n = 0

        async def stream_fast_action(self, messages):
            calls.append(("fast", copy.deepcopy(messages)))
            self.n += 1
            yield 'click 100 200\ndone "clicked"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            calls.append(("reflect", copy.deepcopy(messages)))
            if self.n == 1:
                self.reflect_started.set()
                await asyncio.sleep(5.0)  # Will be interrupted by new user command!
            return LLMCallResult(
                content=json.dumps({
                    "task_completed": True,
                    "should_continue": False,
                    "next_action_plan": "",
                    "reason": "Completed new task",
                    "reply": "Done",
                    "confidence": 0.99,
                }),
                elapsed_ms=4.0,
            )

        async def aclose(self):
            return None

    async def _run():
        llm = SlowReflectInterruptLLM()
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        rt = SkyDiveRuntime(
            cfg,
            llm=llm,
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="interrupt-test"),
            frame_provider=lambda seq: ScreenFrame(jpeg_bytes=f"f{seq}".encode(), width=800, height=500, seq=seq),
        )
        await rt.submit_text("first task", wait=False)
        await asyncio.wait_for(llm.reflect_started.wait(), timeout=2.0)
        # Barge-in while slow reflector is mid-inference!
        res2 = await rt.submit_text("second urgent task", wait=True)
        assert res2["status"] == "completed"

        # Verify 100% prefix match across ALL 4 calls (fast1 -> reflect1[cancelled] -> fast2 -> reflect2)!
        assert [k for k, _ in calls] == ["fast", "reflect", "fast", "reflect"]
        for i in range(1, len(calls)):
            prev_m, curr_m = calls[i - 1][1], calls[i][1]
            assert curr_m[: len(prev_m)] == prev_m, f"Prefix broke after interrupt between call {i-1} and {i}"
        # Verify interrupted reflect committed valid 3-key JSON
        interrupted_reply = calls[2][1][len(calls[1][1])]
        assert interrupted_reply["role"] == "assistant"
        assert json.loads(interrupted_reply["content"]) == {
            "task_completed": False,
            "should_continue": False,
            "next_action_plan": "interrupted by user",
        }
        await rt.aclose()

    asyncio.run(_run())


def test_interrupt_during_fast_stream_commits_partial_actions_and_preserves_prefix(tmp_path):
    calls: list[tuple[str, list[dict]]] = []

    class SlowFastStreamLLM:
        def __init__(self):
            self.last_usage = {}
            self.last_ttft_ms = 2.0
            self.first_line_emitted = asyncio.Event()
            self.n = 0

        async def stream_fast_action(self, messages):
            calls.append(("fast", copy.deepcopy(messages)))
            self.n += 1
            if self.n == 1:
                yield 'open_app "Safari"\n'
                await asyncio.sleep(0.03)
                self.first_line_emitted.set()
                await asyncio.sleep(5.0)  # Interrupted mid-stream before line 2!
                yield 'click 500 500\n'
            else:
                yield 'say "Switched to new command"\n'
                yield 'done "switched"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            calls.append(("reflect", copy.deepcopy(messages)))
            return LLMCallResult(
                content=json.dumps({
                    "task_completed": True,
                    "should_continue": False,
                    "next_action_plan": "",
                    "reason": "Switched cleanly",
                    "reply": "",
                    "confidence": 0.99,
                }),
                elapsed_ms=3.0,
            )

        async def aclose(self):
            return None

    async def _run():
        llm = SlowFastStreamLLM()
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        rt = SkyDiveRuntime(
            cfg,
            llm=llm,
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="fast-interrupt-test"),
            frame_provider=lambda seq: ScreenFrame(jpeg_bytes=f"f{seq}".encode(), width=800, height=500, seq=seq),
        )
        await rt.submit_text("open safari and browse", wait=False)
        await asyncio.wait_for(llm.first_line_emitted.wait(), timeout=2.0)
        res2 = await rt.submit_text("actually stop and just reply", wait=True)
        assert res2["status"] == "completed"

        # calls: fast1 (interrupted after open_app) -> fast2 (say + done completes cleanly with 0 slow calls!)
        assert [k for k, _ in calls] == ["fast", "fast"]
        assert calls[1][1][: len(calls[0][1])] == calls[0][1]
        # Verify the partial executed line was faithfully committed into the assistant turn!
        committed = calls[1][1][len(calls[0][1])]
        assert committed["role"] == "assistant"
        assert 'open_app "Safari"' in committed["content"]
        assert "# interrupted by user" in committed["content"]
        await rt.aclose()

    asyncio.run(_run())


def test_fast_closed_loop_runs_multiple_steps_before_single_slow_reflect(tmp_path):
    """Fast model should receive post-action screenshots and loop until it emits `done`/stops,
    calling the slow reflector ONLY ONCE at the end while preserving 100% KV-cache prefix."""
    calls: list[tuple[str, list[dict]]] = []

    class ClosedLoopLLM:
        def __init__(self):
            self.last_usage = {}
            self.last_ttft_ms = 3.0
            self.n = 0

        async def stream_fast_action(self, messages):
            calls.append(("fast", copy.deepcopy(messages)))
            self.n += 1
            if self.n == 1:
                yield "click 200 300\n"
            elif self.n == 2:
                yield 'type "Sun Yanzi"\npress return\n'
            else:
                yield 'done "opened and searched"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            calls.append(("reflect", copy.deepcopy(messages)))
            return LLMCallResult(
                content=json.dumps({
                    "task_completed": True,
                    "should_continue": False,
                    "next_action_plan": "",
                }),
                elapsed_ms=5.0,
            )

        async def aclose(self):
            return None

    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.agent.fast_burst_max_steps = 6
    rt = SkyDiveRuntime(
        cfg,
        llm=ClosedLoopLLM(),
        asr=MockASR(),
        history=HistoryStore(tmp_path, session_id="fast-closed-loop"),
        frame_provider=lambda seq: ScreenFrame(jpeg_bytes=f"frame-{seq}".encode(), width=896, height=582, seq=seq),
    )
    res = asyncio.run(rt.submit_text("search Sun Yanzi", wait=True))

    assert res["status"] == "completed"
    # Fast ran 3 consecutive closed-loop GUI steps (fast -> screenshot -> fast -> screenshot -> fast done),
    # then Slow Planner/Verifier ALWAYS runs ONCE at the end of GUI tasks to verify quality & completeness!
    assert [k for k, _ in calls] == ["fast", "fast", "fast", "reflect"]
    for i in range(1, len(calls)):
        prev_m, curr_m = calls[i - 1][1], calls[i][1]
        assert curr_m[: len(prev_m)] == prev_m, f"Prefix broke between call {i-1} and {i}"
    asyncio.run(rt.aclose())

    # Now verify slow reflector escalates on a 2-step oscillation loop (A -> B -> A -> B) AND carries active_plan!
    calls2: list[tuple[str, list[dict]]] = []

    class StuckFastLLM:
        def __init__(self):
            self.last_usage = {}
            self.last_ttft_ms = 2.0
            self.n = 0

        async def stream_fast_action(self, messages):
            calls2.append(("fast", copy.deepcopy(messages)))
            self.n += 1
            if self.n <= 4:
                yield "click 200 300\n" if self.n % 2 == 1 else "hotkey cmd+z\n"
            elif self.n == 5:
                yield "click 400 500\n"
            else:
                yield 'done "switched strategy and finished"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            calls2.append(("reflect", copy.deepcopy(messages)))
            if len([k for k, _ in calls2 if k == "reflect"]) == 1:
                return LLMCallResult(
                    content=json.dumps({
                        "task_completed": False,
                        "should_continue": True,
                        "next_action_plan": "1. Click Insert at (400, 500). 2. Pick Shape and draw.",
                    }),
                    elapsed_ms=4.0,
                )
            return LLMCallResult(
                content=json.dumps({
                    "task_completed": True,
                    "should_continue": False,
                    "next_action_plan": "",
                }),
                elapsed_ms=4.0,
            )

        async def aclose(self):
            return None

    cfg2 = AppConfig(vad=VADConfig(backend="energy"))
    cfg2.agent.fast_burst_max_steps = 6
    rt2 = SkyDiveRuntime(
        cfg2,
        llm=StuckFastLLM(),
        asr=MockASR(),
        history=HistoryStore(tmp_path, session_id="fast-escalate"),
        frame_provider=lambda seq: ScreenFrame(jpeg_bytes=f"f-{seq}".encode(), width=896, height=582, seq=seq),
    )
    res2 = asyncio.run(rt2.submit_text("draw a flower", wait=True))
    assert res2["status"] == "completed"
    # 4 steps form A->B->A->B oscillation -> reflect1 -> fast5 (click 400 500) -> fast6 (sees active_plan + emits done) -> reflect2!
    assert [k for k, _ in calls2] == ["fast", "fast", "fast", "fast", "reflect", "fast", "fast", "reflect"]
    # Verify fast6 STILL received `Active plan from planner:` from reflect1!
    fast6_user = calls2[6][1][-1]["content"]
    fast6_text = fast6_user if isinstance(fast6_user, str) else " ".join(p.get("text", "") for p in fast6_user if isinstance(p, dict))
    assert "Active plan from planner:" in fast6_text and "Pick Shape and draw" in fast6_text
    for i in range(1, len(calls2)):
        assert calls2[i][1][: len(calls2[i - 1][1])] == calls2[i - 1][1]
    asyncio.run(rt2.aclose())


# === test_history_recall.py ===
"""Tests for structured memory (`events.jsonl`), interval recall (time & turn/seq ranges + screenshots),
and slow-model controlled bash execution (`run_bash`)."""
import asyncio
import json
import sys
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, AsyncIterator

from PIL import Image

from skydive_agent.actions.bash_tool import parse_bash_directive, run_safe_bash
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig
from skydive_agent.context.history_store import HistoryStore, parse_recall_directive
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame


def _jpeg(color: tuple[int, int, int], size: tuple[int, int] = (320, 180)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def test_parse_recall_and_bash_directives() -> None:
    r1 = parse_recall_directive("recall_history 08:25:00 08:26:30")
    assert r1 and r1["start"] == "08:25:00" and r1["end"] == "08:26:30" and r1["range_kind"] is None

    r2 = parse_recall_directive('recall_history 08:25-08:27 "arxiv"')
    assert r2 and r2["start"] == "08:25" and r2["end"] == "08:27" and r2["keyword"] == "arxiv"

    r3 = parse_recall_directive("recall_history 2026-12-16 08:25:00 2026-12-16 08:26:30")
    assert r3 and r3["start"] == "2026-12-16 08:25:00" and r3["end"] == "2026-12-16 08:26:30"

    r4 = parse_recall_directive("recall_history last 5m")
    assert r4 and r4["last_seconds"] == 300.0

    r5 = parse_recall_directive("recall_history turns 2-5")
    assert r5 and r5["range_kind"] == "entries" and r5["range_start"] == 2 and r5["range_end"] == 5

    r6 = parse_recall_directive("recall_history seq 3..7")
    assert r6 and r6["range_kind"] == "seq" and r6["range_start"] == 3 and r6["range_end"] == 7

    assert parse_recall_directive("click 400 300") is None

    assert parse_bash_directive("run_bash ls -la frames/") == "ls -la frames/"
    assert parse_bash_directive('bash "grep arxiv history.txt"') == "grep arxiv history.txt"
    assert parse_bash_directive("click 100 200") is None


def test_history_store_events_jsonl_and_time_or_index_range_recall(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "runs", session_id="s_recall_test")

    t1 = datetime(2026, 12, 16, 8, 25, 10).timestamp()
    t2 = datetime(2026, 12, 16, 8, 25, 25).timestamp()
    t3 = datetime(2026, 12, 16, 8, 25, 45).timestamp()
    t4 = datetime(2026, 12, 16, 8, 28, 0).timestamp()

    store.log_user_input("Open arxiv paper", source="voice", ts=t1)
    store.save_frame(ScreenFrame(jpeg_bytes=_jpeg((200, 40, 40)), width=320, height=180, seq=1, ts=t1), label="initial")
    store._append_line("[2026-12-16 08:25:20.100] [FAST_ACTION step=1 ttft=280.0ms]")
    store._append_line('  - [2026-12-16 08:25:20.200] open_url "https://arxiv.org/abs/2609.19969" -> OK (120.0ms)')
    store.save_frame(ScreenFrame(jpeg_bytes=_jpeg((40, 200, 40)), width=320, height=180, seq=2, ts=t2), label="after_step_1")
    store._append_line("[2026-12-16 08:25:40.000] [FAST_ACTION step=2 ttft=260.0ms]")
    store._append_line("  - [2026-12-16 08:25:40.100] click 1266 256 -> OK (45.0ms)")
    store.save_frame(ScreenFrame(jpeg_bytes=_jpeg((40, 40, 200)), width=320, height=180, seq=3, ts=t3), label="after_step_2")

    # Outside the 08:25:00..08:26:00 window
    store.log_user_input("Open Calculator", source="voice", ts=t4)
    store.save_frame(ScreenFrame(jpeg_bytes=_jpeg((200, 200, 40)), width=320, height=180, seq=4, ts=t4), label="later")

    # Structured events.jsonl written alongside history.txt
    assert store.events_path.is_file()
    jsonl_rows = [json.loads(ln) for ln in store.events_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(r["kind"] == "user_input" and "arxiv" in r["text"] for r in jsonl_rows)
    assert any(r["kind"] == "screenshot" and r["seq"] == 3 for r in jsonl_rows)

    # Session index advertises entry count + recent goals
    idx = store.session_index()
    assert "entries=1.." in idx and "Open arxiv paper" in idx

    # Time-window recall returns BOTH actions AND sampled screenshots
    res = store.recall_window("08:25:00", "08:26:00", max_images=2)
    assert res.total_matched_frames == 3
    assert [f.seq for f in res.frames] == [1, 3]
    joined = "\n".join(res.lines)
    assert "Open arxiv paper" in joined
    assert 'open_url "https://arxiv.org/abs/2609.19969"' in joined
    assert "Open Calculator" not in joined

    # Entry/turn-range recall (`entries 1..3`)
    res_entries = store.recall_window(range_kind="entries", range_start=1, range_end=3, max_images=4)
    assert "Open arxiv paper" in "\n".join(res_entries.lines)
    assert "Open Calculator" not in "\n".join(res_entries.lines)
    assert [f.seq for f in res_entries.frames] == [1]

    # Frame seq-range recall (`seq 2..3`)
    res_seq = store.recall_window(range_kind="seq", range_start=2, range_end=3, max_images=4)
    assert [f.seq for f in res_seq.frames] == [2, 3]
    assert "click 1266 256" in "\n".join(res_seq.lines)


def test_run_safe_bash_blocks_dangerous_commands(tmp_path: Path) -> None:
    import sys

    blocked = asyncio.run(run_safe_bash("rm -rf /", cwd=tmp_path))
    assert blocked.blocked is True and blocked.exit_code == -1

    ok = asyncio.run(run_safe_bash("echo hello_skydive", cwd=tmp_path))
    assert ok.blocked is False and ok.exit_code == 0 and "hello_skydive" in ok.stdout

    # Multi-line heredoc directive must be preserved verbatim (not truncated to line 1)
    heredoc_plan = "run_bash cat <<'EOF' > sample.py\ndef add(a, b):\n    return a + b\nEOF"
    parsed_cmd = parse_bash_directive(heredoc_plan)
    assert parsed_cmd is not None and "return a + b" in parsed_cmd and parsed_cmd.endswith("EOF")
    if sys.platform != "win32":
        hd = asyncio.run(run_safe_bash(parsed_cmd, cwd=tmp_path))
        assert hd.exit_code == 0 and "return a + b" in (tmp_path / "sample.py").read_text(encoding="utf-8")
    else:
        win_multi = parse_bash_directive("run_bash echo def add(a, b):> sample.py & echo     return a + b>> sample.py")
        assert win_multi is not None
        hd = asyncio.run(run_safe_bash(win_multi, cwd=tmp_path))
        assert hd.exit_code == 0 and "return a + b" in (tmp_path / "sample.py").read_text(encoding="utf-8")


class _RecallAndBashSlowLLM:
    """Mock LLM: slow model calls `recall_history`, then `run_bash` on `events.jsonl`, then finishes."""

    def __init__(self) -> None:
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms: float | None = 12.0
        self.fast_calls = 0
        self.reflect_calls: list[list[dict[str, Any]]] = []

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        self.fast_calls += 1
        if self.fast_calls == 1:
            yield "click 100 100\n"
        else:
            yield 'done "verified from recalled history and bash"\n'

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        self.reflect_calls.append(list(messages))
        n = len(self.reflect_calls)
        if n == 1:
            return LLMCallResult(
                content='{"task_completed": false, "should_continue": true, "next_action_plan": "recall_history last 10m"}'
            )
        if n == 2:
            bash_cmd = "findstr /n . history.txt events.jsonl" if sys.platform == "win32" else "wc -l history.txt events.jsonl"
            return LLMCallResult(
                content=json.dumps({"task_completed": False, "should_continue": True, "next_action_plan": f"run_bash {bash_cmd}"})
            )
        return LLMCallResult(
            content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}'
        )

    async def aclose(self) -> None:
        return None


def test_slow_model_end_to_end_recall_and_bash_preserves_kv_prefix(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.reflect_mode = "always"
    cfg.agent.allow_slow_bash = True

    store = HistoryStore(cfg.context.runs_dir, session_id="s_e2e_recall_bash")
    t_old = datetime.now().timestamp() - 120.0
    store.log_user_input("Earlier experiment spreadsheet", source="voice", ts=t_old)
    store.save_frame(ScreenFrame(jpeg_bytes=_jpeg((120, 80, 220)), width=320, height=180, seq=90, ts=t_old), label="earlier")
    store.log_actions(
        1,
        'open_app "Numbers"',
        [ActionResult(command=ActionCommand(raw='open_app "Numbers"', verb="open_app", args={"app": "Numbers"}), ok=True)],
    )

    llm = _RecallAndBashSlowLLM()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), history=store)
    rt.update_frame(_jpeg((30, 30, 30)), 320, 180, label="current")

    events: list[str] = []
    rt.on_event(lambda ev: events.append(ev.type))

    res = asyncio.run(rt.submit_text("Verify earlier actions, screenshots, and log line count", source="text", wait=True))
    assert res["status"] == "completed"
    assert "history.recalled" in events
    assert "bash.result" in events
    assert len(llm.reflect_calls) == 3

    # Strict 100% Append-Only KV prefix preservation across ALL 3 slow-model turns!
    m1, m2, m3 = llm.reflect_calls
    assert m2[: len(m1)] == m1
    assert m3[: len(m2)] == m2

    # Turn 2 received BOTH recalled action text AND recalled screenshot image_url
    recalled_user_msg = m2[-1]
    assert isinstance(recalled_user_msg["content"], list)
    text_parts = [p["text"] for p in recalled_user_msg["content"] if p.get("type") == "text"]
    img_parts = [p for p in recalled_user_msg["content"] if p.get("type") == "image_url"]
    assert any("Earlier experiment spreadsheet" in tp and 'open_app "Numbers"' in tp for tp in text_parts)
    assert len(img_parts) >= 1

    # Turn 3 received the actual bash stdout from running inside the session directory!
    bash_user_msg = m3[-1]
    assert "[BASH TOOL RESULT]" in str(bash_user_msg["content"])
    assert "history.txt" in str(bash_user_msg["content"])
    assert "events.jsonl" in str(bash_user_msg["content"])
    assert "exit_code=0" in str(bash_user_msg["content"])


def test_fast_escalate_hands_project_inspection_directly_to_slow_bash(tmp_path: Path) -> None:
    """When fast model emits `escalate` (no GUI clicks), `reflect_mode=smart` MUST invoke slow bash."""
    (tmp_path / "demo_file.py").write_text("class DemoWidget:\n    pass\n", encoding="utf-8")

    class _EscalateLLM:
        def __init__(self) -> None:
            self.last_usage: dict[str, Any] = {}
            self.last_ttft_ms: float | None = 10.0
            self.fast_n = 0
            self.slow_n = 0

        async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
            self.fast_n += 1
            if self.fast_n == 1:
                yield 'escalate "inspect local project files via bash"\n'
            else:
                yield 'say "Found DemoWidget in demo_file.py"\ndone "answered"\n'

        async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
            self.slow_n += 1
            if self.slow_n == 1:
                bash_cmd = f'dir "{tmp_path}"' if sys.platform == "win32" else f"ls {tmp_path}"
                return LLMCallResult(
                    content=json.dumps({
                        "task_completed": False,
                        "should_continue": True,
                        "next_action_plan": f"run_bash {bash_cmd}",
                    })
                )
            return LLMCallResult(
                content=json.dumps({
                    "task_completed": False,
                    "should_continue": True,
                    "next_action_plan": 'say "Found DemoWidget in demo_file.py" and done',
                })
            )

        async def aclose(self) -> None:
            return None

    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.reflect_mode = "smart"
    cfg.agent.allow_slow_bash = True

    llm = _EscalateLLM()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR())
    events: list[tuple[str, dict[str, Any]]] = []
    rt.on_event(lambda ev: events.append((ev.type, ev.data)))

    res = asyncio.run(rt.submit_text("Check what files are in the project directory", source="text", wait=True))
    assert res["status"] == "completed"
    assert llm.slow_n == 2  # slow ran bash + returned plan; step 2 pure say skipped extra slow reflect!
    assert any(t == "bash.result" and d["exit_code"] == 0 for t, d in events)
    assert any(t == "assistant.reply" and "DemoWidget" in d["text"] for t, d in events)


def test_slow_task_completed_with_say_plan_still_delivers_reply_and_noop_triggers_slow(tmp_path: Path) -> None:
    """1) Fast `noop` on a real user task must still invoke slow verifier;
    2) If slow sets `task_completed=true` with `say "..."` in `next_action_plan`, the reply is delivered."""

    class _NoopThenSlowSayLLM:
        def __init__(self) -> None:
            self.last_usage: dict[str, Any] = {}
            self.last_ttft_ms: float | None = 8.0
            self.slow_n = 0

        async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
            yield "noop\n"

        async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
            self.slow_n += 1
            return LLMCallResult(
                content=json.dumps({
                    "task_completed": True,
                    "should_continue": False,
                    "next_action_plan": 'say "Your earliest request was opening the browser."',
                })
            )

        async def aclose(self) -> None:
            return None

    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.reflect_mode = "smart"

    llm = _NoopThenSlowSayLLM()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR())
    replies: list[str] = []
    rt.on_event(lambda ev: replies.append(ev.data["text"]) if ev.type == "assistant.reply" else None)

    res = asyncio.run(rt.submit_text("What did I ask first?", source="voice", wait=True))
    assert res["status"] == "completed"
    assert llm.slow_n == 1
    assert replies == ["Your earliest request was opening the browser."]


# === test_persistent_memory.py ===
"""Tests for cross-restart persistent desktop Computer Memory & legacy session recall."""
import asyncio
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any, AsyncIterator

from PIL import Image

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig
from skydive_agent.context.history_store import HistoryStore, parse_recall_directive
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame


def _persist_jpeg(color: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 200), color).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def test_desktop_memory_persists_and_hydrates_across_restarts(tmp_path: Path):
    runs_dir = tmp_path / "runs"

    # Launch #1: record frames, user inputs, and assistant replies in unified `desktop` store
    store1 = HistoryStore(runs_dir, session_id="desktop", include_legacy_sessions=True)
    assert store1.last_frame_seq == 0
    store1.log_user_input("请帮我记下网关端口是 9443", source="voice")
    store1.save_frame(ScreenFrame(jpeg_bytes=_persist_jpeg((20, 60, 120)), width=320, height=200, seq=1), label="initial")
    store1.log_actions(
        1,
        'say "好的，已记住网关端口 9443"\ndone "noted"',
        [
            ActionResult(command=ActionCommand(verb="say", args={"text": "好的，已记住网关端口 9443"}, raw='say "好的，已记住网关端口 9443"'), ok=True),
            ActionResult(command=ActionCommand(verb="done", args={"text": "noted"}, raw='done "noted"'), ok=True),
        ],
    )
    store1.save_frame(ScreenFrame(jpeg_bytes=_persist_jpeg((40, 120, 60)), width=320, height=200, seq=2), label="background_observe")

    # Launch #2 (simulated app restart): new SkyDiveRuntime pointing at same runs_dir
    cfg = AppConfig()
    cfg.context.runs_dir = str(runs_dir)
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    seen_messages: list[list[dict[str, Any]]] = []

    class CaptureLLM:
        last_usage: dict[str, Any] = {}
        last_ttft_ms: float | None = 5.0

        async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
            seen_messages.append(messages)
            yield 'say "你上次记下的网关端口是 9443"\ndone "answered"\n'

        async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}')

        async def aclose(self) -> None:
            return None

    rt2 = SkyDiveRuntime(cfg, llm=CaptureLLM(), asr=MockASR())
    assert rt2.history.session_id == "desktop"
    assert rt2._frame_seq == 2  # continues monotonically instead of overwriting seq_0001
    # Startup digest must already be hydrated into memory before first user query
    init_msgs = rt2.memory.messages()
    assert len(init_msgs) == 3  # system + prior_memory_digest(user) + prior_memory_ack(assistant)
    assert "PERSISTENT COMPUTER MEMORY" in init_msgs[1]["content"]
    assert "9443" in init_msgs[1]["content"]

    # Recall across restart must return both previous text AND original screenshot frames
    recalled = rt2.history.recall_window(keyword="9443")
    assert recalled.total_matched_lines >= 1
    assert len(recalled.frames) >= 1

    # Running a turn in Launch #2 sees the hydrated prior memory in prompt messages
    res = asyncio.run(rt2.submit_text("我上次让你记的端口是多少？"))
    assert res["status"] == "completed"
    assert seen_messages and "9443" in str(seen_messages[0])


def test_unified_desktop_memory_recalls_legacy_sessions_and_dates(tmp_path: Path):
    runs_dir = tmp_path / "runs"

    # Legacy session folder from yesterday
    yesterday = datetime.now() - timedelta(days=1)
    y_ts = yesterday.timestamp()
    legacy = HistoryStore(runs_dir, session_id="s_legacy_prev")
    legacy.log_user_input("帮我在桌面画一个喜羊羊", source="voice", ts=y_ts)
    legacy.save_frame(
        ScreenFrame(jpeg_bytes=_persist_jpeg((200, 80, 80)), width=320, height=200, seq=7, ts=y_ts + 1.0),
        label="initial",
    )
    legacy.log_actions(
        1,
        'say "画好啦，这是喜羊羊～"',
        [ActionResult(command=ActionCommand(verb="say", args={"text": "画好啦，这是喜羊羊～"}, raw='say "画好啦，这是喜羊羊～"'), ok=True)],
    )

    # New unified desktop store must discover & recall legacy session logs + screenshots
    desktop = HistoryStore(runs_dir, session_id="desktop", include_legacy_sessions=True)
    digest = desktop.build_startup_digest()
    assert "喜羊羊" in digest

    # Keyword recall across legacy folders
    rec_kw = desktop.recall_window(keyword="喜羊羊")
    assert rec_kw.total_matched_lines >= 1
    assert len(rec_kw.frames) == 1
    assert rec_kw.frames[0].seq == 7

    # Date / "昨天" directive parsing & recall
    d_req = parse_recall_directive("recall_history 昨天 喜羊羊")
    assert d_req is not None and d_req["keyword"] == "喜羊羊" and d_req["start"] is not None
    rec_yest = desktop.recall_window(d_req["start"], d_req["end"], keyword=d_req["keyword"])
    assert rec_yest.total_matched_lines >= 1 and len(rec_yest.frames) == 1

    # Isolated API session must NOT see legacy or desktop sessions
    isolated = HistoryStore(runs_dir, session_id="alice_isolated", include_legacy_sessions=False)
    assert isolated.recall_window(keyword="喜羊羊").total_matched_lines == 0


# === test_history_event_identity.py ===
import json

from skydive_agent.context.history_store import HistoryStore


def _events(store):
    return [json.loads(line) for line in store.events_path.read_text(encoding="utf-8").splitlines()]


def test_appended_events_have_stable_unique_ids_across_reopened_store(tmp_path):
    first = HistoryStore(tmp_path, session_id="desktop")
    with first.events_path.open("w", encoding="utf-8") as file:
        file.write('{"idx": 1, "kind": "legacy"}\n')
    first.log_user_input("synthetic first", source="text")
    second = HistoryStore(tmp_path, session_id="desktop")
    second.log_user_input("synthetic second", source="text")

    original, a, b = _events(second)
    assert original == {"idx": 1, "kind": "legacy"}  # Never rewrites old logs.
    assert a["idx"] == b["idx"] == 1
    assert len({a["event_id"], b["event_id"]}) == 2
    assert [event["event_id"] for event in _events(first)[1:]] == [a["event_id"], b["event_id"]]

def test_writer_identity_groups_local_event_numbers_without_ambiguity(tmp_path):
    a = HistoryStore(tmp_path, session_id="desktop")
    b = HistoryStore(tmp_path, session_id="desktop")
    a.log_user_input("A1", source="text")
    b.log_user_input("B1", source="text")
    a.log_user_input("A2", source="text")
    a1, b1, a2 = _events(a)
    assert a1["writer_id"] == a2["writer_id"] != b1["writer_id"]
    assert [e["idx"] for e in (a1, b1, a2)] == [1, 1, 2]
