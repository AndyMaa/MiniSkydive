from __future__ import annotations


# === test_streaming_dispatch.py ===
import asyncio
import json
import time

from skydive_agent.actions.executor import CallbackExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionResult


def test_fast_actions_execute_while_stream_is_still_generating(tmp_path):
    marks: dict[str, float] = {}

    class SlowSecondLineLLM:
        def __init__(self):
            self.last_usage = {}
            self.last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            yield "click 100 200\n"
            await asyncio.sleep(0.12)
            marks["second_line_yielded"] = time.perf_counter()
            yield 'type "streamed"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(
                content=json.dumps({
                    "task_completed": True,
                    "should_continue": False,
                    "next_action_plan": "",
                    "reason": "done",
                    "confidence": 0.99,
                }),
                elapsed_ms=5.0,
            )

        async def aclose(self):
            return None

    async def exec_cb(cmd, frame):
        if cmd.verb == "click":
            marks["first_cmd_executed"] = time.perf_counter()
        return ActionResult(command=cmd, ok=True, simulated=True)

    rt = SkyDiveRuntime(
        AppConfig(vad=VADConfig(backend="energy")),
        llm=SlowSecondLineLLM(),
        asr=MockASR(),
        executor=CallbackExecutor(exec_cb),
        history=HistoryStore(tmp_path, session_id="stream-test"),
    )
    res = asyncio.run(rt.submit_text("test streaming dispatch", wait=True))
    assert res["status"] == "completed"
    assert len(res["steps"][0]["actions"]) == 2
    # Proves command #1 executed BEFORE command #2 finished streaming from the model!
    assert marks["first_cmd_executed"] < marks["second_line_yielded"]


def test_drawing_primitives_stroke_circle_and_mouse_hold() -> None:
    from skydive_agent.actions.parser import parse_action_line

    c1 = parse_action_line("stroke 500 400 540 350 580 400 540 450 500 400")
    assert c1 is not None and c1.verb == "stroke"
    assert c1.args["points"] == [[500, 400], [540, 350], [580, 400], [540, 450], [500, 400]]

    c2 = parse_action_line("stroke (100,200) (150,250) (200,200)")
    assert c2 is not None and c2.verb == "stroke"
    assert c2.args["points"] == [[100, 200], [150, 250], [200, 200]]

    c3 = parse_action_line("circle 735 450 45 40")
    assert c3 is not None and c3.verb == "circle"
    assert c3.args == {"cx": 735, "cy": 450, "r": 45, "segments": 40}

    c4 = parse_action_line("mouse_down 300 300")
    c5 = parse_action_line("mouse_up 400 400")
    assert c4 is not None and c4.verb == "mouse_down" and c4.args == {"x": 300, "y": 300}
    assert c5 is not None and c5.verb == "mouse_up" and c5.args == {"x": 400, "y": 400}

    c6 = parse_action_line("ellipse 735 275 34 62 60")
    assert c6 is not None and c6.verb == "ellipse"
    assert c6.args == {"cx": 735, "cy": 275, "rx": 34, "ry": 62, "angle": 60.0, "segments": 36}

    from skydive_agent.actions.executor import _catmull_rom_smooth

    smoothed = _catmull_rom_smooth([(0.0, 0.0), (50.0, 50.0), (100.0, 0.0)])
    assert len(smoothed) > 6 and smoothed[0] == (0.0, 0.0) and smoothed[-1] == (100.0, 0.0)


def test_annotate_pointer_marker_mirrors_overlay_ink_strokes() -> None:
    """Post-action verification frames must mirror desktop overlay ink strokes (`circle`, `ellipse`, `stroke`)."""
    import io
    from PIL import Image
    from skydive_agent.actions.parser import parse_action_line
    from skydive_agent.types import ScreenFrame

    buf = io.BytesIO()
    Image.new("RGB", (600, 400), (20, 24, 32)).save(buf, format="JPEG", quality=80)
    base = ScreenFrame(jpeg_bytes=buf.getvalue(), width=600, height=400, seq=1)

    cmds = [
        parse_action_line("circle 300 180 30"),
        parse_action_line("ellipse 300 110 20 45 0"),
        parse_action_line("stroke 300 210 300 340"),
    ]
    results = [ActionResult(command=c, ok=True) for c in cmds if c is not None]
    annotated, pt = SkyDiveRuntime._annotate_pointer_marker(base, results, coord_space="pixel")
    assert annotated is not None and pt is None
    assert annotated.jpeg_bytes != base.jpeg_bytes


# === test_proactive_watch.py ===
import asyncio
import copy
import io
import json
import time

import pytest
from PIL import Image
from starlette.testclient import TestClient

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import MEDIA_HEADER
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame


def _jpeg(w: int = 800, h: int = 500, color=(20, 30, 50)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="JPEG", quality=60)
    return buf.getvalue()


def test_proactive_watch_noop_skips_reflector_and_preserves_100_percent_prefix_for_voice(tmp_path):
    calls: list[tuple[str, list[dict]]] = []

    class WatchNoopThenVoiceLLM:
        def __init__(self):
            self.last_usage = {}
            self.last_ttft_ms = 3.0
            self.n = 0

        async def stream_fast_action(self, messages):
            calls.append(("fast", copy.deepcopy(messages)))
            self.n += 1
            if self.n == 1:
                yield "noop\n"
            else:
                yield 'say "I saw the error in your previous screen."\n'
                yield 'done "answered"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            calls.append(("reflect", copy.deepcopy(messages)))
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

    cfg = AppConfig(
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=True,
            proactive_screen_watch=True,
            watch_min_interval_s=0.05,
            watch_min_change_ratio=0.02,
            watch_post_action_cooldown_s=2.0,
        ),
    )
    cfg.context.runs_dir = str(tmp_path)
    llm = WatchNoopThenVoiceLLM()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), history=HistoryStore(tmp_path, session_id="watch-noop"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({
                "type": "session.create",
                "id": "c1",
                "ts": 0.0,
                "data": {"client": "Skydive-Agent.app/0.2", "displays": [], "modes": ["drive"], "mode": "drive", "drive_consent": True},
            })
            ws.receive_json()
            ws.receive_json()

            # 1. Heartbeat (changed_rect=[]) & tiny 10x10 cursor blink (<2%) -> MUST NOT trigger fast model
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.1, 1) + _jpeg())
            ws.send_json({"type": "media.frame.meta", "id": "m1", "ts": 0.1, "data": {"seq": 1, "width": 800, "height": 500, "display": 1, "scale": 2.0, "changed_rect": []}})
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.2, 2) + _jpeg())
            ws.send_json({"type": "media.frame.meta", "id": "m2", "ts": 0.2, "data": {"seq": 2, "width": 800, "height": 500, "display": 1, "scale": 2.0, "changed_rect": [10, 10, 10, 10]}})
            time.sleep(0.08)
            assert len(calls) == 0

            # 2. Meaningful 25% screen change -> triggers fast model, gets `noop`, skips slow reflector!
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.3, 3) + _jpeg(color=(60, 20, 20)))
            ws.send_json({"type": "media.frame.meta", "id": "m3", "ts": 0.3, "data": {"seq": 3, "width": 800, "height": 500, "display": 1, "scale": 2.0, "changed_rect": [0, 0, 400, 250]}})
            for _ in range(30):
                if len(calls) >= 1:
                    break
                time.sleep(0.02)
            time.sleep(0.08)
            assert [k for k, _ in calls] == ["fast"]  # Slow reflector was NOT called for `noop`!

            # 3. User now asks a question -> silent watch(noop) did NOT pollute rolling memory (Design 3),
            #    while the committed KV-cache prefix stays 100% byte-for-byte intact!
            assert rt.memory.stats()["kept_turns"] == 0
            ws.send_json({"type": "input.text.append", "id": "t1", "ts": 0.5, "data": {"text": "What error did I just see?"}})
            said = []
            for _ in range(25):
                ev = ws.receive_json()
                if ev["type"] == "say":
                    said.append(ev["data"]["text"])
                if ev["type"] == "computer.commands":
                    for c in ev["data"]["cmds"]:
                        ws.send_json({
                            "type": "computer.command.results",
                            "id": "ack_" + c["cmd_id"],
                            "ts": 0.6,
                            "data": {"results": [{"cmd_id": c["cmd_id"], "ok": True, "at": 0.6}]},
                        })
                if ev["type"] == "task.updated" and ev["data"]["state"] == "done":
                    break

            assert said == ["I saw the error in your previous screen."]
            # Smart mode: pure `say` + `done` completes in fast mode without slow thinking!
            assert [k for k, _ in calls] == ["fast", "fast"]
            # Committed KV prefix before ephemeral watch(noop) is 100% preserved & zero noop bloat!
            assert calls[1][1][0] == calls[0][1][0]
            assert len(calls[1][1]) == 2


def test_proactive_watch_action_escalates_to_reflector_and_respects_cooldown_and_voice_bargein(tmp_path):
    calls: list[tuple[str, list[dict]]] = []

    class ProactiveActAndBargeInLLM:
        def __init__(self):
            self.last_usage = {}
            self.last_ttft_ms = 2.0
            self.watch_started = asyncio.Event()
            self.n = 0

        async def stream_fast_action(self, messages):
            calls.append(("fast", copy.deepcopy(messages)))
            self.n += 1
            if self.n == 1:
                # Proactive watch decides to pop up a message -> must escalate to slow reflector
                yield 'say "Build finished!"\n'
            elif self.n == 2:
                # Second proactive watch hangs mid-stream and gets interrupted by user voice/text!
                self.watch_started.set()
                await asyncio.sleep(5.0)
                yield "noop\n"
            else:
                yield 'say "Got your voice command"\n'
                yield 'done "ok"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            calls.append(("reflect", copy.deepcopy(messages)))
            return LLMCallResult(
                content=json.dumps({
                    "task_completed": True,
                    "should_continue": False,
                    "next_action_plan": "",
                }),
                elapsed_ms=3.0,
            )

        async def aclose(self):
            return None

    async def _run():
        llm = ProactiveActAndBargeInLLM()
        cfg = AppConfig(
            vad=VADConfig(backend="energy"),
            agent=AgentConfig(
                dry_run=True,
                proactive_screen_watch=True,
                watch_min_interval_s=0.05,
                watch_post_action_cooldown_s=5.0,
            ),
        )
        rt = SkyDiveRuntime(
            cfg,
            llm=llm,
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="watch-act"),
            frame_provider=lambda seq: ScreenFrame(jpeg_bytes=_jpeg(), width=800, height=500, seq=seq),
        )
        # 1. Proactive watch emits `say` -> completes cleanly & sets last_action_finished_at cooldown!
        res1 = await rt.submit_screen_watch(ScreenFrame(jpeg_bytes=_jpeg(), width=800, height=500, seq=1), change_ratio=0.3, wait=True)
        assert res1["status"] == "completed"
        assert [k for k, _ in calls] == ["fast"]
        assert rt.last_action_finished_at > 0

        # 2. Mid-watch voice/text barge-in interrupts cleanly & preserves 100% KV-cache prefix!
        await rt.submit_screen_watch(ScreenFrame(jpeg_bytes=_jpeg(), width=800, height=500, seq=2), change_ratio=0.3, wait=False)
        await asyncio.wait_for(llm.watch_started.wait(), timeout=2.0)
        res3 = await rt.submit_text("actually open terminal", wait=True)
        assert res3["status"] == "completed"

        # calls: watch1_fast(committed) -> watch2_fast(ephemeral interrupted, dropped cleanly) -> user_fast
        assert [k for k, _ in calls] == ["fast", "fast", "fast"]
        # Both watch2 and user_fast share 100% of the committed prefix from watch1 (`[sys, watch1_user, watch1_reply]`)
        assert calls[1][1][: len(calls[0][1])] == calls[0][1]
        assert calls[2][1][: len(calls[0][1])] == calls[0][1]
        assert calls[2][1][:-1] == calls[1][1][:-1]
        await rt.aclose()

    asyncio.run(_run())


def test_local_diff_masks_floating_bar_and_always_reflect_skips_watch_say(tmp_path):
    from PIL import ImageDraw
    from skydive_agent.api.skydive_session import SkydiveAppSession

    # 1. Change strictly inside bottom-center Floating Bar zone must NOT self-trigger
    im1 = Image.new("RGB", (1470, 956), (24, 30, 42))
    b1 = io.BytesIO()
    im1.save(b1, format="JPEG", quality=70)
    g1, r1, _, _, ratio1 = SkydiveAppSession._estimate_frame_diff_rect(None, b1.getvalue())
    assert r1 == [0, 0, 0, 0] and ratio1 == 0.0

    im2 = im1.copy()
    d2 = ImageDraw.Draw(im2)
    d2.rectangle([450, 780, 1020, 930], fill=(240, 245, 255))
    b2 = io.BytesIO()
    im2.save(b2, format="JPEG", quality=70)
    g2, r2, _, _, ratio2 = SkydiveAppSession._estimate_frame_diff_rect(g1, b2.getvalue())
    assert r2 == [0, 0, 0, 0] and ratio2 == 0.0

    # 1b. Two tiny distant corner changes must produce <1% true_ratio (never a 70% false bounding-box ratio!)
    im_corners = im2.copy()
    dc = ImageDraw.Draw(im_corners)
    dc.rectangle([40, 50, 70, 80], fill=(250, 250, 250))
    dc.rectangle([1380, 860, 1410, 890], fill=(250, 250, 250))
    bc = io.BytesIO()
    im_corners.save(bc, format="JPEG", quality=70)
    _, _, _, _, corner_ratio = SkydiveAppSession._estimate_frame_diff_rect(g2, bc.getvalue())
    assert 0.0 < corner_ratio < 0.015

    # 2. Change in main content area MUST trigger changed_rect & substantial true_ratio
    im3 = im2.copy()
    d3 = ImageDraw.Draw(im3)
    d3.rectangle([200, 150, 900, 500], fill=(37, 99, 235))
    b3 = io.BytesIO()
    im3.save(b3, format="JPEG", quality=70)
    _, r3, fw, fh, ratio3 = SkydiveAppSession._estimate_frame_diff_rect(g2, b3.getvalue())
    assert fw == 1470 and fh == 956 and r3[2] > 500 and r3[3] > 250 and ratio3 > 0.12

    # 3. Even with reflect_mode="always", proactive_watch pure `say` finishes in fast mode without slow reflection
    calls: list[str] = []

    class WatchNarrateLLM:
        last_usage = {}
        last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            calls.append("fast")
            yield 'say "画面切换到了蓝色视频窗口"\ndone "narrated"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            calls.append("reflect")
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}', elapsed_ms=2.0)

        async def aclose(self):
            return None

    async def _check():
        cfg = AppConfig(agent=AgentConfig(dry_run=True, reflect_mode="always", proactive_screen_watch=True))
        rt = SkyDiveRuntime(
            cfg,
            llm=WatchNarrateLLM(),
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="watch-always"),
            frame_provider=lambda seq: ScreenFrame(jpeg_bytes=b3.getvalue(), width=1470, height=956, seq=seq),
        )
        res = await rt.submit_screen_watch(ScreenFrame(jpeg_bytes=b3.getvalue(), width=1470, height=956, seq=1), change_ratio=0.25, wait=True)
        assert res["status"] == "completed"
        assert calls == ["fast"]
        await rt.aclose()

    asyncio.run(_check())


def test_idle_watch_backoff_prevents_noop_bloat_and_resets_on_user_input(tmp_path):
    """Repeated idle `watch -> noop` checks back off to zero-LLM silent HistoryStore archiving,
    and immediately reset to full cadence as soon as the user speaks or types."""
    calls: list[str] = []

    class NoopWatchLLM:
        last_usage = {}
        last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            calls.append("fast")
            last = str(messages[-1].get("content", ""))
            if "请实时输出画面的变化" in last:
                yield 'say "好的，我会实时播报"\ndone "ok"\n'
            else:
                yield "noop\n"

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}', elapsed_ms=2.0)

        async def aclose(self):
            return None

    cfg = AppConfig(
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=True,
            proactive_screen_watch=True,
            watch_min_interval_s=0.01,
            watch_min_change_ratio=0.02,
            watch_post_action_cooldown_s=0.0,
        ),
    )
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=NoopWatchLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="watch-backoff"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({
                "type": "session.create",
                "id": "c1",
                "ts": 0.0,
                "data": {"client": "MiniSkydive/0.2", "displays": [], "modes": ["drive"], "mode": "drive", "drive_consent": True},
            })
            ws.receive_json()
            ws.receive_json()

            # Simulate 6 rapid 10% changes: first 3 fire LLM, then backoff suppresses 10% changes (<15% / <6s)
            for seq in range(1, 7):
                ws.send_bytes(MEDIA_HEADER.pack(1, seq * 0.05, seq) + _jpeg(color=(10 * seq, 20, 40)))
                ws.send_json({"type": "media.frame.meta", "id": f"m{seq}", "ts": seq * 0.05, "data": {"seq": seq, "width": 800, "height": 500, "display": 1, "scale": 2.0, "change_ratio": 0.10}})
                time.sleep(0.05)

            assert len(calls) == 3

            # User sends a message -> resets backoff counter back to 0 immediately!
            ws.send_json({"type": "input.text.append", "id": "t1", "ts": 1.0, "data": {"text": "请实时输出画面的变化"}})
            for _ in range(25):
                ev = ws.receive_json()
                if ev["type"] == "computer.commands":
                    for c in ev["data"]["cmds"]:
                        ws.send_json({
                            "type": "computer.command.results",
                            "id": "ack_" + c["cmd_id"],
                            "ts": 1.05,
                            "data": {"results": [{"cmd_id": c["cmd_id"], "ok": True, "at": 1.05}]},
                        })
                if ev["type"] == "task.updated" and ev["data"]["state"] == "done":
                    break

            before = len(calls)
            ws.send_bytes(MEDIA_HEADER.pack(1, 1.2, 9) + _jpeg(color=(200, 40, 40)))
            ws.send_json({"type": "media.frame.meta", "id": "m9", "ts": 1.2, "data": {"seq": 9, "width": 800, "height": 500, "display": 1, "scale": 2.0, "change_ratio": 0.10}})
            for _ in range(30):
                if len(calls) > before:
                    break
                time.sleep(0.02)
            assert len(calls) > before


def test_idle_watch_noop_never_sticks_ui_label_on_action(tmp_path):
    """Background watch returning `noop` must NEVER flip the Floating Bar into Working/Action."""

    class OnlyNoopLLM:
        last_usage = {}
        last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            yield "noop\n"

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}', elapsed_ms=2.0)

        async def aclose(self):
            return None

    cfg = AppConfig(
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=True,
            proactive_screen_watch=True,
            watch_min_interval_s=0.01,
            watch_min_change_ratio=0.02,
            watch_post_action_cooldown_s=0.0,
        ),
    )
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=OnlyNoopLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="label-state"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({
                "type": "session.create",
                "id": "c1",
                "ts": 0.0,
                "data": {"client": "MiniSkydive/0.2", "displays": [], "modes": ["drive"], "mode": "drive", "drive_consent": True},
            })
            ev1 = ws.receive_json()
            ev2 = ws.receive_json()
            assert ev1["type"] == "session.created"
            assert ev2["type"] == "computer.label.updated" and ev2["data"]["label"] == "Listening"

            # Trigger watch -> noop, then send single-Esc user stop, then live.stop:
            # NO `Working/Action` or `Paused` label may EVER be emitted!
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.1, 1) + _jpeg(color=(180, 40, 40)))
            ws.send_json({"type": "media.frame.meta", "id": "m1", "ts": 0.1, "data": {"seq": 1, "width": 800, "height": 500, "display": 1, "scale": 2.0, "change_ratio": 0.30}})
            time.sleep(0.15)
            ws.send_json({"type": "computer.input.nack", "id": "n1", "ts": 0.3, "data": {"scope": "user"}})
            ws.send_json({"type": "live.stop", "id": "lstop", "ts": 0.35, "data": {}})
            seen_labels: list[tuple[str, str | None]] = []
            for _ in range(10):
                ev = ws.receive_json()
                if ev["type"] == "computer.label.updated":
                    seen_labels.append((ev["data"]["label"], ev["data"].get("detail")))
                    if ev["data"]["label"] == "Idle":
                        break
            assert seen_labels == [("Idle", None)], f"Unexpected label transitions during watch noop / user stop: {seen_labels}"


def test_runtime_exception_closes_active_task_and_resets_label_to_listening(tmp_path):
    """If the LLM stream raises an error mid-task, activeTask MUST close and label MUST return to Listening."""

    class FailingLLM:
        last_usage = {}
        last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            raise RuntimeError("transient connection reset")
            yield ""  # pragma: no cover

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}', elapsed_ms=2.0)

        async def aclose(self):
            return None

    cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(dry_run=True, proactive_screen_watch=False))
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=FailingLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="err-reset"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({
                "type": "session.create",
                "id": "c1",
                "ts": 0.0,
                "data": {"client": "MiniSkydive/0.2", "displays": [], "modes": ["drive"], "mode": "drive", "drive_consent": True},
            })
            assert ws.receive_json()["type"] == "session.created"
            assert ws.receive_json()["data"]["label"] == "Listening"
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.1, 1) + _jpeg(color=(40, 80, 120)))
            ws.send_json({"type": "input.text.append", "id": "t1", "ts": 0.2, "data": {"text": "上。"}})

            task_states: list[str] = []
            labels: list[str] = []
            saw_error = False
            for _ in range(15):
                ev = ws.receive_json()
                if ev["type"] == "task.updated":
                    task_states.append(ev["data"]["state"])
                elif ev["type"] == "computer.label.updated":
                    labels.append(ev["data"]["label"])
                elif ev["type"] == "error":
                    saw_error = True
                if saw_error and task_states and task_states[-1] == "stopped" and labels and labels[-1] == "Listening":
                    break

            assert saw_error, "Expected error event"
            assert task_states and task_states[-1] == "stopped", f"Active task leaked after error: {task_states}"
            assert labels and labels[-1] == "Listening", f"Label stayed stuck after error: {labels}"


def test_early_partial_noop_never_triggers_working_action_or_stop_button(tmp_path):
    """Speculative partial speech returning `noop` must NEVER flip the Floating Bar to Working/Action."""

    class OnlyNoopLLM:
        last_usage = {}
        last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            yield "noop\n"

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}', elapsed_ms=2.0)

        async def aclose(self):
            return None

    cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(dry_run=True, early_action_on_partial=True))
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=OnlyNoopLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="early-noop-ui"))
    seen_events: list[str] = []

    async def _collect(ev):
        seen_events.append(ev.type)

    rt.on_event(_collect)
    import asyncio
    res = asyncio.run(rt.submit_partial_speech("让我们能玩来玩", wait=True))
    assert res["status"] == "early_noop"
    assert "task.started" not in seen_events, f"early_partial should not emit task.started: {seen_events}"


def test_single_esc_or_stop_prevents_watch_from_resurrecting_stopped_task(tmp_path):
    """After user stops a task via single-Esc / Stop button, screen changes must NOT trigger watch until next user input."""
    watch_calls: list[str] = []

    class TrackingLLM:
        last_usage = {}
        last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            last_txt = str(messages[-1]["content"])
            if "proactive_screen_change" in last_txt:
                watch_calls.append(last_txt)
            yield 'wait 2000\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}', elapsed_ms=2.0)

        async def aclose(self):
            return None

    cfg = AppConfig(
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=True,
            proactive_screen_watch=True,
            watch_min_interval_s=0.01,
            watch_min_change_ratio=0.02,
            watch_post_action_cooldown_s=0.0,
        ),
    )
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=TrackingLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="esc-no-resurrect"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({"type": "session.create", "id": "c1", "ts": 0.0, "data": {"client": "MiniSkydive/1.0", "displays": [], "modes": ["drive"], "mode": "drive", "drive_consent": True}})
            ws.receive_json(); ws.receive_json()
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.1, 1) + _jpeg(color=(40, 40, 40)))
            ws.send_json({"type": "input.text.append", "id": "t1", "ts": 0.2, "data": {"text": "播放周杰伦的歌"}})
            time.sleep(0.08)
            # Single-Esc / Stop button (scope="user")
            ws.send_json({"type": "computer.input.nack", "id": "n1", "ts": 0.3, "data": {"scope": "user"}})
            time.sleep(0.1)
            # Now user switches windows / closes browser (big 70% screen change) -> watch MUST NOT fire!
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.5, 2) + _jpeg(color=(220, 220, 220)))
            ws.send_json({"type": "media.frame.meta", "id": "m2", "ts": 0.5, "data": {"seq": 2, "width": 800, "height": 500, "display": 1, "scale": 2.0, "change_ratio": 0.72}})
            time.sleep(0.25)
            assert len(watch_calls) == 0, f"Watch resurrected task after user Stop/Esc: {watch_calls}"


@pytest.mark.parametrize("history_available", [True, False])
def test_backed_off_watch_archives_without_running_llm(tmp_path, monkeypatch, capsys, history_available):
    from skydive_agent.api.skydive_session import SkydiveAppSession

    class NoLLM:
        async def stream_fast_action(self, *_args):
            raise AssertionError("archive-only watch must not call the model")
            yield

    cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(dry_run=True, proactive_screen_watch=True))
    cfg.context.runs_dir = str(tmp_path)
    history = HistoryStore(tmp_path, session_id="backed-off")
    rt = SkyDiveRuntime(cfg, llm=NoLLM(), asr=MockASR(), history=history)
    session = SkydiveAppSession(None, rt)
    session.live_on = True
    session._consecutive_watch_noops = 6
    session._last_bg_archive_at = float("-inf")
    frame = ScreenFrame(jpeg_bytes=_jpeg(), width=800, height=500, seq=10, ts=0.1)

    if not history_available:
        def save_failed(_frame, *, label):
            assert label == "background_observe"
            raise OSError("synthetic disk failure")

        monkeypatch.setattr(session.runtime.history, "save_frame", save_failed)

    asyncio.run(session._maybe_trigger_screen_watch({"change_ratio": 0.4}, frame_override=frame))

    if not history_available:
        assert session.runtime._latest_frame is None
        assert "Could not archive background frame" in capsys.readouterr().out
        return

    assert session.runtime._latest_frame is not None
    assert session.runtime._latest_frame.seq == session.runtime._frame_seq
    events = (session.runtime.history.session_dir / "events.jsonl").read_text(encoding="utf-8")
    assert any(json.loads(line).get("label") == "background_observe" for line in events.splitlines())


# === test_post_action_fresh_frame.py ===
"""Regression tests for stale post-action screenshots (pause/play toggle loop)."""
import asyncio
import base64
import io
import json
import time
from typing import Any, AsyncIterator

from PIL import Image
from starlette.testclient import TestClient

from skydive_agent.actions.executor import CallbackExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import MEDIA_HEADER
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame


def _fresh_jpeg(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 180), color).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def _last_image_b64(messages: list[dict[str, Any]]) -> str:
    """Extract the last attached screenshot data-URL payload from the final user message."""
    content = messages[-1]["content"]
    assert isinstance(content, list), "expected multimodal user message with an image"
    for part in reversed(content):
        if isinstance(part, dict) and part.get("type") == "image_url":
            url = str(part["image_url"]["url"])
            return url.split(",", 1)[1]
    raise AssertionError("no image_url part attached")


def _prompt_text(messages: list[dict[str, Any]]) -> str:
    content = messages[-1]["content"]
    if isinstance(content, str):
        return content
    return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))


class _ToggleLLM:
    """Fast model emits one `press space` then finishes after seeing the updated screenshot."""

    def __init__(self) -> None:
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms = 1.0
        self.fast_messages: list[list[dict[str, Any]]] = []
        self.reflect_calls = 0

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        self.fast_messages.append(list(messages))
        if len(self.fast_messages) == 1:
            yield "press space\n"
        else:
            yield 'done "paused"\n'

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        self.reflect_calls += 1
        return LLMCallResult(
            content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}),
            elapsed_ms=2.0,
        )

    async def aclose(self) -> None:
        return None


def test_post_action_capture_waits_for_fresh_frame_instead_of_reusing_stale_cache(tmp_path):
    old_jpg = _fresh_jpeg((20, 30, 40))
    new_jpg = _fresh_jpeg((230, 180, 40))
    old_ts = time.time() - 1.0
    release_at = {"t": 0.0}

    def provider(seq: int) -> ScreenFrame:
        # Simulates a cached ScreenCaptureKit "latest frame": the same old bytes/timestamp are returned
        # until the throttled stream catches up, after which a genuinely fresh frame becomes available.
        if release_at["t"] > 0 and time.monotonic() >= release_at["t"]:
            return ScreenFrame(jpeg_bytes=new_jpg, width=320, height=180, seq=seq, ts=time.time())
        return ScreenFrame(jpeg_bytes=old_jpg, width=320, height=180, seq=seq, ts=old_ts)

    async def execute(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        if cmd.verb == "press":
            # Action succeeded immediately, but the screen stream lags ~120ms behind it.
            release_at["t"] = time.monotonic() + 0.12
        return ActionResult(command=cmd, ok=True, elapsed_ms=1.0)

    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.agent.dry_run = False
    cfg.agent.post_action_settle_ms = 0
    cfg.agent.post_action_fresh_timeout_ms = 600
    llm = _ToggleLLM()
    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=CallbackExecutor(execute),
        history=HistoryStore(tmp_path, session_id="fresh-wait"),
        frame_provider=provider,
    )

    t0 = time.monotonic()
    res = asyncio.run(rt.submit_text("暂停视频", wait=True))
    elapsed = time.monotonic() - t0

    assert res["status"] == "completed"
    assert len(llm.fast_messages) == 2
    # The second fast step must see the fresh paused frame, never the stale pre-action frame.
    shown_b64 = _last_image_b64(llm.fast_messages[1])
    assert shown_b64 == base64.b64encode(new_jpg).decode("ascii")
    assert shown_b64 != base64.b64encode(old_jpg).decode("ascii")
    assert "could NOT be confirmed as fresh" not in _prompt_text(llm.fast_messages[1])
    # It waited for the fresh frame (>=120ms) without hitting the timeout fallback.
    assert elapsed >= 0.12
    assert elapsed < 1.5


def test_post_action_capture_timeout_fallback_warns_model_not_to_retry_toggle(tmp_path):
    old_jpg = _fresh_jpeg((15, 25, 35))
    old_ts = time.time() - 2.0

    def provider(seq: int) -> ScreenFrame:
        return ScreenFrame(jpeg_bytes=old_jpg, width=320, height=180, seq=seq, ts=old_ts)

    async def execute(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        return ActionResult(command=cmd, ok=True, elapsed_ms=1.0)

    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.agent.dry_run = False
    cfg.agent.post_action_settle_ms = 0
    cfg.agent.post_action_fresh_timeout_ms = 80
    llm = _ToggleLLM()
    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=CallbackExecutor(execute),
        history=HistoryStore(tmp_path, session_id="fresh-timeout"),
        frame_provider=provider,
    )

    t0 = time.monotonic()
    res = asyncio.run(rt.submit_text("暂停视频", wait=True))
    elapsed = time.monotonic() - t0

    assert res["status"] == "completed"
    assert len(llm.fast_messages) == 2
    second_prompt = _prompt_text(llm.fast_messages[1])
    # Fallback frame is still attached, but the model is explicitly warned that it may predate the action.
    assert "could NOT be confirmed as fresh" in second_prompt
    assert "press space" in second_prompt
    assert elapsed >= 0.08
    assert elapsed < 1.5


def test_app_session_requests_on_demand_fresh_frame_after_action(tmp_path):
    old_jpg = _fresh_jpeg((10, 10, 10))
    new_jpg = _fresh_jpeg((240, 230, 60))

    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    cfg.agent.post_action_settle_ms = 0
    llm = _ToggleLLM()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), history=HistoryStore(tmp_path, session_id="ff-base"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({
                "type": "session.create",
                "id": "c1",
                "ts": 0.0,
                "data": {
                    "client": "Skydive-Agent.app/0.3",
                    "displays": [{"id": 1, "width_pt": 1470, "height_pt": 956, "scale": 2.0, "origin": [0, 0]}],
                    "modes": ["drive", "dry-run"],
                    "mode": "drive",
                    "drive_consent": True,
                    "capabilities": ["fresh_frame"],
                },
            })
            assert ws.receive_json()["type"] == "session.created"
            assert ws.receive_json()["type"] == "computer.label.updated"

            # Initial cached ScreenCaptureKit frame (playing video).
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.1, 1) + old_jpg)
            ws.send_json({"type": "input.text.append", "id": "t1", "ts": 0.2, "data": {"text": "暂停视频"}})

            fresh_request_seen = False
            for _ in range(80):
                ev = ws.receive_json()
                if ev["type"] == "computer.commands":
                    for c in ev["data"]["cmds"]:
                        ws.send_json({
                            "type": "computer.command.results",
                            "id": "ack_" + c["cmd_id"],
                            "ts": 0.3,
                            "data": {"results": [{"cmd_id": c["cmd_id"], "ok": True, "at": 0.3}]},
                        })
                elif ev["type"] == "media.frame.request":
                    fresh_request_seen = True
                    req_id = ev["data"]["request_id"]
                    # Advance past Windows 15.6ms wall-clock tick so fresh post-action capture timestamp > cutoff
                    time.sleep(0.02)
                    # App answers with a freshly captured paused frame.
                    ws.send_bytes(MEDIA_HEADER.pack(1, 0.4, 9) + new_jpg)
                    ws.send_json({
                        "type": "media.frame.result",
                        "id": "fr_result",
                        "ts": 0.41,
                        "data": {"request_id": req_id, "ok": True, "seq": 9},
                    })
                if ev["type"] == "task.updated" and ev["data"]["state"] == "done":
                    break

            assert fresh_request_seen
            assert len(llm.fast_messages) == 2
            shown_b64 = _last_image_b64(llm.fast_messages[1])
            assert shown_b64 == base64.b64encode(new_jpg).decode("ascii")
            assert "could NOT be confirmed as fresh" not in _prompt_text(llm.fast_messages[1])


def test_post_action_frame_preserved_when_newer_motion_frames_arrive(tmp_path):
    """When live motion frames stream in right after `pending_fast_frame`, both the immediate
    post-action frame AND newer motion frames must be attached in chronological order."""
    init_jpg = _fresh_jpeg((10, 20, 30))
    post_click_jpg = _fresh_jpeg((220, 180, 20))
    later_motion_jpg = _fresh_jpeg((40, 210, 90))

    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.agent.dry_run = False
    cfg.agent.auto_capture_screen = False
    cfg.agent.post_action_settle_ms = 0
    llm = _ToggleLLM()
    rt_holder: dict[str, SkyDiveRuntime] = {}

    def fresh_prov(seq: int) -> ScreenFrame:
        fr = ScreenFrame(jpeg_bytes=post_click_jpg, width=320, height=180, seq=seq, ts=time.time())
        # Simulate a fast animation frame arriving immediately after the post-action confirmation capture
        later = ScreenFrame(jpeg_bytes=later_motion_jpg, width=320, height=180, seq=seq + 100, ts=fr.ts + 0.05)
        rt_holder["rt"].push_live_stream_update(frame=later, change_ratio=0.25)
        return fr

    async def execute(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        return ActionResult(command=cmd, ok=True, elapsed_ms=1.0)

    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=CallbackExecutor(execute),
        history=HistoryStore(tmp_path, session_id="motion-preserve"),
        fresh_frame_provider=fresh_prov,
    )
    rt_holder["rt"] = rt
    rt.update_frame(init_jpg, 320, 180)

    res = asyncio.run(rt.submit_text("点击开始", wait=True))
    assert res["status"] == "completed"
    assert len(llm.fast_messages) == 2
    img_parts = [p for p in llm.fast_messages[1][-1]["content"] if isinstance(p, dict) and p.get("type") == "image_url"]
    assert len(img_parts) == 2, f"Expected both post-click frame and newer motion frame, got {len(img_parts)}"
    assert "Motion sequence attached (2 chronological frames" in _prompt_text(llm.fast_messages[1])


# === test_design2_design3_and_game.py ===
import asyncio
import copy
import io
import json
import time

from PIL import Image, ImageDraw

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, ContextConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame


def _render_scene(w: int = 800, h: int = 500, bg=(20, 26, 38), box=None, box_color=(220, 40, 40)) -> bytes:
    im = Image.new("RGB", (w, h), bg)
    if box is not None:
        ImageDraw.Draw(im).rectangle(box, fill=box_color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=65)
    return buf.getvalue()


def test_design3_30_silent_watch_noops_never_pollute_or_evict_early_user_task(tmp_path):
    """30 consecutive silent `proactive_watch -> noop` polls under a tight 8K context budget must:
    1) add ZERO turns to rolling memory,
    2) trigger ZERO evictions (`prefix_epoch == 0`),
    3) preserve 100% KV-cache prefix hit and the user's earliest outer instruction verbatim.
    """
    calls: list[list[dict]] = []

    class SilentWatchLLM:
        last_usage = {}
        last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            calls.append(copy.deepcopy(messages))
            last_txt = str(messages[-1].get("content", ""))
            if "下载完成时提醒我" in last_txt:
                yield 'say "好的，我会盯着下载进度。"\ndone "watching"\n'
            elif "你记得我刚才让你盯什么吗" in last_txt:
                yield 'say "记得，你在等下载完成提醒。"\ndone "recalled"\n'
            else:
                yield "noop\n"

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(
                content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}),
                elapsed_ms=2.0,
            )

        async def aclose(self):
            return None

    async def _run():
        cfg = AppConfig(
            vad=VADConfig(backend="energy"),
            context=ContextConfig(max_tokens=8192, reserve_output_tokens=1024, runs_dir=str(tmp_path)),
            agent=AgentConfig(
                dry_run=True,
                reflect_mode="smart",
                proactive_screen_watch=True,
                watch_min_interval_s=0.0,
                watch_post_action_cooldown_s=0.0,
            ),
        )
        rt = SkyDiveRuntime(
            cfg,
            llm=SilentWatchLLM(),
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="design3-noop-stress"),
            frame_provider=lambda seq: ScreenFrame(jpeg_bytes=_render_scene(), width=800, height=500, seq=seq),
        )
        # 1. User sets an early monitoring instruction
        r0 = await rt.submit_text("下载完成时提醒我", wait=True)
        assert r0["status"] == "completed"
        st_before = rt.memory.stats()
        assert st_before["kept_turns"] == 2
        assert st_before["prefix_epoch"] == 0
        committed_prefix = rt.memory.messages()

        # 2. 30 consecutive screen changes that produce `noop` (~30,000 tokens if polluted -> would evict 8K window!)
        for i in range(1, 31):
            fr = ScreenFrame(
                jpeg_bytes=_render_scene(bg=(20 + i, 26, 38), box=[100 + i * 5, 100, 220 + i * 5, 180]),
                width=800,
                height=500,
                seq=10 + i,
            )
            res = await rt.submit_screen_watch(fr, change_ratio=0.18, wait=True)
            assert res["status"] == "noop"

        st_after = rt.memory.stats()
        assert st_after["kept_turns"] == 2, f"Silent noops polluted memory: {st_after}"
        assert st_after["eviction_events"] == 0
        assert st_after["prefix_epoch"] == 0
        # Every single silent watch reused 100% of the exact committed prefix!
        for watch_msgs in calls[1:]:
            assert watch_msgs[: len(committed_prefix)] == committed_prefix

        # 3. User later asks a follow-up -> 100% KV prefix hit and original instruction still verbatim!
        r_end = await rt.submit_text("你记得我刚才让你盯什么吗", wait=True)
        assert r_end["status"] == "completed"
        assert calls[-1][: len(committed_prefix)] == committed_prefix
        assert any("下载完成时提醒我" in str(m.get("content", "")) for m in calls[-1])
        await rt.aclose()

    asyncio.run(_run())


def test_design3_early_partial_noops_never_pollute_memory(tmp_path):
    """Speculative `early_partial -> early_noop` probes must NOT append junk turns into memory."""

    class EarlyNoopLLM:
        last_usage = {}
        last_ttft_ms = 1.0

        async def stream_fast_action(self, messages):
            last_txt = str(messages[-1].get("content", ""))
            if "Trigger: partial_speech" in last_txt:
                yield "noop\n"
            else:
                yield 'say "好的"\ndone "ok"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}', elapsed_ms=1.0)

        async def aclose(self):
            return None

    async def _run():
        cfg = AppConfig(
            agent=AgentConfig(dry_run=True, reflect_mode="smart", early_action_on_partial=True),
        )
        rt = SkyDiveRuntime(
            cfg,
            llm=EarlyNoopLLM(),
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="design3-partial-noop"),
            frame_provider=lambda seq: ScreenFrame(jpeg_bytes=_render_scene(), width=800, height=500, seq=seq),
        )
        for p in ("帮我", "帮我看一下", "帮我看一下这个", "帮我看一下这个页面"):
            res = await rt.submit_partial_speech(p, wait=True)
            assert res["status"] == "early_noop"
        assert rt.memory.stats()["kept_turns"] == 0
        assert rt.memory.stats()["prefix_epoch"] == 0
        await rt.aclose()

    asyncio.run(_run())


def test_design2_nested_proactive_watches_system2_cleans_only_resolved_inner_task(tmp_path):
    """Nested monitoring test (Design 2):
    - Outer watch A: '下载完成时叫我'
    - Inner watch B: '如果出现红色报错弹窗也马上提醒我'
    When B triggers proactively:
      1) Fast emits `say` alert immediately,
      2) Low-think System 2 `cleanup_proactive_state` removes ONLY B and preserves outer watch A verbatim,
      3) Next screen watch prompt explicitly includes preserved outer watch A (and NOT B),
      4) When A later triggers, System 2 resolves A and clears active watches completely,
      5) 100% append-only KV prefix preserved (`prefix_epoch == 0`) throughout!
    """
    calls: list[tuple[str, list[dict]]] = []
    cleanup_events: list[dict] = []

    class NestedWatchLLM:
        def __init__(self):
            self.last_usage = {}
            self.last_ttft_ms = 2.0
            self.cleanup_n = 0

        async def stream_fast_action(self, messages):
            calls.append(("fast", copy.deepcopy(messages)))
            last_txt = str(messages[-1].get("content", ""))
            if "下载完成时叫我" in last_txt:
                yield 'say "好的，下载完成我会叫你。"\ndone "outer_registered"\n'
            elif "红色报错弹窗" in last_txt:
                yield 'say "明白，出现红色报错弹窗也会立刻提醒。"\ndone "inner_registered"\n'
            elif "Trigger: proactive_screen_change" in last_txt:
                # Inspect frame seq / scene via active state or step counter
                if "Active pending watches/tasks" not in last_txt:
                    # First alert: inner red popup triggered (after 2 noops)
                    if len([c for c in calls if c[0] == "fast"]) <= 4:
                        yield "noop\n"
                    else:
                        yield 'say "注意：屏幕上出现了红色报错弹窗！"\ndone "alerted_popup"\n'
                else:
                    # After inner cleanup, outer watch A is explicitly preserved!
                    assert "下载完成时叫我" in last_txt
                    assert "红色报错弹窗" not in last_txt
                    yield 'say "下载已经全部完成了！"\ndone "alerted_download"\n'
            else:
                yield "noop\n"

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            calls.append(("reflect", copy.deepcopy(messages)))
            self.cleanup_n += 1
            if self.cleanup_n == 1:
                payload = {
                    "resolved_items": ["如果出现红色报错弹窗也马上提醒我"],
                    "remaining_active_watches": ["下载完成时叫我"],
                    "should_keep_watching": True,
                }
            else:
                payload = {
                    "resolved_items": ["下载完成时叫我"],
                    "remaining_active_watches": [],
                    "should_keep_watching": False,
                }
            return LLMCallResult(content=json.dumps(payload, ensure_ascii=False), elapsed_ms=3.5)

        async def aclose(self):
            return None

    async def _run():
        cfg = AppConfig(
            vad=VADConfig(backend="energy"),
            agent=AgentConfig(
                dry_run=True,
                reflect_mode="smart",
                proactive_screen_watch=True,
                watch_min_interval_s=0.0,
                watch_post_action_cooldown_s=0.0,
            ),
        )
        rt = SkyDiveRuntime(
            cfg,
            llm=NestedWatchLLM(),
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="design2-nested"),
            frame_provider=lambda seq: ScreenFrame(jpeg_bytes=_render_scene(), width=800, height=500, seq=seq),
        )

        async def _on_ev(ev):
            if ev.type == "reflection.state_cleanup":
                cleanup_events.append(ev.data)

        rt.on_event(_on_ev)

        # Register outer A + inner B
        await rt.submit_text("下载完成时叫我", wait=True)
        await rt.submit_text("如果出现红色报错弹窗也马上提醒我", wait=True)
        turns_before_noops = rt.memory.stats()["kept_turns"]
        assert turns_before_noops == 4

        # 2 silent noops -> ZERO memory pollution
        for idx in range(2):
            r = await rt.submit_screen_watch(
                ScreenFrame(jpeg_bytes=_render_scene(bg=(20 + idx, 30, 40)), width=800, height=500, seq=10 + idx),
                change_ratio=0.1,
                wait=True,
            )
            assert r["status"] == "noop"
        assert rt.memory.stats()["kept_turns"] == 4

        # Inner red popup triggers proactive alert -> System 2 cleans ONLY inner B, keeps outer A!
        r_inner = await rt.submit_screen_watch(
            ScreenFrame(jpeg_bytes=_render_scene(box=[200, 150, 600, 350], box_color=(230, 30, 30)), width=800, height=500, seq=20),
            change_ratio=0.35,
            wait=True,
        )
        assert r_inner["status"] == "completed"
        assert len(cleanup_events) == 1
        assert cleanup_events[0]["resolved_items"] == ["如果出现红色报错弹窗也马上提醒我"]
        assert cleanup_events[0]["remaining_active_watches"] == ["下载完成时叫我"]
        assert rt._active_watch_items == ["下载完成时叫我"]

        # Outer download completes -> triggers alert using preserved outer watch A -> System 2 clears all!
        r_outer = await rt.submit_screen_watch(
            ScreenFrame(jpeg_bytes=_render_scene(box=[100, 200, 700, 260], box_color=(30, 210, 80)), width=800, height=500, seq=21),
            change_ratio=0.25,
            wait=True,
        )
        assert r_outer["status"] == "completed"
        assert len(cleanup_events) == 2
        assert cleanup_events[1]["remaining_active_watches"] == []
        assert cleanup_events[1]["should_keep_watching"] is False
        assert rt._active_watch_items == []
        assert rt.memory.stats()["prefix_epoch"] == 0

        # Verify System 2 cleanup calls were strictly append-only (100% KV-cache prefix hit with preceding fast call!)
        reflect_indices = [i for i, (kind, _) in enumerate(calls) if kind == "reflect"]
        assert len(reflect_indices) == 2
        for ri in reflect_indices:
            prev_fast_msgs = calls[ri - 1][1]
            assert calls[ri][1][: len(prev_fast_msgs)] == prev_fast_msgs

        await rt.aclose()

    asyncio.run(_run())


def test_realtime_dynamic_game_fast_burst_motion_and_interrupt(tmp_path):
    """Simulate a real-time interactive visual target-catching game:
    - Target moves horizontally across live frames while the agent tracks & clicks it in a fast burst,
    - Verifies multi-frame motion grounding (`Motion sequence attached`),
    - Verifies ZERO System 2 interruption mid-burst while clicking moving targets,
    - Verifies final visual verification on win screen + instant user stop cleans watch state.
    """
    target_positions = [(180, 250), (340, 250), (520, 250), (660, 250)]
    hits: list[tuple[int, int]] = []
    calls: list[tuple[str, int]] = []

    class GameWorld:
        def __init__(self):
            self.idx = 0

        def frame(self, seq: int) -> ScreenFrame:
            tx, ty = target_positions[min(self.idx, len(target_positions) - 1)]
            won = len(hits) >= 3
            bg = (16, 80, 42) if won else (15, 23, 42)
            box = [tx - 30, ty - 30, tx + 30, ty + 30] if not won else [250, 200, 550, 300]
            color = (250, 204, 21) if not won else (34, 197, 94)
            return ScreenFrame(jpeg_bytes=_render_scene(800, 500, bg=bg, box=box, box_color=color), width=800, height=500, seq=seq)

    world = GameWorld()

    class GameAgentLLM:
        def __init__(self):
            self.last_usage = {}
            self.last_ttft_ms = 1.5
            self.fast_n = 0

        async def stream_fast_action(self, messages):
            calls.append(("fast", len(messages)))
            self.fast_n += 1
            if self.fast_n <= 3:
                tx, ty = target_positions[self.fast_n - 1]
                hits.append((tx, ty))
                world.idx = self.fast_n
                yield f"click {tx} {ty}\n"
            else:
                yield 'say "3 个移动目标全部击中，通关！"\ndone "game_won"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            calls.append(("reflect", len(messages)))
            return LLMCallResult(
                content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}),
                elapsed_ms=2.0,
            )

        async def aclose(self):
            return None

    async def _run():
        cfg = AppConfig(
            vad=VADConfig(backend="energy"),
            agent=AgentConfig(
                dry_run=True,
                reflect_mode="always",
                fast_burst_max_steps=8,
                post_action_settle_ms=0,
            ),
        )
        rt = SkyDiveRuntime(
            cfg,
            llm=GameAgentLLM(),
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="game-fast-burst"),
            frame_provider=world.frame,
        )
        # Pre-seed an active watch to confirm gameplay + stop clears watches properly
        rt._active_watch_items = ["旧的监控"]

        # Push live motion frames during gameplay
        rt.push_live_stream_update(frame=world.frame(1), change_ratio=0.12)
        res = await rt.submit_text("玩这个打靶小游戏，把 3 个移动靶子全点中", wait=True)
        assert res["status"] == "completed"
        assert len(hits) == 3
        # All 3 clicks + win `done` ran back-to-back in Fast mode, followed by ONE slow verification at the end!
        assert [k for k, _ in calls] == ["fast", "fast", "fast", "fast", "reflect"]
        assert rt.memory.stats()["prefix_epoch"] == 0

        # Explicit user stop clears any active watches
        await rt.stop_current(reason="user_stop")
        assert rt._active_watch_items == []
        await rt.aclose()

    asyncio.run(_run())


# === test_task_summary_total_steps.py ===
"""The task summary returned by `submit_text` should match the `task.completed` event fields."""
import asyncio
import io
import json

from PIL import Image

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, ContextConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult


def _total_steps_jpeg(w: int = 800, h: int = 500) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (30, 36, 48)).save(buf, format="JPEG", quality=60)
    return buf.getvalue()


class _TotalStepsSayDoneLLM:
    last_usage: dict = {}
    last_ttft_ms = 1.0

    async def stream_fast_action(self, messages):
        yield 'say "ok"\ndone "ok"\n'

    async def reflect_low_thinking(self, messages) -> LLMCallResult:
        return LLMCallResult(
            content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}),
            elapsed_ms=1.0,
        )

    async def aclose(self):
        return None


def test_task_summary_includes_total_steps(tmp_path):
    async def _run():
        cfg = AppConfig(
            vad=VADConfig(backend="energy"),
            context=ContextConfig(runs_dir=str(tmp_path)),
            agent=AgentConfig(dry_run=True, auto_capture_screen=False, proactive_screen_watch=False),
        )
        rt = SkyDiveRuntime(
            cfg,
            llm=_TotalStepsSayDoneLLM(),
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="total-steps"),
        )
        rt.update_frame(_total_steps_jpeg(), 800, 500, label="initial")
        res = await rt.submit_text("hi", wait=True)
        await rt.aclose()
        return res

    res = asyncio.run(_run())
    assert res["status"] == "completed"
    assert res["total_steps"] == 1
    assert len(res["steps"]) == 1
