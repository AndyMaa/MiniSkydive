from __future__ import annotations


# === test_llm_dual_mode.py ===
import asyncio
import json

import httpx
import pytest

from skydive_agent.config import LLMConfig
from skydive_agent.llm.client import UnifiedDualModeLLM


def test_qwen4_and_deepseek_dialects_toggle_thinking_correctly():
    qwen_llm = UnifiedDualModeLLM(LLMConfig(dialect="qwen4", model="Qwen4-35B-A3B"))
    q_fast = qwen_llm.build_fast_action_payload([{"role": "user", "content": "hi"}])
    assert q_fast["stream"] is True
    assert q_fast["chat_template_kwargs"]["enable_thinking"] is False
    assert "thinking" not in q_fast

    q_ref = qwen_llm.build_low_reflect_payload([{"role": "user", "content": "reflect"}])
    assert q_ref["stream"] is False
    assert q_ref["reasoning_effort"] == "low"
    assert q_ref["chat_template_kwargs"]["enable_thinking"] is True
    assert q_ref["response_format"] == {"type": "json_object"}

    ds_llm = UnifiedDualModeLLM(LLMConfig(dialect="deepseek", model="vision-model-fast"))
    d_fast = ds_llm.build_fast_action_payload([{"role": "user", "content": "hi"}])
    assert d_fast["stream"] is True
    assert d_fast["chat_template_kwargs"] == {"enable_thinking": False, "thinking_mode": "chat"}

    d_ref = ds_llm.build_low_reflect_payload([{"role": "user", "content": "reflect"}])
    assert d_ref["stream"] is False
    assert d_ref["temperature"] == 0.2
    assert d_ref["response_format"] == {"type": "json_object"}
    assert d_ref["chat_template_kwargs"] == {
        "enable_thinking": True,
        "thinking_mode": "thinking",
        "reasoning_effort": "low",
    }


def test_sse_stream_and_low_reflection_mock_transport():
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        if body["stream"]:
            sse = (
                'data: {"choices":[{"delta":{"content":"click 500 500\\n"}}]}\n\n'
                'data: {"choices":[],"usage":{"prompt_tokens":1024,"prompt_tokens_details":{"cached_tokens":900}}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "reasoning_content": "Checked screenshot",
                            "content": json.dumps({
                                "task_completed": True,
                                "should_continue": False,
                                "next_action_plan": "",
                                "reason": "ok",
                                "confidence": 0.95,
                            }),
                        }
                    }
                ],
                "usage": {"prompt_tokens": 1400, "prompt_tokens_details": {"cached_tokens": 1024}},
            },
        )

    async def run():
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        llm = UnifiedDualModeLLM(LLMConfig(dialect="qwen4"), http_client=http)
        chunks = [c async for c in llm.stream_fast_action([{"role": "user", "content": "x"}])]
        usage_fast = dict(llm.last_usage)
        ref = await llm.reflect_low_thinking([{"role": "user", "content": "y"}])
        await http.aclose()
        return "".join(chunks), usage_fast, ref

    text, usage_fast, ref = asyncio.run(run())
    assert text == "click 500 500\n"
    assert usage_fast["prompt_tokens_details"]["cached_tokens"] == 900
    assert ref.usage["prompt_tokens_details"]["cached_tokens"] == 1024


def test_fast_stream_raises_on_error_after_partial_action():
    def handler(request: httpx.Request):
        if request.method == "GET":
            return httpx.Response(404)
        sse = (
            'data: {"choices":[{"delta":{"content":"click 100 2"}}]}\n\n'
            'data: {"error":{"message":"upstream failed"}}\n\n'
            'data: [DONE]\n\n'
        )
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            llm = UnifiedDualModeLLM(LLMConfig(), http_client=http)
            stream = llm.stream_fast_action([{"role": "user", "content": "x"}])
            assert await anext(stream) == "click 100 2"
            with pytest.raises(RuntimeError, match="Fast action LLM stream error"):
                await anext(stream)

    asyncio.run(run())


# === test_llm_fallback.py ===
"""Tests for automatic LLM failover when the primary endpoint becomes unreachable."""
import asyncio
import json

import httpx

from skydive_agent.config import LLMConfig, load_config
from skydive_agent.llm.client import UnifiedDualModeLLM


def test_load_config_reads_sibling_env_local_fallback(tmp_path, monkeypatch):
    for k in (
        "SKYDIVE_API_BASE_URL",
        "SKYDIVE_MODEL",
        "SKYDIVE_API_TOKEN",
        "SKYDIVE_FALLBACK_API_BASE_URL",
        "SKYDIVE_FALLBACK_MODEL",
        "SKYDIVE_FALLBACK_API_TOKEN",
    ):
        monkeypatch.delenv(k, raising=False)

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[llm]\nbase_url = "http://127.0.0.1:8002/v1"\nmodel = "primary-m"\n', encoding="utf-8")
    (tmp_path / ".env.local").write_text(
        'SKYDIVE_FALLBACK_API_BASE_URL="https://api.example.com/v1"\n'
        'SKYDIVE_FALLBACK_MODEL="fallback-flash"\n'
        'SKYDIVE_FALLBACK_API_TOKEN="dummy-token-123"\n',
        encoding="utf-8",
    )

    cfg = load_config(cfg_file)
    assert cfg.llm.base_url == "http://127.0.0.1:8002/v1"
    assert cfg.llm.fallback_base_url == "https://api.example.com/v1"
    assert cfg.llm.fallback_model == "fallback-flash"
    assert cfg.llm.fallback_api_key_value == "dummy-token-123"


def test_stream_fast_action_and_reflect_auto_failover_when_primary_offline():
    seen: list[tuple[str, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/_dedup_health"):
            return httpx.Response(404)
        if url.startswith("http://127.0.0.1:19999/"):
            raise httpx.ConnectError("Connection refused", request=request)
        body = json.loads(request.content.decode())
        seen.append((url, body["model"], request.headers.get("Authorization", "")))
        if body.get("stream"):
            sse = (
                'data: {"choices":[{"delta":{"content":"say \\"ok\\"\\ndone \\"ok\\""}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse, headers={"Content-Type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'
                        }
                    }
                ]
            },
        )

    cfg = LLMConfig(
        base_url="http://127.0.0.1:19999/v1",
        model="primary-h800",
        fallback_base_url="https://fallback.example.com/v1",
        fallback_model="fallback-flash",
        fallback_api_key_value="dummy-secret-key",
    )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            llm = UnifiedDualModeLLM(cfg, http_client=client)
            chunks = []
            async for delta in llm.stream_fast_action([{"role": "user", "content": "hi"}]):
                chunks.append(delta)
            assert "say" in "".join(chunks)
            res = await llm.reflect_low_thinking([{"role": "user", "content": "check"}])
            assert '"task_completed": true' in res.content

    asyncio.run(_run())
    assert len(seen) == 2
    assert all(url == "https://fallback.example.com/v1/chat/completions" for url, _, _ in seen)
    assert all(model == "fallback-flash" for _, model, _ in seen)
    assert all(auth == "Bearer dummy-secret-key" for _, _, auth in seen)


# === test_local_asr.py ===
"""Tests for built-in LocalSenseVoiceASR and live DynamicASR hot-switching (local <-> remote HTTP)."""
import asyncio
import wave
from pathlib import Path

import httpx
import pytest

from skydive_agent.audio.asr import (
    ASREvent,
    DynamicASR,
    HttpFastASR,
    LocalSenseVoiceASR,
    make_asr,
    resolve_sensevoice_dir,
)
from skydive_agent.config import ASRConfig


class _StubLocalASR(LocalSenseVoiceASR):
    def __init__(self, cfg: ASRConfig):
        super().__init__(cfg, auto_download=False)
        self.calls = 0

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent:
        self.calls += 1
        return ASREvent(text="本地语音识别成功", is_final=True, elapsed_ms=18.5)


def test_dynamic_asr_hot_switches_between_local_and_remote_http() -> None:
    cfg = ASRConfig(
        mode="local",
        endpoint="https://asr.example.com/v1/audio/transcriptions",
        model="FunAudioLLM/SenseVoiceSmall",
        api_key_value="sk-remote-asr-key",
    )
    seen_auth: list[str | None] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_auth.append(req.headers.get("authorization"))
        return httpx.Response(200, json={"text": "remote api ok"})

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
            stub_local = _StubLocalASR(cfg)
            remote_http = HttpFastASR(cfg, http_client=hc)
            dyn = DynamicASR(cfg, local_asr=stub_local, http_asr=remote_http)

            # 1. Local built-in mode active by default
            assert dyn.name == "local:sensevoice-int8"
            ev1 = await dyn.transcribe(b"\x00\x00" * 320, 16000)
            assert ev1.text == "本地语音识别成功" and stub_local.calls == 1 and not seen_auth

            # 2. Hot-switch live to remote HTTP API -> uses independent ASR key
            cfg.mode = "http"
            assert dyn.name == "http:FunAudioLLM/SenseVoiceSmall"
            ev2 = await dyn.transcribe(b"\x00\x00" * 320, 16000)
            assert ev2.text == "remote api ok" and seen_auth == ["Bearer sk-remote-asr-key"]

            # 3. Hot-switch back to local built-in mode
            cfg.mode = "local"
            ev3 = await dyn.transcribe(b"\x00\x00" * 320, 16000)
            assert ev3.text == "本地语音识别成功" and stub_local.calls == 2

    asyncio.run(_run())


def test_make_asr_returns_dynamic_dispatcher_for_local_and_http() -> None:
    d_local = make_asr(ASRConfig(mode="local"))
    assert isinstance(d_local, DynamicASR) and d_local.name == "local:sensevoice-int8"
    d_http = make_asr(ASRConfig(mode="http", model="whisper-1"))
    assert isinstance(d_http, DynamicASR) and d_http.name == "http:whisper-1"


def test_real_local_sensevoice_if_model_cached() -> None:
    model_dir = resolve_sensevoice_dir()
    if not ((model_dir / "model.int8.onnx").is_file() and (model_dir / "tokens.txt").is_file()):
        pytest.skip("SenseVoice int8 model not pre-cached on this machine")
    cfg = ASRConfig(mode="local", local_model_dir=str(model_dir))
    asr = LocalSenseVoiceASR(cfg, auto_download=False)
    # 0.5s silence returns empty string without error and verifies ONNX session loads cleanly
    ev = asyncio.run(asr.transcribe(b"\x00\x00" * 8000, 16000))
    assert isinstance(ev.text, str) and ev.elapsed_ms < 5000.0


def test_app_bundle_config_redirects_runs_dir_outside_readonly_bundle(tmp_path: Path) -> None:
    from skydive_agent.config import load_config

    bundle_backend = tmp_path / "MiniSkydive.app" / "Contents" / "Resources" / "backend"
    bundle_backend.mkdir(parents=True)
    cfg_file = bundle_backend / "config.toml"
    cfg_file.write_text('[context]\nruns_dir = "runs"\n', encoding="utf-8")

    cfg = load_config(cfg_file)
    assert ".app/Contents/" not in Path(cfg.context.runs_dir).as_posix()
    assert Path(cfg.context.runs_dir).as_posix().endswith("/runs")


# === test_streaming_partial_asr.py ===
"""Tests for streaming partial VAD/ASR and speculative fast-model early execution."""
import asyncio
import json
import struct
from io import BytesIO
from pathlib import Path
from typing import Any, AsyncIterator

from PIL import Image

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.audio.vad import EnergyVAD, SileroVAD
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.llm.client import LLMCallResult


def _tone_pcm16(ms: int, rate: int = 16000, amp: int = 12000) -> bytes:
    n = int(rate * ms / 1000)
    return struct.pack(f"<{n}h", *[amp if (i % 8) < 4 else -amp for i in range(n)])


def _silence_pcm16(ms: int, rate: int = 16000) -> bytes:
    return b"\x00\x00" * int(rate * ms / 1000)


def _jpeg(color: tuple[int, int, int] = (40, 80, 140)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 180), color).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def test_vad_emits_periodic_speech_partial_events_while_speaking() -> None:
    cfg = VADConfig(
        backend="silero",
        sample_rate=16000,
        start_ms=90,
        hangover_ms=250,
        streaming_partial=True,
        partial_min_ms=300,
        partial_interval_ms=300,
    )
    vad = SileroVAD(cfg, prob_fn=lambda chunk: 0.95 if any(b != 0 for b in chunk) else 0.01)

    events = []
    # 1050ms continuous speech -> speech_start + multiple speech_partial snapshots
    for _ in range(33):
        events.extend(vad.feed(_tone_pcm16(32)))
    # 320ms silence -> speech_end
    for _ in range(10):
        events.extend(vad.feed(_silence_pcm16(32)))

    kinds = [e.kind for e in events]
    assert "speech_start" in kinds
    partials = [e for e in events if e.kind == "speech_partial"]
    assert len(partials) >= 2
    assert partials[-1].duration_ms > partials[0].duration_ms
    assert kinds[-1] == "speech_end"

    # EnergyVAD also emits speech_partial cleanly
    evad = EnergyVAD(cfg)
    eevents = []
    for _ in range(25):
        eevents.extend(evad.feed(_tone_pcm16(40)))
    assert any(e.kind == "speech_partial" for e in eevents)


class _EarlyActionMockLLM:
    def __init__(self, partial_reply: str, final_reply: str) -> None:
        self.partial_reply = partial_reply
        self.final_reply = final_reply
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms: float | None = 15.0
        self.fast_messages: list[list[dict[str, Any]]] = []
        self.reflect_calls = 0

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        self.fast_messages.append(list(messages))
        last_text = str(messages[-1]["content"])
        if "Trigger: partial_speech" in last_text:
            yield self.partial_reply + "\n"
        else:
            yield self.final_reply + "\n"

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        self.reflect_calls += 1
        return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}')

    async def aclose(self) -> None:
        return None


def test_submit_partial_speech_runs_safe_prep_and_preserves_kv_prefix_for_final(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.early_action_on_partial = True

    llm = _EarlyActionMockLLM(
        partial_reply='open_app "Google Chrome"',
        final_reply='say "Browser opened and ready to search"\ndone "completed"',
    )
    exe = DryRunExecutor()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), executor=exe)
    rt.update_frame(_jpeg(), 320, 180, label="screen")

    # 1. Mid-sentence partial speech executes safe `open_app` immediately with ZERO slow reflection
    r_partial = asyncio.run(rt.submit_partial_speech("Open the browser", wait=True))
    assert r_partial["status"] == "early_acted"
    assert llm.reflect_calls == 0
    assert [c.verb for c in exe.executed] == ["open_app"]

    # 2. Final complete utterance seamlessly extends the exact same KV-cache prefix!
    r_final = asyncio.run(rt.submit_text("Open the browser and search for Python", source="voice", wait=True))
    assert r_final["status"] == "completed"
    assert len(llm.fast_messages) == 2
    assert llm.fast_messages[1][: len(llm.fast_messages[0])] == llm.fast_messages[0]


def test_submit_partial_speech_blocks_unsafe_verbs_until_final(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.early_action_on_partial = True

    # Even if the model tries to type or press Enter mid-sentence, hard guardrail blocks it!
    llm = _EarlyActionMockLLM(
        partial_reply='type "half sentence"\npress return',
        final_reply='done "ok"',
    )
    exe = DryRunExecutor()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), executor=exe)
    rt.update_frame(_jpeg(), 320, 180, label="screen")

    r_partial = asyncio.run(rt.submit_partial_speech("Send a message saying", wait=True))
    assert r_partial["status"] == "early_noop"
    assert exe.executed == []  # Neither `type` nor `press return` executed mid-sentence!


def test_instant_partial_prelaunch_zero_llm_and_guardrail(tmp_path: Path) -> None:
    from skydive_agent.actions.parser import match_instant_partial_prep

    c1 = match_instant_partial_prep("你需要在VS Code打开")
    assert c1 is not None and c1.verb == "open_app" and c1.args["text"] == "Visual Studio Code"
    c2 = match_instant_partial_prep("帮我打开浏览器然后")
    assert c2 is not None and c2.verb == "open_app" and c2.args["text"] == "Google Chrome"
    c3 = match_instant_partial_prep("打开B站看个视频")
    assert c3 is not None and c3.verb == "open_url" and "bilibili.com" in c3.args["text"]
    # Destructive verbs MUST NEVER trigger instant pre-launch
    assert match_instant_partial_prep("帮我关闭浏览器并删除邮件") is None

    # End-to-end zero-LLM execution + dedup + KV-cache memory recording
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.early_action_on_partial = True

    llm = _EarlyActionMockLLM(partial_reply="noop", final_reply='done "ok"')
    exe = DryRunExecutor()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), executor=exe)
    rt.update_frame(_jpeg(), 320, 180, label="screen")

    r1 = asyncio.run(rt.submit_partial_speech("帮我打开浏览器", wait=True))
    assert r1["status"] == "early_acted" and r1.get("instant") is True
    assert len(llm.fast_messages) == 0  # Zero LLM roundtrip!
    assert [c.raw for c in exe.executed] == ['open_app "Google Chrome"']

    # Repeat same partial in same utterance -> deduplicated
    r2 = asyncio.run(rt.submit_partial_speech("帮我打开浏览器然后", wait=True))
    assert r2["status"] == "early_noop" and len(exe.executed) == 1


def test_event_driven_wait_wakes_immediately_on_live_audio_or_screen_and_partial_say_allowed(tmp_path: Path) -> None:
    """1) Partial speech can emit immediate `say` replies;
    2) Active `wait 2000` wakes in <200ms when `push_live_stream_update` delivers live speech/frame."""
    import time

    class _StreamWaitLLM:
        def __init__(self) -> None:
            self.last_usage: dict[str, Any] = {}
            self.last_ttft_ms: float | None = 5.0
            self.fast_prompts: list[str] = []

        async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
            content = messages[-1]["content"]
            txt = content if isinstance(content, str) else " ".join(p.get("text", "") for p in content if p.get("type") == "text")
            self.fast_prompts.append(txt)
            n = len(self.fast_prompts)
            if n == 1:
                yield 'say "Reacting live mid-speech!"\n'
            elif n == 2:
                yield "wait 2000\n"
            else:
                yield 'say "Saw live update!"\ndone "finished"\n'

        async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}')

        async def aclose(self) -> None:
            return None

    async def _run() -> None:
        cfg = AppConfig()
        cfg.context.runs_dir = str(tmp_path / "runs")
        cfg.agent.dry_run = True
        cfg.agent.auto_capture_screen = False
        cfg.agent.early_action_on_partial = True

        llm = _StreamWaitLLM()
        rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR())
        rt.update_frame(_jpeg(), 320, 180, label="f1")
        replies: list[str] = []
        rt.on_event(lambda ev: replies.append(ev.data["text"]) if ev.type == "assistant.reply" else None)

        # 1. Mid-speech `say` is allowed immediately!
        r_p = await rt.submit_partial_speech("Ready three two", wait=True)
        assert r_p["status"] == "early_acted"
        assert "Reacting live mid-speech!" in replies

        # 2. Active `wait 2000` wakes immediately when live audio+screen update arrives
        t0 = time.perf_counter()
        task = asyncio.create_task(rt.submit_text("Start live observation", source="voice", wait=True))
        await asyncio.sleep(0.05)
        from skydive_agent.types import ScreenFrame
        rt.push_live_stream_update(
            speech="now go!",
            frame=ScreenFrame(jpeg_bytes=_jpeg(), width=320, height=180, seq=99),
            change_ratio=0.12,
        )
        res = await task
        dt = time.perf_counter() - t0
        assert res["status"] == "completed"
        assert dt < 0.8  # Woke immediately instead of sleeping full 2.0s!
        assert any("Live partial speech: now go!" in p and "Live screen changed" in p for p in llm.fast_prompts)
        assert "Saw live update!" in replies
        await rt.aclose()

    asyncio.run(_run())


def _color_jpeg(rgb: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 180), rgb).save(buf, format="JPEG", quality=60)
    return buf.getvalue()


def test_consecutive_waits_stay_in_fast_loop_without_false_cycle_reflect(tmp_path: Path) -> None:
    """Consecutive `wait` steps observing live motion must NOT trigger premature slow-reflect cycle interrupts."""

    class _MultiWaitLLM:
        def __init__(self) -> None:
            self.last_usage: dict[str, Any] = {}
            self.last_ttft_ms: float | None = 5.0
            self.fast_calls = 0
            self.reflect_calls = 0

        async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
            self.fast_calls += 1
            if self.fast_calls <= 3:
                yield "wait 50\n"
            elif self.fast_calls == 4:
                yield "click 120 80\n"
            else:
                yield 'done "reacted"\n'

        async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
            self.reflect_calls += 1
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}')

        async def aclose(self) -> None:
            return None

    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.fast_burst_max_steps = 12

    llm = _MultiWaitLLM()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR())
    rt.update_frame(_color_jpeg((10, 20, 30)), 320, 180, label="init")

    res = asyncio.run(rt.submit_text("Watch the motion then click", source="voice", wait=True))
    assert res["status"] == "completed"
    assert llm.fast_calls == 5
    # Slow reflection runs ONLY ONCE at the end (after `done`), never mid-wait!
    assert llm.reflect_calls == 1


def test_slow_think_records_live_frames_and_attaches_freshest_frame_after_reflect(tmp_path: Path) -> None:
    """While slow thinking runs, live changing frames are archived continuously and the freshest frame
    is attached to the very next fast step so real-time games never act on stale pre-think frames."""
    from skydive_agent.types import ScreenFrame
    import json

    class _SlowThinkMotionLLM:
        def __init__(self) -> None:
            self.last_usage: dict[str, Any] = {}
            self.last_ttft_ms: float | None = 5.0
            self.fast_calls = 0
            self.reflect_calls = 0
            self.post_reflect_msg: dict[str, Any] | None = None
            self.reflect_started = asyncio.Event()

        async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
            self.fast_calls += 1
            if self.fast_calls in (1, 2):
                yield "click 60 60\n"  # Repeated click triggers slow reflection
            else:
                self.post_reflect_msg = messages[-1]
                yield 'done "adapted to live frame"\n'

        async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
            self.reflect_calls += 1
            self.reflect_started.set()
            if self.reflect_calls == 1:
                await asyncio.sleep(0.28)
                return LLMCallResult(
                    content='{"task_completed": false, "should_continue": true, "next_action_plan": "click 200 100"}'
                )
            return LLMCallResult(
                content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}'
            )

        async def aclose(self) -> None:
            return None

    async def _run() -> None:
        cfg = AppConfig()
        cfg.context.runs_dir = str(tmp_path / "runs")
        cfg.agent.dry_run = True
        cfg.agent.auto_capture_screen = False
        cfg.agent.think_frame_interval_ms = 80

        llm = _SlowThinkMotionLLM()
        rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR())
        rt.update_frame(_color_jpeg((15, 25, 35)), 320, 180, label="init")

        task = asyncio.create_task(rt.submit_text("Track the moving cup", source="voice", wait=True))
        await asyncio.wait_for(llm.reflect_started.wait(), timeout=2.0)

        # Simulate two distinct live screen updates arriving while slow thinking is in progress
        await asyncio.sleep(0.05)
        rt.push_live_stream_update(
            frame=ScreenFrame(jpeg_bytes=_color_jpeg((220, 40, 40)), width=320, height=180, seq=501),
            change_ratio=0.18,
        )
        await asyncio.sleep(0.12)
        rt.push_live_stream_update(
            frame=ScreenFrame(jpeg_bytes=_color_jpeg((40, 220, 40)), width=320, height=180, seq=502),
            change_ratio=0.22,
        )

        res = await task
        assert res["status"] == "completed"
        assert llm.post_reflect_msg is not None
        content = llm.post_reflect_msg["content"]
        # Post-reflect fast turn MUST attach the freshest live image + planning-update notice!
        assert isinstance(content, list)
        assert any(p.get("type") == "image_url" for p in content)
        txt = " ".join(p.get("text", "") for p in content if p.get("type") == "text")
        assert "Live screen updated while planning" in txt

        # Intermediate frames during thinking MUST be archived in history.txt for `recall_history`
        hist = rt.history.history_path.read_text(encoding="utf-8")
        assert "during_think" in hist
        await rt.aclose()

    asyncio.run(_run())


def test_fast_loop_attaches_chronological_motion_sequence_during_animation(tmp_path: Path) -> None:
    """When multiple distinct frames arrive during fast inference / wait, the next fast step receives
    up to 3 evenly sampled chronological frames (`t_early -> t_mid -> t_now`)."""
    from skydive_agent.types import ScreenFrame
    import json

    class _MotionBurstLLM:
        def __init__(self) -> None:
            self.last_usage: dict[str, Any] = {}
            self.last_ttft_ms: float | None = 5.0
            self.fast_calls = 0
            self.second_msg: dict[str, Any] | None = None

        async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
            self.fast_calls += 1
            if self.fast_calls == 1:
                yield "wait 350\n"
                return
            self.second_msg = messages[-1]
            yield 'done "tracked"\n'

        async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
            return LLMCallResult(
                content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}),
                elapsed_ms=5.0,
            )

        async def aclose(self) -> None:
            return None

    async def _run() -> None:
        cfg = AppConfig()
        cfg.context.runs_dir = str(tmp_path / "runs")
        cfg.agent.dry_run = True
        cfg.agent.auto_capture_screen = False

        llm = _MotionBurstLLM()
        rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR())
        rt.update_frame(_color_jpeg((10, 10, 10)), 320, 180, label="init")

        task = asyncio.create_task(rt.submit_text("Observe animation", source="text", wait=True))
        await asyncio.sleep(0.03)
        for idx, rgb in enumerate([(200, 30, 30), (30, 200, 30), (30, 30, 200), (200, 200, 30)], start=1):
            rt.push_live_stream_update(
                frame=ScreenFrame(jpeg_bytes=_color_jpeg(rgb), width=320, height=180, seq=100 + idx),
                change_ratio=0.15,
            )
            await asyncio.sleep(0.02)

        res = await task
        assert res["status"] == "completed"
        assert llm.second_msg is not None
        parts = llm.second_msg["content"]
        assert isinstance(parts, list)
        imgs = [p for p in parts if p.get("type") == "image_url"]
        assert len(imgs) == 4  # All 4 chronological motion frames attached (up to max_frames=5)
        txt = " ".join(p.get("text", "") for p in parts if p.get("type") == "text")
        assert "Motion sequence attached (4 chronological frames:" in txt
        await rt.aclose()

    asyncio.run(_run())


def test_stop_cancels_queued_partial_before_it_is_resubmitted(tmp_path: Path) -> None:
    """A partial queued behind a running partial must not start a new model call after Stop."""

    class _GatedPartialLLM:
        def __init__(self) -> None:
            self.last_usage: dict[str, Any] = {}
            self.last_ttft_ms: float | None = 5.0
            self.calls = 0
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
            self.calls += 1
            self.entered.set()
            await self.release.wait()
            yield "noop\n"

        async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
            return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}')

        async def aclose(self) -> None:
            return None

    async def _run() -> None:
        cfg = AppConfig()
        cfg.context.runs_dir = str(tmp_path / "runs")
        cfg.agent.dry_run = True
        cfg.agent.auto_capture_screen = False
        cfg.agent.early_action_on_partial = True
        llm = _GatedPartialLLM()
        rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), executor=DryRunExecutor())
        rt.update_frame(_jpeg(), 320, 180, label="screen")

        first = await rt.submit_partial_speech("look at the", wait=False)
        assert first["status"] == "early_started"
        await llm.entered.wait()
        second = await rt.submit_partial_speech("look at the chart", wait=False)
        assert second["status"] == "queued"

        # Hold the re-submission at its first await, as the real prefill and stop awaits can.
        gate = asyncio.Event()
        real_submit = rt.submit_partial_speech

        async def gated_submit(text: str, **kwargs: Any) -> dict[str, Any]:
            await gate.wait()
            return await real_submit(text, **kwargs)

        rt.submit_partial_speech = gated_submit  # type: ignore[method-assign]
        running = rt._active_task
        assert running is not None
        llm.release.set()
        await running
        requeue = rt._partial_requeue_task
        assert requeue is not None and not requeue.done()

        await rt.stop_current(reason="nack:user")
        gate.set()
        await asyncio.gather(requeue, return_exceptions=True)
        for _ in range(5):
            await asyncio.sleep(0)
        assert requeue.cancelled()
        assert llm.calls == 1
        assert rt._pending_partial_text is None
        assert rt._active_task is None
        await rt.aclose()

    asyncio.run(_run())
