from __future__ import annotations


# === test_api_server.py ===
import base64
import json

from starlette.testclient import TestClient

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult


class StubLLM:
    def __init__(self):
        self.last_usage = {}
        self.last_ttft_ms = 4.0

    async def stream_fast_action(self, messages):
        self.last_usage = {"prompt_tokens": 500}
        yield 'click 300 400\ndone "clicked"\n'

    async def reflect_low_thinking(self, messages) -> LLMCallResult:
        return LLMCallResult(
            content=json.dumps({
                "task_completed": True,
                "should_continue": False,
                "next_action_plan": "",
                "reason": "Completed click",
                "confidence": 0.96,
            }),
            reasoning_content="ok",
            elapsed_ms=6.0,
            usage={"prompt_tokens": 600},
        )

    async def aclose(self):
        return None


def test_http_and_websocket_endpoints(tmp_path):
    rt = SkyDiveRuntime(
        AppConfig(vad=VADConfig(backend="energy")),
        llm=StubLLM(),
        asr=MockASR("Open settings"),
        history=HistoryStore(tmp_path, session_id="api-test"),
    )
    app = create_app(runtime=rt)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200 and h.json()["model"] == "your-vision-model"

        cfg_get = client.get("/v1/config")
        assert cfg_get.status_code == 200 and cfg_get.json()["model"] == "your-vision-model"
        # Flat shorthand (`url`, `model`, `token`, `asr_url`, `asr_model`)
        cfg_flat = client.post(
            "/v1/config",
            json={
                "url": "https://flat.example.com/v1",
                "model": "vision-model-v1",
                "token": "sk-flat-token",
                "asr_url": "https://asr.example.com/v1/audio/transcriptions",
                "asr_model": "asr-model-v1",
            },
        )
        assert cfg_flat.status_code == 200
        assert cfg_flat.json()["url"] == "https://flat.example.com/v1"
        assert cfg_flat.json()["model"] == "vision-model-v1"
        assert cfg_flat.json()["has_token"] is True
        assert cfg_flat.json()["asr"]["endpoint"] == "https://asr.example.com/v1/audio/transcriptions"
        # Nested format also works
        cfg_set = client.post(
            "/v1/config",
            json={
                "llm": {"base_url": "https://api.example.com/v1", "model": "vision-model-v2", "api_key": "sk-test"},
                "asr": {"endpoint": "https://asr2.example.com/v1/audio/transcriptions", "model": "asr-model-v2"},
            },
        )
        assert cfg_set.status_code == 200
        assert cfg_set.json()["llm"]["base_url"] == "https://api.example.com/v1"
        assert cfg_set.json()["llm"]["has_api_key"] is True
        assert cfg_set.json()["asr"]["endpoint"] == "https://asr2.example.com/v1/audio/transcriptions"

        img = base64.b64encode(b"\xff\xd8jpeg").decode("ascii")
        assert client.post("/v1/input/frame", json={"image_base64": img, "width": 896, "height": 560}).status_code == 200

        res = client.post("/v1/input/text", json={"text": "Click confirm", "wait": True})
        assert res.status_code == 200
        assert res.json()["status"] == "completed"

        hist = client.get("/v1/history")
        assert hist.status_code == 200 and "FAST_ACTION" in hist.text

        with client.websocket_connect("/v1/stream") as ws:
            assert ws.receive_json()["type"] == "hello"
            ws.send_json({"type": "text", "text": "Continue clicking"})
            types = []
            for _ in range(10):
                ev = ws.receive_json()
                types.append(ev["type"])
                if ev["type"] == "task.completed":
                    break
            assert "action.emit" in types
            assert "reflection.json" in types
            assert "task.completed" in types


def test_independent_llm_and_asr_api_keys(tmp_path, monkeypatch):
    import asyncio
    import httpx
    from skydive_agent.audio.asr import HttpFastASR
    from skydive_agent.llm.client import UnifiedDualModeLLM

    monkeypatch.setenv("SKYDIVE_LLM_API_KEY", "sk-env-llm-initial")
    monkeypatch.setenv("SKYDIVE_ASR_API_KEY", "sk-env-asr-initial")

    cfg = AppConfig(vad=VADConfig(backend="energy"))
    rt = SkyDiveRuntime(
        cfg,
        llm=StubLLM(),
        asr=MockASR("hi"),
        history=HistoryStore(tmp_path, session_id="keys-test"),
    )
    app = create_app(runtime=rt)
    with TestClient(app) as client:
        # Both start independent from their own env vars
        r0 = client.get("/v1/config").json()
        assert r0["llm"]["has_api_key"] is True and r0["asr"]["has_api_key"] is True
        assert rt.cfg.llm.api_key() == "sk-env-llm-initial"
        assert rt.cfg.asr.api_key() == "sk-env-asr-initial"

        # Update ONLY LLM key -> ASR key stays untouched
        r1 = client.post("/v1/config", json={"llm_api_key": "sk-vision-999"}).json()
        assert r1["llm"]["has_api_key"] is True and r1["asr"]["has_api_key"] is True
        assert rt.cfg.llm.api_key() == "sk-vision-999"
        assert rt.cfg.asr.api_key() == "sk-env-asr-initial"

        # Update ONLY ASR key -> LLM key stays untouched
        r2 = client.post("/v1/config", json={"asr_api_key": "sk-asr-777"}).json()
        assert r2["llm"]["has_api_key"] is True and r2["asr"]["has_api_key"] is True
        assert rt.cfg.llm.api_key() == "sk-vision-999"
        assert rt.cfg.asr.api_key() == "sk-asr-777"

        # Verify actual HTTP Authorization headers are completely independent
        seen_headers: dict[str, str | None] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/chat/completions"):
                seen_headers["llm"] = request.headers.get("authorization")
                return httpx.Response(200, json={"choices": [{"message": {"content": '{"task_completed":true,"should_continue":false,"next_action_plan":""}'}}]})
            if request.url.path.endswith("/audio/transcriptions"):
                seen_headers["asr"] = request.headers.get("authorization")
                return httpx.Response(200, json={"text": "hello"})
            return httpx.Response(404)

        async def _verify_headers() -> None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
                llm_c = UnifiedDualModeLLM(rt.cfg.llm, http_client=hc)
                asr_c = HttpFastASR(rt.cfg.asr, http_client=hc)
                await llm_c.reflect_low_thinking([{"role": "user", "content": "ok"}])
                ev = await asr_c.transcribe(b"\x00\x00" * 160, 16000)
                assert ev.text == "hello"

        asyncio.run(_verify_headers())
        assert seen_headers["llm"] == "Bearer sk-vision-999"
        assert seen_headers["asr"] == "Bearer sk-asr-777"

        # Clear ONLY ASR key -> LLM key remains intact, ASR key is cleared even with env var present
        r3 = client.post("/v1/config", json={"asr": {"api_key": ""}}).json()
        assert r3["llm"]["has_api_key"] is True and r3["asr"]["has_api_key"] is False
        assert r3["has_token"] is True and r3["asr_has_token"] is False
        assert rt.cfg.llm.api_key() == "sk-vision-999"
        assert rt.cfg.asr.api_key() is None

        # Clear ONLY LLM key -> both cleared
        r4 = client.post("/v1/config", json={"llm": {"api_key": ""}}).json()
        assert r4["llm"]["has_api_key"] is False and r4["asr"]["has_api_key"] is False
        assert rt.cfg.llm.api_key() is None


def test_config_capture_quality_sync_and_clamping(tmp_path):
    """Issue #20 Req 1: /v1/config exposes and safely clamps watch_max_edge & jpeg_quality."""
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=StubLLM(), asr=MockASR("hi"), history=HistoryStore(tmp_path, session_id="cap"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        c0 = client.get("/v1/config").json()
        assert c0["capture"]["max_edge"] == cfg.agent.watch_max_edge
        assert c0["capture"]["jpeg_quality"] == cfg.agent.jpeg_quality

        c1 = client.post("/v1/config", json={"capture": {"max_edge": 1920, "jpeg_quality": 82}}).json()
        assert c1["capture"]["max_edge"] == 1920
        assert c1["capture"]["jpeg_quality"] == 82
        assert c1["capture"]["display_target"] == "auto"
        assert rt.cfg.agent.watch_max_edge == 1920
        assert rt.cfg.agent.jpeg_quality == 82

        # Out-of-bounds values must clamp safely to [640..3840] and [30..95]
        c2 = client.post("/v1/config", json={"watch_max_edge": 99999, "jpeg_quality": 10}).json()
        assert c2["capture"]["max_edge"] == 3840
        assert c2["capture"]["jpeg_quality"] == 30


# === test_session_isolation.py ===
"""Tests verifying strict per-session isolation across API, LLM client, and image-dedup proxy."""
import base64
import importlib.util
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from starlette.testclient import TestClient

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, LLMConfig
from skydive_agent.llm.client import LLMCallResult, UnifiedDualModeLLM


class _SessionMockLLM:
    def __init__(self, session_id: str = "default") -> None:
        self.session_id = session_id
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms: float | None = 5.0
        self.seen_sessions: list[str] = []
        self.released: list[str] = []

    def for_session(self, session_id: str) -> "_SessionMockLLM":
        child = _SessionMockLLM(session_id=session_id)
        child.seen_sessions = self.seen_sessions
        child.released = self.released
        return child

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        self.seen_sessions.append(self.session_id)
        yield f'say "reply for {self.session_id}"\n'

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        return LLMCallResult(content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}')

    async def release_remote_session(self) -> None:
        self.released.append(self.session_id)

    async def aclose(self) -> None:
        return None


def _load_proxy_module():
    proxy_path = Path(__file__).resolve().parent.parent / "scripts" / "image_dedup_proxy.py"
    spec = importlib.util.spec_from_file_location("image_dedup_proxy", proxy_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_api_multi_session_isolation(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.reflect_mode = "smart"

    mock_llm = _SessionMockLLM()
    rt = SkyDiveRuntime(cfg, llm=mock_llm, asr=MockASR())
    app = create_app(cfg, runtime=rt)

    with TestClient(app) as client:
        r_a = client.post(
            "/v1/input/text",
            headers={"X-SkyDive-Session-Id": "alice"},
            json={"text": "Alice private task", "wait": True},
        )
        assert r_a.status_code == 200
        assert r_a.json()["session_id"] == "alice"

        r_b = client.post(
            "/v1/input/text",
            params={"session_id": "bob"},
            json={"text": "Bob private task", "wait": True},
        )
        assert r_b.status_code == 200
        assert r_b.json()["session_id"] == "bob"

        # History files and content are strictly isolated
        hist_a = client.get("/v1/history", headers={"X-SkyDive-Session-Id": "alice"}).text
        hist_b = client.get("/v1/history", headers={"X-SkyDive-Session-Id": "bob"}).text
        assert "Alice private task" in hist_a and "Bob private task" not in hist_a
        assert "Bob private task" in hist_b and "Alice private task" not in hist_b

        # Clearing Alice's context does not touch Bob's context
        ctx_b_before = client.get("/v1/context", headers={"X-SkyDive-Session-Id": "bob"}).json()
        assert ctx_b_before["kept_turns"] > 0

        clr = client.post("/v1/context/clear", headers={"X-SkyDive-Session-Id": "alice"})
        assert clr.status_code == 200
        assert client.get("/v1/context", headers={"X-SkyDive-Session-Id": "alice"}).json()["kept_turns"] == 0
        assert client.get("/v1/context", headers={"X-SkyDive-Session-Id": "bob"}).json()["kept_turns"] == ctx_b_before["kept_turns"]

        # Sessions listing shows default + alice + bob
        sess_resp = client.get("/v1/sessions").json()
        sids = {s["session_id"] for s in sess_resp["sessions"]}
        assert {"alice", "bob"}.issubset(sids)

        # Deleting Alice releases her remote session without touching Bob
        del_r = client.delete("/v1/sessions/alice")
        assert del_r.status_code == 200 and del_r.json()["deleted"] is True
        assert "alice" in mock_llm.released
        assert "bob" not in mock_llm.released


def test_image_dedup_proxy_session_isolation() -> None:
    mod = _load_proxy_module()
    cache = mod._SessionImageCache(max_sessions=8, max_images_per_session=2, session_ttl_s=3600)

    # Session A stores img_a1 and img_a2
    cache.bucket("alice").put("k1", "data:image/jpeg;base64,ALICE1")
    cache.bucket("alice").put("k2", "data:image/jpeg;base64,ALICE2")

    # Session B fills its own LRU (capacity=2) -> must NOT evict Alice's images or read Alice's keys
    cache.bucket("bob").put("b1", "data:image/jpeg;base64,BOB1")
    cache.bucket("bob").put("b2", "data:image/jpeg;base64,BOB2")
    cache.bucket("bob").put("b3", "data:image/jpeg;base64,BOB3")

    assert cache.bucket("bob").get("k1") is None
    assert cache.bucket("alice").get("k1") == "data:image/jpeg;base64,ALICE1"
    assert cache.bucket("alice").get("k2") == "data:image/jpeg;base64,ALICE2"
    assert cache.bucket("bob").get("b1") is None  # evicted only within bob's bucket
    assert cache.bucket("bob").get("b3") == "data:image/jpeg;base64,BOB3"

    # Releasing Alice leaves Bob intact
    assert cache.release("alice") is True
    assert cache.bucket("alice").get("k1") is None
    assert cache.bucket("bob").get("b3") == "data:image/jpeg;base64,BOB3"


def test_unified_llm_for_session_headers_and_keys() -> None:
    base = UnifiedDualModeLLM(LLMConfig(base_url="http://127.0.0.1:8002/v1"), session_id="base_sid")
    base._dedup_checked = True
    base._dedup_enabled = True

    s1 = base.for_session("alice")
    s2 = base.for_session("bob")

    assert s1._headers()["X-SkyDive-Session-Id"] == "alice"
    assert s2._headers()["X-SkyDive-Session-Id"] == "bob"
    assert s1._client is base._client
    assert s1._owns_client is False

    img_url = "data:image/jpeg;base64," + base64.b64encode(b"fakejpeg").decode("ascii")
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url}}]}]

    _, sent1 = s1._compress_images(msgs)
    s1._uploaded_img_keys.update(sent1)

    # Bob has NOT uploaded this image yet even though Alice did -> must send full data URL + cache_key
    wire_b, sent2 = s2._compress_images(msgs)
    assert len(sent2) == 1
    assert wire_b[0]["content"][0]["image_url"]["url"] == img_url
    assert "cache_key" in wire_b[0]["content"][0]["image_url"]


# === test_skydive_session.py ===
import io
import json
import math
import struct

import numpy as np
from PIL import Image
from starlette.testclient import TestClient

from skydive_agent.actions.executor import normalized_to_logical, resolve_app_name
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import MEDIA_HEADER, resample_pcm16, translate_command_to_skydive
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionCommand, ScreenFrame


def _make_jpeg(w: int = 800, h: int = 500) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (30, 40, 50)).save(buf, format="JPEG", quality=60)
    return buf.getvalue()


def _speech_pcm24k(seconds: float = 0.25, freq: float = 440.0, amp: int = 12000) -> bytes:
    n = int(24000 * seconds)
    t = np.arange(n, dtype=np.float32) / 24000.0
    sig = (amp * np.sin(2.0 * math.pi * freq * t)).astype(np.int16)
    return sig.tobytes()


def _silence_pcm24k(seconds: float = 0.6) -> bytes:
    return np.zeros(int(24000 * seconds), dtype=np.int16).tobytes()


class StubDualModeLLM:
    def __init__(self):
        self.last_usage = {}
        self.last_ttft_ms = 5.0
        self.calls = []

    async def stream_fast_action(self, messages):
        self.calls.append(("fast", messages))
        self.last_usage = {"prompt_tokens": 420}
        yield "click 400 250 left\n"
        yield 'type "hi"\n'
        yield 'done "typed"\n'

    async def reflect_low_thinking(self, messages) -> LLMCallResult:
        self.calls.append(("reflect", messages))
        return LLMCallResult(
            content=json.dumps({
                "task_completed": True,
                "should_continue": False,
                "next_action_plan": "",
                "reason": "Clicked center and typed hi",
                "confidence": 0.95,
            }),
            reasoning_content="looks good",
            elapsed_ms=8.0,
            usage={"prompt_tokens": 550},
        )

    async def aclose(self):
        return None


def test_macos_helpers_and_skydive_command_translation():
    # Retina-safe logical point mapping
    lx, ly = normalized_to_logical(500, 250, bounds=(0.0, 0.0, 1470.0, 956.0))
    assert lx == 735.0 and ly == 239.0
    assert resolve_app_name("微信") == "WeChat"
    assert resolve_app_name("浏览器") == "Google Chrome"

    # Pixel coordinate mapping (exact 1:1 native resolution)
    from skydive_agent.actions.executor import coords_to_logical
    f1470 = ScreenFrame(jpeg_bytes=b"x", width=1470, height=956, seq=1)
    px, py = coords_to_logical(1310, 292, frame=f1470, bounds=(0.0, 0.0, 1470.0, 956.0), coord_space="pixel")
    assert px == 1310.0 and py == 292.0

    frame = ScreenFrame(jpeg_bytes=b"x", width=800, height=500, seq=3)
    line, tgt = translate_command_to_skydive(ActionCommand("click", {"x": 500, "y": 500, "button": "left"}, "click 500 500"), frame, display_id=1)
    assert line == "click 400 250"
    assert tgt == {"x": 400, "y": 250, "display": 1}

    line2, _ = translate_command_to_skydive(ActionCommand("double_click", {"x": 1000, "y": 0}, "double_click 1000 0"), frame)
    assert line2 == "double 799 0"

    line3, _ = translate_command_to_skydive(ActionCommand("right_click", {"x": 250, "y": 500}, "right_click 250 500"), frame)
    assert line3 == "click 200 250 right"

    line4, _ = translate_command_to_skydive(ActionCommand("hotkey", {"keys": ["cmd", "l"]}, "hotkey cmd+l"), frame)
    assert line4 == "press cmd+l"

    # 24kHz -> 16kHz downsampling length check
    pcm24 = _speech_pcm24k(0.1)
    pcm16 = resample_pcm16(pcm24, 24000, 16000)
    assert abs(len(pcm16) - 1600 * 2) <= 4


def test_skydive_session_text_and_live_vad_asr_roundtrip(tmp_path):
    llm = StubDualModeLLM()
    asr = MockASR("Click center and type test")
    cfg = AppConfig(vad=VADConfig(backend="energy", start_ms=60, hangover_ms=150, speech_dbfs=-30.0))
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=llm, asr=asr, history=HistoryStore(tmp_path, session_id="ff-base"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            # 1. Handshake
            ws.send_json({
                "type": "session.create",
                "id": "e1",
                "ts": 0.0,
                "data": {
                    "client": "Skydive-Agent.app/0.2",
                    "displays": [{"id": 1, "width_pt": 1470, "height_pt": 956, "scale": 2.0, "origin": [0, 0]}],
                    "modes": ["dry-run", "background", "drive"],
                    "mode": "drive",
                    "drive_consent": True,
                    "input_backend": "quartz",
                },
            })
            created = ws.receive_json()
            assert created["type"] == "session.created"
            assert created["data"]["brain"] == "skydive-agent/0.1"
            label = ws.receive_json()
            assert label["type"] == "computer.label.updated"

            # 2. Push binary ScreenCaptureKit JPEG frame (800x500)
            jpg = _make_jpeg(800, 500)
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.1, 7) + jpg)

            # 3. Send text task and acknowledge streamed computer.commands
            ws.send_json({"type": "input.text.append", "id": "e2", "ts": 0.2, "data": {"text": "Click center and type hi"}})

            seen_cmds = []
            seen_types = []
            for _ in range(30):
                ev = ws.receive_json()
                seen_types.append(ev["type"])
                if ev["type"] == "computer.commands":
                    for c in ev["data"]["cmds"]:
                        seen_cmds.append(c["line"])
                        assert c["mode"] == "drive"
                        assert c["frame_seq"] == 7
                        ws.send_json({
                            "type": "computer.command.results",
                            "id": "ack_" + c["cmd_id"],
                            "ts": 0.3,
                            "data": {"results": [{"cmd_id": c["cmd_id"], "ok": True, "at": 0.3}]},
                        })
                if ev["type"] == "task.updated" and ev["data"]["state"] == "done":
                    break

            assert seen_cmds == ["click 400 250", 'type "hi"', 'done "typed"']
            assert "clock.report" in seen_types

            # Verify 100% KV-cache prefix equality between fast call and reflect call!
            assert len(llm.calls) == 2
            fast_msgs = llm.calls[0][1]
            reflect_msgs = llm.calls[1][1]
            assert reflect_msgs[: len(fast_msgs)] == fast_msgs

            # 4. Live mode: 24kHz PCM16 -> local VAD -> remote ASR -> live.transcript + auto task
            ws.send_json({"type": "live.start", "id": "e3", "ts": 1.0, "data": {"provider": "skydive:silero-vad+qwen3-asr"}})
            live_on = None
            for _ in range(5):
                ev = ws.receive_json()
                if ev["type"] == "live.state":
                    live_on = ev
                    break
            assert live_on is not None and live_on["data"]["on"] is True
            # Drain label update if emitted
            ws.send_bytes(MEDIA_HEADER.pack(2, 1.1, 1) + _speech_pcm24k(0.25))
            ws.send_bytes(MEDIA_HEADER.pack(2, 1.4, 2) + _silence_pcm24k(0.35))

            got_transcript = False
            for _ in range(30):
                ev = ws.receive_json()
                if ev["type"] == "live.transcript" and ev["data"]["text"] == "Click center and type test":
                    got_transcript = True
                if ev["type"] == "computer.commands":
                    for c in ev["data"]["cmds"]:
                        ws.send_json({
                            "type": "computer.command.results",
                            "id": "ack2_" + c["cmd_id"],
                            "ts": 1.6,
                            "data": {"results": [{"cmd_id": c["cmd_id"], "ok": True, "at": 1.6}]},
                        })
                if ev["type"] == "task.updated" and ev["data"]["state"] == "done" and ev["data"]["task_id"] == "2":
                    break

            assert got_transcript is True
            assert asr.calls == 1


def test_assistant_popup_say_reply_without_gui_clicks(tmp_path):
    class SayOnlyLLM:
        def __init__(self):
            self.last_usage = {}
            self.last_ttft_ms = 3.0

        async def stream_fast_action(self, messages):
            self.last_usage = {"prompt_tokens": 300}
            yield 'say "The screen shows a blue Search Box and Search Button."\n'
            yield 'done "answered"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(
                content=json.dumps({
                    "task_completed": True,
                    "should_continue": False,
                    "next_action_plan": "",
                    "reason": "Answered user question directly.",
                    "reply": "",
                    "confidence": 0.99,
                }),
                elapsed_ms=5.0,
                usage={"prompt_tokens": 410},
            )

        async def aclose(self):
            return None

    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    rt = SkyDiveRuntime(cfg, llm=SayOnlyLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="say-test"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({
                "type": "session.create",
                "id": "s1",
                "ts": 0.0,
                "data": {"client": "Skydive-Agent.app/0.2", "displays": [], "modes": ["drive"], "mode": "drive", "drive_consent": True},
            })
            ws.receive_json()
            ws.receive_json()
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.1, 1) + _make_jpeg(800, 500))
            ws.send_json({"type": "input.text.append", "id": "s2", "ts": 0.2, "data": {"text": "What is on my screen?"}})

            said_texts = []
            gui_cmds = []
            for _ in range(25):
                ev = ws.receive_json()
                if ev["type"] == "say":
                    said_texts.append(ev["data"]["text"])
                if ev["type"] == "computer.commands":
                    for c in ev["data"]["cmds"]:
                        gui_cmds.append(c["line"])
                        ws.send_json({
                            "type": "computer.command.results",
                            "id": "ack_" + c["cmd_id"],
                            "ts": 0.3,
                            "data": {"results": [{"cmd_id": c["cmd_id"], "ok": True, "at": 0.3}]},
                        })
                if ev["type"] == "task.updated" and ev["data"]["state"] == "done":
                    break

            assert said_texts == ["The screen shows a blue Search Box and Search Button."]
            assert gui_cmds == ['done "answered"']


def test_parser_robustness_and_fresh_frame_per_task(tmp_path):
    from skydive_agent.actions.parser import parse_action_line

    # Bug regression: contractions, smart quotes, and backticks must NEVER be dropped
    c1 = parse_action_line("say It's all done!")
    assert c1 is not None and c1.verb == "say" and c1.args["text"] == "It's all done!"
    c2 = parse_action_line("say “浏览器已经打开了”")
    assert c2 is not None and c2.verb == "say" and c2.args["text"] == "浏览器已经打开了"
    c3 = parse_action_line('`open_url "https://github.com"`')
    assert c3 is not None and c3.verb == "open_url" and c3.args["text"] == "https://github.com"
    c4 = parse_action_line("click (166, 547)")
    assert c4 is not None and c4.verb == "click" and c4.args == {"x": 166, "y": 547}
    c5 = parse_action_line("click 0.52 0.38")
    assert c5 is not None and c5.verb == "click" and c5.args == {"x": 520, "y": 380}

    # Bug regression: Task #2 must fetch a FRESH screenshot from frame_provider (never stale Task #1 frame)
    seen_seqs = []

    def provider(seq: int) -> ScreenFrame:
        seen_seqs.append(seq)
        return ScreenFrame(jpeg_bytes=_make_jpeg(), width=800, height=500, seq=seq)

    class TwoTaskLLM:
        def __init__(self):
            self.last_usage = {}
            self.last_ttft_ms = 2.0

        async def stream_fast_action(self, messages):
            yield 'say "ok"\n'

        async def reflect_low_thinking(self, messages) -> LLMCallResult:
            return LLMCallResult(
                content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}),
                elapsed_ms=2.0,
            )

        async def aclose(self):
            return None

    import asyncio

    async def _run():
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        cfg.agent.auto_capture_screen = False
        rt = SkyDiveRuntime(
            cfg,
            llm=TwoTaskLLM(),
            asr=MockASR(),
            history=HistoryStore(tmp_path, session_id="fresh-frame"),
            frame_provider=provider,
        )
        await rt.submit_text("task 1", wait=True)
        count_after_1 = len(seen_seqs)
        assert count_after_1 == 1  # say-only skips redundant duplicate post-action screenshot
        await rt.submit_text("task 2", wait=True)
        assert len(seen_seqs) == count_after_1 + 1  # Task 2 still fetched its own fresh initial frame!
        await rt.aclose()

    asyncio.run(_run())


def test_translate_command_to_skydive_scales_downscaled_pixel_frame() -> None:
    """Pixel coordinates emitted on a downscaled model frame must scale cleanly to the App's capture frame."""
    from skydive_agent.actions.parser import parse_action_line

    app_frame = ScreenFrame(jpeg_bytes=b"x", width=1280, height=800, seq=10)
    model_frame = ScreenFrame(jpeg_bytes=b"y", width=640, height=400, seq=10)
    cmd = parse_action_line("click 320 200")
    assert cmd is not None
    wire, target = translate_command_to_skydive(
        cmd,
        app_frame,
        display_id=1,
        coord_space="pixel",
        model_frame=model_frame,
    )
    assert wire == "click 640 400"
    assert target == {"x": 640, "y": 400, "display": 1}


def test_build_ink_stroke_generates_smooth_overlay_paths() -> None:
    """Drawing primitives must produce smooth desktop overlay ink polylines for live 60 FPS stroke rendering."""
    from skydive_agent.actions.parser import parse_action_line
    from skydive_agent.api.skydive_session import _build_ink_stroke

    frame = ScreenFrame(jpeg_bytes=b"x", width=1470, height=956, seq=1)
    c_cmd = parse_action_line("circle 735 400 45")
    e_cmd = parse_action_line("ellipse 735 280 35 75 30")
    s_cmd = parse_action_line("stroke 735 450 730 620 720 780")
    assert c_cmd and e_cmd and s_cmd

    c_pts, c_col, fw, fh = _build_ink_stroke(c_cmd, frame, "pixel")
    e_pts, e_col, _, _ = _build_ink_stroke(e_cmd, frame, "pixel")
    s_pts, s_col, _, _ = _build_ink_stroke(s_cmd, frame, "pixel")

    assert (fw, fh) == (1470, 956)
    assert len(c_pts) >= 30 and c_col == "gold"
    assert len(e_pts) >= 30 and e_col == "rose"
    assert len(s_pts) >= 10 and s_col == "emerald"


# === test_skydive_ink_captions.py ===
"""Screen overlay commands must stay separate from mouse-driven drawing in apps."""

import asyncio
from io import BytesIO
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image
from starlette.testclient import TestClient

from skydive_agent.actions.executor import CallbackExecutor, MacOSExecutor
from skydive_agent.actions.parser import LineActionParser, match_instant_partial_prep, parse_action_line
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import MEDIA_HEADER, translate_command_to_skydive
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionResult, ScreenFrame


@pytest.mark.parametrize("verb, spellings", [
    ("pen", ("pen", "draw", "ink_pen")),
    ("marker", ("marker", "highlight", "ink_marker")),
])
def test_overlay_strokes(verb, spellings):
    for name in spellings:
        line = f"{name} (10,20) (0.25, 0.80) 720 300 ttl=1200 width=3.25 color=#fF7788"
        cmd = parse_action_line(line)
        assert cmd.verb == verb and cmd.raw == line
        assert cmd.args == {
            "points": [[10, 20], [250, 800], [720, 300]],
            "color": "#fF7788", "width": 3.25, "ttl": 1200,
        }


def test_overlay_palette_and_label_background():
    for color in ("coral", "amber", "sky", "mint", "violet", "white", "ink",
                  "red", "yellow", "blue", "green", "purple", "pink", "orange"):
        cmd = parse_action_line(f'label 12 34 "花瓣" color={color}')
        assert cmd.args == {"x": 12, "y": 34, "text": "花瓣", "color": color, "bg": True}
    assert parse_action_line("label 12 34 hello bg=on").args["bg"] is True


def test_streamed_overlay_text_preserves_apostrophes_spaces_and_literal_options():
    parser = LineActionParser()
    assert parser.feed('annotate (0.125,0.4) "It\'') == []
    label, caption = parser.feed(
        's  花瓣，color=blue" bg=off color=Mint ttl=0\n'
        "subtitle It's  live 直播中 ttl=3000\n"
        r'caption "绘制中 \"花朵\"\n示例 ttl=500"'
    )
    assert label.verb == "label"
    assert label.args == {
        "x": 125, "y": 400, "text": "It's  花瓣，color=blue", "bg": False, "color": "mint", "ttl": 0,
    }
    assert caption.verb == "caption"
    assert caption.args == {"text": "It's  live 直播中", "ttl": 3000}
    assert parser.flush()[0].args == {"text": '绘制中 "花朵"\n示例 ttl=500'}
    assert parse_action_line("label 1 2 It's ready color=#002244").args["text"] == "It's ready"


def test_clear_without_arguments_and_instant_speech_clear():
    for name in ("clear", "clear_ink", "clear_overlay", "clear_draw"):
        cmd = parse_action_line(name)
        assert cmd.verb == "clear" and cmd.args == {}
    for text in (
        "清除画笔", "清除涂鸦", "清空画笔", "清屏画笔", "擦掉画", "清空字幕",
        "请帮我清空画笔。", "clear ink", "Clear drawing!", "clear overlay",
    ):
        cmd = match_instant_partial_prep(text)
        assert cmd.verb == cmd.raw == "clear" and cmd.args == {}
    for text in ("clear", "clear history", "don't clear ink", "clear ink and delete files",
                 "清空", "别清空画笔", "清空画笔并发送邮件", "打开浏览器并清空历史"):
        assert match_instant_partial_prep(text) is None


def test_incomplete_or_invalid_overlay_commands_do_not_execute():
    for line in (
        "clear history", "pen 1 2", "marker 1 2 3 4 5", "pen 1 2 3 4 color=#123",
        "marker 1 2 3 4 width=NaN", "pen 1 2 3 4 width=0", "label inf 2 title",
        "label 1 2", 'label 1 2 ""', 'label 1 2 "花" bg=maybe', 'caption ""', "caption",
        'caption "花" ttl=-1',
    ):
        assert parse_action_line(line) is None, line


def test_macos_executor_does_not_request_quartz_for_overlays(monkeypatch):
    executor = MacOSExecutor()

    def unexpected(*args, **kwargs):
        pytest.fail("An overlay tried to use Quartz")

    monkeypatch.setattr("skydive_agent.actions.executor.check_macos_permissions", unexpected)
    monkeypatch.setattr(executor, "_exec_quartz_sync", unexpected)
    for line in ("pen 1 2 3 4", "marker 2 3 4 5", 'label 1 2 "title"', 'caption "live"', "clear"):
        cmd = parse_action_line(line)
        result = asyncio.run(executor.execute(cmd, None))
        assert result.command == cmd and result.ok and not result.simulated


_FLOWER = (
    "highlight (0,0) (200,120) color=amber width=18 ttl=1200\n"
    "draw 200 120 400 300 color=#aBCDef width=4.5\n"
    'annotate 400 300 "It\'s 花瓣" color=mint bg=off ttl=780\n'
    'subtitle "春天到了" ttl=2400\n'
)


def test_overlay_wire_lines_round_trip_without_pointer_targets():
    frame = ScreenFrame(jpeg_bytes=b"", width=800, height=500)
    for line in (_FLOWER + "clear_ink").splitlines():
        cmd = parse_action_line(line)
        wire, target = translate_command_to_skydive(cmd, frame, coord_space="pixel")
        assert target is None
        assert wire.split()[0] == cmd.verb
        assert parse_action_line(wire).args == cmd.args
    pen = parse_action_line("pen 0 0 500 500 1000 1000 width=3")
    wire, target = translate_command_to_skydive(pen, frame, coord_space="normalized")
    assert target is None
    assert parse_action_line(wire).args == {"points": [[0, 0], [400, 250], [799, 499]], "width": 3}


class _ScriptedLLM:
    def __init__(self, *turns):
        self.turns = iter(turns)
        self.calls = []
        self.last_usage = {}
        self.last_ttft_ms = 1.0

    async def stream_fast_action(self, messages):
        self.calls.append("fast")
        for line in next(self.turns).splitlines(keepends=True):
            yield line
            await asyncio.sleep(0)

    async def reflect_low_thinking(self, messages):
        self.calls.append("reflect")
        return LLMCallResult(content='{"task_completed":true,"should_continue":false,"next_action_plan":""}')


def _runtime(tmp_path, *turns, **kwargs):
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    cfg.agent.reflect_mode = "always"
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    return SkyDiveRuntime(cfg, llm=_ScriptedLLM(*turns), asr=MockASR(), **kwargs)


def _jpeg():
    buf = BytesIO()
    Image.new("RGB", (800, 500), "gray").save(buf, format="JPEG")
    return buf.getvalue()


@pytest.mark.parametrize("has_frame", [True, False])
@pytest.mark.parametrize("mode", ["drive", "dry-run"])
@pytest.mark.parametrize("coord_space", ["pixel", "normalized"])
def test_session_streams_ink_without_mouse_or_ack(tmp_path, monkeypatch, has_frame, mode, coord_space):
    rt = _runtime(tmp_path, _FLOWER + "clear")
    rt.cfg.agent.coord_space = coord_space
    local = AsyncMock(side_effect=AssertionError("Unexpected local execution"))
    capture = Mock(return_value=ScreenFrame(jpeg_bytes=_jpeg(), width=800, height=500))
    monkeypatch.setattr("skydive_agent.api.skydive_session.sys", Mock(platform="darwin"))
    monkeypatch.setattr(MacOSExecutor, "execute", local)
    monkeypatch.setattr("skydive_agent.api.skydive_session.capture_macos_screen", capture)
    events = []
    with TestClient(create_app(runtime=rt)) as client, client.websocket_connect("/v1/session") as ws:
        ws.send_json({"type": "session.create", "data": {"mode": mode, "drive_consent": True}})
        assert ws.receive_json()["type"] == "session.created"
        if has_frame:
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.1, 7) + _jpeg())
        ws.send_json({"type": "input.text.append", "data": {"text": "在屏幕上画一朵花"}})
        while True:
            event = ws.receive_json()
            kind, data = event["type"], event["data"]
            assert kind not in ("error", "computer.commands", "say"), event
            if kind == "ink.draw":
                events.append(data)
            if kind == "task.updated" and data["state"] != "active":
                assert data["state"] == "done"
                break

    local.assert_not_awaited()
    assert capture.call_count == int(not has_frame and mode == "drive")
    assert rt.llm.calls == ["fast"]
    assert [e["shape"] for e in events] == ["marker", "pen", "label", "caption", "clear"]
    marker, pen, label, caption, clear = events
    assert [e["color"] for e in events[:3]] == ["amber", "#aBCDef", "mint"]
    assert [e.get("ttl_ms", 0) for e in events[:4]] == [1200, 0, 780, 2400]
    w, h = (800, 500) if has_frame or mode == "drive" else (896, 560)
    dims = {"frame_w": w, "frame_h": h}
    if coord_space == "pixel":
        a, b = [200, 120], [400, 300]
        na, nb = [200 / w, 120 / h], [400 / w, 300 / h]
    else:
        na, nb = [0.2, 0.12], [0.4, 0.3]
        a, b = ([160, 60], [320, 150]) if w == 800 else ([179, 67], [358, 168])
    assert marker["params"] == {**dims, "points": [[0, 0], a], "norm_points": [[0, 0], na], "width": 18}
    assert pen["params"] == {**dims, "points": [a, b], "norm_points": [na, nb], "width": 4.5}
    assert label["params"] == {
        **dims, "x": b[0], "y": b[1], "nx": nb[0], "ny": nb[1], "text": "It's 花瓣", "bg": False,
    }
    assert caption["params"] == {"text": "春天到了"}
    assert clear["params"] == {}


@pytest.mark.parametrize("footer", ['done "drawn"', "done", ""])
def test_overlay_only_turn_finishes_without_reflection_or_recapture(tmp_path, footer):
    frames = Mock(return_value=ScreenFrame(jpeg_bytes=_jpeg(), width=800, height=500))
    rt = _runtime(tmp_path, _FLOWER + footer, frame_provider=frames)
    result = asyncio.run(rt.submit_text("在屏幕上画一朵花"))
    assert result["status"] == "completed" and len(result["steps"]) == 1
    assert rt.llm.calls == ["fast"] and result["steps"][0]["reflection"] is None
    assert [cmd.verb for cmd in rt.executor.executed[:4]] == ["marker", "pen", "label", "caption"]
    if footer == 'done "drawn"':
        assert rt.executor.executed[4].verb == "done"
    frames.assert_called_once()


@pytest.mark.parametrize("source", ["text", "voice", "partial"])
def test_clear_skips_llm_and_capture(tmp_path, source):
    frames = Mock()
    rt = _runtime(tmp_path, frame_provider=frames)
    rt.llm.detect_max_model_len = AsyncMock()
    if source == "partial":
        result = asyncio.run(rt.submit_partial_speech("清空画笔", wait=True))
        assert result["status"] == "early_acted"
    else:
        result = asyncio.run(rt.submit_text("clear ink", source=source))
        assert result["status"] == "completed"
    rt.llm.detect_max_model_len.assert_not_awaited()
    assert not rt.llm.calls
    assert [cmd.raw for cmd in rt.executor.executed] == ["clear"]
    frames.assert_not_called()


def test_overlay_allowed_during_partial_speech(tmp_path):
    rt = _runtime(tmp_path, 'caption "绘制中"')
    result = asyncio.run(rt.submit_partial_speech("给屏幕打字幕", wait=True))
    assert result["status"] == "early_acted" and rt.llm.calls == ["fast"]
    assert [cmd.verb for cmd in rt.executor.executed] == ["caption"]


@pytest.mark.parametrize("scenario", ["previous_gui_action", "overlay_error", "escalate"])
def test_overlay_does_not_suppress_required_reflection(tmp_path, scenario):
    async def execute(cmd, frame):
        if scenario == "overlay_error" and cmd.verb == "pen":
            return ActionResult(command=cmd, ok=False, error="failed to draw")
        return ActionResult(command=cmd)

    first = ["click 30 40"] if scenario == "previous_gui_action" else []
    footer = 'escalate "check files"' if scenario == "escalate" else 'done "drawn"'
    rt = _runtime(tmp_path, *first, _FLOWER + footer, executor=CallbackExecutor(execute))
    result = asyncio.run(rt.submit_text("draw and verify"))
    assert result["status"] == "completed"
    assert rt.llm.calls == ["fast"] * (len(first) + 1) + ["reflect"]


def test_styled_circle_and_ellipse_convert_to_overlay_polylines():
    plain_c = parse_action_line("circle 448 210 18 36")
    assert plain_c is not None and plain_c.verb == "circle"
    plain_e = parse_action_line("ellipse 448 160 22 40 30")
    assert plain_e is not None and plain_e.verb == "ellipse"

    styled_c = parse_action_line("circle 448 210 18 24 color=amber width=6 ttl=12000")
    assert styled_c is not None and styled_c.verb == "pen"
    assert styled_c.args["color"] == "amber" and styled_c.args["width"] == 6.0 and styled_c.args["ttl"] == 12000
    assert len(styled_c.args["points"]) == 25

    styled_e = parse_action_line("ellipse 448 160 22 40 30 color=coral width=20 ttl=12000")
    assert styled_e is not None and styled_e.verb == "pen"
    assert styled_e.args["color"] == "coral" and styled_e.args["width"] == 20.0 and styled_e.args["ttl"] == 12000
    assert len(styled_e.args["points"]) == 25

    kw_e = parse_action_line("ellipse 448 160 22 40 angle=30 color=rose width=18")
    assert kw_e is not None and kw_e.verb == "pen" and kw_e.args["color"] == "rose" and len(kw_e.args["points"]) == 25

    dsml_p = parse_action_line('<｜DSML｜ invoke name="pen" 448 330 448 210 color=mint width=5 ttl=6000</｜DSML｜ parameter>')
    assert dsml_p is not None and dsml_p.verb == "pen" and dsml_p.args["color"] == "mint"


def test_ink_payload_scales_downscaled_model_frame_and_accepts_extended_colors():
    from skydive_agent.api.skydive_session import _build_ink_stroke, _ink_payload

    app_frame = ScreenFrame(jpeg_bytes=b"", width=1470, height=956)
    model_frame = ScreenFrame(jpeg_bytes=b"", width=896, height=583)
    for col in ("gold", "emerald", "rose", "cyan", "gray", "black"):
        cmd = parse_action_line(f"pen 448 291 896 583 color={col} width=5")
        assert cmd is not None and cmd.args["color"] == col

    pen = parse_action_line("pen 448 291 896 583 color=rose width=5")
    payload = _ink_payload(pen, app_frame, "pixel", model_frame=model_frame)
    assert payload["params"]["frame_w"] == 1470 and payload["params"]["frame_h"] == 956
    assert payload["params"]["points"][0] == [735, 477]
    assert payload["params"]["points"][1] == [1469, 955]
    assert payload["params"]["norm_points"][0] == pytest.approx([0.5, 291 / 583])

    circ = parse_action_line("circle 448 291 20 16")
    pts, c_col, fw, fh = _build_ink_stroke(circ, app_frame, "pixel", model_frame=model_frame)
    assert (fw, fh, c_col) == (1470, 956, "gold")
    assert pts[0][0] == pytest.approx(735 + 20 * (1470 / 896), abs=0.5)


def test_resilient_pen_and_overlay_syntax_variants():
    """SVG path prefixes, arrows, inline comments, `line` alias, px/ms units, and natural colors must parse."""
    cases = [
        ("pen 610 420 L590 445 color=ink width=4 ttl=20000", "pen", "ink", [[610, 420], [590, 445]]),
        ("pen M 610 420 L 590 445 color=ink width=4", "pen", "ink", [[610, 420], [590, 445]]),
        ("pen 610 420 -> 590 445 color=coral width=5", "pen", "coral", [[610, 420], [590, 445]]),
        ("pen 610 420 590 445 color=ink width=4px ttl=15000ms # left leg", "pen", "ink", [[610, 420], [590, 445]]),
        ("line 610 420 590 445 color=brown width=4", "pen", "brown", [[610, 420], [590, 445]]),
        ("pen 100 200 300 400 color=#162235 width=4 # hex outline", "pen", "#162235", [[100, 200], [300, 400]]),
    ]
    for raw, verb, color, pts in cases:
        cmd = parse_action_line(raw)
        assert cmd is not None, f"Failed to parse: {raw}"
        assert cmd.verb == verb and cmd.args["color"] == color and cmd.args["points"] == pts


def test_multiline_dsml_and_flower_instant_clear():
    from skydive_agent.actions.parser import LineActionParser, match_instant_clear

    p = LineActionParser()
    xml = (
        "<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="click">\n'
        '<｜DSML｜ parameter name="x" string="false">598</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="y" string="false">194</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>\n"
    )
    cmds = p.feed(xml) + p.flush()
    assert len(cmds) == 1 and cmds[0].verb == "click" and cmds[0].args["x"] == 598 and cmds[0].args["y"] == 194

    for phrase in ("清除这朵花。", "帮我擦掉这幅画", "清掉画笔"):
        c = match_instant_clear(phrase)
        assert c is not None and c.verb == "clear", f"Expected instant clear for {phrase!r}"


# === test_mcp_server.py ===
"""Unit tests for the zero-dependency Skydive Computer Use MCP stdio server."""
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from skydive_agent.mcp_server import SERVER_NAME, SkydiveMCPServer


def test_mcp_protocol_initialize_list_and_dry_run_actions() -> None:
    srv = SkydiveMCPServer(dry_run=True)

    init_res = asyncio.run(srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}))
    assert init_res is not None
    assert init_res["result"]["protocolVersion"] == "2025-03-26"
    assert init_res["result"]["serverInfo"]["name"] == SERVER_NAME

    # Notifications (no id) produce no reply
    assert asyncio.run(srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})) is None

    list_res = asyncio.run(srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
    assert list_res is not None
    tool_names = {t["name"] for t in list_res["result"]["tools"]}
    assert {"computer_screenshot", "computer_action", "computer_open", "computer_delegate"} <= tool_names

    # Multi-line action execution (including drawing primitives) in dry-run mode
    act_res = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "computer_action",
                    "arguments": {
                        "commands": "circle 480 320 30\nellipse 540 320 24 44 0\nclick 100 200",
                        "dry_run": True,
                        "return_screenshot": False,
                    },
                },
            }
        )
    )
    assert act_res is not None
    assert act_res["result"]["isError"] is False
    txt = act_res["result"]["content"][0]["text"]
    assert "circle 480 320 30 -> OK" in txt
    assert "click 100 200 -> OK" in txt

    # Convenience computer_open tool
    open_res = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "computer_open", "arguments": {"url": "https://github.com", "return_screenshot": False}},
            }
        )
    )
    assert open_res is not None
    assert open_res["result"]["isError"] is False
    assert 'open_url "https://github.com" -> OK' in open_res["result"]["content"][0]["text"]


def test_mcp_stdio_subprocess_roundtrip() -> None:
    env = dict(os.environ)
    env["SKYDIVE_MCP_DRY_RUN"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-m", "skydive_agent.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
    )
    try:
        payload = "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/list"}),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 12,
                        "method": "tools/call",
                        "params": {
                            "name": "computer_action",
                            "arguments": {"commands": ['open_app "Safari"'], "return_screenshot": False},
                        },
                    }
                ),
            ]
        ) + "\n"
        out, err = proc.communicate(payload, timeout=10)
        assert proc.returncode == 0, f"stderr={err}"
        lines = [json.loads(ln) for ln in out.splitlines() if ln.strip()]
        assert [r["id"] for r in lines] == [10, 11, 12]
        assert lines[0]["result"]["serverInfo"]["name"] == SERVER_NAME
        assert len(lines[1]["result"]["tools"]) == 4
        assert lines[2]["result"]["isError"] is False
    finally:
        if proc.poll() is None:
            proc.kill()


def test_plugin_bundle_files_valid() -> None:
    root = Path(__file__).resolve().parents[1] / "plugin" / "skydive-computer-use"
    manifest = json.loads((root / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "skydive-computer-use"
    assert (root / manifest["logo"]).is_file()
    mcp_cfg = json.loads((root / "mcp_config.json").read_text(encoding="utf-8"))
    assert "skydive-computer-use" in mcp_cfg["mcpServers"]
    assert (root / "skills" / "skydive-computer-use" / "SKILL.md").is_file()
    assert (root / "rules" / "AGENTS.md").is_file()


def test_issue25_windows_stdio_pipe_exits_cleanly_on_eof(monkeypatch) -> None:
    """Issue #25: Windows _serve_stdio reads stdin via asyncio.to_thread(readline) and exits cleanly on EOF."""
    import io
    import skydive_agent.mcp_server as mcp_mod

    payload = (
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                "{not valid json",
            ]
        )
        + "\n"
    ).encode("utf-8")

    class _FakeStdIn:
        def __init__(self, data: bytes) -> None:
            self.buffer = io.BytesIO(data)

    fake_out = io.StringIO()
    monkeypatch.setenv("SKYDIVE_MCP_DRY_RUN", "1")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "stdin", _FakeStdIn(payload))
    monkeypatch.setattr(sys, "stdout", fake_out)

    async def _run_and_verify() -> None:
        loop = asyncio.get_running_loop()

        async def _forbid_connect_read_pipe(*_a, **_kw):
            raise AssertionError("connect_read_pipe must not be called on win32")

        monkeypatch.setattr(loop, "connect_read_pipe", _forbid_connect_read_pipe)
        await asyncio.wait_for(mcp_mod._serve_stdio(), timeout=3.0)

    asyncio.run(_run_and_verify())

    replies = [json.loads(ln) for ln in fake_out.getvalue().splitlines() if ln.strip()]
    assert len(replies) == 3
    assert replies[0]["id"] == 1 and replies[0]["result"]["serverInfo"]["name"] == SERVER_NAME
    assert replies[1]["id"] == 2 and len(replies[1]["result"]["tools"]) == 4
    assert replies[2]["id"] is None and replies[2]["error"]["code"] == -32700


# === test_stop_pending_speech.py ===
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.config import AgentConfig, AppConfig, VADConfig


@pytest.mark.parametrize("asr_has_started", [True, False])
def test_stop_invalidates_queued_and_inflight_utterances(tmp_path, asr_has_started):
    async def check():
        entered = asyncio.Event()

        class SlowASR:
            async def transcribe(self, *_args):
                entered.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    # Simulate an ASR backend returning after cancellation.
                    return SimpleNamespace(text="synthetic request", elapsed_ms=10.0)

        cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(dry_run=True))
        cfg.context.runs_dir = str(tmp_path)
        store = SkyDiveRuntime(cfg, llm=object(), asr=SlowASR())
        session = SkydiveAppSession(None, store)
        session._start_task = AsyncMock()
        session.emit = AsyncMock()
        session._ptt_audio.extend(b"queued")
        session._spawn_asr_job(b"synthetic pcm")
        task, = session._asr_tasks
        if asr_has_started:
            await entered.wait()
        await session.handle_json(json.dumps({"type": "computer.input.nack", "data": {"scope": "user"}}))
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=0.5)
        session._start_task.assert_not_awaited()
        assert not session._ptt_audio
        assert session._asr_in_flight == 0
        assert not session._asr_tasks
        assert session.live_on  # Stop doesn't mute subsequent new requests.

    asyncio.run(check())


# === test_watch_frame_binding.py ===
import asyncio
from io import BytesIO
import json
from unittest.mock import AsyncMock

from PIL import Image

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import MEDIA_HEADER, SkydiveAppSession
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, VADConfig


def test_watch_metadata_resolves_its_frame_not_the_latest_frame(tmp_path):
    def packet(seq, color):
        buffer = BytesIO()
        Image.new("RGB", (8, 8), color=color).save(buffer, format="JPEG")
        jpeg = buffer.getvalue()
        return MEDIA_HEADER.pack(1, 0.1, seq) + jpeg, jpeg

    async def check():
        cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(dry_run=True, device_target="windows"))
        cfg.context.runs_dir = str(tmp_path)
        session = SkydiveAppSession(None, SkyDiveRuntime(cfg, llm=object(), asr=MockASR()))
        session._maybe_trigger_screen_watch = AsyncMock()
        packet_1, jpeg_1 = packet(1, "black")
        packet_2, jpeg_2 = packet(2, "red")
        await session.handle_binary(packet_1)
        await session.handle_binary(packet_2)
        assert session.latest_app_frame.jpeg_bytes == jpeg_2
        d = {"seq": 1, "change_ratio": 0.25}
        await session.handle_json(json.dumps({"type": "media.frame.meta", "data": d}))
        args, kwargs = session._maybe_trigger_screen_watch.call_args
        assert args == (d,)
        assert kwargs["frame_override"].jpeg_bytes == jpeg_1
        await session.handle_json(json.dumps({"type": "media.frame.meta", "data": {"seq": 999}}))
        assert session._maybe_trigger_screen_watch.await_count == 1

    asyncio.run(check())
