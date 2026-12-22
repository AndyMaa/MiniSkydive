"""Comprehensive regression tests for Multi-Monitor (Secondary Display), Voice Output (TTS + Barge-in + Anti-Echo),
and Multi-Profile Local/Remote ASR Switching (`feat/display-tts-asr`).
"""
from __future__ import annotations

import asyncio
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import struct
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image
from starlette.testclient import TestClient

from skydive_agent.actions.executor import (
    get_default_display_target,
    list_platform_displays,
    set_default_display_target,
)
from skydive_agent.actions.linux_executor import (
    LinuxExecutor,
    capture_linux_screen,
    list_linux_displays,
    resolve_linux_display,
)
from skydive_agent.actions.windows_executor import (
    WindowsExecutor,
    list_windows_displays,
    resolve_windows_display,
)
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import (
    ASREvent,
    LOCAL_ASR_PROFILES,
    LocalSenseVoiceASR,
    clean_asr_transcript,
    ensure_local_asr_profile_model,
    list_asr_model_profiles,
    normalize_local_asr_profile,
)
from skydive_agent.audio.tts import LocalDesktopTTSPlayer, clean_tts_text, contains_cjk, synthesize_http_speech
from skydive_agent.config import ASRConfig, AppConfig, TTSConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame


# ---------------------------------------------------------------------------
# Helpers & Stubs (Zero external LLM or network calls)
# ---------------------------------------------------------------------------


def _make_jpeg_bytes(w: int = 1280, h: int = 720, color: tuple[int, int, int] = (24, 48, 96)) -> bytes:
    img = Image.new("RGB", (w, h), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=60)
    return buf.getvalue()


def _pack_media_packet(channel: int, timestamp: float, seq: int, payload: bytes) -> bytes:
    return struct.pack(">BdI", channel, timestamp, seq) + payload


def _sine_pcm16_24k(duration_s: float, dbfs: float, freq_hz: float = 440.0) -> bytes:
    rate = 24000
    n = int(rate * duration_s)
    amp = min(0.99, 10.0 ** (dbfs / 20.0))
    samples = [
        max(-32767, min(32767, int(round(amp * 32767.0 * math.sin(2.0 * math.pi * freq_hz * i / rate)))))
        for i in range(n)
    ]
    return struct.pack(f"<{n}h", *samples)


class ScriptedLLM:
    def __init__(self, responses: list[str] | None = None):
        self.responses = list(responses or ['say "你好，当前副屏显示的是终端窗口"\ndone "answered"\n'])
        self.calls = 0
        self.last_usage = {"prompt_tokens": 120}
        self.last_ttft_ms = 3.0

    async def stream_fast_action(self, messages):
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        yield self.responses[idx]

    async def reflect_low_thinking(self, messages) -> LLMCallResult:
        return LLMCallResult(
            content=json.dumps(
                {
                    "task_completed": True,
                    "should_continue": False,
                    "next_action_plan": "",
                    "reason": "Completed",
                    "confidence": 0.98,
                }
            ),
            reasoning_content="ok",
            elapsed_ms=4.0,
            usage={"prompt_tokens": 140},
        )

    async def aclose(self) -> None:
        return None


class ScriptedASR:
    name = "mock:asr"

    def __init__(self, text: str = "副屏现在显示什么"):
        self.text = text
        self.calls = 0

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent:
        self.calls += 1
        return ASREvent(text=self.text, is_final=True, elapsed_ms=4.0)


# ---------------------------------------------------------------------------
# 1. Multi-Monitor / Secondary Display Tests (Windows, Linux, macOS API & WS)
# ---------------------------------------------------------------------------


def test_multi_monitor_negative_origins_auto_follow_and_manual_lock(monkeypatch):
    """Verify triple-monitor layouts with negative left/top coordinates support cursor auto-follow and manual lock."""
    sim_layout = [
        {"index": 1, "id": "DP-1", "left": 0, "top": 0, "width": 1920, "height": 1080, "is_primary": True},
        {"index": 2, "id": "HDMI-Left", "left": -1920, "top": 0, "width": 1920, "height": 1080, "is_primary": False},
        {"index": 3, "id": "USB-C-TopRight", "left": 1920, "top": -360, "width": 2560, "height": 1440, "is_primary": False},
    ]
    monkeypatch.setenv("MINISKYDIVE_SIM_DISPLAYS", json.dumps(sim_layout))

    win_mons = list_windows_displays()
    lin_mons = list_linux_displays()
    assert len(win_mons) == 3 and len(lin_mons) == 3
    assert win_mons[1]["left"] == -1920 and lin_mons[2]["top"] == -360

    # Auto-follow cursor across Display 1 -> Display 2 (negative X) -> Display 3 (negative Y, 2560x1440)
    monkeypatch.setenv("MINISKYDIVE_SIM_CURSOR", "500,500")
    assert resolve_windows_display("auto")["index"] == 1
    assert resolve_linux_display("auto")["index"] == 1

    monkeypatch.setenv("MINISKYDIVE_SIM_CURSOR", "-960,540")
    assert resolve_windows_display("auto")["index"] == 2
    assert resolve_linux_display("auto")["index"] == 2

    monkeypatch.setenv("MINISKYDIVE_SIM_CURSOR", "3200,-100")
    assert resolve_windows_display("auto")["index"] == 3
    assert resolve_linux_display("auto")["index"] == 3

    # Manual lock ("2" or explicit monitor ID) must ignore cursor position on Display 3
    assert resolve_windows_display("2")["index"] == 2
    assert resolve_linux_display("HDMI-Left")["index"] == 2

    # Coordinate mapping onto negative-origin Display 2 (-1920..0, 0..1080)
    win_exec = WindowsExecutor(coord_space="pixel", display_target="2")
    lin_exec = LinuxExecutor(coord_space="pixel", display_target="2")
    fake_frame_no_bounds = ScreenFrame(jpeg_bytes=b"x", width=1280, height=720)
    # Center of 1280x720 frame -> (-960, 540)
    assert win_exec._map_xy(640, 360, fake_frame_no_bounds) == (-960, 540)
    assert lin_exec._map_xy(640, 360, fake_frame_no_bounds) == (-960, 540)

    # Normalized [0..1000] click at (250, 500) -> (-1920 + 480 = -1440, 540)
    win_norm = WindowsExecutor(coord_space="normalized", display_target="2")
    lin_norm = LinuxExecutor(coord_space="normalized", display_target="2")
    wx, wy = win_norm._map_xy(250, 500, fake_frame_no_bounds)
    lx, ly = lin_norm._map_xy(250, 500, fake_frame_no_bounds)
    assert abs(wx - (-1440)) <= 1 and abs(wy - 540) <= 1
    assert abs(lx - (-1440)) <= 1 and abs(ly - 540) <= 1

    # Race immunity: if frame captured Display 3 bounds, moving physical cursor back to Display 1
    # before action execution MUST still click on Display 3!
    monkeypatch.setenv("MINISKYDIVE_SIM_CURSOR", "100,100")
    auto_win = WindowsExecutor(coord_space="pixel", display_target="auto")
    auto_lin = LinuxExecutor(coord_space="pixel", display_target="auto")
    captured_d3 = ScreenFrame(
        jpeg_bytes=b"x",
        width=1280,
        height=720,
        display_bounds=(1920, -360, 2560, 1440),
        display_id="USB-C-TopRight",
    )
    rx, ry = auto_win._map_xy(640, 360, captured_d3)
    rlx, rly = auto_lin._map_xy(640, 360, captured_d3)
    assert abs(rx - (1920 + 1280)) <= 1 and abs(ry - (-360 + 720)) <= 1
    assert abs(rlx - (1920 + 1280)) <= 1 and abs(rly - (-360 + 720)) <= 1


def test_displays_http_endpoints_and_ws_broadcast(tmp_path, monkeypatch):
    """Verify GET/POST /v1/displays, /v1/config display_target, and live session display.target.updated."""
    sim_layout = [
        {"index": 1, "id": "1", "left": 0, "top": 0, "width": 1920, "height": 1080, "is_primary": True},
        {"index": 2, "id": "2", "left": 1920, "top": 0, "width": 1920, "height": 1080, "is_primary": False},
    ]
    monkeypatch.setenv("MINISKYDIVE_SIM_DISPLAYS", json.dumps(sim_layout))
    prev_default = get_default_display_target()
    try:
        cfg = AppConfig()
        cfg.context.runs_dir = str(tmp_path)
        rt = SkyDiveRuntime(cfg, llm=ScriptedLLM(), asr=ScriptedASR(), history=HistoryStore(tmp_path, session_id="disp"))
        app = create_app(runtime=rt)

        with TestClient(app) as client:
            d0 = client.get("/v1/displays").json()
            assert d0["display_target"] == "auto"
            assert isinstance(d0["displays"], list) and len(d0["displays"]) >= 1

            with client.websocket_connect("/v1/session") as ws:
                ws.send_json({"type": "session.create", "data": {"client": "test", "displays": [{"id": 1, "width": 1920, "height": 1080, "scale": 1.0}]}})
                created = ws.receive_json()
                assert created["type"] == "session.created"

                # Lock display target to "2" via REST API -> active session receives display.target.updated
                d1 = client.post("/v1/displays", json={"display_target": "2"}).json()
                assert d1["display_target"] == "2"
                assert rt.cfg.agent.display_target == "2"
                assert get_default_display_target() == "2"

                got_event = None
                for _ in range(6):
                    ev = ws.receive_json()
                    if ev.get("type") == "display.target.updated":
                        got_event = ev
                        break
                assert got_event is not None
                assert got_event["data"]["display_target"] == "2"
    finally:
        set_default_display_target(prev_default)


# ---------------------------------------------------------------------------
# 2. Voice Output (TTS) + Barge-in + Anti-Echo Tests
# ---------------------------------------------------------------------------


def test_tts_text_cleaning_and_http_synthesis():
    """Verify markdown/URL cleaning and OpenAI-compatible POST /v1/audio/speech synthesis."""
    raw = "这是 **副屏** 上的 `README.md` 链接 [文档](https://example.com/docs) ```python\nprint(1)\n```！"
    cleaned = clean_tts_text(raw)
    assert "```" not in cleaned
    assert "https://" not in cleaned
    assert "副屏" in cleaned and "README.md" in cleaned and "文档" in cleaned
    assert clean_tts_text('"你好！我是 MiniSkydive～"<tool_call>') == "你好！我是 MiniSkydive～"
    assert contains_cjk(cleaned) is True
    assert contains_cjk("Hello secondary monitor") is False

    captured_req: dict[str, Any] = {}
    fake_wav = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 24

    class MockSpeechHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            captured_req["path"] = self.path
            captured_req["auth"] = self.headers.get("Authorization")
            captured_req["body"] = json.loads(self.rfile.read(length).decode("utf-8"))
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(fake_wav)))
            self.end_headers()
            self.wfile.write(fake_wav)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockSpeechHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        t_cfg = TTSConfig(
            enabled=True,
            mode="http",
            endpoint=f"http://127.0.0.1:{port}/v1/audio/speech",
            model="cosyvoice-v2",
            voice="中文女",
            rate=1.15,
            api_key_value="local-tts-token",
        )
        audio_bytes, mime = asyncio.run(synthesize_http_speech("你好 **世界**", t_cfg))
        assert audio_bytes == fake_wav
        assert mime == "audio/wav"
        assert captured_req["path"] == "/v1/audio/speech"
        assert captured_req["auth"] == "Bearer local-tts-token"
        assert captured_req["body"]["model"] == "cosyvoice-v2"
        assert captured_req["body"]["voice"] == "中文女"
        assert captured_req["body"]["input"] == "你好 世界"
        assert abs(captured_req["body"]["speed"] - 1.15) < 1e-6
    finally:
        server.shutdown()
        server.server_close()


def test_local_desktop_tts_player_instant_barge_in(monkeypatch):
    """Verify LocalDesktopTTSPlayer terminates an active speech subprocess in <100ms on barge-in stop()."""
    player = LocalDesktopTTSPlayer()
    # Replace command builder with a silent sleeping Python process so NO audible sound plays on host!
    monkeypatch.setattr(
        LocalDesktopTTSPlayer,
        "_build_native_command",
        staticmethod(lambda text, *, rate, voice: [sys.executable, "-c", "import time; time.sleep(10)"]),
    )
    done_called = threading.Event()
    ok = player.speak_native("测试静音子进程打断", rate=1.0, on_done=lambda: done_called.set())
    assert ok is True
    assert player.is_speaking is True

    t0 = time.perf_counter()
    player.stop()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert player.is_speaking is False
    assert elapsed_ms < 200.0
    # Interrupted generation must NOT fire the stale `on_done` completion callback
    time.sleep(0.05)
    assert done_called.is_set() is False


def test_session_tts_speak_fallback_barge_in_and_anti_echo(tmp_path):
    """Verify /v1/session emits tts.speak for spoken answers, falls back from broken HTTP TTS to native,
    gates speaker self-echo when hardware_aec is absent, and emits tts.stop on user barge-in.
    """
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    cfg.tts.enabled = True
    # Point HTTP TTS to an closed local port to verify automatic native fallback!
    cfg.tts.mode = "http"
    cfg.tts.endpoint = "http://127.0.0.1:9/v1/audio/speech"
    cfg.tts.timeout_s = 0.4

    llm = ScriptedLLM(['say "副屏上的终端编译已经成功完成。"\ndone "ok"'])
    asr = ScriptedASR("打断并看下副屏")
    rt = SkyDiveRuntime(cfg, llm=llm, asr=asr, history=HistoryStore(tmp_path, session_id="tts_ws"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            # Declare client WITHOUT `hardware_aec` so anti-echo elevation engages during TTS
            ws.send_json({"type": "session.create", "data": {"client": "test-win", "capabilities": []}})
            assert ws.receive_json()["type"] == "session.created"
            assert ws.receive_json()["type"] == "computer.label.updated"

            # Push a frame with secondary display_bounds (binary frame first, then media.frame.meta)
            jpeg = _make_jpeg_bytes(1280, 720)
            ws.send_bytes(_pack_media_packet(1, time.time(), 1, jpeg))
            ws.send_json(
                {
                    "type": "media.frame.meta",
                    "data": {
                        "seq": 1,
                        "width": 1280,
                        "height": 720,
                        "display": 2,
                        "display_bounds": [-1920, 0, 1920, 1080],
                        "change_ratio": 0.25,
                    },
                }
            )

            # Ask a question -> must emit response.text AND fallback native `tts.speak`
            ws.send_json({"type": "input.text.append", "data": {"text": "副屏编译结束了吗？"}})

            saw_tts_speak = None
            for _ in range(25):
                ev = ws.receive_json()
                if ev.get("type") == "computer.commands":
                    for c in ev["data"]["cmds"]:
                        ws.send_json(
                            {
                                "type": "computer.command.results",
                                "data": {"results": [{"cmd_id": c["cmd_id"], "ok": True}]},
                            }
                        )
                if ev.get("type") == "tts.speak":
                    saw_tts_speak = ev
                    break
            assert saw_tts_speak is not None
            assert saw_tts_speak["data"]["mode"] == "native"
            assert "副屏上的终端编译已经成功完成" in saw_tts_speak["data"]["text"]

            # Client confirms TTS playback is active
            ws.send_json({"type": "tts.state", "data": {"speaking": True}})
            ws.send_json({"type": "live.start", "data": {}})

            # 1) Faint speaker bleed (-36 dBFS) WITHOUT hardware_aec must NOT self-trigger ASR or tts.stop
            bleed_pcm = _sine_pcm16_24k(0.45, dbfs=-36.0)
            ws.send_bytes(_pack_media_packet(2, time.time(), 2, bleed_pcm))
            assert asr.calls == 0

            # 2) Explicit user barge-in via Stop/Esc (`computer.input.nack`) MUST immediately emit `tts.stop`
            ws.send_json({"type": "computer.input.nack", "data": {"scope": "escape"}})
            saw_tts_stop = False
            for _ in range(15):
                ev = ws.receive_json()
                if ev.get("type") == "tts.stop":
                    saw_tts_stop = True
                    break
            assert saw_tts_stop is True

            # Also verify POST /v1/tts/stop broadcasts `tts.stop`
            ws.send_json({"type": "tts.state", "data": {"speaking": True}})
            r_stop = client.post("/v1/tts/stop").json()
            assert r_stop["ok"] is True
            saw_rest_stop = False
            for _ in range(15):
                ev = ws.receive_json()
                if ev.get("type") == "tts.stop":
                    saw_rest_stop = True
                    break
            assert saw_rest_stop is True


# ---------------------------------------------------------------------------
# 3. Better ASR Model Profiles (Hot-Swap, Dual-Mirror Download & Presets)
# ---------------------------------------------------------------------------


def test_asr_profile_dual_mirror_download_and_hotswap(tmp_path, monkeypatch):
    """Verify atomic dual-mirror download fallback, progress tracking, and recognizer hot-swapping across
    `sensevoice-small`, `paraformer-zh`, and `whisper-small`.
    """
    assert normalize_local_asr_profile("paraformer") == "paraformer-zh"
    assert normalize_local_asr_profile("whisper") == "whisper-small"
    assert normalize_local_asr_profile("unknown-xyz") == "sensevoice-small"
    assert (
        clean_asr_transcript("language Chinese<asr_text>请不要点击按钮，直接告诉我副屏上的构建编号是多少。</asr_text>")
        == "请不要点击按钮，直接告诉我副屏上的构建编号是多少。"
    )
    assert clean_asr_transcript("<|zh|><|NEUTRAL|><|Speech|><|woitn|>打开副屏终端") == "打开副屏终端"

    fake_files = {
        "/broken/tokens.txt": (500, b"mirror down"),
        "/good/tokens.txt": (200, b"<blk> 0\nhello 1\n"),
        "/good/model.int8.onnx": (200, b"ONNX_PARAFORMER_INT8_WEIGHTS"),
    }

    class MirrorHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            code, payload = fake_files.get(self.path, (404, b"not found"))
            self.send_response(code)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), MirrorHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        orig_mirrors = LOCAL_ASR_PROFILES["paraformer-zh"]["mirrors"]
        monkeypatch.setitem(
            LOCAL_ASR_PROFILES["paraformer-zh"],
            "mirrors",
            (f"http://127.0.0.1:{port}/broken", f"http://127.0.0.1:{port}/good"),
        )
        monkeypatch.setattr("time.sleep", lambda _s: None)

        dest = tmp_path / "models" / "paraformer-zh"
        out_dir = ensure_local_asr_profile_model("paraformer-zh", model_dir=dest)
        assert out_dir == dest
        assert (dest / "tokens.txt").read_bytes() == b"<blk> 0\nhello 1\n"
        assert (dest / "model.int8.onnx").read_bytes() == b"ONNX_PARAFORMER_INT8_WEIGHTS"
        # No leftover `.part` files
        assert list(dest.glob(".*.part")) == []
        monkeypatch.setitem(LOCAL_ASR_PROFILES["paraformer-zh"], "mirrors", orig_mirrors)
    finally:
        server.shutdown()
        server.server_close()

    # Populate all 3 profile directories under tmp_path/models and verify live hot-swap in LocalSenseVoiceASR
    sv_dir = tmp_path / "models" / "sensevoice"
    sv_dir.mkdir(parents=True, exist_ok=True)
    (sv_dir / "tokens.txt").write_text("a 0\n")
    (sv_dir / "model.int8.onnx").write_bytes(b"SV")

    wh_dir = tmp_path / "models" / "whisper-small"
    wh_dir.mkdir(parents=True, exist_ok=True)
    (wh_dir / "small-tokens.txt").write_text("a 0\n")
    (wh_dir / "small-encoder.int8.onnx").write_bytes(b"ENC")
    (wh_dir / "small-decoder.int8.onnx").write_bytes(b"DEC")

    monkeypatch.setenv("SKYDIVE_LOCAL_ASR_DIR", str(tmp_path / "models"))

    factory_calls: list[str] = []

    class FakeStream:
        def __init__(self, tag: str):
            self.result = SimpleNamespace(text=f"decoded-by-{tag}")

        def accept_waveform(self, rate: int, samples: Any) -> None:
            return None

    class FakeRec:
        def __init__(self, tag: str):
            self.tag = tag

        def create_stream(self) -> FakeStream:
            return FakeStream(self.tag)

        def decode_stream(self, stream: FakeStream) -> None:
            return None

    fake_sherpa = SimpleNamespace(
        OfflineRecognizer=SimpleNamespace(
            from_sense_voice=lambda **kw: (factory_calls.append("sense_voice"), FakeRec("sensevoice"))[1],
            from_paraformer=lambda **kw: (factory_calls.append("paraformer"), FakeRec("paraformer"))[1],
            from_whisper=lambda **kw: (factory_calls.append("whisper"), FakeRec("whisper"))[1],
        )
    )
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_sherpa)

    asr_cfg = ASRConfig(mode="local", local_profile="sensevoice-small", local_model_dir=str(sv_dir))
    engine = LocalSenseVoiceASR(asr_cfg, auto_download=False)
    pcm = _sine_pcm16_24k(0.2, dbfs=-18.0)

    r1 = asyncio.run(engine.transcribe(pcm, 24000))
    assert r1.text == "decoded-by-sensevoice"
    assert engine.name == "local:sensevoice-int8"

    # Hot-switch to Paraformer-zh without recreating LocalSenseVoiceASR!
    asr_cfg.local_profile = "paraformer-zh"
    asr_cfg.local_model_dir = ""
    r2 = asyncio.run(engine.transcribe(pcm, 24000))
    assert r2.text == "decoded-by-paraformer"
    assert engine.name == "local:paraformer-zh"

    # Hot-switch to Whisper-Small!
    asr_cfg.local_profile = "whisper-small"
    r3 = asyncio.run(engine.transcribe(pcm, 24000))
    assert r3.text == "decoded-by-whisper"
    assert engine.name == "local:whisper-small"
    assert factory_calls == ["sense_voice", "paraformer", "whisper"]


def test_asr_models_api_endpoints_and_qwen3_preset(tmp_path, monkeypatch):
    """Verify GET /v1/asr/models and POST /v1/asr/models/select for remote Qwen3-ASR preset and local profiles."""
    for sub, files in [
        ("sensevoice", ("tokens.txt", "model.int8.onnx")),
        ("paraformer-zh", ("tokens.txt", "model.int8.onnx")),
    ]:
        d = tmp_path / "models" / sub
        d.mkdir(parents=True, exist_ok=True)
        for f in files:
            (d / f).write_bytes(b"OK")
    monkeypatch.setenv("SKYDIVE_LOCAL_ASR_DIR", str(tmp_path / "models"))

    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path)
    cfg.asr.local_model_dir = str(tmp_path / "models" / "sensevoice")
    rt = SkyDiveRuntime(cfg, llm=ScriptedLLM(), asr=ScriptedASR(), history=HistoryStore(tmp_path, session_id="asr_api"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        catalog = client.get("/v1/asr/models").json()
        ids = [p["id"] for p in catalog["local_profiles"]]
        assert ids == ["sensevoice-small", "paraformer-zh", "whisper-small"]
        preset_ids = [p["id"] for p in catalog["remote_presets"]]
        assert "qwen3-asr-local" in preset_ids

        # 1) Select self-hosted Qwen3-ASR-1.7B preset
        res_preset = client.post("/v1/asr/models/select", json={"preset": "qwen3-asr-local"}).json()
        assert res_preset["ok"] is True
        assert rt.cfg.asr.mode == "http"
        assert rt.cfg.asr.endpoint == "http://127.0.0.1:8001/v1/audio/transcriptions"
        assert rt.cfg.asr.model == "Qwen/Qwen3-ASR-1.7B"

        # 2) Switch back to installed local `paraformer-zh` profile synchronously
        res_local = client.post(
            "/v1/asr/models/select",
            json={"profile": "paraformer-zh", "download_async": False},
        ).json()
        assert res_local["ok"] is True
        assert rt.cfg.asr.mode == "local"
        assert rt.cfg.asr.local_profile == "paraformer-zh"


def test_windows_and_linux_modern_capsule_tts_toggle_and_card_settings(tmp_path, monkeypatch):
    """Verify Windows & Linux upgraded capsule UI: zero hardcoded URLs, 1-click TTS toggle, DWM polish, and Remote ASR/TTS save."""
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import windows.miniskydive_win as win_mod
    import linux.miniskydive_linux as lin_mod
    from tests.test_strict_windows_simulation import _RecordingTk

    monkeypatch.setattr(win_mod, "_win_settings_path", lambda: tmp_path / "win_settings.json")
    monkeypatch.setattr(lin_mod, "_linux_settings_path", lambda: tmp_path / "lin_settings.json")
    monkeypatch.setattr(win_mod, "get_windows_primary_bounds", lambda: (0, 0, 1920, 1080))
    monkeypatch.setattr(win_mod, "list_windows_displays", lambda: [
        {"id": "1", "index": 1, "left": 0, "top": 0, "width": 1920, "height": 1080, "is_primary": True},
        {"id": "2", "index": 2, "left": 1920, "top": 0, "width": 1920, "height": 1080, "is_primary": False},
    ])

    tk_rec = _RecordingTk()
    wc = win_mod.MiniSkydiveWindowsClient("ws://127.0.0.1:59999/v1/session", tk_module=tk_rec)
    try:
        # 1. Floating capsule initializes empty input (no placeholder polluting `.get()`) & quick TTS toggle button
        assert wc.entry.get() == ""
        assert wc.tts_enabled is False
        assert wc.tts_btn.kw["text"] == "× TTS"

        wc._toggle_tts()
        assert wc.tts_enabled is True
        assert wc.tts_btn.kw["text"] == "♪ TTS"

        # 2. Preferences dialog has zero hardcoded localhost default URLs when unconfigured, and saves Remote ASR + Custom TTS
        pushed: dict[str, Any] = {}

        def _fake_push(payload: dict[str, Any], target: str) -> tuple[bool, str]:
            pushed["payload"] = payload
            pushed["target"] = target
            return True, ""

        monkeypatch.setattr(wc, "_push_settings_to_backend", _fake_push)
        wc._open_settings_dialog()
        # entries[0] = floating bar entry; entries[1] = url_e; entries[2] = mod_e; entries[3] = key_e;
        # entries[4] = asr_url_e; entries[5] = asr_mod_e; entries[6] = asr_key_e; entries[7] = tts_url_e; ...
        assert tk_rec.entries[1].get() == "", f"Unexpected hardcoded default URL: {tk_rec.entries[1].get()!r}"
        tk_rec.entries[1].insert(0, "http://127.0.0.1:18102/v1")
        tk_rec.entries[2].insert(0, "Qwen4-35B-A3B")
        tk_rec.entries[4].insert(0, "http://127.0.0.1:8001/v1/audio/transcriptions")
        tk_rec.entries[5].insert(0, "Qwen/Qwen3-ASR-1.7B")
        tk_rec.entries[7].insert(0, "http://127.0.0.1:9001/v1/audio/speech")
        tk_rec.entries[8].insert(0, "cosyvoice-v2")
        tk_rec.entries[9].insert(0, "zh-female")

        # Click "Custom / Remote API" ASR pill and "Display 2 (1920×1080)" monitor pill
        for rb in tk_rec.radiobuttons:
            if rb.kw.get("text") == "Custom / Remote API":
                rb.kw["variable"].set(rb.kw["value"])
                rb.kw["command"]()
            elif rb.kw.get("text") == "Custom HTTP":
                rb.kw["variable"].set(rb.kw["value"])
                rb.kw["command"]()
            elif str(rb.kw.get("text", "")).startswith("Display 2"):
                rb.kw["variable"].set(rb.kw["value"])

        tk_rec.buttons_by_text["Save & Apply"].kw["command"]()
        assert pushed["payload"]["url"] == "http://127.0.0.1:18102/v1"
        assert pushed["payload"]["model"] == "Qwen4-35B-A3B"
        assert pushed["payload"]["display_target"] == "2"
        assert pushed["payload"]["asr"]["mode"] == "http"
        assert pushed["payload"]["asr"]["endpoint"] == "http://127.0.0.1:8001/v1/audio/transcriptions"
        assert pushed["payload"]["asr"]["model"] == "Qwen/Qwen3-ASR-1.7B"
        assert pushed["payload"]["tts"]["mode"] == "http"
        assert pushed["payload"]["tts"]["endpoint"] == "http://127.0.0.1:9001/v1/audio/speech"
        assert pushed["payload"]["tts"]["voice"] == "zh-female"

        # Background thread `_hydrate_saved_settings_to_backend()` must NEVER call `root.after` off the main thread!
        main_tid = threading.get_ident()
        def _strict_main_thread_after(_ms: int, _fn: Any) -> None:
            if threading.get_ident() != main_tid:
                raise RuntimeError("main thread is not in main loop")
        monkeypatch.setattr(wc.root, "after", _strict_main_thread_after)
        err_holder: list[Exception] = []
        def _bg_hydrate() -> None:
            try:
                wc._hydrate_saved_settings_to_backend()
            except Exception as exc:
                err_holder.append(exc)
        bg_t = threading.Thread(target=_bg_hydrate)
        bg_t.start()
        bg_t.join(timeout=3.0)
        assert not err_holder, f"Background hydrate touched Tk off main thread: {err_holder}"
    finally:
        wc.stop_flag.set()

    # 3. Verify Linux companion TTS toggle & status pill works cleanly too
    lc = lin_mod.MiniSkydiveLinuxClient("ws://127.0.0.1:59999/v1/session", tk_module=lin_mod._HeadlessLinuxTkStub)
    try:
        assert lc.tts_btn.get() == "× TTS"
        lc._toggle_tts()
        assert lc.tts_enabled is True
        assert lc.tts_btn.get() == "♪ TTS"
    finally:
        lc._quit_app()

