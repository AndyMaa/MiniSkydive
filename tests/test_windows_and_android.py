from __future__ import annotations


# === test_windows_and_android.py ===
"""Unit and end-to-end integration tests for Android Phone (ADB), Windows (Win32), and Live Web Console."""
import asyncio
import base64
import ctypes
import io
import json
from types import SimpleNamespace
from typing import Any, AsyncIterator

from PIL import Image
from starlette.testclient import TestClient

from skydive_agent.actions.android_executor import (
    AndroidExecutor,
    _DEVICE_DIMENSIONS,
    _normalize_screencap_png,
    capture_android_screen,
)
from skydive_agent.actions.executor import make_platform_executor, normalize_device_target
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.actions.windows_executor import (
    KEYEVENTF_KEYUP,
    KEYEVENTF_UNICODE,
    WindowsExecutor,
    _INPUT,
    map_windows_coords,
    normalize_to_win32_absolute,
    resolve_windows_vk,
)
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.api.skydive_session import MEDIA_HEADER
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame


def _png_bytes(w: int, h: int, color: tuple[int, int, int] = (30, 140, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def _jpg_bytes(w: int, h: int, color: tuple[int, int, int] = (10, 10, 10)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def test_normalize_device_target_and_factory():
    assert normalize_device_target("phone") == "android"
    assert normalize_device_target("ANDROID") == "android"
    assert normalize_device_target("mobile") == "android"
    assert normalize_device_target("windows") == "windows"
    assert normalize_device_target("win32") == "windows"
    assert normalize_device_target("auto", platform_override="win32") == "windows"
    assert normalize_device_target("auto", platform_override="darwin") == "macos"

    assert type(make_platform_executor(target="phone")).__name__ == "AndroidExecutor"
    assert type(make_platform_executor(target="windows")).__name__ == "WindowsExecutor"
    assert type(make_platform_executor(target="phone", dry_run=True)).__name__ == "DryRunExecutor"


def test_android_capture_downscale_and_crlf_repair(monkeypatch):
    raw_png = _png_bytes(1080, 2400, (40, 200, 120))
    corrupted_crlf = raw_png.replace(b"\n", b"\r\n")
    assert _normalize_screencap_png(corrupted_crlf) == raw_png

    monkeypatch.setattr("skydive_agent.actions.android_executor.resolve_adb_binary", lambda _p="adb": "/usr/bin/adb")
    monkeypatch.setattr("skydive_agent.actions.android_executor.pick_android_serial", lambda s="", _a="adb": s or "emu-5554")
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kw: SimpleNamespace(returncode=0, stdout=raw_png, stderr=b""),
    )

    frame = capture_android_screen(max_edge=1280, jpeg_quality=70, seq=7, serial="emu-5554")
    assert (frame.width, frame.height, frame.seq) == (576, 1280, 7)
    assert _DEVICE_DIMENSIONS["emu-5554"] == (1080, 2400)


def test_android_executor_touch_scroll_cjk_and_apps(monkeypatch):
    _DEVICE_DIMENSIONS["phone-1"] = (1080, 2400)
    monkeypatch.setattr("skydive_agent.actions.android_executor.resolve_adb_binary", lambda _p="adb": "/usr/bin/adb")
    monkeypatch.setattr("skydive_agent.actions.android_executor.pick_android_serial", lambda s="", _a="adb": "phone-1")

    shell_calls: list[str] = []
    has_adb_ime = {"on": True}

    async def fake_adb_shell(self, adb: str, target: str, shell_cmd: str, *, timeout: float = 8.0):
        shell_calls.append(shell_cmd)
        if shell_cmd == "ime list -a -s":
            return (0, "com.android.adbkeyboard/.AdbIME" if has_adb_ime["on"] else "com.google.android.inputmethod.latin", "")
        return (0, "Events injected: 1", "")

    monkeypatch.setattr(AndroidExecutor, "_adb_shell", fake_adb_shell)

    ex = AndroidExecutor(serial="phone-1", coord_space="pixel", app_open_wait_ms=0)
    portrait_frame = ScreenFrame(jpeg_bytes=b"", width=576, height=1280, seq=1)

    async def run_all():
        # Center click on 576x1280 -> physical (540, 1200) on 1080x2400
        r1 = await ex.execute(parse_action_line("click 288 640"), portrait_frame)
        assert r1.ok and shell_calls[-1] == "input tap 540 1200"

        # Landscape rotation auto-detection: 1280x576 frame flips cached (1080, 2400) -> (2400, 1080)
        landscape_frame = ScreenFrame(jpeg_bytes=b"", width=1280, height=576, seq=2)
        r_rot = await ex.execute(parse_action_line("click 640 288"), landscape_frame)
        assert r_rot.ok and shell_calls[-1] == "input tap 1200 540"

        # Switch back to portrait and test touchscreen scroll: DY>0 scrolls DOWN => finger swipes UP
        _DEVICE_DIMENSIONS["phone-1"] = (1080, 2400)
        r_scr = await ex.execute(parse_action_line("scroll 288 640 0 5"), portrait_frame)
        assert r_scr.ok
        parts = shell_calls[-1].split()
        # `input swipe sx sy ex ey 280` -> ey < sy (finger moves UP to scroll content down)
        assert parts[:2] == ["input", "swipe"] and int(parts[5]) < int(parts[3])
        # DY<0 scrolls UP => finger swipes DOWN (ey > sy); DX>0 scrolls RIGHT => finger swipes LEFT (ex < sx)
        r_scr_up = await ex.execute(parse_action_line("scroll 288 640 0 -5"), portrait_frame)
        assert r_scr_up.ok
        parts_up = shell_calls[-1].split()
        assert parts_up[:2] == ["input", "swipe"] and int(parts_up[5]) > int(parts_up[3])
        r_scr_right = await ex.execute(parse_action_line("scroll 288 640 5 0"), portrait_frame)
        assert r_scr_right.ok
        parts_right = shell_calls[-1].split()
        assert parts_right[:2] == ["input", "swipe"] and int(parts_right[4]) < int(parts_right[2])

        # CJK text via ADBKeyboard base64 broadcast
        r_cjk = await ex.execute(parse_action_line('type "你好世界"'), portrait_frame)
        assert r_cjk.ok
        expected_b64 = base64.b64encode("你好世界".encode("utf-8")).decode("ascii")
        assert f"ADB_INPUT_B64 --es msg {expected_b64}" in shell_calls[-1]

        # CJK fallback via Android 10+ native `cmd clipboard` + KEYCODE_PASTE when ADBKeyboard is absent
        ex2 = AndroidExecutor(serial="phone-1", coord_space="pixel", app_open_wait_ms=0)
        has_adb_ime["on"] = False
        r_clip = await ex2.execute(parse_action_line('type "测试粘贴"'), portrait_frame)
        assert r_clip.ok and "cmd clipboard set text" in shell_calls[-1] and "279" in shell_calls[-1]

        # App launch & navigation keys
        r_app = await ex.execute(parse_action_line('open_app "微信"'), portrait_frame)
        assert r_app.ok and "com.tencent.mm" in shell_calls[-1]
        r_back = await ex.execute(parse_action_line("press esc"), portrait_frame)
        assert r_back.ok and shell_calls[-1] == "input keyevent 4"
        r_copy = await ex.execute(parse_action_line("hotkey cmd+c"), portrait_frame)
        assert r_copy.ok and shell_calls[-1] == "input keyevent 278"

    asyncio.run(run_all())


def test_windows_struct_sizing_coord_mapping_and_unicode_encoding():
    # On 64-bit Python, Win32 INPUT struct MUST be 40 bytes (or 28 bytes on 32-bit)
    expected_size = 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28
    assert ctypes.sizeof(_INPUT) == expected_size

    frame = ScreenFrame(jpeg_bytes=b"", width=1280, height=720, seq=1)
    px, py = map_windows_coords(640, 360, frame=frame, primary_bounds=(0, 0, 2560, 1440), coord_space="pixel")
    assert (px, py) == (1281, 721)  # nearest pixel on the inclusive display interval

    # Multi-monitor virtual desktop (-1920, 0, 4480, 1440): primary origin (0, 0) maps to ~28086
    ax, ay = normalize_to_win32_absolute(0, 720, (-1920, 0, 4480, 1440))
    assert 28080 <= ax <= 28095 and 32750 <= ay <= 32790

    # Cross-platform shortcut normalization: `cmd` in combo -> VK_CONTROL (0x11); standalone `cmd` -> VK_LWIN (0x5B)
    assert resolve_windows_vk("cmd", in_combo=True) == 0x11
    assert resolve_windows_vk("cmd", in_combo=False) == 0x5B
    assert resolve_windows_vk("f5", in_combo=False) == 0x74

    # UTF-16LE surrogate-pair Unicode key events (CJK + 4-byte emoji + newline)
    wex = WindowsExecutor()
    evts = wex._unicode_inputs("中🪂\n")
    # '中' = 1 UTF-16 unit (2 events), '🪂' = 2 UTF-16 surrogate units (4 events), '\n' = VK_RETURN down+up (2 events)
    assert len(evts) == 8
    assert evts[0].u.ki.wScan == ord("中") and (evts[0].u.ki.dwFlags & KEYEVENTF_UNICODE)
    assert evts[1].u.ki.dwFlags == (KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)
    assert evts[6].u.ki.wVk == 0x0D and evts[7].u.ki.wVk == 0x0D


class _PhoneTapLLM:
    def __init__(self) -> None:
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms = 2.0
        self.seen_images: list[tuple[int, int]] = []
        self.step = 0

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        self.step += 1
        content = messages[-1]["content"]
        if isinstance(content, list):
            for part in reversed(content):
                if isinstance(part, dict) and part.get("type") == "image_url":
                    b64 = str(part["image_url"]["url"]).split(",", 1)[1]
                    with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
                        self.seen_images.append(im.size)
                    break
        if self.step == 1:
            yield "click 288 640\n"
        else:
            yield 'say "已点击手机屏幕"\ndone "tapped phone"\n'

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        return LLMCallResult(content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}))

    async def aclose(self) -> None:
        return None


def test_web_console_and_session_android_phone_e2e(tmp_path, monkeypatch):
    _DEVICE_DIMENSIONS["emu-phone"] = (1080, 2400)
    phone_png = _png_bytes(1080, 2400, (20, 160, 200))
    tapped: list[str] = []

    monkeypatch.setattr("skydive_agent.actions.android_executor.resolve_adb_binary", lambda _p="adb": "/usr/bin/adb")
    monkeypatch.setattr("skydive_agent.actions.android_executor.pick_android_serial", lambda s="", _a="adb": s or "emu-phone")
    monkeypatch.setattr(
        "skydive_agent.api.server.list_android_devices",
        lambda _p="adb": [{"serial": "emu-phone", "state": "device", "detail": "Pixel_8"}],
    )
    monkeypatch.setattr(
        "skydive_agent.actions.android_executor.list_android_devices",
        lambda _p="adb": [{"serial": "emu-phone", "state": "device", "detail": "Pixel_8"}],
    )
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kw: SimpleNamespace(returncode=0, stdout=phone_png, stderr=b""),
    )

    async def fake_adb_shell(self, adb: str, target: str, shell_cmd: str, *, timeout: float = 8.0):
        tapped.append(f"{target}:{shell_cmd}")
        return (0, "ok", "")

    monkeypatch.setattr(AndroidExecutor, "_adb_shell", fake_adb_shell)

    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False
    cfg.agent.dry_run = False
    cfg.agent.watch_max_edge = 1280
    cfg.agent.post_action_settle_ms = 0
    llm = _PhoneTapLLM()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), history=HistoryStore(tmp_path, session_id="phone-e2e"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        # 1. Verify `/console` & `/phone` HTML UI and `/v1/device` target switching
        assert client.get("/console").status_code == 200
        assert "MiniSkydive Console" in client.get("/phone").text

        r_set = client.post("/v1/device", json={"device_target": "phone", "adb_serial": "emu-phone"})
        assert r_set.status_code == 200
        dev_info = r_set.json()
        assert dev_info["resolved_target"] == "android"
        assert dev_info["adb_devices"][0]["serial"] == "emu-phone"

        r_shot = client.get("/v1/device/screenshot.jpg")
        assert r_shot.status_code == 200 and r_shot.headers["content-type"] == "image/jpeg"
        with Image.open(io.BytesIO(r_shot.content)) as shot_im:
            assert shot_im.size == (576, 1280)

        # 2. Connect `/v1/session`, send a host desktop frame (must be ignored in phone mode!), and execute phone tap
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({"type": "session.create", "data": {"mode": "drive", "drive_consent": True}})
            assert ws.receive_json()["type"] == "session.created"
            assert ws.receive_json()["type"] == "computer.label.updated"

            # Host desktop 1470x956 frame must NOT override the 576x1280 Android portrait phone screen
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.1, 1) + _jpg_bytes(1470, 956))
            ws.send_json({"type": "input.text.append", "data": {"text": "点一下手机屏幕中间"}})

            saw_ripple = False
            for _ in range(50):
                ev = ws.receive_json()
                if ev["type"] == "touch.ripple":
                    saw_ripple = True
                if ev["type"] == "task.updated" and ev["data"]["state"] == "done":
                    break

            assert saw_ripple
            assert llm.seen_images[0] == (576, 1280)
            assert "emu-phone:input tap 540 1200" in tapped


def test_mcp_server_dynamic_phone_target(monkeypatch):
    from skydive_agent.mcp_server import SkydiveMCPServer

    _DEVICE_DIMENSIONS["mcp-phone"] = (1080, 2400)
    phone_png = _png_bytes(1080, 2400, (35, 160, 220))
    adb_calls: list[str] = []

    monkeypatch.setattr("skydive_agent.actions.android_executor.resolve_adb_binary", lambda _p="adb": "/usr/bin/adb")
    monkeypatch.setattr("skydive_agent.actions.android_executor.pick_android_serial", lambda s="", _a="adb": s or "mcp-phone")
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kw: SimpleNamespace(returncode=0, stdout=phone_png, stderr=b""),
    )

    async def fake_adb_shell(self, adb: str, target: str, shell_cmd: str, *, timeout: float = 8.0):
        adb_calls.append(f"{target}:{shell_cmd}")
        return (0, "ok", "")

    monkeypatch.setattr(AndroidExecutor, "_adb_shell", fake_adb_shell)

    async def run():
        srv = SkydiveMCPServer()
        tools = (await srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}))["result"]["tools"]
        assert "target" in tools[0]["inputSchema"]["properties"]

        r_shot = await srv.handle_tool_call("computer_screenshot", {"target": "phone", "adb_serial": "mcp-phone", "max_edge": 1280})
        assert not r_shot["isError"] and "576x1280" in r_shot["content"][0]["text"]

        r_act = await srv.handle_tool_call("computer_action", {
            "target": "phone",
            "adb_serial": "mcp-phone",
            "commands": "click 288 640",
            "settle_ms": 0,
        })
        assert not r_act["isError"]
        assert "mcp-phone:input tap 540 1200" in adb_calls

    asyncio.run(run())


def test_android_screencap_shell_fallback_and_live_hotswitch_no_desktop_ink(tmp_path, monkeypatch):
    _DEVICE_DIMENSIONS["pixel-hot"] = (1080, 2400)
    crlf_png = _png_bytes(1080, 2400, (50, 180, 100)).replace(b"\n", b"\r\n")
    adb_log: list[str] = []

    monkeypatch.setattr("skydive_agent.actions.android_executor.resolve_adb_binary", lambda _p="adb": "/usr/bin/adb")
    monkeypatch.setattr("skydive_agent.actions.android_executor.pick_android_serial", lambda s="", _a="adb": s or "pixel-hot")

    def fake_run(cmd, **kw):
        if "devices" in cmd:
            return SimpleNamespace(returncode=0, stdout="List of devices attached\npixel-hot\tdevice model:Pixel\n", stderr="")
        if "size" in cmd:
            return SimpleNamespace(returncode=0, stdout="Physical size: 1080x2400\n", stderr="")
        if "exec-out" in cmd:
            return SimpleNamespace(returncode=1, stdout=b"", stderr=b"exec-out unsupported")
        return SimpleNamespace(returncode=0, stdout=crlf_png, stderr=b"")

    monkeypatch.setattr("subprocess.run", fake_run)

    # 1. Verify `exec-out` failure falls back cleanly to `adb shell screencap -p` with CRLF repair
    fr = capture_android_screen(max_edge=1280, serial="pixel-hot")
    assert (fr.width, fr.height) == (576, 1280)

    async def fake_adb_shell(self, adb: str, target: str, shell_cmd: str, *, timeout: float = 8.0):
        adb_log.append(shell_cmd)
        if shell_cmd == "ime list -a -s":
            return (0, "com.google.android.inputmethod.latin", "")
        return (0, "ok", "")

    monkeypatch.setattr(AndroidExecutor, "_adb_shell", fake_adb_shell)

    class _PhoneMatrixLLM:
        def __init__(self) -> None:
            self.last_usage: dict[str, Any] = {}
            self.last_ttft_ms = 2.0
            self.turn = 0

        async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
            self.turn += 1
            if self.turn == 1:
                yield 'open_app "微信"\nclick 288 640\ntype "你好MiniSkydive"\ncircle 288 640 60\npress back\n'
            else:
                yield 'done "ok"\n'

        async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
            return LLMCallResult(content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}))

        async def aclose(self) -> None:
            return None

    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False
    cfg.agent.dry_run = False
    cfg.agent.watch_max_edge = 1280
    cfg.agent.post_action_settle_ms = 0
    rt = SkyDiveRuntime(cfg, llm=_PhoneMatrixLLM(), asr=MockASR(), history=HistoryStore(tmp_path, session_id="hot"))
    app = create_app(runtime=rt)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({"type": "session.create", "data": {"mode": "drive", "drive_consent": True}})
            assert ws.receive_json()["type"] == "session.created"
            assert ws.receive_json()["type"] == "computer.label.updated"

            ws.send_bytes(MEDIA_HEADER.pack(1, 0.1, 1) + _jpg_bytes(1470, 956))
            r_sw = client.post("/v1/device", json={"device_target": "phone", "adb_serial": "pixel-hot"})
            assert r_sw.status_code == 200 and r_sw.json()["resolved_target"] == "android"

            # Host desktop frames & meta while in phone mode must be ignored
            ws.send_bytes(MEDIA_HEADER.pack(1, 0.2, 2) + _jpg_bytes(1470, 956))
            ws.send_json({"type": "media.frame.meta", "data": {"seq": 2, "width": 1470, "height": 956, "change_ratio": 0.6}})

            ws.send_json({"type": "input.text.append", "data": {"text": "在手机微信操作"}})
            desktop_ink_events = 0
            for _ in range(80):
                ev = ws.receive_json()
                if ev["type"] == "ink.draw":
                    desktop_ink_events += 1
                if ev["type"] == "task.updated" and ev["data"]["state"] == "done":
                    break

            assert desktop_ink_events == 0
            assert any("monkey -p com.tencent.mm" in c for c in adb_log)
            assert "input tap 540 1200" in adb_log
            assert any("cmd clipboard set text" in c and "你好MiniSkydive" in c for c in adb_log)
            assert any("input motionevent DOWN" in c for c in adb_log)
            assert "input keyevent 4" in adb_log

            r_mac = client.post("/v1/device", json={"device_target": "macos"})
            assert r_mac.status_code == 200 and r_mac.json()["resolved_target"] == "macos"


# === test_strict_windows_simulation.py ===
"""Strict full-stack simulation & binary verification tests for Windows (.exe, Win32 GDI/SendInput/Esc, and live Floating Client)."""
import asyncio
import ctypes
import io
import json
import socket
import struct
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator

import pytest
import uvicorn
from PIL import Image

from skydive_agent.actions import esc_monitor as esc_mod
from skydive_agent.actions.esc_monitor import GlobalEscMonitor
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.actions import windows_executor as win_mod
from skydive_agent.actions.windows_executor import (
    INPUT_KEYBOARD,
    INPUT_MOUSE,
    KEYEVENTF_KEYUP,
    KEYEVENTF_UNICODE,
    MOUSEEVENTF_HWHEEL,
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_RIGHTDOWN,
    MOUSEEVENTF_RIGHTUP,
    MOUSEEVENTF_WHEEL,
    WindowsExecutor,
    _INPUT,
    capture_windows_screen,
)
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "windows"))
import miniskydive_win  # noqa: E402


def _inspect_pe64(raw: bytes) -> dict[str, int]:
    """Parse DOS + COFF + OptionalHeader64 fields from a Windows PE32+ executable."""
    assert raw[:2] == b"MZ", "Missing DOS MZ header"
    pe_off = struct.unpack_from("<I", raw, 0x3C)[0]
    assert raw[pe_off : pe_off + 4] == b"PE\x00\x00", "Missing PE\\0\\0 signature"
    machine, num_sections = struct.unpack_from("<HH", raw, pe_off + 4)
    opt_off = pe_off + 24
    magic = struct.unpack_from("<H", raw, opt_off)[0]
    # In PE32+ (0x20B), Subsystem is at OptionalHeader + 68
    subsystem = struct.unpack_from("<H", raw, opt_off + 68)[0]
    return {
        "machine": machine,
        "sections": num_sections,
        "magic": magic,
        "subsystem": subsystem,
    }


def test_compiled_windows_exe_pe64_headers_and_zero_secrets():
    import pytest

    setup_exe = REPO_ROOT / "dist" / "MiniSkydive-Windows-x64-Setup.exe"
    win_zip = REPO_ROOT / "dist" / "MiniSkydive-Windows-x64.zip"
    if not setup_exe.is_file() or not win_zip.is_file():
        pytest.skip("Prebuilt dist/ Windows installers not present in clean CI checkout")

    setup_bytes = setup_exe.read_bytes()
    setup_pe = _inspect_pe64(setup_bytes)
    assert setup_pe["machine"] == 0x8664, "Setup.exe must be x86-64 (0x8664)"
    assert setup_pe["magic"] == 0x20B, "Setup.exe must be 64-bit PE32+ (0x20B)"
    assert setup_pe["subsystem"] == 3, "Setup.exe should use console subsystem (3) for install progress"
    env_local = REPO_ROOT / ".env.local"
    if env_local.is_file():
        for raw_ln in env_local.read_text(encoding="utf-8").splitlines():
            if "TOKEN=" in raw_ln or "KEY=" in raw_ln:
                secret_val = raw_ln.split("=", 1)[1].strip().strip('"').strip("'")
                if len(secret_val) >= 8:
                    assert secret_val.encode() not in setup_bytes, "Local secret leaked into Setup.exe!"

    with zipfile.ZipFile(win_zip, "r") as zf:
        names = set(zf.namelist())
        assert "MiniSkydive-Windows/MiniSkydive.exe" in names
        assert "MiniSkydive-Windows/windows/miniskydive_win.py" in names
        assert "MiniSkydive-Windows/assets/MiniSkydive.ico" in names
        assert "MiniSkydive-Windows/models/silero_vad.onnx" in names
        for n in names:
            assert not n.endswith(".env.local"), f"Secret file leaked into zip: {n}"

        launcher_bytes = zf.read("MiniSkydive-Windows/MiniSkydive.exe")
        launcher_pe = _inspect_pe64(launcher_bytes)
        assert launcher_pe["machine"] == 0x8664
        assert launcher_pe["magic"] == 0x20B
        assert launcher_pe["subsystem"] == 2, "MiniSkydive.exe MUST be WINDOWS_GUI subsystem (2) so no black console flashes!"


class _FakeWin32Env:
    """Stateful Win32 User32 + Gdi32 + Shcore simulator exercising real ctypes memory buffers."""

    def __init__(self, width: int = 640, height: int = 360) -> None:
        self.width = width
        self.height = height
        self.dib_buf = ctypes.create_string_buffer(width * height * 4)
        # Fill virtual screen with BGRA=(210, 130, 45, 255) => RGB=(45, 130, 210)
        pixel = bytes([210, 130, 45, 255]) * (width * height)
        ctypes.memmove(self.dib_buf, pixel, len(pixel))

        self.sent_inputs: list[dict[str, Any]] = []
        self.esc_down = False
        self.esc_polls = 0
        self.window_styles: dict[int, int] = {101: 0x00000008}
        self.dpi_aware = False

        env = self

        class User32:
            def SetProcessDpiAwarenessContext(self, _ctx: Any) -> int:
                env.dpi_aware = True
                return 1

            def SetProcessDPIAware(self) -> int:
                env.dpi_aware = True
                return 1

            def GetSystemMetrics(self, idx: int) -> int:
                if idx in (0, 78):
                    return env.width
                if idx in (1, 79):
                    return env.height
                return 0

            def GetDC(self, _hwnd: int) -> int:
                return 11

            def ReleaseDC(self, _hwnd: int, _hdc: int) -> int:
                return 1

            def SendInput(self, count: int, arr: Any, cb_size: int) -> int:
                assert cb_size == ctypes.sizeof(_INPUT)
                for i in range(count):
                    item = arr[i]
                    if item.type == INPUT_MOUSE:
                        env.sent_inputs.append({
                            "type": "mouse",
                            "dx": item.u.mi.dx,
                            "dy": item.u.mi.dy,
                            "data": item.u.mi.mouseData,
                            "flags": item.u.mi.dwFlags,
                            "tag": item.u.mi.dwExtraInfo,
                        })
                    elif item.type == INPUT_KEYBOARD:
                        env.sent_inputs.append({
                            "type": "key",
                            "vk": item.u.ki.wVk,
                            "scan": item.u.ki.wScan,
                            "flags": item.u.ki.dwFlags,
                            "tag": item.u.ki.dwExtraInfo,
                        })
                return count

            def GetAsyncKeyState(self, vk: int) -> int:
                if vk == 0x1B:
                    env.esc_polls += 1
                    if env.esc_down:
                        return 0x8000
                return 0

            def GetParent(self, hwnd: int) -> int:
                return hwnd

            def GetWindowLongW(self, hwnd: int, _idx: int) -> int:
                return env.window_styles.get(hwnd, 0)

            def SetWindowLongW(self, hwnd: int, _idx: int, val: int) -> int:
                env.window_styles[hwnd] = val
                return val

        class Gdi32:
            def CreateCompatibleDC(self, _hdc: int) -> int:
                return 22

            def CreateDIBSection(self, _hdc: int, _bmi: Any, _usage: int, bits_ptr_ref: Any, _sec: Any, _off: int) -> int:
                ptr_obj = ctypes.cast(bits_ptr_ref, ctypes.POINTER(ctypes.c_void_p))
                ptr_obj[0] = ctypes.addressof(env.dib_buf)
                return 33

            def SelectObject(self, _hdc: int, obj: int) -> int:
                return obj

            def BitBlt(self, *_args: Any) -> int:
                return 1

            def DeleteObject(self, _obj: int) -> int:
                return 1

            def DeleteDC(self, _hdc: int) -> int:
                return 1

        class Shcore:
            def SetProcessDpiAwareness(self, _level: int) -> int:
                env.dpi_aware = True
                return 0

        self.windll = SimpleNamespace(user32=User32(), gdi32=Gdi32(), shcore=Shcore())


def test_strict_win32_gdi_capture_sendinput_and_esc_monitor(monkeypatch):
    fake = _FakeWin32Env(640, 360)
    monkeypatch.setattr(win_mod, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(esc_mod, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(ctypes, "windll", fake.windll, raising=False)
    win_mod._DPI_INITIALIZED = False
    # Force pure Win32 GDI BitBlt capture path by blocking optional `mss`
    monkeypatch.setitem(sys.modules, "mss", None)
    monkeypatch.setattr(win_mod.shutil, "which", lambda cmd: cmd if cmd == "notepad.exe" else None)

    # 1. Test real GDI CreateDIBSection + BitBlt + BGRA->RGB JPEG pipeline
    shot = capture_windows_screen(max_edge=320, jpeg_quality=90, seq=3)
    assert (shot.width, shot.height, shot.seq) == (320, 180, 3)
    assert fake.dpi_aware is True
    with Image.open(io.BytesIO(shot.jpeg_bytes)) as im:
        r, g, b = im.convert("RGB").getpixel((160, 90))
        assert abs(r - 45) <= 8 and abs(g - 130) <= 8 and abs(b - 210) <= 8, f"BGRA channel mismatch: got RGB=({r},{g},{b})"

    # 2. Test every WindowsExecutor action & balance of down/up input events
    started_files: list[str] = []
    monkeypatch.setattr("os.startfile", lambda p: started_files.append(str(p)), raising=False)

    ex = WindowsExecutor(app_open_wait_ms=0, coord_space="pixel")
    ref_frame = ScreenFrame(jpeg_bytes=shot.jpeg_bytes, width=320, height=180, seq=3)

    async def run_actions():
        for raw in (
            "click 160 90",
            "right_click 80 45",
            "double_click 240 135",
            "drag 40 40 280 140",
            "scroll 160 90 0 -5",
            "circle 160 90 30",
            'type "测试Win11🪂\\n"',
            "hotkey cmd+c",
            'open_app "记事本"',
            'open_url "miniskydive.github.io"',
        ):
            cmd = parse_action_line(raw)
            assert cmd is not None, raw
            res = await ex.execute(cmd, ref_frame)
            assert res.ok, f"{raw} failed: {res.error}"

    asyncio.run(run_actions())

    assert "notepad.exe" in started_files
    assert "https://miniskydive.github.io" in started_files

    # Verify balanced mouse buttons & modifiers (zero stuck keys!)
    left_downs = sum(1 for e in fake.sent_inputs if e["type"] == "mouse" and (e["flags"] & MOUSEEVENTF_LEFTDOWN))
    left_ups = sum(1 for e in fake.sent_inputs if e["type"] == "mouse" and (e["flags"] & MOUSEEVENTF_LEFTUP))
    right_downs = sum(1 for e in fake.sent_inputs if e["type"] == "mouse" and (e["flags"] & MOUSEEVENTF_RIGHTDOWN))
    right_ups = sum(1 for e in fake.sent_inputs if e["type"] == "mouse" and (e["flags"] & MOUSEEVENTF_RIGHTUP))
    assert left_downs == left_ups >= 5
    assert right_downs == right_ups == 1

    # Verify wheel scroll: DY<0 scrolls UP => positive wheel delta (5 notches * 120 = +600)
    wheels = [e for e in fake.sent_inputs if e["type"] == "mouse" and (e["flags"] & MOUSEEVENTF_WHEEL)]
    assert len(wheels) == 1 and wheels[0]["data"] == 600

    # Verify Ctrl down & up around 'C' for `hotkey cmd+c`
    ctrl_downs = [e for e in fake.sent_inputs if e["type"] == "key" and e["vk"] == 0x11 and not (e["flags"] & KEYEVENTF_KEYUP)]
    ctrl_ups = [e for e in fake.sent_inputs if e["type"] == "key" and e["vk"] == 0x11 and (e["flags"] & KEYEVENTF_KEYUP)]
    assert len(ctrl_downs) == len(ctrl_ups) == 1

    # 3. Test Windows GlobalEscMonitor: synthetic Esc ignored, physical single & double Esc detected!
    esc_events: list[bool] = []

    async def run_esc_test():
        async def wait_esc_polls(min_polls: int = 2) -> None:
            target = fake.esc_polls + min_polls
            for _ in range(100):
                if fake.esc_polls >= target:
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.01)

        mon = GlobalEscMonitor(
            asyncio.get_running_loop(),
            lambda is_dbl: esc_events.append(is_dbl),
            double_window_s=2.0,
        )
        assert mon.start() is True
        try:
            # Synthetic `press esc` from WindowsExecutor sets `_LAST_SYNTHETIC_ESC_AT`
            await ex.execute(parse_action_line("press esc"), ref_frame)
            fake.esc_down = True
            await wait_esc_polls(2)
            fake.esc_down = False
            await wait_esc_polls(2)
            assert esc_events == [], f"Synthetic Esc should be ignored, got {esc_events}"

            # Wait past 200ms synthetic guard window, then press physical Esc twice!
            await asyncio.sleep(0.25)
            fake.esc_down = True
            await wait_esc_polls(2)
            fake.esc_down = False
            await wait_esc_polls(2)
            fake.esc_down = True
            await wait_esc_polls(2)
            fake.esc_down = False
            await wait_esc_polls(2)
            assert esc_events == [False, True], f"Expected [single, double] Esc, got {esc_events}"
        finally:
            mon.stop()

    asyncio.run(run_esc_test())


def test_windows_scroll_direction_and_pixel_ticks(monkeypatch):
    """Protocol convention: DY>0 scrolls DOWN, DY<0 scrolls UP, DX>0 scrolls RIGHT (pixels).

    Windows wheel deltas are positive when rotated forward (= scroll UP), so DY>0 must map to a
    negative delta. Large pixel deltas are converted to notches (~60 px per notch, capped at 20).
    """
    fake = _FakeWin32Env(640, 360)
    monkeypatch.setattr(win_mod, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(ctypes, "windll", fake.windll, raising=False)
    win_mod._DPI_INITIALIZED = False
    ex = WindowsExecutor(app_open_wait_ms=0, coord_space="pixel")
    frame = ScreenFrame(jpeg_bytes=b"", width=320, height=180, seq=1)

    async def run_scroll(raw: str) -> list[dict[str, Any]]:
        fake.sent_inputs.clear()
        cmd = parse_action_line(raw)
        assert cmd is not None, raw
        res = await ex.execute(cmd, frame)
        assert res.ok, res.error
        return [e for e in fake.sent_inputs if e["type"] == "mouse" and (e["flags"] & (MOUSEEVENTF_WHEEL | MOUSEEVENTF_HWHEEL))]

    # DY>0 = scroll down -> negative wheel delta (5 px -> 5 notches)
    w = asyncio.run(run_scroll("scroll 160 90 0 5"))
    assert len(w) == 1 and (w[0]["flags"] & MOUSEEVENTF_WHEEL)
    assert w[0]["data"] == ((-600) & 0xFFFFFFFF)

    # DY<0 = scroll up -> positive wheel delta
    w = asyncio.run(run_scroll("scroll 160 90 0 -5"))
    assert len(w) == 1 and w[0]["data"] == 600

    # Large pixel delta: 480 px -> 480 // 60 = 8 notches (NOT 480 notches)
    w = asyncio.run(run_scroll("scroll 160 90 0 480"))
    assert len(w) == 1 and w[0]["data"] == ((-8 * 120) & 0xFFFFFFFF)

    # DX>0 = scroll right -> positive HWHEEL
    w = asyncio.run(run_scroll("scroll 160 90 5 0"))
    assert len(w) == 1 and (w[0]["flags"] & MOUSEEVENTF_HWHEEL) and w[0]["data"] == 600

    # DX<0 = scroll left -> negative HWHEEL
    w = asyncio.run(run_scroll("scroll 160 90 -5 0"))
    assert len(w) == 1 and (w[0]["flags"] & MOUSEEVENTF_HWHEEL) and w[0]["data"] == ((-600) & 0xFFFFFFFF)


class _RecordingTk:
    """Headless Tkinter widget & canvas recorder exercising 100% of MiniSkydiveWindowsClient UI code."""

    def __init__(self) -> None:
        self.created_items: dict[int, dict[str, Any]] = {}
        self.deleted_ids: list[int] = []
        self._next_id = 1
        self.dialogs: list[Any] = []
        self.buttons_by_text: dict[str, Any] = {}
        self.entries: list[Any] = []
        self.radiobuttons: list[Any] = []

        recorder = self

        class Widget:
            def __init__(self, master: Any = None, **kw: Any) -> None:
                self.master = master
                self.kw = dict(kw)
                self._val = ""
                self.packed = False
                self.bindings: dict[str, Any] = {}
                if "text" in kw and "command" in kw:
                    recorder.buttons_by_text[str(kw["text"])] = self

            def pack(self, **_kw: Any) -> None:
                self.packed = True

            def pack_forget(self) -> None:
                self.packed = False

            def bind(self, seq: str, fn: Any) -> None:
                self.bindings[seq] = fn

            def configure(self, **kw: Any) -> None:
                self.kw.update(kw)
                if "text" in kw and "command" in self.kw:
                    recorder.buttons_by_text[str(kw["text"])] = self

            def title(self, _t: str) -> None: pass
            def overrideredirect(self, _b: bool) -> None: pass
            def attributes(self, *_a: Any) -> None: pass
            def wm_attributes(self, *_a: Any) -> None: pass
            def geometry(self, _g: str) -> None: pass
            def update_idletasks(self) -> None: pass
            def winfo_id(self) -> int: return 101
            def winfo_x(self) -> int: return 200
            def winfo_y(self) -> int: return 800

            def insert(self, _idx: Any, txt: str) -> None:
                self._val = txt

            def get(self) -> str:
                return self._val

            def delete(self, first: Any, _last: Any = None) -> None:
                if first == "all":
                    recorder.deleted_ids.extend(list(recorder.created_items.keys()))
                    recorder.created_items.clear()
                elif isinstance(first, int):
                    recorder.deleted_ids.append(first)
                    recorder.created_items.pop(first, None)
                else:
                    self._val = ""

            def _alloc(self, kind: str, args: Any, kw: Any) -> int:
                cid = recorder._next_id
                recorder._next_id += 1
                recorder.created_items[cid] = {"kind": kind, "args": args, "kw": kw}
                return cid

            def create_text(self, *a: Any, **kw: Any) -> int: return self._alloc("text", a, kw)
            def create_rectangle(self, *a: Any, **kw: Any) -> int: return self._alloc("rect", a, kw)
            def create_line(self, *a: Any, **kw: Any) -> int: return self._alloc("line", a, kw)
            def create_oval(self, *a: Any, **kw: Any) -> int: return self._alloc("oval", a, kw)
            def bbox(self, _cid: int) -> tuple[int, int, int, int]: return (100, 100, 240, 130)
            def tag_lower(self, *_a: Any) -> None: pass
            def destroy(self) -> None: pass

        class EntryWidget(Widget):
            def __init__(self, *a: Any, **kw: Any) -> None:
                super().__init__(*a, **kw)
                recorder.entries.append(self)

        class ToplevelWidget(Widget):
            def __init__(self, *a: Any, **kw: Any) -> None:
                super().__init__(*a, **kw)
                recorder.dialogs.append(self)

        class RadioWidget(Widget):
            def __init__(self, *a: Any, **kw: Any) -> None:
                super().__init__(*a, **kw)
                recorder.radiobuttons.append(self)

        class StringVar:
            def __init__(self, value: str = "") -> None:
                self._v = value

            def get(self) -> str:
                return self._v

            def set(self, v: str) -> None:
                self._v = v

        class TkRoot(Widget):
            def after(self, _ms: int, _fn: Any) -> None:
                pass

            def mainloop(self) -> None:
                pass

        self.Tk = TkRoot
        self.Toplevel = ToplevelWidget
        self.Frame = Widget
        self.Label = Widget
        self.Entry = EntryWidget
        self.Button = Widget
        self.Radiobutton = RadioWidget
        self.Canvas = Widget
        self.StringVar = StringVar


class _WinClientScriptedLLM:
    def __init__(self) -> None:
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms = 2.0
        self.calls = 0

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        self.calls += 1
        if self.calls == 1:
            yield (
                "pen 80 60 240 140 color=coral width=6 ttl=2000\n"
                'label 250 145 "Win11 Verified" color=mint ttl=2000\n'
                "double_click 160 90\n"
                "right_click 100 70\n"
                'type "double check 中文"\n'
            )
        else:
            yield 'say "Windows 全链路验证通过"\ndone "verified"\n'

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        return LLMCallResult(content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}))

    async def aclose(self) -> None:
        return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_strict_miniskydive_windows_client_live_websocket_e2e(tmp_path, monkeypatch):
    fake_win = _FakeWin32Env(640, 360)
    monkeypatch.setattr(win_mod, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(esc_mod, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(miniskydive_win, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(ctypes, "windll", fake_win.windll, raising=False)
    monkeypatch.setitem(sys.modules, "mss", None)

    # Simulate sounddevice streaming 24kHz PCM16 mic chunks
    class FakeRawInputStream:
        def __init__(self, *, callback: Any, blocksize: int = 960, **_kw: Any) -> None:
            self.cb = callback
            self.blocksize = blocksize

        def __enter__(self) -> "FakeRawInputStream":
            self.cb(b"\x00\x00" * self.blocksize, self.blocksize, None, None)
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(RawInputStream=FakeRawInputStream))

    # Start real Uvicorn server on ephemeral port
    port = _free_port()
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False
    cfg.agent.device_target = "windows"
    cfg.agent.dry_run = False
    cfg.agent.post_action_settle_ms = 0
    cfg.agent.watch_max_edge = 1600
    cfg.agent.jpeg_quality = 82
    llm = _WinClientScriptedLLM()
    rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR(), history=HistoryStore(tmp_path, session_id="win-live"))
    app = create_app(runtime=rt)

    uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(uv_cfg)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    # Wait for Uvicorn server readiness
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.05)

    tk_rec = _RecordingTk()
    win_client = miniskydive_win.MiniSkydiveWindowsClient(
        f"ws://127.0.0.1:{port}/v1/session",
        max_edge=640,
        tk_module=tk_rec,
    )
    # 1. Verify overlay HWND received WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
    style = fake_win.window_styles[101]
    assert (style & 0x00080000) and (style & 0x00000020) and (style & 0x00000080) and (style & 0x08000000)

    net_thread = threading.Thread(target=lambda: asyncio.run(win_client._network_main()), daemon=True)
    net_thread.start()
    try:
        # Wait for initial screen frame to stream to live session
        t_wait = time.monotonic() + 4.0
        while time.monotonic() < t_wait:
            win_client._ui_tick()
            sessions = list(app.state.sessions._app_sessions.values())
            if sessions and sessions[0].latest_app_frame is not None:
                break
            time.sleep(0.05)

        sessions = list(app.state.sessions._app_sessions.values())
        assert sessions and sessions[0].latest_app_frame is not None
        assert win_client.max_edge == 1600, "Windows client must follow /v1/config capture.max_edge"
        assert win_client.jpeg_quality == 82, "Windows client must follow /v1/config capture.jpeg_quality"
        assert sessions[0].live_on is True, "Windows client must auto-send live.start on connect so voice works immediately"
        assert "fresh_frame" in sessions[0].client_capabilities

        # 2. Submit task through the Windows Floating Bar entry widget!
        win_client.entry.insert(0, "执行Windows全链路测试")
        win_client._on_submit_text()

        # Pump UI ticks until task completes (`llm.calls >= 2` and status returns to LISTENING)
        saw_working_stop_btn = False
        t_done = time.monotonic() + 6.0
        while time.monotonic() < t_done:
            win_client._ui_tick()
            if win_client.stop_btn.packed:
                saw_working_stop_btn = True
            if llm.calls >= 2 and win_client.state_lbl.kw.get("text") == "LISTENING" and len(tk_rec.created_items) >= 4:
                break
            time.sleep(0.04)

        assert llm.calls == 2, "Expected Step 1 actions + fresh_frame confirmation + Step 2 done"
        assert saw_working_stop_btn or not win_client.stop_btn.packed

        # 3. Verify `type "double check 中文"` was NOT corrupted by `"double "` replacement!
        typed_chars = [
            chr(e["scan"])
            for e in fake_win.sent_inputs
            if e["type"] == "key" and (e["flags"] & KEYEVENTF_UNICODE) and not (e["flags"] & KEYEVENTF_KEYUP)
        ]
        typed_str = "".join(typed_chars)
        assert typed_str == "double check 中文", f"Corrupted typed string: {typed_str!r}"

        # Verify double_click (2 left clicks) + right_click (1 right click) executed on Win32
        r_downs = sum(1 for e in fake_win.sent_inputs if e["type"] == "mouse" and (e["flags"] & MOUSEEVENTF_RIGHTDOWN))
        l_downs = sum(1 for e in fake_win.sent_inputs if e["type"] == "mouse" and (e["flags"] & MOUSEEVENTF_LEFTDOWN))
        assert r_downs == 1 and l_downs == 2

        # Verify ink (`line`), `label` (`text`+`rect`), ripples (`oval`), and `say` caption were drawn on overlay
        kinds = {v["kind"] for v in tk_rec.created_items.values()}
        assert {"line", "text", "rect"}.issubset(kinds)

        # 4. Verify automatic TTL expiry cleans up all ink & captions
        win_client._ink_items = [(ids, time.monotonic() - 0.1) for ids, _ in win_client._ink_items]
        win_client._caption_expiry = time.monotonic() - 0.1
        win_client._ui_tick()
        assert len(tk_rec.created_items) == 0, f"Expired overlay items leaked: {tk_rec.created_items}"

        # 5. Test Settings Dialog (`⚙`) GET + Save & Apply POST round-trip against live server!
        win_client._open_settings_dialog()
        # Last 2 entries created in dialog are url_e, mod_e, key_e, asr_key_e => entries[1]=url, entries[2]=model
        tk_rec.entries[2].insert(0, "win11-verified-model")
        # Capture entries are the final 2 entries in Card 3: entries[-2]=max edge, entries[-1]=JPEG quality
        tk_rec.entries[-2].insert(0, "1920")
        tk_rec.entries[-1].insert(0, "90")
        tk_rec.buttons_by_text["Save & Apply"].kw["command"]()
        assert rt.cfg.llm.model == "win11-verified-model"
        assert rt.cfg.agent.watch_max_edge == 1920
        assert rt.cfg.agent.jpeg_quality == 90
        assert win_client.max_edge == 1920
        assert win_client.jpeg_quality == 90
    finally:
        win_client.stop_flag.set()
        server.should_exit = True
        srv_thread.join(timeout=3.0)


def test_windows_settings_persistence_ime_sanitize_and_diff_mask(tmp_path: Path, monkeypatch: Any) -> None:
    import importlib.util
    import numpy as np

    win_ui_path = Path(__file__).resolve().parents[1] / "windows" / "miniskydive_win.py"
    spec = importlib.util.spec_from_file_location("miniskydive_win_helpers", win_ui_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. IME smart-dash & zero-width sanitization
    assert mod._clean_ascii_field("my–vision—model\u200b") == "my-vision-model"
    assert mod._clean_ascii_field("https：//api.example.com／v1") == "https://api.example.com/v1"

    # 2. Settings persistence across restarts
    fake_settings = tmp_path / "settings.json"
    monkeypatch.setattr(mod, "_win_settings_path", lambda: fake_settings)
    mod._save_win_settings({"url": "https://api.example.com/v1", "model": "vlm-1", "token": "sk-test"})
    loaded = mod._load_saved_win_settings()
    assert loaded["url"] == "https://api.example.com/v1"
    assert loaded["model"] == "vlm-1"
    assert loaded["token"] == "sk-test"

    # 3. Taskbar & Floating Bar diff masking prevents self-triggering watch loops
    base = np.full((36, 64), 100, dtype=np.int16)
    only_bar_changed = base.copy()
    only_bar_changed[29:, 15:50] = 240  # floating bar + taskbar region
    assert mod._compute_masked_screen_diff(base, only_bar_changed) == 0.0

    content_changed = base.copy()
    content_changed[4:16, 10:35] = 220  # real desktop app window change
    assert mod._compute_masked_screen_diff(base, content_changed) > 0.10


def test_ascii_token_position42_sanitization_and_windows_hidpi_layout(tmp_path: Path, monkeypatch: Any) -> None:
    from skydive_agent.config import LLMConfig, sanitize_api_token
    from skydive_agent.llm.client import UnifiedDualModeLLM

    # 1. Exact reproduction of `'ascii' codec can't encode character '\xdf' in position 42`:
    #    "Bearer " (7 chars) + "sk-" + 32 hex chars (35 chars) => index 42 is trailing '\xdf' ('ß' from Option+S)!
    dirty_key = "sk-" + ("a" * 32) + "\xdf\xa0"
    assert sanitize_api_token(dirty_key) == "sk-" + ("a" * 32)
    assert miniskydive_win._clean_ascii_field(dirty_key) == "sk-" + ("a" * 32)

    cfg = LLMConfig(base_url="https://api.example.com/v1\xdf", model="vlm-fast\xdf", api_key_value=dirty_key)
    client = UnifiedDualModeLLM(cfg, session_id="sess_1\xdf")
    hdrs = client._headers()
    for k, v in hdrs.items():
        k.encode("ascii")
        v.encode("ascii")
    assert hdrs["Authorization"] == "Bearer sk-" + ("a" * 32)
    assert client._endpoint() == "https://api.example.com/v1/chat/completions"
    asyncio.run(client.aclose())

    # 2. High-DPI (175% = 168 DPI on 2560x1600 laptop) Floating Bar & Settings Dialog unclipped layout + button order
    monkeypatch.setattr(miniskydive_win, "_win_settings_path", lambda: tmp_path / "hidpi_settings.json")
    monkeypatch.setattr(miniskydive_win, "get_windows_primary_bounds", lambda: (0, 0, 2560, 1600))
    monkeypatch.setattr(
        miniskydive_win,
        "list_windows_displays",
        lambda: [{"id": "1", "index": 1, "left": 0, "top": 0, "width": 2560, "height": 1600, "is_primary": True}],
    )
    right_packed_order: list[str] = []
    geometries: dict[str, str] = {}

    class HiDpiTk(_RecordingTk):
        def __init__(self) -> None:
            super().__init__()
            orig_tk = self.Tk
            orig_top = self.Toplevel
            orig_frame = self.Frame
            orig_btn = self.Button

            class Root(orig_tk):  # type: ignore[valid-type,misc]
                def winfo_fpixels(self, _spec: str) -> float:
                    return 168.0  # 175% Windows scaling

                def geometry(self, g: str) -> None:
                    geometries["bar"] = g

            class BarFrame(orig_frame):  # type: ignore[valid-type,misc]
                def winfo_reqwidth(self) -> int:
                    return 620

                def winfo_reqheight(self) -> int:
                    return 74

            class Dlg(orig_top):  # type: ignore[valid-type,misc]
                def winfo_reqwidth(self) -> int:
                    return 860

                def winfo_reqheight(self) -> int:
                    return 690

                def geometry(self, g: str) -> None:
                    geometries["dlg"] = g

            class Btn(orig_btn):  # type: ignore[valid-type,misc]
                def pack(self, **kw: Any) -> None:
                    super().pack(**kw)
                    if kw.get("side") == "right" and "text" in self.kw:
                        right_packed_order.append(str(self.kw["text"]))

            self.Tk = Root
            self.Frame = BarFrame
            self.Toplevel = Dlg
            self.Button = Btn

    hidpi_tk = HiDpiTk()
    wc = miniskydive_win.MiniSkydiveWindowsClient("ws://127.0.0.1:8790/v1/session", tk_module=hidpi_tk)
    assert wc.dpi_scale == 1.75
    # Outside-in right-pack order MUST put '✕' at far right, then '⚙', then '● Mic ON'
    assert right_packed_order[:3] == ["✕", "⚙", "● Mic ON"]

    bar_wh = geometries["bar"].split("+")[0]
    bar_w, bar_h = (int(x) for x in bar_wh.split("x"))
    assert bar_w >= 1100 and bar_h >= 82, f"High-DPI floating bar still clipped: {geometries['bar']}"

    wc._open_settings_dialog()
    dlg_wh = geometries["dlg"].split("+")[0]
    dlg_w, dlg_h = (int(x) for x in dlg_wh.split("x"))
    assert dlg_w >= 880 and dlg_h >= 710, f"High-DPI settings dialog still clipped at 500x430: {geometries['dlg']}"


def test_windows_uipi_integrity_precheck_and_admin_relaunch(monkeypatch: Any) -> None:
    """Issue #19: Medium-integrity MiniSkydive must detect High-integrity windows (e.g. QQGame.exe) BEFORE SendInput."""
    fake = _FakeWin32Env(1280, 800)
    monkeypatch.setattr(win_mod, "sys", SimpleNamespace(platform="win32", executable="C:\\MiniSkydive\\MiniSkydive.exe", argv=[]))
    monkeypatch.setattr(ctypes, "windll", fake.windll, raising=False)
    win_mod._DPI_INITIALIZED = False

    # Wire WindowFromPoint, GetAncestor, GetWindowThreadProcessId, GetWindowTextW, GetForegroundWindow
    win_state: dict[str, Any] = {
        "self_rid": win_mod.SECURITY_MANDATORY_MEDIUM_RID,
        "self_uiaccess": False,
        "hit_hwnd": 1001,
        "root_hwnd": 1000,
        "pids": {1001: 4242, 1000: 4242},
        "rids": {4242: (win_mod.SECURITY_MANDATORY_HIGH_RID, False, 0, "QQGame.exe")},
        "titles": {1001: "QQ游戏大厅", 1000: "QQ游戏大厅"},
        "shell_calls": [],
    }

    def _wfp(_pt: Any) -> int:
        return int(win_state["hit_hwnd"])

    def _anc(_hwnd: int, _flags: int) -> int:
        return int(win_state["root_hwnd"])

    def _fg() -> int:
        return int(win_state["root_hwnd"])

    def _wtpid(hwnd: int, pid_ptr: Any) -> int:
        p = ctypes.cast(pid_ptr, ctypes.POINTER(ctypes.c_uint32))
        p[0] = int(win_state["pids"].get(hwnd, 0))
        return 1

    def _wtext(hwnd: int, buf: Any, _n: int) -> int:
        t = str(win_state["titles"].get(hwnd, ""))
        buf.value = t
        return len(t)

    fake.windll.user32.WindowFromPoint = _wfp
    fake.windll.user32.GetAncestor = _anc
    fake.windll.user32.GetForegroundWindow = _fg
    fake.windll.user32.GetWindowThreadProcessId = _wtpid
    fake.windll.user32.GetWindowTextW = _wtext

    class _Shell32:
        def ShellExecuteW(self, hwnd: Any, op: str, file: str, params: str, directory: Any, show: int) -> int:
            win_state["shell_calls"].append((op, file, params, show))
            return 42

    fake.windll.shell32 = _Shell32()

    def _fake_integrity(pid: int | None = None) -> tuple[int | None, bool, int, str]:
        if pid is None:
            return (win_state["self_rid"], win_state["self_uiaccess"], 0, "MiniSkydive.exe")
        return win_state["rids"].get(pid, (win_mod.SECURITY_MANDATORY_MEDIUM_RID, False, 0, "calc.exe"))

    monkeypatch.setattr(win_mod, "get_process_integrity_info", _fake_integrity)

    ex = WindowsExecutor(app_open_wait_ms=0, coord_space="pixel")
    frame = ScreenFrame(jpeg_bytes=b"x", width=1280, height=800, seq=1)

    # 1. Medium (8192) -> High (12288) QQGame.exe: MUST block BEFORE SendInput (0 inputs sent!)
    fake.sent_inputs.clear()
    res_blocked = asyncio.run(ex.execute(parse_action_line("click 640 527 left"), frame))  # type: ignore[arg-type]
    assert res_blocked.ok is False
    assert res_blocked.error and "Windows UIPI blocked" in res_blocked.error
    assert "QQGame.exe" in res_blocked.error and "12288" in res_blocked.error
    assert len(fake.sent_inputs) == 0, "SendInput must NOT be called when UIPI pre-check blocks!"

    # 2. ACCESS_DENIED (5) when opening elevated process token: MUST also block cleanly!
    win_state["rids"][4242] = (None, False, win_mod.ERROR_ACCESS_DENIED, "QQGame.exe")
    res_denied = asyncio.run(ex.execute(parse_action_line('type "hello"'), frame))  # type: ignore[arg-type]
    assert res_denied.ok is False and res_denied.error and "Windows UIPI blocked" in res_denied.error
    assert len(fake.sent_inputs) == 0

    # 3. Medium (8192) -> Medium (8192) Calculator: MUST allow and call SendInput!
    win_state["rids"][4242] = (win_mod.SECURITY_MANDATORY_MEDIUM_RID, False, 0, "CalculatorApp.exe")
    res_ok = asyncio.run(ex.execute(parse_action_line("click 640 527 left"), frame))  # type: ignore[arg-type]
    assert res_ok.ok is True and len(fake.sent_inputs) > 0

    # 4. Elevated MiniSkydive (High / 12288) -> High (12288) QQGame.exe: MUST allow!
    fake.sent_inputs.clear()
    win_state["self_rid"] = win_mod.SECURITY_MANDATORY_HIGH_RID
    win_state["rids"][4242] = (win_mod.SECURITY_MANDATORY_HIGH_RID, False, 0, "QQGame.exe")
    assert win_mod.is_windows_admin_or_high_integrity() is True
    res_elev = asyncio.run(ex.execute(parse_action_line("click 640 527 left"), frame))  # type: ignore[arg-type]
    assert res_elev.ok is True and len(fake.sent_inputs) > 0

    # 5. Optional UAC elevation helper invokes ShellExecuteW(..., "runas", ...)
    assert win_mod.relaunch_windows_as_admin() is True
    assert win_state["shell_calls"] and win_state["shell_calls"][0][0] == "runas"


def test_issue24_uipi_64bit_handle_prototypes_and_integrity_query(monkeypatch):
    """Issue #24: Ensure 64-bit HANDLE/HWND/PSID ctypes prototypes avoid truncation and propagate Win32 errors."""
    import os
    import skydive_agent.actions.windows_executor as win_mod

    # 1. Verify _configure_uipi_dll_prototypes declares explicit 64-bit safe pointer restype/argtypes
    class _FnStub:
        argtypes: Any = None
        restype: Any = None

    class _DllStub:
        def __init__(self, names: list[str]) -> None:
            for n in names:
                setattr(self, n, _FnStub())

    k32_stub = _DllStub(["GetCurrentProcess", "OpenProcess", "CloseHandle", "QueryFullProcessImageNameW"])
    a32_stub = _DllStub(["OpenProcessToken", "GetTokenInformation", "GetSidSubAuthorityCount", "GetSidSubAuthority"])
    u32_stub = _DllStub(["WindowFromPoint", "GetForegroundWindow", "GetAncestor", "GetWindowThreadProcessId", "GetWindowTextW"])
    s32_stub = _DllStub(["ShellExecuteW"])

    win_mod._configure_uipi_dll_prototypes(k32_stub, a32_stub, u32_stub, s32_stub)
    assert k32_stub.GetCurrentProcess.restype is ctypes.c_void_p
    assert k32_stub.OpenProcess.restype is ctypes.c_void_p
    assert k32_stub.CloseHandle.argtypes == [ctypes.c_void_p]
    assert a32_stub.OpenProcessToken.argtypes[0] is ctypes.c_void_p
    assert a32_stub.GetTokenInformation.argtypes[0] is ctypes.c_void_p
    assert a32_stub.GetSidSubAuthorityCount.restype is ctypes.c_void_p
    assert a32_stub.GetSidSubAuthority.restype is ctypes.c_void_p
    assert u32_stub.WindowFromPoint.restype is ctypes.c_void_p
    assert u32_stub.GetForegroundWindow.restype is ctypes.c_void_p
    assert u32_stub.GetAncestor.restype is ctypes.c_void_p
    assert s32_stub.ShellExecuteW.restype is ctypes.c_void_p

    # 2. Simulate 64-bit handles (> 0xFFFFFFFF) + SID lookup + PID 0 -> ERROR_INVALID_PARAMETER (87)
    PSEUDO_CURRENT_PROC = 0xFFFFFFFFFFFFFFFF
    HIGH_64BIT_PROC = 0x00007FF800001234
    HIGH_64BIT_TOK = 0x00007FF800005678
    FAKE_SID = ctypes.c_uint64(0x11223344)
    FAKE_SID_PTR = ctypes.addressof(FAKE_SID)
    SUB_AUTH_CNT = ctypes.c_ubyte(1)
    SUB_AUTH_RID = ctypes.c_uint32(win_mod.SECURITY_MANDATORY_MEDIUM_RID)
    state = {"last_err": 0, "closed": []}

    class _FakeKernel32:
        def GetCurrentProcess(self) -> int:
            return PSEUDO_CURRENT_PROC

        def OpenProcess(self, _access: int, _inherit: bool, pid: int) -> int:
            if pid == 0:
                state["last_err"] = 87  # ERROR_INVALID_PARAMETER
                return 0
            state["last_err"] = 0
            return HIGH_64BIT_PROC

        def QueryFullProcessImageNameW(self, hproc: int, _flags: int, buf: Any, buf_len: Any) -> int:
            assert hproc in (PSEUDO_CURRENT_PROC, HIGH_64BIT_PROC)
            path = r"C:\Python312\python.exe"
            buf.value = path
            buf_len._obj.value = len(path)
            return 1

        def CloseHandle(self, h: int) -> int:
            state["closed"].append(h)
            return 1

        def GetLastError(self) -> int:
            return state["last_err"]

    class _FakeAdvapi32:
        def OpenProcessToken(self, hproc: int, _access: int, out_tok: Any) -> int:
            if hproc not in (PSEUDO_CURRENT_PROC, HIGH_64BIT_PROC):
                state["last_err"] = 6  # ERROR_INVALID_HANDLE
                return 0
            out_tok._obj.value = HIGH_64BIT_TOK
            return 1

        def GetTokenInformation(self, htok: int, info_class: int, buf: Any, length: int, needed: Any) -> int:
            assert htok == HIGH_64BIT_TOK
            if info_class == win_mod.TOKEN_INFORMATION_INTEGRITY_LEVEL:
                size = ctypes.sizeof(win_mod._TOKEN_MANDATORY_LABEL)
                needed._obj.value = size
                if buf is None or length < size:
                    state["last_err"] = 122  # ERROR_INSUFFICIENT_BUFFER
                    return 0
                lbl = win_mod._TOKEN_MANDATORY_LABEL()
                lbl.Label.Sid = FAKE_SID_PTR
                ctypes.memmove(buf, ctypes.byref(lbl), size)
                return 1
            if info_class == win_mod.TOKEN_INFORMATION_UIACCESS:
                buf._obj.value = 0
                return 1
            return 0

        def GetSidSubAuthorityCount(self, sid_ptr: int) -> int:
            assert sid_ptr == FAKE_SID_PTR
            return ctypes.addressof(SUB_AUTH_CNT)

        def GetSidSubAuthority(self, sid_ptr: int, idx: int) -> int:
            assert sid_ptr == FAKE_SID_PTR and idx == 0
            return ctypes.addressof(SUB_AUTH_RID)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(win_mod, "_get_uipi_dlls", lambda: (_FakeKernel32(), _FakeAdvapi32(), None, None, False))

    info_self = win_mod.get_process_integrity_info(None)
    info_pid = win_mod.get_process_integrity_info(os.getpid())
    info_zero = win_mod.get_process_integrity_info(0)

    assert info_self == (win_mod.SECURITY_MANDATORY_MEDIUM_RID, False, 0, "python.exe")
    assert info_pid == info_self
    assert info_zero == (None, False, 87, "")
    assert HIGH_64BIT_TOK in state["closed"]
    assert HIGH_64BIT_PROC in state["closed"]
    assert PSEUDO_CURRENT_PROC not in state["closed"]


# === test_windows_reconnect.py ===
import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


def _client_module():
    path = Path(__file__).resolve().parents[1] / "windows" / "miniskydive_win.py"
    spec = importlib.util.spec_from_file_location("miniskydive_win_reconnect", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_offline_enter_keeps_input_without_queuing_it():
    cls = _client_module().MiniSkydiveWindowsClient
    client = cls.__new__(cls)
    client.out_queue = None
    client.net_loop = Mock()
    client.entry = Mock()
    client.entry.get.return_value = "synthetic user input"
    client._show_caption = Mock()
    client._on_submit_text()
    client.entry.delete.assert_not_called()
    client.net_loop.call_soon_threadsafe.assert_not_called()
    assert "Not sent" in client._show_caption.call_args.args[0]


def test_cross_thread_send_is_bound_to_its_original_connection_queue():
    cls = _client_module().MiniSkydiveWindowsClient
    client = cls.__new__(cls)
    callbacks = []
    client.net_loop = SimpleNamespace(is_closed=lambda: False,
                                      call_soon_threadsafe=lambda *args: callbacks.append(args))
    old = asyncio.Queue()
    client.out_queue = old
    assert client._post_net("json", {"synthetic": "message"})

    # Connection closes before the Tk-thread callback reaches the asyncio loop.
    new = asyncio.Queue()
    client.out_queue = new
    (callback, data), = callbacks
    callback(data)
    assert new.empty()
    assert old.get_nowait() == ("json", {"synthetic": "message"})

def test_clean_disconnect_also_clears_queue_and_backs_off(monkeypatch):
    import queue
    import threading
    import websockets

    module = _client_module()
    client = module.MiniSkydiveWindowsClient.__new__(module.MiniSkydiveWindowsClient)
    client.ws_url = "ws://valid.example/v1/session"
    client.ui_queue, client.stop_flag = queue.Queue(), threading.Event()
    client.out_queue, client.net_loop = None, None
    client.live_on = False
    client.screen_w = client.screen_h = 1
    client._hydrate_saved_settings_to_backend = lambda: None
    intervals = []

    class CleanlyClosingSocket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            pass

        async def send(self, _data):
            pass

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

    async def sleep(duration):
        intervals.append(duration)
        client.stop_flag.set()

    monkeypatch.setattr(module, "_ensure_loopback_no_proxy", lambda: None)
    monkeypatch.setattr(websockets, "connect", lambda *_a, **_kw: CleanlyClosingSocket())
    monkeypatch.setattr(module.asyncio, "sleep", sleep)
    asyncio.run(client._network_main())
    assert client.out_queue is None
    assert intervals == [1.5]
    assert list(client.ui_queue.queue)[-1] == ("status", "Reconnecting")


# === test_windows_capture_config.py ===
"""Issue #20 Req 1 follow-up: Windows client follows backend `/v1/config` capture settings."""
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from windows.miniskydive_win import MiniSkydiveWindowsClient


class _FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_exc: Any) -> bool:
        return False


class _FakeOpener:
    def __init__(self, payload: dict[str, Any] | None = None, exc: Exception | None = None) -> None:
        self._payload = payload or {}
        self._exc = exc
        self.urls: list[str] = []

    def open(self, url: Any, timeout: float = 0.0) -> Any:
        self.urls.append(str(getattr(url, "full_url", url)))
        if self._exc is not None:
            raise self._exc
        return _FakeResponse(self._payload)


def _bare_client() -> MiniSkydiveWindowsClient:
    client = MiniSkydiveWindowsClient.__new__(MiniSkydiveWindowsClient)
    client.ws_url = "ws://127.0.0.1:8790/v1/session"
    client.max_edge = 1280
    client.jpeg_quality = 58
    return client


def test_sync_capture_config_from_backend(monkeypatch: Any) -> None:
    opener = _FakeOpener({"capture": {"max_edge": 1920, "jpeg_quality": 82}})
    monkeypatch.setattr("windows.miniskydive_win._NO_PROXY_OPENER", opener)
    client = _bare_client()

    client._sync_runtime_config_from_backend()

    assert client.max_edge == 1920
    assert client.jpeg_quality == 82
    assert opener.urls == ["http://127.0.0.1:8790/v1/config"]


def test_sync_capture_config_clamps_and_tolerates_offline(monkeypatch: Any) -> None:
    client = _bare_client()

    monkeypatch.setattr(
        "windows.miniskydive_win._NO_PROXY_OPENER",
        _FakeOpener({"capture": {"max_edge": 99999, "jpeg_quality": 10}}),
    )
    client._sync_runtime_config_from_backend()
    assert client.max_edge == 3840
    assert client.jpeg_quality == 30

    monkeypatch.setattr("windows.miniskydive_win._NO_PROXY_OPENER", _FakeOpener(exc=OSError("offline")))
    client._sync_runtime_config_from_backend()
    assert client.max_edge == 3840
    assert client.jpeg_quality == 30


def test_sync_capture_config_ignores_missing_section(monkeypatch: Any) -> None:
    monkeypatch.setattr("windows.miniskydive_win._NO_PROXY_OPENER", _FakeOpener({"llm": {}}))
    client = _bare_client()

    client._sync_runtime_config_from_backend()

    assert client.max_edge == 1280
    assert client.jpeg_quality == 58


def test_sync_runtime_config_applies_virtual_cursor(monkeypatch: Any) -> None:
    client = _bare_client()
    client.virtual_cursor_enabled = True
    monkeypatch.setattr("windows.miniskydive_win._NO_PROXY_OPENER", _FakeOpener({"virtual_cursor": False}))

    client._sync_runtime_config_from_backend()

    assert client.virtual_cursor_enabled is False


# === test_windows_bash_tool.py ===
"""Windows-only run_safe_bash helpers: cmd /c wrapper, output decoding, destructive-command filter."""
import asyncio
import sys
from types import SimpleNamespace

import pytest

from skydive_agent.actions import bash_tool as bash_tool_mod
from skydive_agent.actions.bash_tool import (
    check_bash_safety,
    decode_process_output,
    normalize_bash_command,
    parse_bash_directive,
    run_safe_bash,
)


def test_normalize_bash_command_strips_cmd_wrapper_on_windows_only():
    def win(cmd: str) -> str:
        return normalize_bash_command(cmd, platform="win32")

    assert win("cmd /c dir /b") == "dir /b"
    assert win("cmd.exe /c dir /b") == "dir /b"
    assert win("CMD /C dir /b") == "dir /b"
    assert win("cmd /d /c dir /b") == "dir /b"
    assert win('cmd /c "dir /b"') == "dir /b"
    assert win("cmd /c cmd /c dir /b") == "dir /b"
    assert win("dir /b") == "dir /b"
    assert win("echo cmd /c is fine") == "echo cmd /c is fine"
    assert win("") == ""
    # Other hosts keep the command untouched
    assert normalize_bash_command("cmd /c dir /b", platform="linux") == "cmd /c dir /b"
    assert normalize_bash_command("cmd /c dir /b", platform="darwin") == "cmd /c dir /b"


def test_parse_bash_directive_normalizes_cmd_wrapper_on_windows(monkeypatch):
    monkeypatch.setattr(bash_tool_mod, "sys", SimpleNamespace(platform="win32"))
    assert parse_bash_directive("run_bash cmd /c dir /b") == "dir /b"
    assert parse_bash_directive("bash cmd.exe /c echo hi") == "echo hi"
    assert parse_bash_directive("run_bash dir /b") == "dir /b"
    monkeypatch.setattr(bash_tool_mod, "sys", SimpleNamespace(platform="linux"))
    assert parse_bash_directive("run_bash cmd /c dir /b") == "cmd /c dir /b"


def test_decode_process_output_windows_code_page_fallbacks(monkeypatch):
    assert decode_process_output("中文.txt".encode("utf-8"), platform="win32") == "中文.txt"
    # Chinese Windows: console OEM code page is cp936/GBK
    monkeypatch.setattr(bash_tool_mod, "_windows_fallback_encodings", lambda: ("gbk",))
    assert decode_process_output("测试文件.txt".encode("gbk"), platform="win32") == "测试文件.txt"
    # Western Windows: cmd built-ins write the OEM code page (cp850), not the ANSI one (cp1252)
    monkeypatch.setattr(bash_tool_mod, "_windows_fallback_encodings", lambda: ("cp850", "cp1252"))
    assert decode_process_output("café.txt".encode("cp850"), platform="win32") == "café.txt"
    # A missing codec (e.g. "oem" off Windows) is skipped
    monkeypatch.setattr(bash_tool_mod, "_windows_fallback_encodings", lambda: ("no-such-codec", "gbk"))
    assert decode_process_output("测试文件.txt".encode("gbk"), platform="win32") == "测试文件.txt"
    # Non-Windows hosts keep plain UTF-8 decoding
    gbk = "测试".encode("gbk")
    assert decode_process_output(gbk, platform="linux") == gbk.decode("utf-8", errors="replace")


def test_check_bash_safety_blocks_windows_destructive_commands():
    for cmd in (
        "rd /s /q C:\\",
        'rmdir /s /q "C:\\"',
        "rd /q/s C:\\",
        "rd /s /q %USERPROFILE%",
        "rd /s /q $env:USERPROFILE",
        "rd /s /q C:\\Users\\me",
        "rmdir /s /q C:\\Users",
        "del /f /s /q C:\\*",
        "del /s /q C:\\",
        "del /s /q %SYSTEMDRIVE%\\*",
        "format C:",
        "Remove-Item -Recurse -Force C:\\",
        "Remove-Item C:\\ -Recurse -Force",
        "Remove-Item -Recurse -Force $env:USERPROFILE",
        "ri $HOME -r",
        'powershell -NoProfile -Command "Remove-Item -Recurse -Force C:\\"',
        "pwsh -c 'rm -r -fo ~'",
        "cd /d C:\\ && rd /s /q C:\\",
    ):
        assert check_bash_safety(cmd, platform="win32") is not None, cmd
    for cmd in (
        "dir /b",
        "dir C:\\",
        'type "C:\\Users\\me\\notes.txt"',
        "rd /s /q .\\build",
        "rd /s /q C:\\Users\\me\\Downloads\\tmp",
        "del /q foo.txt",
        "echo format C: is fine",
        "Remove-Item -Recurse D:\\tmp\\foo",
        "Remove-Item -Recurse C:\\Users\\me\\project\\build",
    ):
        assert check_bash_safety(cmd, platform="win32") is None, cmd
    # Windows-only patterns are not applied on other hosts
    assert check_bash_safety("rd /s /q C:\\", platform="linux") is None


def test_run_safe_bash_normalizes_nested_cmd_wrapper_before_safety(tmp_path, monkeypatch):
    monkeypatch.setattr(bash_tool_mod, "sys", SimpleNamespace(platform="win32"))
    blocked = asyncio.run(run_safe_bash("cmd /c rd /s /q C:\\", cwd=tmp_path))
    assert blocked.blocked is True and blocked.exit_code == -1
    assert blocked.command == "rd /s /q C:\\"


@pytest.mark.skipif(sys.platform != "win32", reason="cmd.exe specific")
def test_run_safe_bash_strips_cmd_c_prefix_on_windows(tmp_path):
    res = asyncio.run(run_safe_bash("cmd /c dir /b", cwd=tmp_path))
    assert res.blocked is False and res.exit_code == 0
    assert res.command == "dir /b"


def test_windows_pixel_mapping_preserves_identity_and_corners():
    frame = ScreenFrame(jpeg_bytes=b"", width=1280, height=720)
    for x, y in [(0, 0), (640, 360), (960, 540), (1279, 719)]:
        assert map_windows_coords(x, y, frame=frame, primary_bounds=(0, 0, 1280, 720)) == (x, y)
    bounds = (-2560, 10, 2560, 1440)
    assert map_windows_coords(1279, 719, frame=frame, primary_bounds=bounds) == (-1, 1449)
    assert map_windows_coords(-10, 800, frame=frame, primary_bounds=bounds) == (-2560, 1449)
    tiny = ScreenFrame(jpeg_bytes=b"", width=1, height=1)
    assert map_windows_coords(0, 0, frame=tiny, primary_bounds=bounds) == (-2560, 10)


# === test_windows_frame_publisher.py ===
import asyncio
import importlib.util
import json
import time
from pathlib import Path

from skydive_agent.types import ScreenFrame


def test_concurrent_frame_producers_send_distinct_paired_ids():
    path = Path(__file__).resolve().parents[1] / "windows" / "miniskydive_win.py"
    spec = importlib.util.spec_from_file_location("miniskydive_win_frames", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    async def check():
        first_binary = asyncio.Event()
        unblock = asyncio.Event()
        sent = []

        class Socket:
            async def send(self, value):
                sent.append(value)
                if len(sent) == 1:
                    first_binary.set()
                    await unblock.wait()

        pub = module._FramePublisher(Socket(), time.monotonic())
        streaming = ScreenFrame(jpeg_bytes=b"ordinary-image", width=4, height=4)
        requested = ScreenFrame(jpeg_bytes=b"requested-image", width=5, height=5)
        video_task = asyncio.create_task(pub.publish(streaming, "media.frame.meta", change_ratio=0.1))
        await first_binary.wait()
        fresh_task = asyncio.create_task(pub.publish(requested, "media.frame.result", request_id="r1", ok=True))
        await asyncio.sleep(0)
        assert len(sent) == 1
        unblock.set()
        await asyncio.gather(video_task, fresh_task)
        b1, meta, b2, result = sent
        assert module.MEDIA_HEADER.unpack_from(b1)[2] == json.loads(meta)["data"]["seq"] == 1
        assert module.MEDIA_HEADER.unpack_from(b2)[2] == json.loads(result)["data"]["seq"] == 2
        assert b1[module.MEDIA_HEADER.size:] == streaming.jpeg_bytes
        assert b2[module.MEDIA_HEADER.size:] == requested.jpeg_bytes
        assert pub.latest.seq == 2

    asyncio.run(check())


# === test_windows_stop_semantics.py ===
import importlib.util
import queue
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest


def _stop_client_module():
    path = Path(__file__).resolve().parents[1] / "windows" / "miniskydive_win.py"
    spec = importlib.util.spec_from_file_location("miniskydive_win_stop", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("phase", ["Action", "Planning", "Tool", "Search", "Opening"])
def test_active_backend_phase_keeps_stop_visible(phase):
    module = _stop_client_module()
    client = module.MiniSkydiveWindowsClient.__new__(module.MiniSkydiveWindowsClient)
    client.ui_queue = queue.Queue()
    client.state_lbl, client.dot_lbl, client.stop_btn = Mock(), Mock(), Mock()
    client._cursor_item_ids = []
    client.dpi_scale = 1.0
    client.entry = Mock()
    client.task_active = False
    client.stop_flag = Event()
    client.stop_flag.set()
    client._ink_items, client._caption_ids = [], []

    client.ui_queue.put(("status", ("Working", phase)))
    client._ui_tick()
    client.state_lbl.configure.assert_called_with(text=phase.upper())
    client.stop_btn.pack.assert_called_once()
    assert client.task_active
    client.ui_queue.put(("status", ("Listening", None)))
    client._ui_tick()
    client.stop_btn.pack_forget.assert_called_once()
    assert not client.task_active
