"""Tests for platform-aware system prompts, hot-switch prompt sync, and cross-platform app aliases."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, AsyncIterator

from starlette.testclient import TestClient

from skydive_agent.actions.android_executor import ANDROID_APP_PACKAGES
from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.actions.linux_executor import LINUX_APP_ALIASES
from skydive_agent.actions.parser import _INSTANT_APP_KEYWORDS, match_instant_partial_prep
from skydive_agent.actions.windows_executor import WINDOWS_APP_ALIASES
from skydive_agent.agent import SHARED_SYSTEM_PROMPT, SkyDiveRuntime, build_system_prompt
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.context.memory import SharedKVCacheMemory32K
from skydive_agent.llm.client import LLMCallResult


class _PromptCapturingLLM:
    def __init__(self) -> None:
        self.fast_system_prompts: list[str] = []
        self.slow_system_prompts: list[str] = []
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms: float | None = None

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        self.fast_system_prompts.append(str(messages[0]["content"]))
        yield 'say "ok"\ndone "done"\n'

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        self.slow_system_prompts.append(str(messages[0]["content"]))
        return LLMCallResult(
            content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}',
            reasoning_content="",
            usage={"prompt_tokens": 100, "completion_tokens": 10},
        )

    async def aclose(self) -> None:
        return None


def test_build_system_prompt_platform_profiles_and_no_macos_leaks() -> None:
    mac_prompt = build_system_prompt("macos")
    assert mac_prompt == SHARED_SYSTEM_PROMPT
    assert "macOS desktop" in mac_prompt
    assert "macOS tips:" in mac_prompt
    assert "transparent Metal overlay" in mac_prompt
    assert 'open_app "Freeform"' in mac_prompt

    win_prompt = build_system_prompt("windows")
    linux_prompt = build_system_prompt("linux")
    android_prompt = build_system_prompt("android")

    assert "Windows desktop" in win_prompt
    assert "Windows tips:" in win_prompt
    assert 'open_app "Paint"' in win_prompt
    assert "Linux desktop" in linux_prompt
    assert "Linux tips:" in linux_prompt
    assert "Android device (via ADB)" in android_prompt
    assert "press back" in android_prompt

    for prompt in (mac_prompt, win_prompt, linux_prompt, android_prompt):
        assert "__DEVICE_INTRO__" not in prompt
        assert "__STROKE_HINT__" not in prompt
        assert "__PLATFORM_TIPS__" not in prompt
        assert "__OVERLAY_SURFACE_RULE__" not in prompt
        assert "__CANVAS_APP_EXAMPLE__" not in prompt
        assert "[MODE: FAST_ACTION]" in prompt
        assert "[MODE: LOW_THINK_REFLECT]" in prompt

    for non_mac in (win_prompt, linux_prompt, android_prompt):
        for forbidden in ("macOS", "cmd+space", "Freeform", "Preview", "Metal"):
            assert forbidden not in non_mac

    # Target alias normalization
    assert build_system_prompt("phone") == android_prompt
    assert build_system_prompt("win32") == win_prompt
    assert build_system_prompt("darwin") == mac_prompt


def test_memory_set_system_prompt_preserves_kv_cache_when_unchanged() -> None:
    win_prompt = build_system_prompt("windows")
    android_prompt = build_system_prompt("android")
    mem = SharedKVCacheMemory32K(win_prompt)
    mem.append_user("[MODE: FAST_ACTION]\nTest", tag="u1")
    mem.append_assistant('done "ok"', tag="a1")
    mem.record_usage({"prompt_tokens": 500, "prompt_tokens_details": {"cached_tokens": 400}})

    epoch_before = mem.prefix_epoch
    assert mem.set_system_prompt(win_prompt) is False
    assert mem.prefix_epoch == epoch_before
    assert mem.needs_prefill is False
    assert mem._last_cached_tokens == 400

    assert mem.set_system_prompt(android_prompt) is True
    assert mem.system_prompt == android_prompt
    assert mem.prefix_epoch == epoch_before + 1
    assert mem.needs_prefill is True
    assert mem._last_cached_tokens is None


def test_runtime_uses_target_prompt_for_fast_and_slow_calls(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.context.persistent_desktop_memory = False
    cfg.agent.device_target = "windows"
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    cfg.agent.reflect_mode = "always"

    llm = _PromptCapturingLLM()
    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=DryRunExecutor(),
        history=HistoryStore(tmp_path / "runs", session_id="win-prompt"),
    )
    assert rt.memory.system_prompt == build_system_prompt("windows")

    asyncio.run(rt.submit_text("测试提示词", wait=True))
    assert llm.fast_system_prompts == [build_system_prompt("windows")]
    assert llm.slow_system_prompts == [build_system_prompt("windows")]


def test_hot_switch_device_endpoint_syncs_runtime_and_session_prompts(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.context.persistent_desktop_memory = False
    cfg.agent.device_target = "windows"
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False

    rt = SkyDiveRuntime(
        cfg,
        llm=_PromptCapturingLLM(),
        asr=MockASR(),
        executor=DryRunExecutor(),
        history=HistoryStore(tmp_path / "runs", session_id="hot-prompt"),
    )
    app = create_app(runtime=rt)
    assert rt.memory.system_prompt == build_system_prompt("windows")

    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({"type": "session.create", "data": {"mode": "dry-run"}})
            assert ws.receive_json()["type"] == "session.created"
            assert ws.receive_json()["type"] == "computer.label.updated"

            sessions = app.state.sessions._app_sessions
            assert len(sessions) == 1
            sess = next(iter(sessions.values()))
            assert sess.runtime.memory.system_prompt == build_system_prompt("windows")

            # Switch to Android phone -> updates both base runtime and live session prompt
            r_phone = client.post("/v1/device", json={"device_target": "phone", "adb_serial": "emu-5554"})
            assert r_phone.status_code == 200 and r_phone.json()["resolved_target"] == "android"
            assert rt.memory.system_prompt == build_system_prompt("android")
            assert sess.runtime.memory.system_prompt == build_system_prompt("android")
            epoch_after_phone = sess.runtime.memory.prefix_epoch

            # Idempotent switch -> does not bump prefix_epoch
            r_same = client.post("/v1/device", json={"device_target": "android"})
            assert r_same.status_code == 200
            assert sess.runtime.memory.prefix_epoch == epoch_after_phone

            # Switch to Linux -> updates both prompts again
            r_linux = client.post("/v1/device", json={"device_target": "linux"})
            assert r_linux.status_code == 200 and r_linux.json()["resolved_target"] == "linux"
            assert rt.memory.system_prompt == build_system_prompt("linux")
            assert sess.runtime.memory.system_prompt == build_system_prompt("linux")
            assert sess.runtime.memory.prefix_epoch == epoch_after_phone + 1


def test_instant_partial_prep_is_target_aware_and_backed_by_executor_aliases() -> None:
    # Default (target=None) keeps full macOS backward compatibility
    assert match_instant_partial_prep("打开系统设置").args["text"] == "System Settings"
    assert match_instant_partial_prep("打开画板").args["text"] == "Freeform"
    assert match_instant_partial_prep("打开 Safari").args["text"] == "Safari"
    assert match_instant_partial_prep("打开访达").args["text"] == "Finder"
    assert match_instant_partial_prep("打开画图") is None

    # Windows target: maps whiteboard/paint/settings/explorer cleanly and skips macOS-only apps
    assert match_instant_partial_prep("打开系统设置", target="windows").args["text"] == "Settings"
    assert match_instant_partial_prep("打开画板", target="windows").args["text"] == "Paint"
    assert match_instant_partial_prep("打开画图", target="windows").args["text"] == "Paint"
    assert match_instant_partial_prep("打开访达", target="windows").args["text"] == "Explorer"
    assert match_instant_partial_prep("打开飞书", target="windows").args["text"] == "Lark"
    assert match_instant_partial_prep("打开 Safari", target="windows") is None
    assert match_instant_partial_prep("打开无边记", target="windows") is None
    assert match_instant_partial_prep("打开邮件", target="windows") is None

    # Linux target
    assert match_instant_partial_prep("打开系统设置", target="linux").args["text"] == "Settings"
    assert match_instant_partial_prep("打开访达", target="linux").args["text"] == "Files"
    assert match_instant_partial_prep("打开VS Code", target="linux").args["text"] == "Visual Studio Code"
    assert match_instant_partial_prep("打开 Safari", target="linux") is None
    assert match_instant_partial_prep("打开画板", target="linux") is None
    assert match_instant_partial_prep("打开备忘录", target="linux") is None

    # Android target
    assert match_instant_partial_prep("打开系统设置", target="android").args["text"] == "Settings"
    assert match_instant_partial_prep("打开微信", target="android").args["text"] == "WeChat"
    assert match_instant_partial_prep("打开日历", target="android").args["text"] == "Calendar"
    assert match_instant_partial_prep("打开 Safari", target="android") is None
    assert match_instant_partial_prep("打开VS Code", target="android") is None
    assert match_instant_partial_prep("打开终端", target="android") is None
    assert match_instant_partial_prep("打开画板", target="android") is None
    assert match_instant_partial_prep("打开访达", target="android") is None

    # Every instant-launched app on Windows/Linux/Android resolves in the target's alias map
    samples = [
        "打开VS Code", "打开浏览器", "打开 Safari", "打开终端", "打开备忘录",
        "打开计算器", "打开微信", "打开飞书", "打开无边记", "打开画板",
        "打开画图", "打开访达", "打开系统设置", "打开邮件", "打开日历",
    ]
    for target, alias_map in (
        ("windows", WINDOWS_APP_ALIASES),
        ("linux", LINUX_APP_ALIASES),
        ("android", ANDROID_APP_PACKAGES),
    ):
        for utterance in samples:
            cmd = match_instant_partial_prep(utterance, target=target)
            if cmd is not None and cmd.verb == "open_app":
                app_key = cmd.args["text"].lower()
                assert app_key in alias_map, f"{target} missing alias for {app_key!r} (from {utterance!r})"

    # LLM-emitted macOS-flavored names also resolve safely on Windows & Linux
    for alias in ("system settings", "lark", "访达", "画板", "白板", "freeform"):
        assert alias in WINDOWS_APP_ALIASES
    for alias in ("system settings", "visual studio code", "feishu", "lark"):
        assert alias in LINUX_APP_ALIASES


def test_instant_app_tables_are_per_target_and_keep_scanning_past_unavailable_apps() -> None:
    # Each target has its own keyword table; an app missing on a target never blocks later matches.
    assert match_instant_partial_prep("用画图打开系统设置").args["text"] == "System Settings"
    assert match_instant_partial_prep("打开 Safari 再打开微信", target="windows").args["text"] == "WeChat"
    assert match_instant_partial_prep("打开备忘录和计算器", target="linux").args["text"] == "Calculator"
    assert match_instant_partial_prep("打开终端和微信", target="android").args["text"] == "WeChat"

    # Windows opens Notepad for both 记事本 and 备忘录; Android covers common third-party apps
    assert match_instant_partial_prep("打开记事本", target="windows").args["text"] == "Notepad"
    assert match_instant_partial_prep("打开备忘录", target="windows").args["text"] == "Notepad"
    assert match_instant_partial_prep("打开QQ", target="android").args["text"] == "QQ"
    assert match_instant_partial_prep("打开QQ音乐", target="android") is None
    assert match_instant_partial_prep("打开快手", target="android").args["text"] == "快手"
    assert match_instant_partial_prep("打开支付宝", target="android") is None  # payment words never pre-launch
    assert match_instant_partial_prep("打开高德地图导航回家", target="android").args["text"] == "Amap"
    assert match_instant_partial_prep("打开淘宝", target="windows") is None

    # Every app listed in a non-macOS table resolves in that target's executor alias map
    for target, alias_map in (
        ("windows", WINDOWS_APP_ALIASES),
        ("linux", LINUX_APP_ALIASES),
        ("android", ANDROID_APP_PACKAGES),
    ):
        for _pattern, app in _INSTANT_APP_KEYWORDS[target]:
            assert app.lower() in alias_map, f"{target} instant table lists {app!r} without an executor alias"


def test_run_bash_cmd_exe_hint_only_on_windows_hosts() -> None:
    for target in ("macos", "windows", "linux", "android"):
        win_host = build_system_prompt(target, host_platform="win32")
        assert "runs through `cmd.exe`" in win_host
        assert "do not wrap the command in `cmd /c`" in win_host
        for host in ("darwin", "linux"):
            prompt = build_system_prompt(target, host_platform=host)
            assert "cmd.exe" not in prompt
            assert "__RUN_BASH_SHELL_HINT__" not in prompt
