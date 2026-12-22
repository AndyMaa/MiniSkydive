"""MiniSkydive Native Linux (X11 / Wayland) Floating Companion, HUD Captions & Virtual Agent Cursor.

Zero Electron / zero heavy Qt dependency — runs on standard Python (`tkinter` + `websockets` + `sounddevice`):
  - Compositor-safe click-through Virtual Agent Cursor & floating HUD caption/ink overlay (works on Ubuntu GNOME
    Wayland/X11, KDE Plasma, XFCE, tiling WMs, and headless Xvfb without opaque-black fullscreen artifacts)
  - Draggable dark floating bar (`LISTENING` / `WORKING` / `PAUSED` / `OFFLINE`, Live Mic, Text bar, `■ Stop`, `⚙`, `✕`)
  - Full `/v1/session` client: 24 kHz PipeWire/PulseAudio/ALSA mic streaming (released immediately when paused),
    change-gated screen streaming, on-demand `media.frame.request` (`fresh_frame`), and `LinuxExecutor` dispatch
  - Supports HTTP VLM, OpenAI Realtime WebSocket API, and Gemini Live WebSocket API configuration out of the box
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes
import io
import json
import math
import os
import queue
import re
import struct
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from skydive_agent.actions.linux_executor import (
    LinuxExecutor,
    capture_linux_screen,
    get_linux_primary_bounds,
    list_linux_displays,
    resolve_linux_display,
)
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.audio.tts import LocalDesktopTTSPlayer
from skydive_agent.api.skydive_session import resample_pcm16
from skydive_agent.types import ScreenFrame

MEDIA_HEADER = struct.Struct(">BdI")
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212\ufe58\ufe63\uff0d]")
_NON_VISIBLE_ASCII_RE = re.compile(r"[^\x21-\x7e]+")


def _clean_ascii_field(raw: str) -> str:
    s = _UNICODE_DASH_RE.sub("-", raw or "").replace("：", ":").replace("／", "/").strip()
    return _NON_VISIBLE_ASCII_RE.sub("", s)


def _detect_dpi_scale(root: Any) -> float:
    for env_k in ("GDK_SCALE", "QT_SCALE_FACTOR"):
        if val := os.environ.get(env_k, "").strip():
            try:
                f = float(val)
                if 0.75 <= f <= 3.5:
                    return max(1.0, f)
            except ValueError:
                pass
    try:
        fpix = getattr(root, "winfo_fpixels", None)
        if callable(fpix):
            dpi = float(fpix("1i"))
            if dpi > 40.0:
                return max(1.0, min(3.0, dpi / 96.0))
    except Exception:
        pass
    return 1.0


def _ensure_loopback_no_proxy() -> None:
    for key in ("NO_PROXY", "no_proxy"):
        cur = os.environ.get(key, "")
        items = [x.strip() for x in cur.split(",") if x.strip()]
        changed = False
        for host in ("127.0.0.1", "localhost", "::1"):
            if host not in items:
                items.append(host)
                changed = True
        if changed:
            os.environ[key] = ",".join(items)


def _linux_settings_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".config")
    return base / "miniskydive" / "settings.json"


def _load_saved_linux_settings() -> dict[str, Any]:
    p = _linux_settings_path()
    try:
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _save_linux_settings(data: dict[str, Any]) -> None:
    p = _linux_settings_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        existing = _load_saved_linux_settings()
        existing.update({k: v for k, v in data.items() if v is not None})
        p.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"[LINUX-SETTINGS] Persist warning: {exc}", flush=True)


def _compute_masked_screen_diff(prev_gray: np.ndarray | None, gray: np.ndarray) -> float:
    if prev_gray is None or prev_gray.shape != gray.shape:
        return 1.0
    h, w = gray.shape
    mask = np.ones((h, w), dtype=bool)
    mask[0, :] = False  # top GNOME/KDE panel clock strip
    mask[max(1, int(h * 0.92)) :, :] = False  # bottom dock/panel
    mask[max(1, int(h * 0.76)) :, int(w * 0.20) : int(w * 0.80)] = False  # floating bar & caption zone
    changed = (np.abs(gray - prev_gray) >= 14) & mask
    return float(np.sum(changed)) / float(max(1, int(np.sum(mask))))


_X11_ERR_HANDLER_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
_NOOP_X11_ERR_HANDLER = _X11_ERR_HANDLER_TYPE(lambda _dpy, _ev: 0)


def _set_noop_x11_error_handler(x11: Any) -> Any:
    x11.XSetErrorHandler.argtypes = [ctypes.c_void_p]
    x11.XSetErrorHandler.restype = ctypes.c_void_p
    return x11.XSetErrorHandler(ctypes.cast(_NOOP_X11_ERR_HANDLER, ctypes.c_void_p))


def _set_x11_borderless_managed(xid: int) -> None:
    """Remove titlebar/borders via EWMH/Motif `_MOTIF_WM_HINTS` while keeping WM keyboard focus & IME input on Ubuntu/Linux."""
    if not sys.platform.startswith("linux") or not xid or not os.environ.get("DISPLAY"):
        return
    try:
        x11 = ctypes.cdll.LoadLibrary("libX11.so.6")
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        x11.XFlush.argtypes = [ctypes.c_void_p]
        x11.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        x11.XInternAtom.restype = ctypes.c_ulong
        x11.XChangeProperty.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        x11.XQueryTree.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_ulong)),
            ctypes.POINTER(ctypes.c_uint),
        ]
        x11.XQueryTree.restype = ctypes.c_int
        x11.XFree.argtypes = [ctypes.c_void_p]
        dpy = x11.XOpenDisplay(None)
        if not dpy:
            return
        prev_h = _set_noop_x11_error_handler(x11)
        x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
        try:
            atom = x11.XInternAtom(dpy, b"_MOTIF_WM_HINTS", 0)
            if not atom:
                return
            # flags=2 (MWM_HINTS_DECORATIONS), functions=0, decorations=0, input_mode=0, status=0
            hints = (ctypes.c_ulong * 5)(2, 0, 0, 0, 0)
            chain = [int(xid)]
            cur = int(xid)
            for _ in range(4):
                rw = ctypes.c_ulong(0)
                pw = ctypes.c_ulong(0)
                ch = ctypes.POINTER(ctypes.c_ulong)()
                nc = ctypes.c_uint(0)
                if not x11.XQueryTree(dpy, cur, ctypes.byref(rw), ctypes.byref(pw), ctypes.byref(ch), ctypes.byref(nc)):
                    break
                if ch:
                    x11.XFree(ch)
                pval = int(pw.value)
                if not pval or pval == int(rw.value) or pval in chain:
                    break
                chain.append(pval)
                cur = pval
            # PropModeReplace = 0, format = 32, nelements = 5
            for target_xid in chain:
                x11.XChangeProperty(dpy, target_xid, atom, atom, 32, 0, ctypes.byref(hints), 5)
            x11.XSync(dpy, 0)
        finally:
            x11.XSetErrorHandler(prev_h)
            x11.XCloseDisplay(dpy)
    except Exception:
        pass


def _try_make_x11_window_click_through(xid: int) -> None:
    """Apply empty XShape input region (`ShapeInput = 2`) on X11 (including outer Tk wrapper window) so overlay widgets never intercept clicks."""
    if not sys.platform.startswith("linux") or not xid or not os.environ.get("DISPLAY"):
        return
    try:
        x11 = ctypes.cdll.LoadLibrary("libX11.so.6")
        xext = ctypes.cdll.LoadLibrary("libXext.so.6")
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        x11.XFlush.argtypes = [ctypes.c_void_p]
        x11.XQueryTree.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_ulong)),
            ctypes.POINTER(ctypes.c_uint),
        ]
        x11.XQueryTree.restype = ctypes.c_int
        x11.XFree.argtypes = [ctypes.c_void_p]
        xext.XShapeCombineRectangles.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        dpy = x11.XOpenDisplay(None)
        if dpy:
            prev_h = _set_noop_x11_error_handler(x11)
            x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
            try:
                chain = [int(xid)]
                cur = int(xid)
                for _ in range(6):
                    rw = ctypes.c_ulong(0)
                    pw = ctypes.c_ulong(0)
                    ch = ctypes.POINTER(ctypes.c_ulong)()
                    nc = ctypes.c_uint(0)
                    if not x11.XQueryTree(dpy, cur, ctypes.byref(rw), ctypes.byref(pw), ctypes.byref(ch), ctypes.byref(nc)):
                        break
                    if ch:
                        x11.XFree(ch)
                    pval = int(pw.value)
                    if not pval or pval == int(rw.value) or pval in chain:
                        break
                    chain.append(pval)
                    cur = pval
                for target_xid in chain:
                    # destKind=2 (ShapeInput), op=0 (ShapeSet), n_rects=0 -> 100% click-through
                    xext.XShapeCombineRectangles(dpy, target_xid, 2, 0, 0, None, 0, 0, 0)
                x11.XSync(dpy, 0)
            finally:
                x11.XSetErrorHandler(prev_h)
                x11.XCloseDisplay(dpy)
    except Exception:
        pass


class _XRectangle(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_short),
        ("y", ctypes.c_short),
        ("width", ctypes.c_ushort),
        ("height", ctypes.c_ushort),
    ]


def _apply_x11_rounded_shape(xid: int, width: int, height: int, radius: int = 16, *, click_through: bool = False) -> None:
    """Apply smooth circular-arc corner clipping (`ShapeBounding = 0`) and optional `ShapeInput = 2` click-through on X11."""
    if not sys.platform.startswith("linux") or not xid or not os.environ.get("DISPLAY") or width <= 4 or height <= 4:
        return
    try:
        x11 = ctypes.cdll.LoadLibrary("libX11.so.6")
        xext = ctypes.cdll.LoadLibrary("libXext.so.6")
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        x11.XFlush.argtypes = [ctypes.c_void_p]
        x11.XQueryTree.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_ulong)),
            ctypes.POINTER(ctypes.c_uint),
        ]
        x11.XQueryTree.restype = ctypes.c_int
        x11.XFree.argtypes = [ctypes.c_void_p]
        xext.XShapeCombineRectangles.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(_XRectangle),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        dpy = x11.XOpenDisplay(None)
        if not dpy:
            return
        prev_h = _set_noop_x11_error_handler(x11)
        x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
        try:
            chain = [int(xid)]
            cur = int(xid)
            for _ in range(6):
                rw = ctypes.c_ulong(0)
                pw = ctypes.c_ulong(0)
                ch = ctypes.POINTER(ctypes.c_ulong)()
                nc = ctypes.c_uint(0)
                if not x11.XQueryTree(dpy, cur, ctypes.byref(rw), ctypes.byref(pw), ctypes.byref(ch), ctypes.byref(nc)):
                    break
                if ch:
                    x11.XFree(ch)
                pval = int(pw.value)
                if not pval or pval == int(rw.value) or pval in chain:
                    break
                chain.append(pval)
                cur = pval
            r = max(2, min(int(radius), width // 2, height // 2))
            rects: list[_XRectangle] = []
            for y in range(height):
                inset = 0
                if y < r:
                    dy = r - y - 0.5
                    inset = max(0, int(round(r - math.sqrt(max(0.0, r * r - dy * dy)))))
                elif y >= height - r:
                    dy = y - (height - r) + 0.5
                    inset = max(0, int(round(r - math.sqrt(max(0.0, r * r - dy * dy)))))
                rects.append(_XRectangle(inset, y, max(1, width - 2 * inset), 1))
            arr = (_XRectangle * len(rects))(*rects)
            for target_xid in chain:
                xext.XShapeCombineRectangles(dpy, target_xid, 0, 0, 0, arr, len(rects), 0, 0)
                if click_through:
                    xext.XShapeCombineRectangles(dpy, target_xid, 2, 0, 0, None, 0, 0, 0)
            x11.XSync(dpy, 0)
        finally:
            x11.XSetErrorHandler(prev_h)
            x11.XCloseDisplay(dpy)
    except Exception:
        pass


class MiniSkydiveLinuxClient:
    def __init__(
        self,
        ws_url: str,
        *,
        max_edge: int = 1280,
        tk_module: Any = None,
        owns_backend: bool = False,
        virtual_cursor: bool = True,
    ) -> None:
        if tk_module is None:
            import tkinter as tk_mod

            self.tk = tk_mod
        else:
            self.tk = tk_module
        self.ws_url = ws_url
        self.max_edge = max_edge
        self.jpeg_quality = 58
        self.owns_backend = bool(owns_backend)
        saved = _load_saved_linux_settings()
        self.virtual_cursor_enabled = bool(saved.get("virtual_cursor", virtual_cursor))
        self.display_target: str = str(saved.get("display_target", "auto") or "auto")
        self.tts_enabled: bool = bool(saved.get("tts_enabled", False))
        self.tts_player = LocalDesktopTTSPlayer()
        self.session_id: str = ""
        self.ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.out_queue: asyncio.Queue[tuple[str, Any]] | None = None
        self.net_loop: asyncio.AbstractEventLoop | None = None
        self._live_state_event: asyncio.Event | None = None
        self.stop_flag = threading.Event()

        self.live_on = True
        self.task_active = False
        self.status_label = "Connecting"
        self.executor = LinuxExecutor(coord_space="pixel", display_target=self.display_target)

        if self.display_target.strip().lower() != "auto" or len(list_linux_displays()) > 1:
            _init_mon = resolve_linux_display(self.display_target)
            self.origin_x, self.origin_y, self.screen_w, self.screen_h = (
                int(_init_mon["left"]),
                int(_init_mon["top"]),
                max(1, int(_init_mon["width"])),
                max(1, int(_init_mon["height"])),
            )
        else:
            self.origin_x, self.origin_y, self.screen_w, self.screen_h = get_linux_primary_bounds()
        self.root = self.tk.Tk()
        self.root.title("MiniSkydive")
        # IMPORTANT on Ubuntu/GNOME/KDE/Wayland: NEVER use `overrideredirect(True)` on the interactive Floating Bar!
        # Window managers deny keyboard focus & IME input to `overrideredirect` windows, making the text box un-typeable.
        # Instead keep `self.root` WM-managed and strip borders via `_MOTIF_WM_HINTS` (decorations=0) + `-topmost`.
        self.root.attributes("-topmost", True)
        if callable(getattr(self.root, "resizable", None)):
            self.root.resizable(False, False)
        self.root.configure(bg="#0B1120")
        self.dpi_scale = _detect_dpi_scale(self.root)

        self._drag_origin = (0, 0)
        self._tick_after_id: Any = None
        self._build_floating_bar()
        self._layout_floating_bar()
        self.root.update_idletasks()
        if self.root.winfo_id():
            _set_x11_borderless_managed(int(self.root.winfo_id()))
            if callable(getattr(self.root, "after", None)):
                self.root.after(120, lambda: _set_x11_borderless_managed(int(self.root.winfo_id())))
        self._build_hud_overlays()

        self._caption_expiry: float = 0.0
        self._cursor_expiry: float = 0.0
        self._cursor_pos: tuple[float, float] = (self.screen_w * 0.5, self.screen_h * 0.5)
        self._cursor_target: tuple[float, float] = self._cursor_pos
        self._cursor_visible: bool = False

    def _sp(self, px: int) -> int:
        return max(1, int(round(px * self.dpi_scale)))

    def _layout_floating_bar(self) -> None:
        self.root.update_idletasks()
        req_w = int(getattr(self.bar_frame, "winfo_reqwidth", lambda: 0)() or 0)
        req_h = int(getattr(self.bar_frame, "winfo_reqheight", lambda: 0)() or 0)
        max_w = max(360, self.screen_w - self._sp(32))
        bar_w = min(max_w, max(self._sp(680), req_w + self._sp(180)))
        bar_h = max(self._sp(56), req_h + self._sp(8))
        bx = self.origin_x + max(16, (self.screen_w - bar_w) // 2)
        by = self.origin_y + max(32, self.screen_h - bar_h - self._sp(64))
        self.root.geometry(f"{bar_w}x{bar_h}{int(bx):+d}{int(by):+d}")
        self.root.update_idletasks()
        if self.root.winfo_id():
            _apply_x11_rounded_shape(int(self.root.winfo_id()), bar_w, bar_h, radius=self._sp(16))
            if callable(getattr(self.root, "after", None)):
                self.root.after(
                    130,
                    lambda: _apply_x11_rounded_shape(int(self.root.winfo_id()), bar_w, bar_h, radius=self._sp(16)),
                )

    def _build_floating_bar(self) -> None:
        tk = self.tk
        sp = self._sp
        bar = tk.Frame(self.root, bg="#0B1120", bd=0, highlightthickness=1, highlightbackground="#293856")
        bar.pack(fill="both", expand=True)
        bar.bind("<ButtonPress-1>", self._on_drag_start)
        bar.bind("<B1-Motion>", self._on_drag_move)
        self.bar_frame = bar

        accent = tk.Frame(bar, bg="#6366F1", height=max(2, sp(2)), bd=0, highlightthickness=0)
        accent.pack(side="top", fill="x")
        accent.bind("<ButtonPress-1>", self._on_drag_start)
        accent.bind("<B1-Motion>", self._on_drag_move)

        self.status_pill = tk.Frame(bar, bg="#0D2E26", bd=0, highlightthickness=1, highlightbackground="#10B981")
        self.status_pill.pack(side="left", padx=(sp(14), sp(8)), pady=sp(10))
        self.status_pill.bind("<ButtonPress-1>", self._on_drag_start)
        self.status_pill.bind("<B1-Motion>", self._on_drag_move)

        self.dot_lbl = tk.Label(self.status_pill, text="●", fg="#34D399", bg="#0D2E26", font=("Sans", 10, "bold"))
        self.dot_lbl.pack(side="left", padx=(sp(9), sp(4)), pady=sp(3))
        self.dot_lbl.bind("<ButtonPress-1>", self._on_drag_start)
        self.dot_lbl.bind("<B1-Motion>", self._on_drag_move)

        self.state_lbl = tk.Label(self.status_pill, text="LISTENING", fg="#A7F3D0", bg="#0D2E26", font=("Sans", 8, "bold"), width=10, anchor="w")
        self.state_lbl.pack(side="left", padx=(0, sp(9)), pady=sp(3))
        self.state_lbl.bind("<ButtonPress-1>", self._on_drag_start)
        self.state_lbl.bind("<B1-Motion>", self._on_drag_move)

        # Outside-in right-pack order: [● LISTENING] [❯ entry ↵] [■ Stop] [♪ TTS] [● Mic ON] [⚙] [✕]
        self.clear_btn = tk.Button(
            bar,
            text="✕",
            command=self._quit_app,
            bg="#182238",
            fg="#FDA4AF",
            activebackground="#311320",
            activeforeground="#FFE4E6",
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=("Sans", 9, "bold"),
            padx=sp(9),
            pady=sp(4),
        )
        self.clear_btn.pack(side="right", padx=(sp(3), sp(14)), pady=sp(10))

        self.settings_btn = tk.Button(
            bar,
            text="⚙",
            command=self._open_settings_dialog,
            bg="#182238",
            fg="#CBD5E1",
            activebackground="#263554",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=("Sans", 10),
            padx=sp(9),
            pady=sp(4),
        )
        self.settings_btn.pack(side="right", padx=sp(3), pady=sp(10))

        self.mic_btn = tk.Button(
            bar,
            text="● Mic ON",
            command=self._toggle_mic,
            bg="#4F46E5",
            fg="#FFFFFF",
            activebackground="#6366F1",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=("Sans", 9, "bold"),
            padx=sp(10),
            pady=sp(4),
        )
        self.mic_btn.pack(side="right", padx=sp(3), pady=sp(10))

        self.tts_btn = tk.Button(
            bar,
            text="♪ TTS" if self.tts_enabled else "× TTS",
            command=self._toggle_tts,
            bg="#0F2E28" if self.tts_enabled else "#182238",
            fg="#34D399" if self.tts_enabled else "#94A3B8",
            activebackground="#164239" if self.tts_enabled else "#263554",
            activeforeground="#A7F3D0" if self.tts_enabled else "#E2E8F0",
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=("Sans", 9, "bold"),
            padx=sp(9),
            pady=sp(4),
        )
        self.tts_btn.pack(side="right", padx=sp(3), pady=sp(10))

        self.stop_btn = tk.Button(
            bar,
            text="■ Stop",
            command=self._on_stop_clicked,
            bg="#E11D48",
            fg="#FFFFFF",
            activebackground="#F43F5E",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=("Sans", 9, "bold"),
            padx=sp(9),
            pady=sp(4),
        )

        self.entry_wrap = tk.Frame(bar, bg="#141E33", bd=0, highlightthickness=1, highlightbackground="#283959")
        self.entry_wrap.pack(side="left", fill="x", expand=True, padx=sp(6), pady=sp(9))

        prompt_lbl = tk.Label(self.entry_wrap, text="❯", fg="#818CF8", bg="#141E33", font=("Sans", 9, "bold"))
        prompt_lbl.pack(side="left", padx=(sp(10), sp(4)))

        keycap_lbl = tk.Label(self.entry_wrap, text="↵", fg="#475569", bg="#141E33", font=("Sans", 9, "bold"))
        keycap_lbl.pack(side="right", padx=(sp(4), sp(10)))

        self.entry = tk.Entry(
            self.entry_wrap,
            bg="#141E33",
            fg="#F8FAFC",
            insertbackground="#818CF8",
            relief="flat",
            bd=0,
            highlightthickness=0,
            font=("Sans", 10),
        )
        self.entry.pack(side="left", fill="x", expand=True, pady=sp(5), ipady=sp(2))
        self.entry.bind("<Button-1>", self._focus_entry)
        self._bind_entry_shortcuts(self.entry)
        self.entry.bind("<Return>", self._on_submit_text)
        self.entry.bind("<Escape>", lambda _e: self._on_stop_clicked())
        self.entry.bind("<FocusIn>", lambda _e: self.entry_wrap.configure(highlightbackground="#6366F1"))
        self.entry.bind("<FocusOut>", lambda _e: self.entry_wrap.configure(highlightbackground="#283959"))
        prompt_lbl.bind("<Button-1>", self._focus_entry)
        keycap_lbl.bind("<Button-1>", self._on_submit_text)

    @staticmethod
    def _bind_entry_shortcuts(ent: Any) -> None:
        """Bind standard Ctrl+A (Select All) & Ctrl+V (CLIPBOARD paste) on Linux Tkinter Entry widgets."""
        def _select_all(_e: Any = None) -> str:
            if callable(getattr(ent, "select_range", None)):
                ent.select_range(0, "end")
            if callable(getattr(ent, "icursor", None)):
                ent.icursor("end")
            return "break"

        def _paste_clip(_e: Any = None) -> str:
            try:
                txt = ent.clipboard_get()
            except Exception:
                return "break"
            if txt:
                try:
                    ent.delete("sel.first", "sel.last")
                except Exception:
                    pass
                ent.insert("insert", txt)
            return "break"

        ent.bind("<Control-a>", _select_all)
        ent.bind("<Control-A>", _select_all)
        ent.bind("<Control-v>", _paste_clip)
        ent.bind("<Control-V>", _paste_clip)

    def _focus_entry(self, _event: Any = None) -> None:
        if callable(getattr(self.root, "focus_force", None)):
            try:
                self.root.focus_force()
            except Exception:
                pass
        if callable(getattr(self.entry, "focus_set", None)):
            try:
                self.entry.focus_set()
            except Exception:
                pass

    def _build_hud_overlays(self) -> None:
        """Build compositor-independent floating Caption Platter and Virtual Agent Cursor windows."""
        tk = self.tk
        sp = self._sp

        # 1. Floating Caption Platter (above Floating Bar)
        cap_win = tk.Toplevel(self.root)
        cap_win.overrideredirect(True)
        cap_win.attributes("-topmost", True)
        cap_win.configure(bg="#0D1424", highlightthickness=2, highlightbackground="#6366F1")
        tk.Label(
            cap_win,
            text="● MINISKYDIVE",
            fg="#818CF8",
            bg="#0D1424",
            font=("Sans", 8, "bold"),
            anchor="w",
            padx=sp(18),
        ).pack(fill="x", pady=(sp(8), 0))
        self.caption_lbl = tk.Label(
            cap_win,
            text="",
            fg="#F8FAFC",
            bg="#0D1424",
            font=("Sans", 11, "bold"),
            wraplength=min(sp(720), max(300, self.screen_w - sp(120))),
            justify="left",
            anchor="w",
            padx=sp(18),
            pady=sp(8),
        )
        self.caption_lbl.pack(fill="x")
        cap_win.update_idletasks()
        _try_make_x11_window_click_through(cap_win.winfo_id())
        if callable(getattr(cap_win, "withdraw", None)):
            cap_win.withdraw()
        self.caption_win = cap_win

        # 2. Virtual Agent Cursor badge (offset +6,+6 from click point & XShape click-through on X11)
        cur_win = tk.Toplevel(self.root)
        cur_win.overrideredirect(True)
        cur_win.attributes("-topmost", True)
        cur_win.configure(bg="#312E81", highlightthickness=1, highlightbackground="#818CF8")
        self.cursor_lbl = tk.Label(
            cur_win,
            text="↖ AI",
            fg="#FFFFFF",
            bg="#312E81",
            font=("Sans", 8, "bold"),
            padx=sp(6),
            pady=sp(2),
        )
        self.cursor_lbl.pack()
        cur_win.update_idletasks()
        _try_make_x11_window_click_through(cur_win.winfo_id())
        if callable(getattr(cur_win, "withdraw", None)):
            cur_win.withdraw()
        self.cursor_win = cur_win

    def _on_drag_start(self, event: Any) -> None:
        self._drag_origin = (event.x_root - self.root.winfo_x(), event.y_root - self.root.winfo_y())

    def _on_drag_move(self, event: Any) -> None:
        nx = int(event.x_root - self._drag_origin[0])
        ny = int(event.y_root - self._drag_origin[1])
        self.root.geometry(f"{nx:+d}{ny:+d}")

    def _post_net(self, kind: str, payload: Any) -> None:
        if self.net_loop and self.out_queue and not self.net_loop.is_closed():
            self.net_loop.call_soon_threadsafe(self.out_queue.put_nowait, (kind, payload))

    def _on_submit_text(self, _event: Any = None) -> None:
        txt = self.entry.get().strip()
        if not txt:
            return
        self.tts_player.stop()
        self.entry.delete(0, "end")
        self._post_net("json", {"type": "input.text.append", "data": {"text": txt}})

    def _on_stop_clicked(self) -> None:
        self.tts_player.stop()
        self._hide_caption()
        self._post_net("json", {"type": "computer.input.nack", "data": {"scope": "user"}})

    def _wake_live_event(self) -> None:
        ev = self._live_state_event
        loop = self.net_loop
        if ev is not None and loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(ev.set)
            except Exception:
                pass

    def _apply_status_badge(self, lbl: str) -> None:
        self.status_label = lbl
        low = lbl.lower()
        is_work = low in ("working", "action", "thinking", "planning", "search", "tool")
        if is_work:
            pill_bg, pill_bd, dot_col, txt_col = "#0C2A42", "#0EA5E9", "#38BDF8", "#BAE6FD"
        elif low == "hearing":
            pill_bg, pill_bd, dot_col, txt_col = "#1E1B4B", "#818CF8", "#A5B4FC", "#E0E7FF"
        elif low in ("offline", "reconnecting"):
            pill_bg, pill_bd, dot_col, txt_col = "#311320", "#F43F5E", "#FB7185", "#FECDD3"
        elif low in ("paused", "idle"):
            pill_bg, pill_bd, dot_col, txt_col = "#182238", "#334155", "#94A3B8", "#CBD5E1"
        else:
            pill_bg, pill_bd, dot_col, txt_col = "#0D2E26", "#10B981", "#34D399", "#A7F3D0"
        self.status_pill.configure(bg=pill_bg, highlightbackground=pill_bd)
        self.dot_lbl.configure(fg=dot_col, bg=pill_bg)
        self.state_lbl.configure(text=lbl.upper()[:12], fg=txt_col, bg=pill_bg)
        if is_work and not self.task_active:
            self.task_active = True
            self.stop_btn.pack(side="right", before=self.entry_wrap, padx=self._sp(3), pady=self._sp(10))
        elif not is_work and self.task_active:
            self.task_active = False
            self.stop_btn.pack_forget()

    def _apply_tts_btn_style(self) -> None:
        btn = getattr(self, "tts_btn", None)
        if btn is None:
            return
        btn.configure(
            text="♪ TTS" if self.tts_enabled else "× TTS",
            bg="#0F2E28" if self.tts_enabled else "#182238",
            fg="#34D399" if self.tts_enabled else "#94A3B8",
            activebackground="#164239" if self.tts_enabled else "#263554",
            activeforeground="#A7F3D0" if self.tts_enabled else "#E2E8F0",
        )

    def _toggle_tts(self) -> None:
        self.tts_enabled = not self.tts_enabled
        if not self.tts_enabled:
            self.tts_player.stop()
            self._post_net("json", {"type": "tts.state", "data": {"speaking": False}})
        self._apply_tts_btn_style()
        _save_linux_settings({"tts_enabled": self.tts_enabled})
        http_base = self._http_base()
        enabled_val = self.tts_enabled

        def _sync_tts() -> None:
            try:
                req = urllib.request.Request(
                    f"{http_base}/v1/config",
                    data=json.dumps({"tts": {"enabled": enabled_val}}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                _NO_PROXY_OPENER.open(req, timeout=2.0).read()
            except Exception:
                pass

        threading.Thread(target=_sync_tts, daemon=True).start()

    def _apply_live_state(self, on: bool, *, status_hint: str | None = None) -> None:
        self.live_on = bool(on)
        self.mic_btn.configure(
            text="● Mic ON" if self.live_on else "○ Mic OFF",
            bg="#4F46E5" if self.live_on else "#26334D",
            activebackground="#6366F1" if self.live_on else "#334155",
        )
        if status_hint and not self.task_active:
            self._apply_status_badge(status_hint)
        self._wake_live_event()

    def _toggle_mic(self) -> None:
        new_on = not self.live_on
        self._apply_live_state(new_on, status_hint="Listening" if new_on else "Paused")
        self._post_net("json", {"type": "live.start" if new_on else "live.stop", "data": {}})

    def _http_base(self) -> str:
        base = self.ws_url.replace("wss://", "https://").replace("ws://", "http://")
        return base.split("/v1/")[0].rstrip("/")

    def _request_owned_backend_shutdown(self) -> bool:
        if not self.owns_backend:
            return False
        http_base = self._http_base()
        req = urllib.request.Request(
            f"{http_base}/v1/shutdown",
            data=json.dumps({"exclude_session": self.session_id}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _NO_PROXY_OPENER.open(req, timeout=1.2) as resp:
                return int(getattr(resp, "status", 200)) == 200
        except Exception:
            return False

    def _quit_app(self) -> None:
        self.stop_flag.set()
        if self._tick_after_id is not None and callable(getattr(self.root, "after_cancel", None)):
            try:
                self.root.after_cancel(self._tick_after_id)
            except Exception:
                pass
            self._tick_after_id = None
        self.tts_player.stop()
        self._wake_live_event()
        self._request_owned_backend_shutdown()
        self.root.destroy()

    def _show_caption(self, text: str, ttl_ms: int = 6500) -> None:
        clean = text.strip()
        if not clean:
            self._hide_caption()
            return
        self.caption_lbl.configure(text=clean)
        self.caption_win.update_idletasks()
        cw = max(180, int(getattr(self.caption_win, "winfo_reqwidth", lambda: 280)() or 280))
        ch = max(36, int(getattr(self.caption_win, "winfo_reqheight", lambda: 44)() or 44))
        cx = self.origin_x + max(16, (self.screen_w - cw) // 2)
        cy = self.origin_y + max(24, self.screen_h - ch - self._sp(136))
        self.caption_win.geometry(f"{cw}x{ch}{cx:+d}{cy:+d}")
        if callable(getattr(self.caption_win, "deiconify", None)):
            self.caption_win.deiconify()
        if self.caption_win.winfo_id():
            _try_make_x11_window_click_through(int(self.caption_win.winfo_id()))
        self._caption_expiry = time.monotonic() + max(2.0, min(20.0, ttl_ms / 1000.0))

    def _hide_caption(self) -> None:
        self._caption_expiry = 0.0
        if callable(getattr(self.caption_win, "withdraw", None)):
            self.caption_win.withdraw()

    def _move_virtual_cursor(self, px: int, py: int, verb: str = "move") -> None:
        if not self.virtual_cursor_enabled:
            return
        tx = float(max(0, min(self.screen_w - 1, int(px))))
        ty = float(max(0, min(self.screen_h - 1, int(py))))
        self._cursor_target = (tx, ty)
        badge_txt = "↖ AI ●" if verb in ("click", "double_click", "right_click", "drag") else "↖ AI"
        badge_bg = "#0EA5E9" if verb in ("click", "double_click", "right_click") else "#0284C7"
        self.cursor_lbl.configure(text=badge_txt, bg=badge_bg)
        self.cursor_win.configure(bg=badge_bg)
        self._cursor_expiry = time.monotonic() + 3.5
        if not self._cursor_visible:
            self._cursor_visible = True
            if callable(getattr(self.cursor_win, "deiconify", None)):
                self.cursor_win.deiconify()
            if self.cursor_win.winfo_id():
                _try_make_x11_window_click_through(int(self.cursor_win.winfo_id()))
        self._render_virtual_cursor_step()

    def _render_virtual_cursor_step(self) -> None:
        if not self._cursor_visible:
            return
        cx, cy = self._cursor_pos
        tx, ty = self._cursor_target
        nx = cx + (tx - cx) * 0.42
        ny = cy + (ty - cy) * 0.42
        if abs(tx - nx) < 1.0 and abs(ty - ny) < 1.0:
            nx, ny = tx, ty
        self._cursor_pos = (nx, ny)
        # Offset by (+6, +6) so the badge never covers the exact pixel under the pointer
        gx = self.origin_x + int(round(nx)) + 6
        gy = self.origin_y + int(round(ny)) + 6
        self.cursor_win.geometry(f"{gx:+d}{gy:+d}")

    def _push_settings_to_backend(self, payload: dict[str, Any], device_target: str) -> tuple[bool, str]:
        http_base = self._http_base()
        try:
            req1 = urllib.request.Request(
                f"{http_base}/v1/config",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            _NO_PROXY_OPENER.open(req1, timeout=3.0).read()
            req2 = urllib.request.Request(
                f"{http_base}/v1/device",
                data=json.dumps({"device_target": device_target}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            _NO_PROXY_OPENER.open(req2, timeout=3.0).read()
            return True, ""
        except Exception as exc:
            err_msg = f"Saved locally, but local runtime is offline ({http_base}): {exc}"
            self.ui_queue.put(("status", "Offline"))
            self.ui_queue.put(("say", f"Saved locally — local runtime is offline ({http_base})."))
            return False, err_msg

    def _open_settings_dialog(self) -> None:
        tk = self.tk
        sp = self._sp
        http_base = self._http_base()
        cfg_data: dict[str, Any] = {}
        dev_data: dict[str, Any] = {}
        backend_reachable = False
        saved_fallback = _load_saved_linux_settings()
        try:
            with _NO_PROXY_OPENER.open(f"{http_base}/v1/config", timeout=2.0) as r:
                cfg_data = json.loads(r.read())
            with _NO_PROXY_OPENER.open(f"{http_base}/v1/device", timeout=2.0) as r:
                dev_data = json.loads(r.read())
            backend_reachable = True
        except Exception:
            cfg_data = {
                "url": saved_fallback.get("url", ""),
                "model": saved_fallback.get("model", ""),
                "llm": {"dialect": saved_fallback.get("dialect", "deepseek")},
                "asr": {
                    "mode": saved_fallback.get("asr_mode", "local"),
                    "local_profile": saved_fallback.get("asr_profile", "sensevoice-small"),
                    "endpoint": saved_fallback.get("asr_endpoint", ""),
                    "model": saved_fallback.get("asr_model", ""),
                },
                "tts": {
                    "enabled": saved_fallback.get("tts_enabled", self.tts_enabled),
                    "mode": saved_fallback.get("tts_mode", "native"),
                    "endpoint": saved_fallback.get("tts_endpoint", ""),
                    "model": saved_fallback.get("tts_model", ""),
                    "voice": saved_fallback.get("tts_voice", ""),
                },
            }
            dev_data = {"configured_target": saved_fallback.get("device_target", "linux")}

        win = tk.Toplevel(self.root)
        win.title("MiniSkydive Preferences (Linux)")
        win.configure(bg="#0B1120")
        win.attributes("-topmost", True)

        tk.Frame(win, bg="#6366F1", height=max(2, sp(2)), bd=0, highlightthickness=0).pack(fill="x")
        hdr = tk.Frame(win, bg="#0B1120", bd=0, highlightthickness=0)
        hdr.pack(fill="x", padx=sp(18), pady=(sp(12), sp(6)))
        tk.Label(hdr, text="MiniSkydive Preferences", fg="#F8FAFC", bg="#0B1120", font=("Sans", 12, "bold"), anchor="w").pack(fill="x")
        tk.Label(
            hdr,
            text="Configure Vision / Realtime model, multi-profile ASR, voice output, and active monitor",
            fg="#64748B",
            bg="#0B1120",
            font=("Sans", 8),
            anchor="w",
        ).pack(fill="x", pady=(sp(1), 0))

        def make_card(section_title: str) -> Any:
            card = tk.Frame(win, bg="#121B2E", bd=0, highlightthickness=1, highlightbackground="#23324F")
            card.pack(fill="x", padx=sp(16), pady=sp(5))
            tk.Label(card, text=section_title, fg="#818CF8", bg="#121B2E", font=("Sans", 8, "bold"), anchor="w").pack(
                fill="x", padx=sp(14), pady=(sp(9), sp(4))
            )
            return card

        def make_pill_radio(parent: Any, text: str, var: Any, val: str, cmd: Any = None, *, select_bg: str = "#4F46E5") -> Any:
            kw: dict[str, Any] = {
                "text": text,
                "variable": var,
                "value": val,
                "indicatoron": 0,
                "relief": "flat",
                "bd": 0,
                "highlightthickness": 0,
                "bg": "#1B2742",
                "fg": "#F1F5F9",
                "selectcolor": select_bg,
                "activebackground": "#28395E",
                "activeforeground": "#FFFFFF",
                "font": ("Sans", 8, "bold"),
                "padx": sp(10),
                "pady": sp(4),
                "cursor": "hand2",
            }
            if cmd is not None:
                kw["command"] = cmd
            rb = tk.Radiobutton(parent, **kw)
            rb.pack(side="left", padx=(0, sp(6)))
            return rb

        def add_field(parent: Any, label_txt: str, initial: str, *, secret: bool = False) -> Any:
            tk.Label(parent, text=label_txt, fg="#94A3B8", bg="#121B2E", font=("Sans", 8, "bold"), anchor="w").pack(
                fill="x", pady=(sp(5), sp(2))
            )
            wrap = tk.Frame(parent, bg="#0B1120", bd=0, highlightthickness=1, highlightbackground="#283959")
            wrap.pack(fill="x")
            ent = tk.Entry(
                wrap,
                bg="#0B1120",
                fg="#F8FAFC",
                insertbackground="#818CF8",
                relief="flat",
                bd=0,
                highlightthickness=0,
                font=("Sans", 9),
                show="•" if secret else "",
            )
            ent.pack(fill="x", padx=sp(8), pady=sp(4), ipady=sp(1))
            self._bind_entry_shortcuts(ent)
            ent.bind("<FocusIn>", lambda _e, w=wrap: w.configure(highlightbackground="#6366F1"))
            ent.bind("<FocusOut>", lambda _e, w=wrap: w.configure(highlightbackground="#283959"))
            if initial:
                ent.insert(0, initial)
            return ent

        def _fit_dialog_geometry() -> None:
            win.update_idletasks()
            req_w = int(getattr(win, "winfo_reqwidth", lambda: 0)() or 0)
            req_h = int(getattr(win, "winfo_reqheight", lambda: 0)() or 0)
            dlg_w = min(max(400, self.screen_w - sp(40)), max(sp(560), req_w + sp(24)))
            dlg_h = min(max(400, self.screen_h - sp(40)), max(sp(480), req_h + sp(20)))
            dx = self.origin_x + max(20, (self.screen_w - dlg_w) // 2)
            dy = self.origin_y + max(20, (self.screen_h - dlg_h) // 2)
            win.geometry(f"{dlg_w}x{dlg_h}{int(dx):+d}{int(dy):+d}")

        llm_sec = cfg_data.get("llm") or {}
        asr_sec = cfg_data.get("asr") or {}
        tts_sec = cfg_data.get("tts") or {}

        c_model = make_card("VISION & REALTIME MODEL")
        c_model_body = tk.Frame(c_model, bg="#121B2E", bd=0, highlightthickness=0)
        c_model_body.pack(fill="x", padx=sp(14), pady=(0, sp(10)))

        raw_dialect = str(llm_sec.get("dialect") or "deepseek").strip() or "deepseek"
        http_dialect_val = raw_dialect if raw_dialect not in ("openai_realtime", "gemini_live") else "deepseek"
        dialect_var = tk.StringVar(value=raw_dialect)
        dial_row = tk.Frame(c_model_body, bg="#121B2E", bd=0, highlightthickness=0)
        dial_row.pack(fill="x", pady=(0, sp(2)))
        _realtime_default_urls = {
            "wss://api.openai.com/v1/realtime",
            "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
        }
        _known_default_urls = {"", "http://127.0.0.1:8000/v1"} | _realtime_default_urls
        _known_default_models = {"", "your-vision-model", "gpt-4o-realtime-preview", "gemini-2.0-flash-live-001"}
        url_e: Any = None
        mod_e: Any = None

        def _on_dialect_selected() -> None:
            if url_e is None or mod_e is None:
                return
            sel = dialect_var.get()
            cur_u = url_e.get().strip()
            cur_m = mod_e.get().strip()
            if sel == "openai_realtime":
                if cur_u in _known_default_urls:
                    url_e.delete(0, "end")
                    url_e.insert(0, "wss://api.openai.com/v1/realtime")
                if cur_m in _known_default_models:
                    mod_e.delete(0, "end")
                    mod_e.insert(0, "gpt-4o-realtime-preview")
            elif sel == "gemini_live":
                if cur_u in _known_default_urls:
                    url_e.delete(0, "end")
                    url_e.insert(0, "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent")
                if cur_m in _known_default_models:
                    mod_e.delete(0, "end")
                    mod_e.insert(0, "gemini-2.0-flash-live-001")
            else:
                if cur_u in _realtime_default_urls:
                    url_e.delete(0, "end")
                if cur_m in {"gpt-4o-realtime-preview", "gemini-2.0-flash-live-001"}:
                    mod_e.delete(0, "end")

        for lbl_d, val_d in (("HTTP Vision LLM", http_dialect_val), ("OpenAI Realtime", "openai_realtime"), ("Gemini Live", "gemini_live")):
            make_pill_radio(dial_row, lbl_d, dialect_var, val_d, _on_dialect_selected)

        has_llm_key = bool(cfg_data.get("has_token") or llm_sec.get("has_api_key"))
        url_e = add_field(c_model_body, "Base URL / Realtime WebSocket URL", str(llm_sec.get("base_url") or cfg_data.get("url") or ""))
        row_mk = tk.Frame(c_model_body, bg="#121B2E", bd=0, highlightthickness=0)
        row_mk.pack(fill="x")
        col_mod = tk.Frame(row_mk, bg="#121B2E", bd=0, highlightthickness=0)
        col_mod.pack(side="left", fill="x", expand=True, padx=(0, sp(6)))
        col_key = tk.Frame(row_mk, bg="#121B2E", bd=0, highlightthickness=0)
        col_key.pack(side="left", fill="x", expand=True, padx=(sp(6), 0))
        mod_e = add_field(col_mod, "Model ID", str(llm_sec.get("model") or cfg_data.get("model") or ""))
        key_e = add_field(col_key, "API Key (Saved — enter to replace)" if has_llm_key else "API Key", "", secret=True)

        c_voice = make_card("SPEECH RECOGNITION (ASR) & VOICE OUTPUT (TTS)")
        c_voice_body = tk.Frame(c_voice, bg="#121B2E", bd=0, highlightthickness=0)
        c_voice_body.pack(fill="x", padx=sp(14), pady=(0, sp(10)))

        asr_mode_var = tk.StringVar(value=str(asr_sec.get("mode") or "local"))
        asr_prof_var = tk.StringVar(value=str(asr_sec.get("local_profile") or "sensevoice-small"))
        asr_top_row = tk.Frame(c_voice_body, bg="#121B2E", bd=0, highlightthickness=0)
        asr_top_row.pack(fill="x")
        tk.Label(asr_top_row, text="ASR Mode", fg="#94A3B8", bg="#121B2E", font=("Sans", 8, "bold"), width=11, anchor="w").pack(side="left")

        asr_sub_wrap = tk.Frame(c_voice_body, bg="#121B2E", bd=0, highlightthickness=0)
        asr_sub_wrap.pack(fill="x", pady=(sp(5), 0))

        local_asr_frame = tk.Frame(asr_sub_wrap, bg="#121B2E", bd=0, highlightthickness=0)
        tk.Label(local_asr_frame, text="Local Model", fg="#94A3B8", bg="#121B2E", font=("Sans", 8, "bold"), width=11, anchor="w").pack(side="left")
        for p_lbl, p_id in (
            ("SenseVoice (Bundled)", "sensevoice-small"),
            ("Paraformer-zh (High-Acc)", "paraformer-zh"),
            ("Whisper-Small (99-Lang)", "whisper-small"),
        ):
            make_pill_radio(local_asr_frame, p_lbl, asr_prof_var, p_id, select_bg="#0284C7")

        remote_asr_frame = tk.Frame(asr_sub_wrap, bg="#121B2E", bd=0, highlightthickness=0)
        asr_url_e = add_field(
            remote_asr_frame,
            "Custom ASR Endpoint (/v1/audio/transcriptions)",
            str(asr_sec.get("endpoint") or saved_fallback.get("asr_endpoint") or ""),
        )
        asr_mk_row = tk.Frame(remote_asr_frame, bg="#121B2E", bd=0, highlightthickness=0)
        asr_mk_row.pack(fill="x")
        asr_col_m = tk.Frame(asr_mk_row, bg="#121B2E", bd=0, highlightthickness=0)
        asr_col_m.pack(side="left", fill="x", expand=True, padx=(0, sp(6)))
        asr_col_k = tk.Frame(asr_mk_row, bg="#121B2E", bd=0, highlightthickness=0)
        asr_col_k.pack(side="left", fill="x", expand=True, padx=(sp(6), 0))
        asr_mod_e = add_field(asr_col_m, "ASR Model ID", str(asr_sec.get("model") or saved_fallback.get("asr_model") or ""))
        has_asr_key = bool(cfg_data.get("asr_has_token") or asr_sec.get("has_api_key"))
        asr_key_e = add_field(asr_col_k, "ASR API Key (Saved)" if has_asr_key else "ASR API Key (optional)", "", secret=True)

        def _sync_asr_panel(*, resize: bool = True) -> None:
            if asr_mode_var.get() == "http":
                local_asr_frame.pack_forget()
                remote_asr_frame.pack(fill="x")
            else:
                remote_asr_frame.pack_forget()
                local_asr_frame.pack(fill="x")
            if resize:
                _fit_dialog_geometry()

        make_pill_radio(asr_top_row, "Local On-Device", asr_mode_var, "local", _sync_asr_panel)
        make_pill_radio(asr_top_row, "Custom / Remote API", asr_mode_var, "http", _sync_asr_panel)
        _sync_asr_panel(resize=False)

        tts_var = tk.StringVar(value="1" if tts_sec.get("enabled", self.tts_enabled) else "0")
        tts_mode_var = tk.StringVar(value=str(tts_sec.get("mode") or saved_fallback.get("tts_mode") or "native"))
        tts_row = tk.Frame(c_voice_body, bg="#121B2E", bd=0, highlightthickness=0)
        tts_row.pack(fill="x", pady=(sp(8), 0))
        tk.Label(tts_row, text="Voice Output", fg="#94A3B8", bg="#121B2E", font=("Sans", 8, "bold"), width=11, anchor="w").pack(side="left")

        tts_http_frame = tk.Frame(c_voice_body, bg="#121B2E", bd=0, highlightthickness=0)
        tts_url_e = add_field(
            tts_http_frame,
            "Custom TTS Endpoint (/v1/audio/speech)",
            str(tts_sec.get("endpoint") or saved_fallback.get("tts_endpoint") or ""),
        )
        tts_mv_row = tk.Frame(tts_http_frame, bg="#121B2E", bd=0, highlightthickness=0)
        tts_mv_row.pack(fill="x")
        tts_col_m = tk.Frame(tts_mv_row, bg="#121B2E", bd=0, highlightthickness=0)
        tts_col_m.pack(side="left", fill="x", expand=True, padx=(0, sp(6)))
        tts_col_v = tk.Frame(tts_mv_row, bg="#121B2E", bd=0, highlightthickness=0)
        tts_col_v.pack(side="left", fill="x", expand=True, padx=(sp(6), 0))
        tts_mod_e = add_field(tts_col_m, "TTS Model", str(tts_sec.get("model") or saved_fallback.get("tts_model") or ""))
        tts_voice_e = add_field(tts_col_v, "Voice ID", str(tts_sec.get("voice") or saved_fallback.get("tts_voice") or ""))

        def _sync_tts_panel(*, resize: bool = True) -> None:
            if tts_mode_var.get() == "http":
                tts_http_frame.pack(fill="x", pady=(sp(4), 0))
            else:
                tts_http_frame.pack_forget()
            if resize:
                _fit_dialog_geometry()

        make_pill_radio(tts_row, "♪ Speak Replies ON", tts_var, "1", select_bg="#059669")
        make_pill_radio(tts_row, "Mute", tts_var, "0", select_bg="#334155")
        tk.Label(tts_row, text="  Engine:", fg="#64748B", bg="#121B2E", font=("Sans", 8, "bold")).pack(side="left", padx=(sp(6), sp(4)))
        make_pill_radio(tts_row, "System Native", tts_mode_var, "native", _sync_tts_panel, select_bg="#0284C7")
        make_pill_radio(tts_row, "Custom HTTP", tts_mode_var, "http", _sync_tts_panel, select_bg="#0284C7")
        _sync_tts_panel(resize=False)

        c_disp = make_card("MULTI-MONITOR & CONTROL TARGET")
        c_disp_body = tk.Frame(c_disp, bg="#121B2E", bd=0, highlightthickness=0)
        c_disp_body.pack(fill="x", padx=sp(14), pady=(0, sp(10)))

        disp_var = tk.StringVar(value=str(cfg_data.get("display_target") or self.display_target or "auto"))
        disp_row = tk.Frame(c_disp_body, bg="#121B2E", bd=0, highlightthickness=0)
        disp_row.pack(fill="x")
        tk.Label(disp_row, text="Monitor", fg="#94A3B8", bg="#121B2E", font=("Sans", 8, "bold"), width=11, anchor="w").pack(side="left")
        make_pill_radio(disp_row, "Auto (Follow Cursor)", disp_var, "auto")
        for d_info in list_linux_displays()[:4]:
            d_id = str(d_info["id"])
            make_pill_radio(disp_row, f"Display {d_info['index']} ({d_info['width']}×{d_info['height']})", disp_var, d_id)

        tgt_var = tk.StringVar(value="android" if dev_data.get("configured_target") == "android" else "linux")
        vcur_var = tk.StringVar(value="1" if self.virtual_cursor_enabled else "0")
        tgt_row = tk.Frame(c_disp_body, bg="#121B2E", bd=0, highlightthickness=0)
        tgt_row.pack(fill="x", pady=(sp(7), 0))
        tk.Label(tgt_row, text="Target", fg="#94A3B8", bg="#121B2E", font=("Sans", 8, "bold"), width=11, anchor="w").pack(side="left")
        make_pill_radio(tgt_row, "■ Linux Desktop", tgt_var, "linux")
        make_pill_radio(tgt_row, "◆ Android (ADB)", tgt_var, "android")
        tk.Label(tgt_row, text="  Cursor:", fg="#64748B", bg="#121B2E", font=("Sans", 8, "bold")).pack(side="left", padx=(sp(6), sp(4)))
        make_pill_radio(tgt_row, "↖ AI Cursor ON", vcur_var, "1", select_bg="#0284C7")
        make_pill_radio(tgt_row, "OFF", vcur_var, "0", select_bg="#334155")

        cap_sec = cfg_data.get("capture") if isinstance(cfg_data.get("capture"), dict) else {}
        cap_row = tk.Frame(c_disp_body, bg="#121B2E", bd=0, highlightthickness=0)
        cap_row.pack(fill="x", pady=(sp(4), 0))
        cap_col_e = tk.Frame(cap_row, bg="#121B2E", bd=0, highlightthickness=0)
        cap_col_e.pack(side="left", fill="x", expand=True, padx=(0, sp(6)))
        cap_col_q = tk.Frame(cap_row, bg="#121B2E", bd=0, highlightthickness=0)
        cap_col_q.pack(side="left", fill="x", expand=True, padx=(sp(6), 0))
        cap_edge_e = add_field(
            cap_col_e,
            "Capture Max Edge (640–3840)",
            str(cap_sec.get("max_edge") if cap_sec.get("max_edge") is not None else self.max_edge),
        )
        cap_quality_e = add_field(
            cap_col_q,
            "Capture JPEG Quality (30–95)",
            str(cap_sec.get("jpeg_quality") if cap_sec.get("jpeg_quality") is not None else self.jpeg_quality),
        )

        status_notice_lbl = tk.Label(
            win,
            text="" if backend_reachable else f"⚠ Local runtime is offline ({http_base}). Settings will be saved locally.",
            fg="#FCA5A5",
            bg="#0B1120",
            font=("Sans", 8, "bold"),
            anchor="w",
            justify="left",
            wraplength=sp(520),
        )
        status_notice_lbl.pack(fill="x", padx=sp(18), pady=(sp(4), 0))

        btn_row = tk.Frame(win, bg="#0B1120", bd=0, highlightthickness=0)
        btn_row.pack(fill="x", padx=sp(16), pady=(sp(8), sp(14)))

        def save_all() -> None:
            clean_url = _clean_ascii_field(url_e.get())
            clean_model = _clean_ascii_field(mod_e.get())
            clean_key = _clean_ascii_field(key_e.get())
            clean_asr_url = _clean_ascii_field(asr_url_e.get())
            clean_asr_model = _clean_ascii_field(asr_mod_e.get())
            clean_asr_key = _clean_ascii_field(asr_key_e.get())
            clean_tts_url = _clean_ascii_field(tts_url_e.get())
            clean_tts_model = _clean_ascii_field(tts_mod_e.get())
            clean_tts_voice = (tts_voice_e.get() or "").strip()

            self.virtual_cursor_enabled = vcur_var.get() == "1"
            self.display_target = disp_var.get() or "auto"
            self.executor.display_target = self.display_target
            self.tts_enabled = tts_var.get() == "1"
            self._apply_tts_btn_style()
            if not self.tts_enabled:
                self.tts_player.stop()
            if not self.virtual_cursor_enabled and self._cursor_visible:
                self._cursor_visible = False
                if callable(getattr(self.cursor_win, "withdraw", None)):
                    self.cursor_win.withdraw()
            cap_payload: dict[str, Any] = {}
            edge_txt = str(cap_edge_e.get()).strip()
            quality_txt = str(cap_quality_e.get()).strip()
            try:
                if edge_txt:
                    cap_payload["max_edge"] = int(edge_txt)
                if quality_txt:
                    cap_payload["jpeg_quality"] = int(quality_txt)
            except ValueError:
                status_notice_lbl.configure(text="⚠ Capture values must be integers: max edge 640-3840, JPEG quality 30-95.")
                return

            sel_asr_mode = asr_mode_var.get()
            sel_asr_prof = asr_prof_var.get()
            sel_tts_mode = tts_mode_var.get()

            asr_payload: dict[str, Any] = {"mode": sel_asr_mode, "local_profile": sel_asr_prof}
            if clean_asr_url:
                asr_payload["endpoint"] = clean_asr_url
            if clean_asr_model:
                asr_payload["model"] = clean_asr_model
            if clean_asr_key:
                asr_payload["api_key"] = clean_asr_key

            tts_payload: dict[str, Any] = {"enabled": self.tts_enabled, "mode": sel_tts_mode}
            if clean_tts_url:
                tts_payload["endpoint"] = clean_tts_url
            if clean_tts_model:
                tts_payload["model"] = clean_tts_model
            if clean_tts_voice:
                tts_payload["voice"] = clean_tts_voice

            payload: dict[str, Any] = {
                "dialect": dialect_var.get(),
                "url": clean_url,
                "model": clean_model,
                "virtual_cursor": self.virtual_cursor_enabled,
                "display_target": self.display_target,
                "asr": asr_payload,
                "tts": tts_payload,
            }
            if clean_key:
                payload["token"] = clean_key
            if cap_payload:
                payload["capture"] = cap_payload
            persist_rec: dict[str, Any] = {
                "dialect": dialect_var.get(),
                "url": clean_url,
                "model": clean_model,
                "asr_mode": sel_asr_mode,
                "asr_profile": sel_asr_prof,
                "asr_endpoint": clean_asr_url,
                "asr_model": clean_asr_model,
                "tts_enabled": self.tts_enabled,
                "tts_mode": sel_tts_mode,
                "tts_endpoint": clean_tts_url,
                "tts_model": clean_tts_model,
                "tts_voice": clean_tts_voice,
                "display_target": self.display_target,
                "device_target": tgt_var.get(),
                "virtual_cursor": self.virtual_cursor_enabled,
            }
            if clean_key:
                persist_rec["token"] = clean_key
            if clean_asr_key:
                persist_rec["asr_api_key"] = clean_asr_key
            if "max_edge" in cap_payload:
                persist_rec["capture_max_edge"] = cap_payload["max_edge"]
            if "jpeg_quality" in cap_payload:
                persist_rec["capture_jpeg_quality"] = cap_payload["jpeg_quality"]
            _save_linux_settings(persist_rec)
            ok, err_msg = self._push_settings_to_backend(payload, tgt_var.get())
            if ok:
                self._sync_runtime_config_from_backend()
                if sel_asr_mode == "local" and sel_asr_prof != "sensevoice-small":
                    def _trigger_asr_download() -> None:
                        try:
                            req_sel = urllib.request.Request(
                                f"{http_base}/v1/asr/models/select",
                                data=json.dumps({"profile": sel_asr_prof, "download_async": True}).encode("utf-8"),
                                headers={"Content-Type": "application/json"},
                                method="POST",
                            )
                            _NO_PROXY_OPENER.open(req_sel, timeout=2.5).read()
                        except Exception:
                            pass

                    threading.Thread(target=_trigger_asr_download, daemon=True).start()
                win.destroy()
            else:
                status_notice_lbl.configure(text=f"⚠ {err_msg}")

        tk.Button(
            btn_row,
            text="Open Web Mirror",
            command=lambda: webbrowser.open(f"{http_base}/console"),
            bg="#182238",
            fg="#CBD5E1",
            activebackground="#263554",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=("Sans", 8, "bold"),
            padx=sp(12),
            pady=sp(6),
        ).pack(side="left")
        tk.Button(
            btn_row,
            text="Save & Apply",
            command=save_all,
            bg="#4F46E5",
            fg="#FFFFFF",
            activebackground="#6366F1",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=("Sans", 9, "bold"),
            padx=sp(16),
            pady=sp(6),
        ).pack(side="right")
        tk.Button(
            btn_row,
            text="Close",
            command=win.destroy,
            bg="#182238",
            fg="#CBD5E1",
            activebackground="#263554",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=("Sans", 8, "bold"),
            padx=sp(12),
            pady=sp(6),
        ).pack(side="right", padx=(0, sp(8)))

        _fit_dialog_geometry()
        if callable(getattr(win, "lift", None)):
            win.lift()

    def _ui_tick(self) -> None:
        now = time.monotonic()
        while True:
            try:
                kind, payload = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                self._apply_status_badge(str(payload))
            elif kind == "live_state":
                if isinstance(payload, dict):
                    self._apply_live_state(bool(payload.get("on", False)), status_hint=payload.get("status_hint"))
                else:
                    self._apply_live_state(bool(payload), status_hint="Listening" if payload else "Paused")
            elif kind == "say":
                self._show_caption(str(payload), 7000)
            elif kind == "ink":
                shape = str(payload.get("shape", "")).lower()
                if shape == "clear":
                    self._hide_caption()
                elif shape in ("caption", "label"):
                    txt = str((payload.get("params") or {}).get("text", "")).strip()
                    if txt:
                        self._show_caption(txt, int(payload.get("ttl_ms") or 7000))
            elif kind == "cursor":
                self._move_virtual_cursor(int(payload[0]), int(payload[1]), str(payload[2]))
            elif kind == "display_bounds":
                if payload and len(payload) == 4:
                    self.origin_x, self.origin_y, self.screen_w, self.screen_h = (
                        int(payload[0]),
                        int(payload[1]),
                        max(1, int(payload[2])),
                        max(1, int(payload[3])),
                    )
            elif kind == "tts_enabled":
                self.tts_enabled = bool(payload)
                self._apply_tts_btn_style()

        if self._caption_expiry > 0 and now >= self._caption_expiry:
            self._hide_caption()

        if self._cursor_visible:
            if now >= self._cursor_expiry:
                self._cursor_visible = False
                if callable(getattr(self.cursor_win, "withdraw", None)):
                    self.cursor_win.withdraw()
            else:
                self._render_virtual_cursor_step()

        if not self.stop_flag.is_set():
            self._tick_after_id = self.root.after(35, self._ui_tick)

    def _hydrate_saved_settings_to_backend(self) -> None:
        saved = _load_saved_linux_settings()
        if not saved:
            return
        http_base = self._http_base()
        cfg_payload: dict[str, Any] = {}
        if saved.get("dialect"):
            cfg_payload["dialect"] = str(saved["dialect"])
        if saved.get("url"):
            cfg_payload["url"] = _clean_ascii_field(str(saved["url"]))
        if saved.get("model"):
            cfg_payload["model"] = _clean_ascii_field(str(saved["model"]))
        if saved.get("token"):
            cfg_payload["token"] = _clean_ascii_field(str(saved["token"]))
        if "virtual_cursor" in saved:
            cfg_payload["virtual_cursor"] = bool(saved["virtual_cursor"])
        if saved.get("display_target"):
            cfg_payload["display_target"] = str(saved["display_target"])
            self.display_target = str(saved["display_target"])
            self.executor.display_target = self.display_target
        tts_sec_h: dict[str, Any] = {}
        if "tts_enabled" in saved:
            tts_sec_h["enabled"] = bool(saved["tts_enabled"])
            self.tts_enabled = bool(saved["tts_enabled"])
            self.ui_queue.put(("tts_enabled", self.tts_enabled))
        if saved.get("tts_mode"):
            tts_sec_h["mode"] = str(saved["tts_mode"])
        if saved.get("tts_endpoint"):
            tts_sec_h["endpoint"] = _clean_ascii_field(str(saved["tts_endpoint"]))
        if saved.get("tts_model"):
            tts_sec_h["model"] = _clean_ascii_field(str(saved["tts_model"]))
        if saved.get("tts_voice"):
            tts_sec_h["voice"] = str(saved["tts_voice"]).strip()
        if tts_sec_h:
            cfg_payload["tts"] = tts_sec_h
        asr_sec: dict[str, Any] = {}
        if saved.get("asr_mode"):
            asr_sec["mode"] = str(saved["asr_mode"])
        if saved.get("asr_profile"):
            asr_sec["local_profile"] = str(saved["asr_profile"])
        if saved.get("asr_endpoint"):
            asr_sec["endpoint"] = _clean_ascii_field(str(saved["asr_endpoint"]))
        if saved.get("asr_model"):
            asr_sec["model"] = _clean_ascii_field(str(saved["asr_model"]))
        if saved.get("asr_api_key"):
            asr_sec["api_key"] = _clean_ascii_field(str(saved["asr_api_key"]))
        if asr_sec:
            cfg_payload["asr"] = asr_sec
        cap_sec: dict[str, Any] = {}
        if saved.get("capture_max_edge") is not None:
            cap_sec["max_edge"] = saved["capture_max_edge"]
        if saved.get("capture_jpeg_quality") is not None:
            cap_sec["jpeg_quality"] = saved["capture_jpeg_quality"]
        if cap_sec:
            cfg_payload["capture"] = cap_sec
        try:
            if cfg_payload:
                req1 = urllib.request.Request(
                    f"{http_base}/v1/config",
                    data=json.dumps(cfg_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                _NO_PROXY_OPENER.open(req1, timeout=3.0).read()
            if saved.get("device_target"):
                req2 = urllib.request.Request(
                    f"{http_base}/v1/device",
                    data=json.dumps({"device_target": str(saved["device_target"])}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                _NO_PROXY_OPENER.open(req2, timeout=3.0).read()
        except Exception:
            pass

    def _sync_runtime_config_from_backend(self) -> None:
        """Apply `/v1/config` runtime settings (`virtual_cursor`, `capture.max_edge` / `capture.jpeg_quality`)."""
        http_base = self._http_base()
        try:
            with _NO_PROXY_OPENER.open(f"{http_base}/v1/config", timeout=2.0) as r:
                cfg = json.loads(r.read())
        except Exception as exc:
            print(f"[LINUX-CONFIG] config sync skipped: {exc}", flush=True)
            return
        if not isinstance(cfg, dict):
            return
        if isinstance(cfg.get("virtual_cursor"), bool):
            self.virtual_cursor_enabled = bool(cfg["virtual_cursor"])
        cap = cfg.get("capture")
        if not isinstance(cap, dict):
            return
        try:
            if cap.get("max_edge") is not None:
                self.max_edge = max(640, min(3840, int(cap["max_edge"])))
        except (TypeError, ValueError):
            pass
        try:
            if cap.get("jpeg_quality") is not None:
                self.jpeg_quality = max(30, min(95, int(cap["jpeg_quality"])))
        except (TypeError, ValueError):
            pass

    async def _network_main(self) -> None:
        import websockets

        _ensure_loopback_no_proxy()
        self.net_loop = asyncio.get_running_loop()
        self.out_queue = asyncio.Queue()
        self._live_state_event = asyncio.Event()
        seq = 0
        t0 = time.monotonic()

        while not self.stop_flag.is_set():
            try:
                await asyncio.to_thread(self._hydrate_saved_settings_to_backend)
                await asyncio.to_thread(self._sync_runtime_config_from_backend)
                async with websockets.connect(self.ws_url, max_size=24 * 1024 * 1024) as ws:
                    self.ui_queue.put(("status", "Listening" if self.live_on else "Paused"))
                    await ws.send(
                        json.dumps(
                            {
                                "type": "session.create",
                                "id": "linux_init",
                                "ts": 0.0,
                                "data": {
                                    "client": "MiniSkydive-Linux/0.1",
                                    "mode": "drive",
                                    "modes": ["drive", "dry-run"],
                                    "drive_consent": True,
                                    "live": bool(self.live_on),
                                    "capabilities": ["fresh_frame", "virtual_cursor", "tts"],
                                    "displays": [
                                        {
                                            "id": 1,
                                            "width_pt": self.screen_w,
                                            "height_pt": self.screen_h,
                                            "scale": 1.0,
                                            "origin": [self.origin_x, self.origin_y],
                                        }
                                    ],
                                },
                            }
                        )
                    )
                    if self.live_on:
                        await ws.send(json.dumps({"type": "live.start", "id": "linux_live", "ts": 0.0, "data": {}}))
                    else:
                        await ws.send(json.dumps({"type": "live.stop", "id": "linux_live_stop", "ts": 0.0, "data": {}}))

                    latest_sent_frame: dict[str, ScreenFrame | None] = {"frame": None}

                    async def _upload_fresh_baseline() -> None:
                        nonlocal seq
                        try:
                            frame = await asyncio.to_thread(
                                capture_linux_screen,
                                max_edge=self.max_edge,
                                jpeg_quality=self.jpeg_quality,
                                seq=seq + 1,
                                display_target=self.display_target,
                            )
                        except Exception:
                            return
                        if frame.display_bounds is not None:
                            self.ui_queue.put(("display_bounds", frame.display_bounds))
                        seq += 1
                        latest_sent_frame["frame"] = frame
                        await ws.send(MEDIA_HEADER.pack(1, time.monotonic() - t0, seq) + frame.jpeg_bytes)
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "media.frame.meta",
                                    "data": {
                                        "seq": seq,
                                        "display": int(frame.display_id) if str(frame.display_id or "").isdigit() else 1,
                                        "display_bounds": list(frame.display_bounds) if frame.display_bounds else [self.origin_x, self.origin_y, self.screen_w, self.screen_h],
                                        "width": frame.width,
                                        "height": frame.height,
                                        "change_ratio": 0.0,
                                    },
                                }
                            )
                        )

                    async def sender_loop() -> None:
                        assert self.out_queue is not None
                        while not self.stop_flag.is_set():
                            kind, payload = await self.out_queue.get()
                            if kind == "json":
                                if isinstance(payload, dict) and payload.get("type") == "input.text.append":
                                    await _upload_fresh_baseline()
                                await ws.send(json.dumps(payload))
                            elif kind == "bytes":
                                await ws.send(payload)

                    async def screen_loop() -> None:
                        nonlocal seq
                        prev_gray: np.ndarray | None = None
                        last_emit = 0.0
                        while not self.stop_flag.is_set():
                            if not self.live_on and latest_sent_frame["frame"] is not None:
                                prev_gray = None
                                assert self._live_state_event is not None
                                self._live_state_event.clear()
                                if not self.live_on and not self.stop_flag.is_set():
                                    try:
                                        await asyncio.wait_for(self._live_state_event.wait(), timeout=0.5)
                                    except TimeoutError:
                                        pass
                                continue
                            await asyncio.sleep(0.26)
                            try:
                                frame = await asyncio.to_thread(
                                    capture_linux_screen,
                                    max_edge=self.max_edge,
                                    jpeg_quality=self.jpeg_quality,
                                    seq=seq + 1,
                                    display_target=self.display_target,
                                )
                            except Exception:
                                continue
                            if frame.display_bounds is not None:
                                self.ui_queue.put(("display_bounds", frame.display_bounds))
                            with Image.open(io.BytesIO(frame.jpeg_bytes)) as im:
                                gray = np.asarray(im.convert("L").resize((64, 36)), dtype=np.int16)
                            now = time.monotonic()
                            if not self.live_on:
                                ratio = 0.0
                            else:
                                ratio = _compute_masked_screen_diff(prev_gray, gray)
                                if prev_gray is not None and ratio < 0.005 and (now - last_emit) < 2.0:
                                    continue
                            prev_gray = gray
                            last_emit = now
                            seq += 1
                            latest_sent_frame["frame"] = frame
                            await ws.send(MEDIA_HEADER.pack(1, now - t0, seq) + frame.jpeg_bytes)
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "media.frame.meta",
                                        "data": {
                                            "seq": seq,
                                            "display": int(frame.display_id) if str(frame.display_id or "").isdigit() else 1,
                                            "display_bounds": list(frame.display_bounds) if frame.display_bounds else [self.origin_x, self.origin_y, self.screen_w, self.screen_h],
                                            "width": frame.width,
                                            "height": frame.height,
                                            "change_ratio": round(ratio, 4),
                                        },
                                    }
                                )
                            )

                    async def mic_loop() -> None:
                        try:
                            import sounddevice as sd
                        except ImportError:
                            return
                        loop = asyncio.get_running_loop()
                        aud_seq = 0
                        candidate_rates: list[int] = [24000]
                        try:
                            dev_info = sd.query_devices(kind="input")
                            if isinstance(dev_info, dict) and dev_info.get("default_samplerate"):
                                dr = int(round(float(dev_info["default_samplerate"])))
                                if dr > 0 and dr not in candidate_rates:
                                    candidate_rates.append(dr)
                        except Exception:
                            pass
                        for r_fb in (48000, 44100, 16000):
                            if r_fb not in candidate_rates:
                                candidate_rates.append(r_fb)

                        warned = False
                        while not self.stop_flag.is_set():
                            if not self.live_on:
                                assert self._live_state_event is not None
                                self._live_state_event.clear()
                                if not self.live_on and not self.stop_flag.is_set():
                                    try:
                                        await asyncio.wait_for(self._live_state_event.wait(), timeout=0.5)
                                    except TimeoutError:
                                        pass
                                continue

                            audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=48)

                            def cb(indata: Any, _frames: int, _time_info: Any, _status: Any) -> None:
                                if self.live_on and not self.stop_flag.is_set():
                                    try:
                                        loop.call_soon_threadsafe(audio_q.put_nowait, bytes(indata))
                                    except Exception:
                                        pass

                            opened_rate: int | None = None
                            last_exc: Exception | None = None
                            for rate_try in candidate_rates:
                                if not self.live_on or self.stop_flag.is_set():
                                    break
                                try:
                                    blk = max(256, int(round(rate_try * 0.04)))
                                    with sd.RawInputStream(samplerate=rate_try, blocksize=blk, channels=1, dtype="int16", callback=cb):
                                        opened_rate = rate_try
                                        warned = False
                                        while self.live_on and not self.stop_flag.is_set():
                                            try:
                                                pcm = await asyncio.wait_for(audio_q.get(), timeout=0.12)
                                            except TimeoutError:
                                                continue
                                            if not self.live_on:
                                                break
                                            if opened_rate != 24000:
                                                pcm = resample_pcm16(pcm, opened_rate, 24000)
                                            aud_seq += 1
                                            await ws.send(MEDIA_HEADER.pack(2, time.monotonic() - t0, aud_seq) + pcm)
                                    break
                                except asyncio.CancelledError:
                                    raise
                                except Exception as exc:
                                    last_exc = exc
                            if opened_rate is None and self.live_on and not self.stop_flag.is_set():
                                if not warned:
                                    warned = True
                                    print(f"[LINUX-AUDIO] Microphone stream unavailable: {last_exc}", flush=True)
                                await asyncio.sleep(2.0)

                    tasks = [
                        asyncio.create_task(sender_loop()),
                        asyncio.create_task(screen_loop()),
                        asyncio.create_task(mic_loop()),
                    ]
                    try:
                        async for raw in ws:
                            if not isinstance(raw, str):
                                continue
                            msg = json.loads(raw)
                            etype = msg.get("type", "")
                            d = msg.get("data") or {}
                            if etype == "session.created":
                                self.session_id = str(d.get("session") or "")
                            elif etype == "live.state":
                                on_val = bool(d.get("on", False))
                                self.live_on = on_val
                                if self._live_state_event is not None:
                                    self._live_state_event.set()
                                self.ui_queue.put(("live_state", {"on": on_val, "status_hint": "Listening" if on_val else "Paused"}))
                            elif etype == "computer.label.updated":
                                lbl = d.get("detail") or d.get("label") or ("Listening" if self.live_on else "Paused")
                                if not self.live_on and str(lbl).lower() in ("idle", "listening"):
                                    lbl = "Paused"
                                self.ui_queue.put(("status", lbl))
                            elif etype == "live.activity":
                                if d.get("active"):
                                    self.ui_queue.put(("status", "Hearing"))
                            elif etype == "live.transcript":
                                t_txt = str(d.get("text") or "").strip()
                                if t_txt:
                                    self.ui_queue.put(("say", f"🎙 {t_txt}"))
                            elif etype == "ink.draw":
                                self.ui_queue.put(("ink", d))
                            elif etype == "say":
                                self.ui_queue.put(("say", d.get("text", "")))
                            elif etype == "tts.speak":
                                mode_t = str(d.get("mode") or "native")
                                txt_t = str(d.get("text") or "").strip()
                                rate_t = float(d.get("rate") or 1.0)
                                voice_t = str(d.get("voice") or "")
                                b64_t = str(d.get("audio_base64") or "")
                                mime_t = str(d.get("mime_type") or "audio/wav")

                                def _notify_tts_done() -> None:
                                    self._post_net("json", {"type": "tts.state", "data": {"speaking": False}})

                                started_tts = False
                                if mode_t == "http" and b64_t:
                                    import base64 as _b64

                                    started_tts = self.tts_player.play_audio_bytes(_b64.b64decode(b64_t), mime_type=mime_t, on_done=_notify_tts_done)
                                elif txt_t:
                                    started_tts = self.tts_player.speak_native(txt_t, rate=rate_t, voice=voice_t, on_done=_notify_tts_done)
                                if started_tts:
                                    self._post_net("json", {"type": "tts.state", "data": {"speaking": True}})
                            elif etype == "tts.stop":
                                self.tts_player.stop()
                                self._post_net("json", {"type": "tts.state", "data": {"speaking": False}})
                            elif etype == "display.target.updated":
                                dt_val = str(d.get("display_target") or "auto").strip() or "auto"
                                self.display_target = dt_val
                                self.executor.display_target = dt_val
                                latest_sent_frame["frame"] = None
                                if self._live_state_event is not None:
                                    self._live_state_event.set()
                            elif etype == "cursor.move":
                                nx_val = d.get("nx")
                                ny_val = d.get("ny")
                                if isinstance(nx_val, (int, float)) and isinstance(ny_val, (int, float)):
                                    cx = int(float(nx_val) * self.screen_w)
                                    cy = int(float(ny_val) * self.screen_h)
                                    self.ui_queue.put(("cursor", (cx, cy, str(d.get("verb") or "move"))))
                            elif etype == "error":
                                err_msg = str(d.get("message") or "").strip()
                                if err_msg:
                                    self.ui_queue.put(("say", err_msg[:180]))
                            elif etype == "media.frame.request":
                                req_id = d.get("request_id", "")
                                try:
                                    seq += 1
                                    fresh = await asyncio.to_thread(
                                        capture_linux_screen,
                                        max_edge=self.max_edge,
                                        jpeg_quality=self.jpeg_quality,
                                        seq=seq,
                                        display_target=self.display_target,
                                    )
                                    if fresh.display_bounds is not None:
                                        self.ui_queue.put(("display_bounds", fresh.display_bounds))
                                    latest_sent_frame["frame"] = fresh
                                    await ws.send(MEDIA_HEADER.pack(1, time.monotonic() - t0, seq) + fresh.jpeg_bytes)
                                    await ws.send(
                                        json.dumps(
                                            {
                                                "type": "media.frame.result",
                                                "data": {
                                                    "request_id": req_id,
                                                    "ok": True,
                                                    "seq": seq,
                                                    "display_bounds": list(fresh.display_bounds) if fresh.display_bounds else None,
                                                },
                                            }
                                        )
                                    )
                                except Exception:
                                    await ws.send(
                                        json.dumps({"type": "media.frame.result", "data": {"request_id": req_id, "ok": False}})
                                    )
                            elif etype == "computer.commands":
                                results = []
                                for item in d.get("cmds") or []:
                                    cid = item.get("cmd_id", "")
                                    line = str(item.get("line", ""))
                                    wire_norm = line.strip()
                                    if wire_norm.startswith("double "):
                                        wire_norm = "double_click " + wire_norm[7:]
                                    elif wire_norm.startswith("click ") and wire_norm.endswith(" right"):
                                        wire_norm = "right_click " + wire_norm[6:-6].strip()
                                    parsed = parse_action_line(wire_norm)
                                    ok, err = True, None
                                    t_exec0 = time.perf_counter()
                                    if parsed is not None:
                                        tgt = item.get("target")
                                        f_ref = latest_sent_frame["frame"]
                                        if tgt and f_ref and f_ref.width > 0:
                                            rx = int(float(tgt.get("x", 0)) / f_ref.width * self.screen_w)
                                            ry = int(float(tgt.get("y", 0)) / f_ref.height * self.screen_h)
                                            self.ui_queue.put(("cursor", (rx, ry, parsed.verb)))
                                        res = await self.executor.execute(parsed, latest_sent_frame["frame"])
                                        ok, err = res.ok, res.error
                                    exec_ms = round((time.perf_counter() - t_exec0) * 1000.0, 1)
                                    results.append({"cmd_id": cid, "ok": ok, "error": err, "exec_ms": exec_ms, "at": time.time()})
                                await ws.send(json.dumps({"type": "computer.command.results", "data": {"results": results}}))
                    finally:
                        for t in tasks:
                            t.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
            except Exception:
                self.ui_queue.put(("status", "Offline"))
                await asyncio.sleep(1.5)

    def run(self) -> None:
        net_thread = threading.Thread(target=lambda: asyncio.run(self._network_main()), daemon=True)
        net_thread.start()
        self._tick_after_id = self.root.after(35, self._ui_tick)
        self.root.mainloop()
        self.stop_flag.set()


class _HeadlessLinuxTkStub:
    """Minimal UI stub when `python3-tk` is absent on headless Linux servers (falls back to Web Console)."""

    class _Widget:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self._text = str(_kw.get("text", ""))
            self.config_kwargs: dict[str, Any] = dict(_kw)

        def pack(self, *_a: Any, **_kw: Any) -> None: pass
        def pack_forget(self) -> None: pass
        def bind(self, *_a: Any, **_kw: Any) -> None: pass
        def configure(self, **_kw: Any) -> None:
            self.config_kwargs.update(_kw)
            if "text" in _kw:
                self._text = str(_kw["text"])
        def title(self, *_a: Any) -> None: pass
        def overrideredirect(self, *_a: Any) -> None: pass
        def attributes(self, *_a: Any) -> None: pass
        def geometry(self, g: str = "") -> None:
            self.config_kwargs["geometry"] = g
        def update_idletasks(self) -> None: pass
        def withdraw(self) -> None:
            self.config_kwargs["visible"] = False
        def deiconify(self) -> None:
            self.config_kwargs["visible"] = True
        def winfo_id(self) -> int: return 0
        def winfo_x(self) -> int: return 0
        def winfo_y(self) -> int: return 0
        def insert(self, *_a: Any) -> None:
            if len(_a) >= 2:
                self._text = str(_a[1])
        def get(self) -> str: return self._text
        def delete(self, *_a: Any) -> None: self._text = ""
        def destroy(self) -> None: pass

    class StringVar:
        def __init__(self, value: str = "") -> None: self._v = value
        def get(self) -> str: return self._v
        def set(self, v: str) -> None: self._v = v

    class Tk(_Widget):
        def __init__(self) -> None:
            super().__init__()
            self._stopped = False

        def after(self, ms: int, fn: Any) -> None:
            if not self._stopped:
                t = threading.Timer(ms / 1000.0, fn)
                t.daemon = True
                t.start()

        def mainloop(self) -> None:
            while not self._stopped:
                time.sleep(0.2)

        def destroy(self) -> None:
            self._stopped = True

    Toplevel = Frame = Label = Entry = Button = Radiobutton = Canvas = _Widget


def _load_tk_or_fallback(http_console_url: str) -> Any:
    try:
        import tkinter as tk

        return tk, False
    except Exception as exc:
        print(f"[LINUX-UI] tkinter unavailable ({exc}); opening Web Console at {http_console_url}", flush=True)
        try:
            webbrowser.open(http_console_url)
        except Exception:
            pass
        return _HeadlessLinuxTkStub, True


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    ap = argparse.ArgumentParser(description="MiniSkydive Native Linux Companion")
    ap.add_argument("--url", default="ws://127.0.0.1:8790/v1/session")
    ap.add_argument("--max-edge", type=int, default=1280)
    ap.add_argument("--owns-backend", action="store_true")
    ap.add_argument("--no-virtual-cursor", action="store_true")
    args = ap.parse_args()
    http_console = args.url.replace("wss://", "https://").replace("ws://", "http://").split("/v1/")[0] + "/console"
    tk_mod, _ = _load_tk_or_fallback(http_console)
    MiniSkydiveLinuxClient(
        args.url,
        max_edge=args.max_edge,
        tk_module=tk_mod,
        owns_backend=bool(args.owns_backend),
        virtual_cursor=not bool(args.no_virtual_cursor),
    ).run()


if __name__ == "__main__":
    main()
