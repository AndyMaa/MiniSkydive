# Contributing to MiniSkydive / 贡献指南

Thank you for your interest in contributing to **MiniSkydive**! / 感谢你参与 **MiniSkydive** 开源共建！

---

## 1. Branch & Scope Guidelines / 分支与改动范围

- **Target Branch / 目标分支**: Open all Pull Requests against `main`. Keep each PR focused on **one clear issue or feature**.
- **Core Algorithm Protection / 核心算法保护**: Changes touching core reasoning, memory, parsing, or LLM orchestration (`src/skydive_agent/agent/`, `src/skydive_agent/context/`, `src/skydive_agent/actions/parser.py`, `src/skydive_agent/llm/`) are automatically flagged by CI and require maintainer discussion + live regression testing before merge.
- **Platform Scope / 平台说明**: Currently **macOS** provides the flagship native experience; **Windows, Linux, and Android** are preview builds. Please note in your PR whether a cross-platform change affects other platforms.
- **Zero Secrets / 严禁密钥泄漏**: Never commit `.env.local`, API keys, tokens, or personal localhost endpoints.

---

## 2. Local Development & Verification / 本地开发与验证

Requirements: Python `>= 3.11`, plus optional platform toolchains (Xcode / SwiftPM on macOS, Go `1.24+` for Windows/Linux launchers, JDK 17 + Android SDK for Android).

```bash
# Python core & cross-platform tests (zero external LLM API calls)
.venv/bin/pytest -q

# macOS native Swift app (on macOS)
cd app && swift build && swift test

# Windows Go launcher tests
cd windows/launcher && go test -v ./...

# Android Kotlin unit tests
cd android && gradle :app:compileDebugKotlin :app:testDebugUnitTest --no-daemon

# SkyDive-Arena 13-game offline smoke test
python skydive-arena/build.py && python skydive-arena/check.py skydive-arena/index.html SkyDive-Arena.html
```

---

## 3. Issue & PR Conventions / Issue 与 PR 规范

- **Before large changes / 大改动先沟通**: Open or comment on an existing Issue before implementing large architectural changes to avoid duplicate work.
- **PR Title / PR 标题**: Concise conventional format, e.g. `fix(windows): ...`, `feat(macos): ...`, `docs(readme): ...`.
- **Issue Linking / 关联 Issue**: Reference related issues on their own line in the PR description (`Fixes #123` or `Refs #123`).
- **CI Checks / 自动检查**: Every PR targeting `main` automatically runs our 5-platform GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) covering Linux (Xvfb), Windows, macOS, Android, and SkyDive-Arena.
