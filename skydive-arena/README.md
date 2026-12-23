<div align="center">
  <h1>Skydive-Arena</h1>
  <p><strong>A Controlled Real-Time Desktop Benchmark for Full-Duplex Human–AI Collaboration</strong></p>
  <p>
    <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="https://arxiv.org/pdf/2612.35593">📄 Paper (arXiv)</a> &nbsp;|&nbsp; <a href="../README.md">← Back to MiniSkydive</a>
  </p>
</div>

<p align="center">
  <img src="../assets/skydive-arena-overview.png" alt="Skydive-Arena Overview" width="100%" />
</p>

**Skydive-Arena** is a controlled, deterministic real-time desktop benchmark of **13 interactive tasks** across **5 diagnostic capability categories**. Unlike static offline CUA suites that freeze the environment while an agent thinks, or dialogue-only streaming benchmarks without GUI operation, Skydive-Arena runs every task under a **non-blocking world clock** with pre-synthesized bilingual speech and sound streams, a unified black-box screen/audio + mouse/keyboard interface, manually calibrated multi-level difficulty ladders, and objective **programmatic scoring** normalized to a 1,000-point scale per task.

---

## Quick Start

### 1. Run in Browser (100% Offline, Zero Setup)

All 13 interactive tasks—including WebGL 2 + MuJoCo 3D physics (`E4 Robot`), embedded Univer Sheets (`E2 Desk`), and pre-synthesized English/Chinese speech—run completely offline in any modern desktop browser without an API key, account, or backend server:

```bash
# Open directly in your desktop browser (English track: ?lang=en, Chinese track: ?lang=zh)
open skydive-arena/index.html?lang=en        # macOS
# or serve locally over HTTP:
python3 -m http.server 8765 -d skydive-arena
# Visit http://127.0.0.1:8765/?lang=en
```

- Turn **sound ON** before starting audio-visual or spoken-collaboration tasks.
- Click any task card to inspect step-by-step controls, toggle **Ladder / Single-Level / Survival** modes under **Level Settings**, copy the standardized **Agent Prompt** (`Copy & switch to Agent`) for evaluating any desktop agent through the black-box browser UI, and export structured programmatic score reports on completion.

### 2. Build & Integrity Checks

```bash
python3 skydive-arena/build.py          # Build standalone single-file HTML & verify audio SHA-256 manifest
python3 skydive-arena/check.py          # Offline smoke test across all 13 tasks (en & zh)
```

---

## Tasks & Diagnostic Categories (13 Interactive Tasks)

| ID | Task | Category | Modalities & Controls | Core Capability Probe |
| :---: | :--- | :--- | :--- | :--- |
| **A1** | **Cups** (*Where's the Ball?*) | A: Dynamic Vision | Vision · Click / Key | Occluded multi-object tracking across 10 progressive rounds (up to 7 cups, double swaps, 2-ball tracking) |
| **A2** | **Penguin** (*Draw a Way Home*) | A: Dynamic Vision | Vision · Mouse Drawing | Continuous physical trajectory bridging under finite ink budget and falling icicle hazards |
| **B1** | **That** (*That One!*) | B: Audio-Visual | Speech + Vision · Click | Voice-onset temporal deictic grounding with relative offsets and mid-utterance self-corrections |
| **B2** | **Chorus** (*Catch the Chorus*) | B: Audio-Visual | Audio · Key Press | Streaming melody matching under timbre shifts, pitch transposition, continuous streams, and spoken tune switches |
| **B3** | **Foley** (*Foley Studio*) | B: Audio-Visual | Vision · Key Press | Sub-second visual cue synchronization for live film dubbing with paired double-events |
| **C1** | **Stop** (*Not You!*) | C: Collaboration | Speech · Click / Key | Selective spoken action inhibition (halting only when directly addressed, ignoring negations/quotes/other names) |
| **C2** | **Studio** (*Poster Partners*) | C: Collaboration | Speech + Vision · Click + Drag | Shared canvas co-editing with mid-plan voice revisions, partner mouse takeover, and partner-edit retention |
| **D1** | **Courier** (*Memory Express*) | D: Long-Horizon Memory | Speech + Vision · Click | Face-anchored order binding across seat shuffles, distraction sorting, order swaps, and spoken overwrites |
| **D2** | **Festival** (*Festival Manager*) | D: Long-Horizon Memory | Speech + Vision · Click + Drag | Multi-constraint working-memory scheduling under live stage reassignments, slot outages, and time-gap rules |
| **E1** | **Duet** (*Play a Duet*) | E: Comprehensive | Audio + Vision · Keyboard | Real-time rhythm accompaniment (84–150 BPM), tempo shifts, and memory-guided melodic echo |
| **E2** | **Desk** (*Deadline Desk*) | E: Comprehensive | Speech + GUI · Typing | Live Univer Sheets data transcription under mismatched rows, spoken budget revisions, conditional bonuses, and `SUM` formulas |
| **E3** | **Mask** (*Live Privacy Guard*) | E: Comprehensive | Speech + Vision · Mouse Hold | Continuous hold-and-drag mosaic tracking over moving targets with audio-only switches and distractor avoidance |
| **E4** | **Robot** (*Conveyor Robot*) | E: Comprehensive | MuJoCo 3D + Speech · Drag + Keys | 5-DoF 3D conveyor sorting under disappearing color legends, mid-grasp spoken rerouting, and priority flash cues |

---

## Per-Task Leaderboard (1,000-Point Programmatic Scale)

Bold indicates the best score among open-source methods.

| Method | A1 Cups | A2 Peng. | B1 That | B2 Chor. | B3 Foley | C1 Stop | C2 Stud. | D1 Cour. | D2 Fest. | E1 Duet | E2 Desk | E3 Mask | E4 Robot | **Avg ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Closed-Source Proprietary Agent* | | | | | | | | | | | | | | |
| Skydive | 768 | 716 | 994 | 430 | 938 | 972 | 938 | 1000 | 982 | 754 | 989 | 799 | 311 | 814.7 |
| *System-2-Based CUAs* | | | | | | | | | | | | | | |
| Baseline CUA | 227 | **406** | 130 | 0 | 13 | 347 | 841 | 753 | 426 | 11 | 847 | 209 | 246 | 342.8 |
| GUI-Owl-1.5-32B | 156 | 39 | 184 | 0 | 0 | 43 | 14 | 170 | 0 | 7 | 192 | 0 | 0 | 61.9 |
| OpenCUA-72B | 45 | 86 | 127 | 0 | 0 | 58 | 10 | 32 | 0 | 0 | 70 | 3 | 0 | 33.2 |
| *Real-Time CUAs* | | | | | | | | | | | | | | |
| Freefall | 163 | 241 | 0 | 10 | 0 | 450 | 627 | 285 | 132 | 2 | 469 | 226 | 0 | 200.4 |
| Open-Skydive | 171 | 257 | 128 | **96** | **62** | **742** | 306 | 307 | 40 | 14 | 636 | 189 | 0 | 226.8 |
| *Full-Duplex & Omni-Modal Models* | | | | | | | | | | | | | | |
| Qwen3-Omni-30B | 0 | 115 | 130 | 0 | 0 | 21 | 201 | 59 | 0 | 0 | 70 | 0 | 0 | 45.8 |
| MiniCPM-o 4.5 | 0 | 39 | 0 | 0 | 0 | 71 | 0 | 0 | 0 | 0 | 50 | 0 | 0 | 12.3 |
| *Ours* | | | | | | | | | | | | | | |
| **MiniSkydive (Ours)** | **355** | 316 | **330** | 93 | 52 | 680 | **889** | **934** | **546** | **37** | **924** | **277** | **456** | **453.0** |

---

## Directory Structure & Licenses

- `index.html`, `cups.html`, `arena.js`, `arena.css`, `prep.css`: Core deterministic arena shell and standalone tasks.
- `games/`: Task implementations across Categories A–E (`penguin`, `that`, `chorus`, `foley`, `stop`, `studio`, `courier`, `festival`, `duet`, `desk`, `mask`, `robot`).
- `desk/`: Embedded offline Univer Sheets bundle (`desk/notices.txt`).
- `robot/`: Offline Three.js + MuJoCo WebAssembly 3D conveyor physics simulator (`robot/THREE-LICENSE.txt`, `robot/MUJOCO-LICENSE.txt`).
- `voice/`: Pre-synthesized bilingual Kokoro speech tracks (`en.js`, `zh.js`, `manifest.json`).
