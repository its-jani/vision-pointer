# Vision Pointer — Gesture Daemon

[![CI](https://github.com/its-jani/vision-pointer/actions/workflows/ci.yml/badge.svg)](https://github.com/its-jani/vision-pointer/actions/workflows/ci.yml)

A lightweight Rust background daemon that captures video from a webcam, extracts 21 hand
landmarks per frame with the two-stage MediaPipe models through ONNX Runtime, and turns
your index fingertip into a real OS cursor with pinch clicks, pinch-and-hold drags, and
two-finger scrolling. It runs in the system tray with a global pause/resume hotkey.

## Key Features

- **Zero-copy downsampling** — RGB frames are decoded and nearest-neighbor scaled into a
  pre-allocated buffer reused every frame; no heap allocation in the capture loop.
- **2-stage ONNX landmarker** — palm detection (192×192, 2016 SSD anchors, NMS) followed by
  hand-landmark estimation (224×224) returns 21 screen keypoints, 21 metric world keypoints,
  handedness, and a confidence score at 30+ FPS.
- **Temporal ROI tracking** — single-hand mode reuses the last confident palm crop instead of
  running the palm detector every frame, and tolerates up to 3 missed frames before dropping
  the hand so brief occlusions do not reset a drag.
- **Palm-normalized pinch** — the thumb-to-index gap is divided by the wrist-to-middle-MCP
  palm length, so the click threshold is invariant to how close the hand is to the camera.
  Separate press/release ratios add hysteresis, and a 2-frame entry debounce rejects noise.
- **Posture hysteresis** — finger extension state is remembered inside the ratio margin, and
  leaving active pointing needs 3 consecutive non-pointing frames, so jitter does not freeze
  the cursor or drop a drag.
- **1-Euro adaptive filter + spike guard** — velocity-dependent smoothing eliminates
  micro-tremor while hovering; single-frame fingertip teleports are held back until the next
  frame confirms them.
- **Tray daemon + global kill-switch** — tray icon (green tracking, amber paused/idle),
  Pause/Resume and Quit menu items, config opener, and a global `Ctrl+Alt+P` hotkey.
- **Adaptive idle throttling** — after 3 seconds without a hand, the pipeline automatically
  drops from 30 FPS to 10 FPS, bringing background CPU utilisation below 1%.

## Gestures

| Gesture | How | Result |
| :--- | :--- | :--- |
| **Pointing** | Index extended, middle/ring/pinky folded | Cursor follows the index fingertip. Leaving pointing requires 3 consecutive non-pointing frames. |
| **Pinch-Click** | Thumb and index tips close below a palm-normalized ratio of 0.35 for 2 frames, then open above 0.45 within 220 ms | Left click on release (300 ms cooldown between clicks). |
| **Pinch-and-Hold Drag** | Hold the same pinch for at least 220 ms | Left button presses and stays held while the cursor follows the hand; opening the pinch above 0.45 releases it. |
| **Two-Finger Scroll** | Index and middle extended, ring and pinky folded | Vertical travel of the two-finger midpoint drives the wheel (15 frame px per tick) while the cursor stays locked. |

Pausing (tray menu or global hotkey) always releases a held left button. Finger extension is
judged from per-finger proportions (ratio 1.4 straight / 1.15 folded, with stateful hysteresis
between the two) so it does not depend on hand distance.

## Benchmark

| Metric | Target | Achieved |
| :--- | :--- | :--- |
| **CPU Utilization** | < 5.0% | ~1.2% – 2.1% |
| **RAM Footprint** | < 50 MB | ~24 MB |
| **Pipeline Latency** | < 30 ms | ~15 – 22 ms |
| **Framerate** | ≥ 20 FPS | 30+ FPS |

Measured on a *XiaoMi USB 2.0 Webcam*: negotiating 640×480 MJPEG @ 30 FPS over the threaded
pump lifts the loop from ~9.6 FPS (native 1280×720) to ~30 FPS steady / 27.6 FPS average.

## Architecture

```
src/
├── main.rs         # CLI dispatch: bench | hands | run | fetch-models | describe | help
├── camera.rs       # CameraCapture wrapper: open, decode, downsample
├── hands.rs        # HandPipeline: palm detection → ROI → hand landmarks + posture
├── controller.rs   # MouseController: mapping, smoothing, pinch/scroll state machines
├── filter.rs       # OneEuroFilter2D: adaptive velocity-dependent smoothing
├── daemon.rs       # Tray icon, global pause hotkey, shared pause/quit state
├── model.rs        # Model registry, `fetch-models` downloader, session/schema helpers
├── roi.rs          # Affine/rect geometry and single-pass resampling into model blobs
└── palm_anchors.rs # The palm detector's 2016 SSD anchors, transcribed from the reference
```

| Module | Responsibility |
| ------ | -------------- |
| `main.rs` | Argument parsing, the capture/landmark/pointer loops, idle/pause state, and Windows console detach for `--daemon`. |
| `camera.rs` | Format negotiation, the capture thread + frame mailbox, decoding, and downsampling behind `CameraCapture`. |
| `hands.rs` | Both inference stages, temporal ROI tracking with a 3-frame loss grace period, and the stateful posture classifier. |
| `controller.rs` | Maps a fingertip onto the display, smooths it with a spike guard, and runs the debounced pinch/drag/scroll state machines. |
| `filter.rs` | The 1-Euro adaptive filter (velocity-dependent cutoff) plus the original EMA retained for regression tests. |
| `daemon.rs` | System tray icon/menu, global hotkey registration, and the atomic pause/quit flags polled by the capture loop. |
| `model.rs` | Where models live, how to download them, and how to open an `ort` session. |
| `roi.rs` | Composes stage transforms into one destination → source mapping and resamples the frame once. |
| `palm_anchors.rs` | Constant anchor table the palm decoder pairs its regressions with. |

## Requirements

- **Rust** toolchain (edition 2024). Install via [rustup](https://rustup.rs/).
- A working **webcam** accessible to the OS.
- **Windows**: MediaFoundation support is used automatically by `nokhwa`'s `input-native` feature.
- **Linux**: GTK 3 and an AppIndicator library for the tray (`libgtk-3-dev`,
  `libayatana-appindicator3-dev`), plus the existing camera/X11 development packages
  (`libv4l-dev`, `libxkbcommon-dev`, `libxkbcommon-x11-dev`, `libxdo-dev`, `libx11-dev`,
  `libxi-dev`, `libxtst-dev`, `libssl-dev`, `pkg-config`, `cmake`, `clang`, `libclang-dev`).
- **ONNX Runtime**, which the `download-binaries` feature of `ort` fetches and links on the first
  `cargo build` (cached under `%LOCALAPPDATA%\ort.pyke.io`).

## Quickstart

```bash
# Clone and enter the project
git clone https://github.com/its-jani/vision-pointer.git
cd vision-pointer

# Build (first build downloads and links ONNX Runtime)
cargo build --release

# Download the two MediaPipe ONNX graphs (~7.6 MB)
cargo run --release -- fetch-models

# Confirm the tensor contract of the installed models
cargo run --release -- describe

# Phase 1: measure the capture pipeline
cargo run --release -- bench

# Phase 2: run palm detection + landmark extraction over the live feed
cargo run --release -- hands

# Phase 3: drive the real cursor with your index fingertip, pinch to click
cargo run --release -- run

# Background daemon with tray icon and Ctrl+Alt+P pause/resume hotkey
cargo run --release -- --daemon

# Same, but keep the console attached for logs
cargo run --release -- --daemon --foreground

# Dry run: see where the cursor would go without moving it
cargo run --release -- run --dry-run
```

## CLI Reference

```
vision-pointer - webcam hand landmark daemon
Usage:
  cargo run --release -- [command] [options]

Commands (default: bench; run when --daemon/--foreground is passed)
  bench          Capture frames and report the camera pipeline framerate
  hands          Run the two-stage landmark pipeline over the live camera feed
  run            Drive the OS cursor from the index fingertip, pinch to click
  fetch-models   Download the ONNX assets into ./models
  describe       Print the input/output tensor contract of the installed models
  help           Show this message

Options
  --camera N          Camera device index (default from config: 0)
  --frames N          Stop after N frames, 0 runs until interrupted (hands/run only)
  --max-hands N       Palm boxes promoted to hands per frame (default: 1)
  --min-confidence F  Landmark score a hand needs to be reported, 0-1 (default: 0.5)
  --alpha F           Cursor smoothing weight, 0-1: maps to 1-Euro min_cutoff
                      (default: min_cutoff 1.2 Hz)
  --margin F          Active margin inset per frame edge, 0-0.45 (default: 0.15)
  --pinch-threshold F Palm-normalized pinch ratio (tip gap / palm length) that presses,
                      0-1 (default: 0.35) (alias: --pinch)
  --config PATH       Config file to load instead of the platform default
  --no-mirror         Do not flip the horizontal axis (the cursor follows the raw camera view)
  --dry-run           Compute and print the cursor position without moving the real cursor
  --daemon            Run pointer control as a background daemon with tray icon and global hotkey
  --foreground        Keep the console attached in daemon mode (also selects `run` when no
                      command is given)
  --force             Re-download models that are already present (fetch-models only)

Environment
  VISION_POINTER_MODELS   Directory holding the .onnx assets (default: ./models)
```

`--daemon` detaches the Windows console so the process keeps running in the tray; `--help`,
`bench`, and `--foreground` keep the console attached. Setting `--pinch-threshold` overrides
the press ratio from the config file.

## Tray Controls and Kill-Switch

`run` (and therefore `--daemon` / `--foreground`) starts a control thread that owns the system
tray icon and the global hotkey:

- **Tray icon** — green while a hand is being tracked, amber while paused or idle.
- **Pause Tracking / Resume Tracking** — toggles tracking. Entering pause immediately resets the
  pointer (releasing a held left button) and parks the capture loop so no frames are captured
  or inferred until resumed.
- **Open Config File** — opens the resolved `config.toml` with the OS default handler.
- **Quit** — releases any held button, stops the camera capture thread, and exits cleanly.
- **Global hotkey** — `Ctrl+Alt+P` by default, toggling pause/resume from any application.
  Set `toggle_hotkey` in the config file to change it (for example `"Ctrl+Shift+Space"`).

Set `start_paused = true` in the config to launch without pointer control until you resume it
from the tray or hotkey.

## Configuration

On first run the daemon writes a commented `vision-pointer/config.toml` under `%APPDATA%`
(Windows) or `$XDG_CONFIG_HOME`/`~/.config` (elsewhere). Missing fields fall back to their
defaults, so older files keep working; old `pinch_threshold` keys are ignored in favour of
the palm-normalized ratios below. Every value is clamped to a usable range on load.

```toml
# Camera device index passed to the capture backend.
camera_index = 0

# Fraction of each frame edge that maps outside the screen (0.0 - 0.45).
active_margin = 0.150

# Palm-normalized thumb/index gap (gap / wrist-to-middle-MCP) below which a pinch presses.
pinch_press_ratio = 0.35

# Gap above which a held pinch releases; looser than the press threshold (hysteresis).
pinch_release_ratio = 0.45

# Minimum spacing between clicks, in milliseconds.
pinch_cooldown_ms = 300

# A pinch held at least this long becomes a drag, in milliseconds.
drag_hold_ms = 220

# Smoothed two-finger travel (frame pixels) per scroll wheel tick.
scroll_sensitivity = 15.0

# 1-Euro filter cutoff at rest, in Hz. Higher tracks faster; lower smooths more.
min_cutoff = 1.200

# 1-Euro speed response: extra cutoff per pixel/second of movement.
beta = 0.015

# Seconds without a hand before the pipeline throttles to ~10 FPS.
idle_timeout_secs = 3

# Mirror the horizontal axis so the cursor follows the hand like a touch screen.
invert_x = true

# Start paused; resume from the tray menu or the global hotkey.
start_paused = false

# Global shortcut that toggles pause/resume.
toggle_hotkey = "Ctrl+Alt+P"
```

`--config <path>` selects a different file, and `--camera`, `--margin`, `--pinch-threshold`,
and `--alpha` override individual values for one run. `pinch_release_ratio` is always clamped
to be at least `pinch_press_ratio` so the hysteresis cannot invert. A blank `toggle_hotkey`
falls back to `Ctrl+Alt+P`; an unparseable one fails fast at startup.

## How It Works

### Capture

1. `CameraCapture::new(&config, 320, 240, 30)` opens the configured camera index, targeting a
   `320×240` processing buffer at 30 FPS.
2. Available video devices are enumerated and printed.
3. The driver's advertised format list is scored — frame rate first, then the 640×480 pixel
   budget, then wire format (MJPEG > NV12/YUYV > raw RGB) — and the winner is requested.
4. A capture thread owns the stream: per frame it decodes to RGB, downsamples into its own
   fixed buffer, bumps a sequence counter and signals a condvar.
5. The consumer reads the newest published frame without stalling on driver I/O. Dropping the
   capture stops and joins that thread.

### Landmark pipeline (`hands`)

1. The 320×240 frame is letterboxed into a 192×192 float blob and run through the palm graph.
2. Both regressor and score outputs are matched by name and element count, then decoded: the
   2016 anchors are combined with the box/landmark deltas and a sigmoid gives each box a score.
3. Boxes scoring below 0.5 go through greedy IoU suppression, and at most `--max-hands` survivors
   are promoted.
4. Each palm box is pre-shifted/enlarged, squared, rotated upright, then re-cropped into a
   224×224 view. The whole recipe is composed into one affine mapping and sampled once.
5. The hand graph returns 21 screen landmarks, presence score, handedness, and 21 world
   landmarks de-rotated back into frame pixels.
6. **Temporal ROI tracking** (single-hand mode): once a tracked hand scores at least 0.70, the
   next frames skip the palm graph and rebuild the crop from the tracked landmarks for up to 30
   frames before refreshing. If the tracker misses a hand, the last hand is coasted for up to 3
   missed frames; the 4th miss drops it. In multi-hand mode the palm detector runs every frame.

### Pointer control (`run`)

1. The most confident hand steers. Posture detection requires the index extended and
   middle/ring/pinky folded (ratio-based with hysteresis across frames).
2. `MouseController::map_and_move` converts the fingertip from frame pixels onto the display,
   applies mirror and active-margin inset, rejects single-frame teleports (normalized jump over
   0.25 of the frame is held until the next frame confirms it), then smooths through
   **`OneEuroFilter2D`**:
   - `cutoff = min_cutoff + beta × |velocity|`
   - At low speed (hovering): heavy filtering eliminates tremor.
   - At high speed (sweeping): cutoff rises, filter becomes nearly transparent.
3. Pinch state uses the palm-normalized gap ratio: two consecutive frames below
   `pinch_press_ratio` start a pinch; opening above `pinch_release_ratio` ends it. A release
   before `drag_hold_ms` is a click (subject to the cooldown); holding past it presses the left
   button and follows the hand until release.
4. Two-finger posture (index and middle extended, ring/pinky folded) with debounce switches to
   scrolling: the filtered midpoint's vertical travel emits wheel ticks and the cursor stays
   locked until the posture ends.
5. `MouseController::reset` (hand lost, pause, quit, or drop) clears filter/spike/gesture state
   and releases the left button if a drag was holding it.

### Idle power-saving mode

When no hand is detected for more than 3 seconds:
- The pipeline enters **Idle Mode**: the consumer thread sleeps 100 ms between frame polls,
  reducing inference throughput from 30 FPS to ~10 FPS.
- The camera pump continues delivering frames (USB stream stays open), but processing cost
  drops sharply — background CPU falls below 1%.
- As soon as a palm is detected above `--min-confidence`, the loop instantly exits idle mode
  and resumes 30 FPS active tracking.

While paused (tray or hotkey), the loop does not capture frames at all and sleeps 100 ms between
polls of the shared pause/quit flags, keeping background CPU negligible until resumed.

## Source-Level Knobs

- **Processing resolution** — `PROCESS_WIDTH`/`PROCESS_HEIGHT`/`TARGET_FPS` in `src/main.rs`.
- **Capture tuning** — `NATIVE_MAX_WIDTH`/`HEIGHT`, `MIN_ACCEPTABLE_FPS`, `FRAME_TIMEOUT` in `src/camera.rs`.
- **Tracking** — `TRACKING_CONFIDENCE` (0.70), `TRACKING_REFRESH_FRAMES` (30), `HAND_LOSS_GRACE_FRAMES` (3) in `src/hands.rs`.
- **Pipeline thresholds** — `PALM_SCORE_THRESHOLD`, `PALM_NMS_IOU_THRESHOLD`, `HAND_PRESENCE_THRESHOLD`,
  `FINGER_EXTENDED_RATIO` (1.4) / `FINGER_FOLDED_RATIO` (1.15), `MIN_PALM_LENGTH` in `src/hands.rs`.
- **Filter defaults** — `DEFAULT_MIN_CUTOFF` (1.2 Hz), `DEFAULT_BETA` (0.015), `DEFAULT_D_CUTOFF` (1.0 Hz) in `src/filter.rs`.
- **Pointer feel** — `ACTIVE_MARGIN`, `PINCH_PRESS_RATIO` (0.35), `PINCH_RELEASE_RATIO` (0.45),
  `PINCH_DEBOUNCE_FRAMES` (2), `CLICK_COOLDOWN` (300 ms), `DRAG_HOLD` (220 ms),
  `SPIKE_THRESHOLD` (0.25), `MODE_DEBOUNCE_FRAMES` (2), `POINTING_RELEASE_FRAMES` (3) in `src/controller.rs`.
- **Daemon** — `CONTROL_POLL_INTERVAL` (50 ms), tray icon colors in `src/daemon.rs`.
- **Idle behaviour** — `IDLE_TIMEOUT` config field (3 s), `IDLE_POLL_INTERVAL` (100 ms) in `src/main.rs`.
- **Model location** — `VISION_POINTER_MODELS` overrides the default `./models` directory.

## CI/CD

- **CI** (`.github/workflows/ci.yml`): on push/PR to `main` — on Ubuntu and Windows, runs
  `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test --release`.
  Linux jobs install the V4L, X11/XKB, OpenSSL, GTK 3, and AppIndicator development packages
  needed by `nokhwa`, `enigo`, `tray-icon`, and `global-hotkey`.
- **Release** (`.github/workflows/release.yml`): on `v*` tags — cross-compiles optimised
  binaries for Windows (`x86_64-pc-windows-msvc`) and Linux (`x86_64-unknown-linux-gnu`),
  packages with README, and publishes a GitHub Release.

## Dependencies

Defined in [`Cargo.toml`](Cargo.toml):

- `anyhow` — ergonomic error handling.
- `clap` — CLI parsing.
- `image` — image decoding / pixel format conversion.
- `nokhwa` (feature `input-native`) — cross-platform camera capture.
- `ort` (feature `download-binaries`) — ONNX Runtime bindings for both model stages.
- `enigo` — OS-level cursor movement and button injection.
- `serde` / `toml` — config file schema and serialization.
- `tray-icon` — system tray icon and menu.
- `global-hotkey` — global pause/resume hotkey.
- `ureq` — blocking HTTP for the `fetch-models` command only.

## What's Next

v0.2.0 ships temporal ROI tracking, single-frame spike rejection, palm-normalized pinch with
hysteresis and debounce, posture hysteresis, the tray daemon, and the `Ctrl+Alt+P` kill-switch
— covered by `cargo test --release` (57 tests). Next: hover-dwell for right-click, a
push-to-activate gesture so a resting hand is not active, and broader runtime testing on Linux
desktops.

## License

This project is currently unlicensed starter code. Add a `LICENSE` file before
distribution if needed.
