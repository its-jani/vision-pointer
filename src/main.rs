mod camera;
mod config;
mod controller;
mod daemon;
mod filter;
mod hands;
mod model;
mod palm_anchors;
mod roi;

use anyhow::Result;
use camera::CameraCapture;
use clap::{Parser, Subcommand};
use controller::{Gesture, MouseController};
use hands::{Hand, HandPipeline, Posture, PostureTracker, Timings};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Resolution the vision models run at; the camera downsamples its native stream into this.
const PROCESS_WIDTH: u32 = 320;
const PROCESS_HEIGHT: u32 = 240;
/// Frame rate asked of the camera driver.
const TARGET_FPS: u32 = 30;
/// Frames captured by the `bench` command.
const BENCH_FRAMES: u32 = 150;
/// Frames averaged into the live FPS readout.
const FPS_WINDOW: u32 = 30;
/// Sleep between processed frames in idle mode, capping inference throughput to ~10 FPS.
/// The camera pump still delivers frames; only the consumer slows down.
const IDLE_POLL_INTERVAL: Duration = Duration::from_millis(100);
/// Sleep between polls while tracking is paused; no frames are captured or inferred.
const PAUSED_POLL_INTERVAL: Duration = Duration::from_millis(100);

#[derive(Debug, Parser)]
#[command(
    name = "vision-pointer",
    version,
    about = "webcam hand landmark daemon",
    after_help = "Environment:\n  VISION_POINTER_MODELS   Directory holding the .onnx assets (default: ./models)"
)]
struct Flags {
    /// Command to run (default: bench)
    #[command(subcommand)]
    command: Option<Command>,

    /// Camera device index
    #[arg(long, global = true, value_name = "N")]
    camera: Option<u32>,

    /// Active margin inset per frame edge, 0-0.45
    #[arg(long, global = true, value_name = "F")]
    margin: Option<f32>,

    /// Palm-normalized pinch ratio (tip gap / palm length) that presses, 0-1
    #[arg(
        long = "pinch-threshold",
        visible_alias = "pinch",
        global = true,
        value_name = "F"
    )]
    pinch: Option<f32>,

    /// Path to config.toml (default: platform config directory)
    #[arg(long = "config", global = true, value_name = "PATH")]
    config_path: Option<PathBuf>,

    /// Stop after N frames, 0 runs until interrupted (hands/run only)
    #[arg(long, global = true, default_value_t = 0, value_name = "N")]
    frames: u32,

    /// Palm boxes promoted to hands per frame
    #[arg(
        long = "max-hands",
        global = true,
        default_value_t = 1,
        value_name = "N"
    )]
    max_hands: usize,

    /// Landmark score a hand needs to be reported, 0-1
    #[arg(
        long = "min-confidence",
        global = true,
        default_value_t = hands::HAND_PRESENCE_THRESHOLD,
        value_name = "F"
    )]
    min_confidence: f64,

    /// Cursor smoothing weight, 0-1: higher follows the hand, lower is glassy
    #[arg(long, global = true, value_name = "F")]
    alpha: Option<f32>,

    /// Do not flip the horizontal axis (the cursor follows the raw camera view)
    #[arg(long = "no-mirror", global = true)]
    no_mirror: bool,

    /// Compute and print the cursor position without moving the real cursor
    #[arg(long = "dry-run", global = true)]
    dry_run: bool,

    /// Run pointer control as a background daemon with tray icon and global hotkey
    #[arg(long, global = true)]
    daemon: bool,

    /// Keep the console attached in daemon mode (also selects `run` when no command is given)
    #[arg(long, global = true)]
    foreground: bool,

    /// Re-download models that are already present (fetch-models only)
    #[arg(long, global = true)]
    force: bool,

    /// Resolved configuration: file values with CLI overrides applied.
    #[arg(skip)]
    config: config::Config,

    /// Resolved configuration file path, for the tray's "Open Config File" item.
    #[arg(skip)]
    config_file: PathBuf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Subcommand)]
enum Command {
    /// Capture frames and report the camera pipeline framerate
    Bench,
    /// Run the two-stage landmark pipeline over the live camera feed
    Hands,
    /// Drive the OS cursor from the index fingertip, pinch to click
    Run,
    /// Download the ONNX assets into ./models (nothing is fetched automatically)
    FetchModels,
    /// Print the input/output tensor contract of the installed models
    Describe,
}

impl Flags {
    /// Loads the config file, applies CLI overrides on top, then clamps to usable bounds.
    fn resolve(mut self) -> Result<Self> {
        let config_file = config::resolve_path(self.config_path.as_deref());
        let mut loaded = config::load(Some(&config_file))?;
        if let Some(camera) = self.camera {
            loaded.camera_index = camera;
        }
        if let Some(margin) = self.margin {
            loaded.active_margin = margin;
        }
        if let Some(pinch) = self.pinch {
            loaded.pinch_press_ratio = pinch;
        }
        if let Some(alpha) = self.alpha {
            loaded.min_cutoff = f64::from(alpha.clamp(0.0, 1.0) * 4.0);
        }
        if self.no_mirror {
            loaded.invert_x = false;
        }
        loaded.sanitize();
        self.config = loaded;
        self.config_file = config_file;
        Ok(self)
    }
}

fn main() -> Result<()> {
    let flags = Flags::parse();
    let command = flags
        .command
        .unwrap_or(if flags.daemon || flags.foreground {
            Command::Run
        } else {
            Command::Bench
        });
    let flags = flags.resolve()?;
    if command == Command::Run {
        // Validate before detaching the console so a bad hotkey still reports its error visibly.
        daemon::parse_hotkey(&flags.config.toggle_hotkey)?;
        if flags.daemon && !flags.foreground {
            detach_console();
        }
    }
    match command {
        Command::Bench => bench(&flags),
        Command::Hands => hands(&flags),
        Command::Run => run(&flags),
        Command::FetchModels => fetch_models(&flags),
        Command::Describe => describe(),
    }
}

/// Detaches the Windows console for background daemon mode. Standard streams are pointed at NUL
/// first so prints cannot hit a console handle that `FreeConsole` has just closed.
#[cfg(target_os = "windows")]
fn detach_console() {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Console::{
        FreeConsole, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE, SetStdHandle,
    };
    if let Ok(nul) = std::fs::OpenOptions::new().write(true).open("NUL") {
        let handle = nul.as_raw_handle() as HANDLE;
        // SAFETY: the handle stays open because the File is leaked below; the calls only update
        // this process's standard-handle table.
        unsafe {
            SetStdHandle(STD_OUTPUT_HANDLE, handle);
            SetStdHandle(STD_ERROR_HANDLE, handle);
        }
        std::mem::forget(nul);
    }
    // SAFETY: detaches only this process from its console; no pointers involved.
    unsafe {
        FreeConsole();
    }
}

#[cfg(not(target_os = "windows"))]
fn detach_console() {}

fn open_camera(config: &config::Config, header: &str) -> Result<CameraCapture> {
    println!("============================================================");
    println!("  {header}");
    println!("============================================================");
    let camera = CameraCapture::new(config, PROCESS_WIDTH, PROCESS_HEIGHT, TARGET_FPS)?;
    let stream = camera.stream_info();
    let (width, height) = camera.resolution();
    println!("Camera Stream Opened:");
    println!(
        " - Native Camera Resolution: {}x{} {} @ {} FPS",
        stream.width, stream.height, stream.fourcc, stream.fps
    );
    println!(
        " - Frame Delivery: {}",
        if stream.pumped {
            "threaded pump (non-blocking capture loop)"
        } else {
            "blocking grab on caller thread"
        }
    );
    println!(
        " - Target Processing Buffer: {}x{} RGB ({} bytes/frame)",
        width,
        height,
        width * height * 3
    );
    Ok(camera)
}

/// Phase 1: measure the capture path on its own.
fn bench(flags: &Flags) -> Result<()> {
    let mut camera = open_camera(
        &flags.config,
        "Gesture Daemon - Phase 1: Camera Capture Benchmark",
    )?;

    println!(
        "\nCapturing {BENCH_FRAMES} frames to measure zero-copy buffer & FPS performance...\n"
    );

    let started = Instant::now();
    let mut window = Instant::now();
    let mut frames_in_window = 0u32;
    let mut captured = 0u32;
    while captured < BENCH_FRAMES {
        let frame_started = Instant::now();
        let frame = camera.capture_frame()?;
        let duration = frame_started.elapsed();
        captured += 1;
        frames_in_window += 1;

        if captured.is_multiple_of(20) {
            let rolling = frames_in_window as f64 / window.elapsed().as_secs_f64();
            println!(
                "Frame {:>3}/{BENCH_FRAMES}: buffer = {} bytes | frame capture = {:>6.2?} | rolling FPS = {:>5.1} | avg FPS = {:>5.1}",
                captured,
                frame.len(),
                duration,
                rolling,
                captured as f64 / started.elapsed().as_secs_f64()
            );
            window = Instant::now();
            frames_in_window = 0;
        }
    }

    let elapsed = started.elapsed().as_secs_f64();
    let average = captured as f64 / elapsed;
    println!("\n------------------------------------------------------------");
    println!("Phase 1 Verification Complete!");
    println!(" - Total Frames: {captured}");
    println!(" - Total Time:   {elapsed:.2}s");
    println!(" - Average FPS:  {average:.1} FPS");
    println!("------------------------------------------------------------");
    if average >= 20.0 {
        println!("Framerate target met (>= 20 FPS) - inference can now share the loop.");
    } else {
        println!("Framerate target NOT met (< 20 FPS) - capture path still needs tuning.");
    }
    Ok(())
}

/// Phase 2: run both MediaPipe stages over the live feed.
fn hands(flags: &Flags) -> Result<()> {
    let environment = model::init_environment()?;
    let mut pipeline = HandPipeline::new(&environment)?
        .with_max_hands(flags.max_hands)?
        .with_hand_threshold(flags.min_confidence);
    let mut camera = open_camera(
        &flags.config,
        "Gesture Daemon - Phase 2: Hand Landmark Extraction",
    )?;

    let (width, height) = camera.resolution();
    println!(
        "\nLandmark pipeline ready (max {} hand(s), min confidence {:.2}, processing {}x{}). Ctrl-C stops.\n",
        flags.max_hands, flags.min_confidence, width, height
    );
    let idle_timeout = Duration::from_secs(flags.config.idle_timeout_secs);

    let started = Instant::now();
    let mut window = Instant::now();
    let mut frames_in_window = 0u32;
    let mut captured = 0u32;
    let mut detected = 0u32;
    let mut detect_ms = 0.0f64;

    // Idle power-saving state machine.
    let mut last_hand_seen = Instant::now();
    let mut idle = false;

    loop {
        if flags.frames > 0 && captured >= flags.frames {
            break;
        }
        let frame = camera.capture_frame()?;
        let infer_started = Instant::now();
        let result = pipeline.detect(frame, width, height);
        let elapsed = infer_started.elapsed().as_secs_f64() * 1000.0;
        captured += 1;
        frames_in_window += 1;
        detect_ms += elapsed;

        let hands = result
            .map_err(|why| anyhow::anyhow!("frame {captured}: landmark pipeline failed: {why}"))?;
        if hands.is_empty() {
            if last_hand_seen.elapsed() > idle_timeout && !idle {
                idle = true;
                println!(
                    "[idle] no hand for {:.1}s - throttling to ~10 FPS",
                    idle_timeout.as_secs_f64()
                );
            }
        } else {
            if idle {
                idle = false;
                println!("[active] hand detected - resuming full rate");
            }
            last_hand_seen = Instant::now();
        }
        detected = detected.max(hands.len() as u32);
        let fps = frames_in_window as f64 / window.elapsed().as_secs_f64();
        // Every frame with a hand, plus a heartbeat so a still camera does not look frozen.
        if !hands.is_empty() || captured.is_multiple_of(FPS_WINDOW) {
            readout(captured, &hands, pipeline.timings(), elapsed, fps);
        }
        if captured.is_multiple_of(FPS_WINDOW) {
            window = Instant::now();
            frames_in_window = 0;
        }
        if idle {
            std::thread::sleep(IDLE_POLL_INTERVAL);
        }
    }

    let elapsed = started.elapsed().as_secs_f64();
    println!("\n------------------------------------------------------------");
    println!("Frames processed:      {captured}");
    println!(
        "Framerate:             {:.1} FPS",
        captured as f64 / elapsed
    );
    println!(
        "Average inference:     {:.1} ms/frame",
        detect_ms / captured.max(1) as f64
    );
    println!("Hands seen in a frame: {detected}");
    println!("------------------------------------------------------------");
    Ok(())
}

/// Phase 3: point the OS cursor with the index fingertip and click on a pinch.
fn run(flags: &Flags) -> Result<()> {
    let control = Arc::new(daemon::Control::new(flags.config.start_paused));
    daemon::spawn(
        Arc::clone(&control),
        flags.config_file.clone(),
        &flags.config.toggle_hotkey,
    )?;
    let environment = model::init_environment()?;
    let mut pipeline = HandPipeline::new(&environment)?
        .with_max_hands(flags.max_hands)?
        .with_hand_threshold(flags.min_confidence);
    let mut pointer = MouseController::new()?
        .with_filter(flags.config.min_cutoff, flags.config.beta)
        .with_margin(flags.config.active_margin)
        .with_pinch_thresholds(
            flags.config.pinch_press_ratio,
            flags.config.pinch_release_ratio,
        )
        .with_click_cooldown(Duration::from_millis(flags.config.pinch_cooldown_ms))
        .with_drag_hold(Duration::from_millis(flags.config.drag_hold_ms))
        .with_scroll_sensitivity(flags.config.scroll_sensitivity)
        .with_mirror(flags.config.invert_x)
        .with_dry_run(flags.dry_run);
    let mut camera = open_camera(&flags.config, "Gesture Daemon - Phase 3: Pointer Control")?;

    let (width, height) = camera.resolution();
    let idle_timeout = Duration::from_secs(flags.config.idle_timeout_secs);
    let (display_w, display_h) = pointer.display_size();
    println!(
        "\nPointer ready: frame {width}x{height} on a {display_w}x{display_h} display | {}{}\nPause/resume: {} or the tray menu.\nCtrl-C stops.\n",
        pointer.tuning(),
        if flags.dry_run {
            " | dry run: the real cursor stays put"
        } else {
            ""
        },
        flags.config.toggle_hotkey
    );

    let started = Instant::now();
    let mut window = Instant::now();
    let mut frames_in_window = 0u32;
    let mut captured = 0u32;
    let mut pointing_frames = 0u32;
    let mut clicks = 0u32;

    // --- Adaptive power-saving state machine ---
    let mut last_hand_seen = Instant::now();
    let mut idle = false;
    let mut was_paused = false;
    // Remembers each finger's classification across frames so ratio jitter in the hysteresis
    // band does not flip the posture every frame.
    let mut posture_tracker = PostureTracker::new();

    loop {
        if flags.frames > 0 && captured >= flags.frames {
            break;
        }
        if control.is_quit_requested() {
            break;
        }
        if control.is_paused() {
            if !was_paused {
                // Safety: pausing must release a held drag button and stop feeding stale hands.
                pointer.reset();
                posture_tracker.reset();
                control.set_active(false);
                was_paused = true;
                println!(
                    "[paused] tracking paused - resume with {} or the tray menu",
                    flags.config.toggle_hotkey
                );
            }
            std::thread::sleep(PAUSED_POLL_INTERVAL);
            continue;
        }
        if was_paused {
            was_paused = false;
            last_hand_seen = Instant::now();
            window = Instant::now();
            frames_in_window = 0;
            println!("[active] tracking resumed");
        }
        let frame = camera.capture_frame()?;
        let infer_started = Instant::now();
        let hands = pipeline.detect(frame, width, height)?;
        control.set_active(!hands.is_empty());
        let elapsed = infer_started.elapsed().as_secs_f64() * 1000.0;
        captured += 1;
        frames_in_window += 1;
        let fps = frames_in_window as f64 / window.elapsed().as_secs_f64();

        // The most confident hand steers. Anything else in view is ignored rather than allowed to
        // fight the cursor for control.
        let pilot = hands.into_iter().max_by(|a, b| a.score.total_cmp(&b.score));
        let report = match pilot {
            None => {
                // Check idle transition: no hand present, see if we should throttle.
                if last_hand_seen.elapsed() > idle_timeout && !idle {
                    idle = true;
                    println!(
                        "[idle] no hand for {:.1}s - throttling to ~10 FPS",
                        idle_timeout.as_secs_f64()
                    );
                }
                pointer.reset();
                posture_tracker.reset();
                PointerReport {
                    frame: captured,
                    hand: None,
                    posture: Posture::default(),
                    pinch: 0.0,
                    gesture: Gesture::Idle,
                    dragging: false,
                    scroll_ticks: 0,
                    position: None,
                    clicked: false,
                    timings: pipeline.timings(),
                    elapsed,
                    fps,
                }
            }
            Some(hand) => {
                // Hand detected: exit idle immediately and reset the timer.
                if idle {
                    idle = false;
                    println!(
                        "[active] hand detected (conf {:.2}) - resuming 30 FPS",
                        hand.score
                    );
                }
                last_hand_seen = Instant::now();
                let pinch = hand.pinch_ratio();
                // A pinch curls the index finger, so it is scored on every tracked frame rather
                // than only while pointing. The same frame also decides whether this pinch is a
                // click, a drag, or whether two fingers are scrolling instead.
                let posture = posture_tracker.update(&hand);
                let outcome =
                    pointer.update_gesture(pinch, posture, hand.scroll_midpoint(), Instant::now());
                clicks += u32::from(outcome.clicked);
                if outcome.move_cursor {
                    let tip = hand.tip();
                    pointer.map_and_move(tip.x as f32, tip.y as f32, width, height)?;
                }
                // Otherwise the cursor stays where it is; the filter keeps its history so the
                // pointer glides back to the fingertip when pointing resumes.
                pointing_frames += u32::from(outcome.gesture == Gesture::Pointing);
                PointerReport {
                    frame: captured,
                    hand: Some(hand),
                    posture,
                    pinch,
                    gesture: outcome.gesture,
                    dragging: outcome.dragging,
                    scroll_ticks: outcome.scroll_ticks,
                    position: pointer.last_position(),
                    clicked: outcome.clicked,
                    timings: pipeline.timings(),
                    elapsed,
                    fps,
                }
            }
        };
        // Print every frame that moves, scrolls or clicks, plus a heartbeat so a still camera does
        // not look frozen.
        if report.gesture == Gesture::Pointing
            || report.dragging
            || report.scroll_ticks != 0
            || report.clicked
            || captured.is_multiple_of(FPS_WINDOW)
        {
            pointer_readout(&report);
        }
        if captured.is_multiple_of(FPS_WINDOW) {
            window = Instant::now();
            frames_in_window = 0;
        }
        // Idle mode: sleep between polls to reduce CPU from 30 to ~10 FPS.
        if idle {
            std::thread::sleep(IDLE_POLL_INTERVAL);
        }
    }

    // Release any held drag button and clear tracking state before printing the summary.
    pointer.reset();

    let elapsed = started.elapsed().as_secs_f64();
    println!("\n------------------------------------------------------------");
    println!("Frames processed:   {captured}");
    println!("Framerate:          {:.1} FPS", captured as f64 / elapsed);
    println!("Pointing frames:    {pointing_frames}");
    println!(
        "Clicks injected:    {clicks}{}",
        if flags.dry_run { " (dry run)" } else { "" }
    );
    println!("------------------------------------------------------------");
    Ok(())
}

/// One frame's worth of pointer state, gathered for the status line.
struct PointerReport {
    frame: u32,
    hand: Option<Hand>,
    posture: Posture,
    pinch: f32,
    /// Debounced posture the controller acted on.
    gesture: Gesture,
    /// A sustained pinch is holding the left button down.
    dragging: bool,
    /// Wheel ticks emitted this frame (negative scrolls down).
    scroll_ticks: i32,
    /// Screen coordinate the cursor was last sent to; still reported while pointing is off, because
    /// that is where the cursor is holding.
    position: Option<(i32, i32)>,
    clicked: bool,
    timings: Timings,
    elapsed: f64,
    fps: f64,
}

/// Prints `[Pointing: Active | Smoothed X, Y | Pinch Dist | Click]` or the drag/scroll equivalent.
fn pointer_readout(report: &PointerReport) {
    let mut line = format!("Frame {:>5} | ", report.frame);
    match (report.hand, report.dragging, report.gesture) {
        (None, _, _) => {
            let _ = write!(
                line,
                "Pointing: Lost | no hand tracked | {:.1} FPS",
                report.fps
            );
        }
        (Some(hand), true, _) => {
            let (x, y) = report.position.unwrap_or((0, 0));
            let _ = write!(
                line,
                "Dragging: Active | Smoothed ({x}, {y}) | Pinch {:.3}",
                report.pinch
            );
            if report.clicked {
                line.push_str(" | Click");
            }
            let _ = write!(
                line,
                " | {:?} conf {:.2} | {:.1} ms ({:.1} palm + {:.1} hand) | {:.1} FPS",
                hand.handedness,
                hand.score,
                report.elapsed,
                report.timings.palm_ms,
                report.timings.hand_ms,
                report.fps
            );
        }
        (Some(_hand), false, Gesture::Scrolling) => {
            let _ = write!(line, "Scrolling: {} tick(s)", report.scroll_ticks);
            if let Some((x, y)) = report.position {
                let _ = write!(line, " | cursor locked at ({x}, {y})");
            }
            let _ = write!(line, " | {:.1} FPS", report.fps);
        }
        (Some(hand), false, Gesture::Pointing) => {
            let (x, y) = report.position.unwrap_or((0, 0));
            let _ = write!(
                line,
                "Pointing: Active | Smoothed ({x}, {y}) | Pinch {:.3}",
                report.pinch
            );
            if report.clicked {
                line.push_str(" | Click");
            }
            let _ = write!(
                line,
                " | {:?} conf {:.2} | {:.1} ms ({:.1} palm + {:.1} hand) | {:.1} FPS",
                hand.handedness,
                hand.score,
                report.elapsed,
                report.timings.palm_ms,
                report.timings.hand_ms,
                report.fps
            );
        }
        // Tracked but not aimed: the posture explains why the cursor is holding still.
        (Some(hand), false, Gesture::Idle) => {
            let _ = write!(
                line,
                "Pointing: {} | Pinch {:.3} | conf {:.2}",
                report.posture.label(),
                report.pinch,
                hand.score
            );
            if let Some((x, y)) = report.position {
                let _ = write!(line, " | cursor holding at ({x}, {y})");
            }
            let _ = write!(line, " | {:.1} FPS", report.fps);
        }
    }
    println!("{}", line.trim_end());
}

fn readout(frame: u32, hands: &[Hand], timings: Timings, elapsed: f64, fps: f64) {
    if hands.is_empty() {
        println!(
            "Frame {:>5} | no hands | palm {:>5.1} ms | {:.1} FPS",
            frame, timings.palm_ms, fps
        );
        return;
    }
    let mut line = format!(
        "Frame {:>5} | {} hand(s) | palm {:>5.1} ms + landmark {:>5.1} ms = {:>5.1} ms | {:.1} FPS | ",
        frame,
        hands.len(),
        timings.palm_ms,
        timings.hand_ms,
        elapsed,
        fps
    );
    for hand in hands {
        let tip = hand.tip();
        let _ = write!(
            line,
            "[tip ({:.0},{:.0}) depth {:.3} box {:.0}x{:.0} conf {:.2} {:?}] ",
            tip.x,
            tip.y,
            hand.tip_depth(),
            hand.bbox.w,
            hand.bbox.h,
            hand.score,
            hand.handedness
        );
    }
    println!("{}", line.trim_end());
}

fn fetch_models(flags: &Flags) -> Result<()> {
    let dir = model::models_dir();
    if flags.force {
        println!("Re-downloading every asset into {}", dir.display());
    }
    let fetched = model::fetch_models(flags.force)?;
    if fetched == 0 {
        println!(
            "Nothing to do - both models are already in {}.",
            dir.display()
        );
    } else {
        println!("\nDownloaded {fetched} model(s) into {}.", dir.display());
        println!("Check the tensor contract next:\n  cargo run --release -- describe");
        println!("Then watch the pipeline run:\n  cargo run --release -- hands");
    }
    Ok(())
}

fn describe() -> Result<()> {
    model::require_models()?;
    let environment = model::init_environment()?;
    model::describe_models(&environment)
}
