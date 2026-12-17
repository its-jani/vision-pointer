//! Phase 3: turn a tracked fingertip into OS cursor movement, pinch clicks/drags, and scrolling.
//!
//! The camera sees a 320x240 slice of the world; the display it drives is something else entirely.
//! Between those two spaces sit three jobs: remap the frame position onto the screen, smooth the
//! jitter out ([`crate::filter`]), and decide what the hand is asking for - point, pinch, or
//! two-finger scroll.
//!
//! Movement uses absolute coordinates (`Coordinate::Abs`), so the cursor sits where the hand
//! points rather than accumulating drift, and on Windows it is delivered through
//! `MOUSEEVENTF_ABSOLUTE`, which bypasses the "enhance pointer precision" acceleration curve that
//! would otherwise make the mapping depend on how fast the hand moves.

use crate::filter::{DEFAULT_BETA, DEFAULT_D_CUTOFF, DEFAULT_MIN_CUTOFF, OneEuroFilter2D};
use crate::hands::Posture;
use anyhow::{Context, Result, anyhow, bail};
use enigo::{Axis, Button, Coordinate, Direction, Enigo, Mouse, Settings};
use std::time::{Duration, Instant};

/// Fraction of the frame, measured from each edge, that maps outside the screen.
///
/// A hand can physically travel much further left in view than the cursor can travel left on the
/// display. Compressing the useful range into the middle 70% of the frame means the screen corners
/// and edges are reached by pointing comfortably inside the frame, instead of by putting the
/// fingertip against the edge of the camera view where the crop goes unreliable.
pub const ACTIVE_MARGIN: f32 = 0.15;
/// Palm-normalized thumb-to-index gap (see [`crate::hands::Hand::pinch_ratio`]) below which a
/// pinch can start. Touching tips measure ~0.
pub const PINCH_PRESS_RATIO: f32 = 0.35;
/// Palm-normalized gap above which a held pinch releases. Looser than the press threshold so a
/// shaky hold cannot chatter between states.
pub const PINCH_RELEASE_RATIO: f32 = 0.45;
/// Consecutive sub-threshold frames needed before a pinch starts.
const PINCH_DEBOUNCE_FRAMES: u8 = 2;
/// Shortest spacing between injected clicks, so a shaky hold cannot rattle off double-clicks.
pub const CLICK_COOLDOWN: Duration = Duration::from_millis(300);
/// A pinch held this long becomes a drag instead of a click.
pub const DRAG_HOLD: Duration = Duration::from_millis(220);
/// Smoothed two-finger travel (frame pixels) per scroll wheel tick.
pub const SCROLL_SENSITIVITY: f64 = 15.0;
/// Consecutive frames a posture must persist before it changes the gesture mode. This is what
/// keeps a one-frame landmark flicker from toggling scrolling or dropping a drag.
const MODE_DEBOUNCE_FRAMES: u8 = 2;
/// Consecutive non-pointing frames required before an active pointing gesture lets go and the
/// cursor freezes; shorter posture flickers keep following the hand.
const POINTING_RELEASE_FRAMES: u8 = 3;
/// Largest fingertip step, in normalized frame units, trusted within one frame. A bigger jump is
/// held back until the following frame confirms it did not snap back.
const SPIKE_THRESHOLD: f32 = 0.25;

/// The stable posture the hand is holding, after debouncing.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Gesture {
    Idle,
    Pointing,
    Scrolling,
}

/// What the controller decided for one frame.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GestureOutcome {
    pub gesture: Gesture,
    /// A pinch passed the hold threshold and the left button is held down.
    pub dragging: bool,
    /// A short pinch ended: emit a normal left click.
    pub clicked: bool,
    /// This frame must press the left button.
    pub pressed: bool,
    /// This frame must release the left button.
    pub released: bool,
    /// Vertical wheel ticks; positive scrolls up.
    pub scroll_ticks: i32,
    /// Whether the cursor should follow the fingertip this frame.
    pub move_cursor: bool,
}

/// The posture/pinch state machine, kept free of OS input so it can be tested at frame rate.
struct GestureTracker {
    stable: Gesture,
    pending: Gesture,
    pending_frames: u8,
    pinching: bool,
    pinch_started: Option<Instant>,
    dragging: bool,
    last_click: Option<Instant>,
    pinch_press: f32,
    pinch_release: f32,
    /// Consecutive frames below the press threshold; a pinch starts on the second.
    pinch_pending: u8,
    drag_hold: Duration,
    click_cooldown: Duration,
    scroll_sensitivity: f64,
    /// Dedicated filter for the two-finger midpoint, separate from the cursor filter.
    scroll_filter: OneEuroFilter2D,
    scroll_anchor: Option<f32>,
    /// Fractional wheel ticks carried between frames.
    scroll_accum: f64,
}

impl GestureTracker {
    fn new() -> Self {
        GestureTracker {
            stable: Gesture::Idle,
            pending: Gesture::Idle,
            pending_frames: 0,
            pinching: false,
            pinch_started: None,
            dragging: false,
            last_click: None,
            pinch_press: PINCH_PRESS_RATIO,
            pinch_release: PINCH_RELEASE_RATIO,
            pinch_pending: 0,
            drag_hold: DRAG_HOLD,
            click_cooldown: CLICK_COOLDOWN,
            scroll_sensitivity: SCROLL_SENSITIVITY,
            scroll_filter: OneEuroFilter2D::with_parameters(
                DEFAULT_MIN_CUTOFF,
                DEFAULT_BETA,
                DEFAULT_D_CUTOFF,
            ),
            scroll_anchor: None,
            scroll_accum: 0.0,
        }
    }

    fn update(
        &mut self,
        pinch: f32,
        posture: Posture,
        scroll_mid: (f32, f32),
        now: Instant,
    ) -> GestureOutcome {
        let mut outcome = GestureOutcome {
            gesture: self.stable,
            dragging: false,
            clicked: false,
            pressed: false,
            released: false,
            scroll_ticks: 0,
            move_cursor: false,
        };

        // A posture must be seen on two consecutive frames before it becomes the stable mode.
        let raw = if posture.scrolling() {
            Gesture::Scrolling
        } else if posture.pointing() {
            Gesture::Pointing
        } else {
            Gesture::Idle
        };
        if raw == self.stable {
            self.pending = raw;
            self.pending_frames = 0;
        } else {
            if raw == self.pending {
                self.pending_frames = self.pending_frames.saturating_add(1);
            } else {
                self.pending = raw;
                self.pending_frames = 1;
            }
            // Leaving an active pointing gesture needs three consecutive non-pointing frames;
            // entering any mode still takes the usual two.
            let needed = if self.stable == Gesture::Pointing {
                POINTING_RELEASE_FRAMES
            } else {
                MODE_DEBOUNCE_FRAMES
            };
            if self.pending_frames >= needed {
                self.stable = raw;
                self.pending_frames = 0;
            }
        }
        outcome.gesture = self.stable;

        if self.pinching {
            // Hysteresis: stay pinched until the gap passes the looser release threshold.
            if pinch > self.pinch_release {
                self.pinching = false;
                self.pinch_pending = 0;
                let held = self.pinch_started.take().map_or(Duration::ZERO, |started| {
                    now.saturating_duration_since(started)
                });
                if self.dragging {
                    self.dragging = false;
                    outcome.released = true;
                } else if held >= self.drag_hold {
                    // No frame landed between the hold threshold and the release; still honour the
                    // drag so a slow frame rate cannot turn a held pinch into a click.
                    outcome.pressed = true;
                    outcome.released = true;
                } else if self.last_click.is_none_or(|previous| {
                    now.saturating_duration_since(previous) >= self.click_cooldown
                }) {
                    self.last_click = Some(now);
                    outcome.clicked = true;
                }
                self.scroll_anchor = None;
                self.scroll_accum = 0.0;
            } else {
                let held = self.pinch_started.map_or(Duration::ZERO, |started| {
                    now.saturating_duration_since(started)
                });
                if !self.dragging && held >= self.drag_hold {
                    self.dragging = true;
                    outcome.pressed = true;
                }
            }
        } else if pinch < self.pinch_press {
            // Entry debounce: a single noisy sub-threshold frame must not start a pinch.
            self.pinch_pending = self.pinch_pending.saturating_add(1);
            if self.pinch_pending >= PINCH_DEBOUNCE_FRAMES {
                self.pinching = true;
                self.pinch_pending = 0;
                self.pinch_started = Some(now);
                self.dragging = false;
                self.scroll_anchor = None;
                self.scroll_accum = 0.0;
            }
        } else {
            self.pinch_pending = 0;
        }

        if !self.pinching && !self.dragging && self.stable == Gesture::Scrolling {
            // x is pinned to zero: the filter raises its cutoff with combined 2D speed, so a purely
            // horizontal sweep would otherwise catch y up and emit a false vertical tick.
            let (_, filtered_y) = self.scroll_filter.filter(0.0, scroll_mid.1, now);
            if let Some(anchor) = self.scroll_anchor {
                let ticks = f64::from(anchor - filtered_y) / self.scroll_sensitivity.max(0.001);
                self.scroll_accum += ticks;
                let whole = self.scroll_accum.trunc();
                if whole != 0.0 {
                    self.scroll_accum -= whole;
                    outcome.scroll_ticks = whole as i32;
                }
            }
            self.scroll_anchor = Some(filtered_y);
        } else {
            self.scroll_anchor = None;
            self.scroll_accum = 0.0;
            self.scroll_filter.reset();
        }

        outcome.dragging = self.dragging;
        outcome.move_cursor = self.dragging || (self.stable == Gesture::Pointing && !self.pinching);
        outcome
    }

    fn reset(&mut self) {
        self.stable = Gesture::Idle;
        self.pending = Gesture::Idle;
        self.pending_frames = 0;
        self.pinching = false;
        self.pinch_started = None;
        self.pinch_pending = 0;
        self.dragging = false;
        self.scroll_anchor = None;
        self.scroll_accum = 0.0;
        self.scroll_filter.reset();
    }
}

/// Holds back single-frame fingertip teleports until the next frame confirms them.
///
/// A landmark glitch can move the reported tip by a large fraction of the frame for one frame;
/// feeding that to the pointer filter throws the cursor across the screen. A real fast move
/// produces the same big step on two consecutive frames, so the candidate is remembered and
/// accepted as soon as the next frame lands near it.
#[derive(Copy, Clone, Debug)]
struct SpikeGuard {
    /// Last point accepted, in frame pixels.
    last: Option<(f32, f32)>,
    /// Rejected candidate awaiting confirmation, in frame pixels.
    pending: Option<(f32, f32)>,
}

impl SpikeGuard {
    const fn new() -> Self {
        Self {
            last: None,
            pending: None,
        }
    }

    fn reset(&mut self) {
        self.last = None;
        self.pending = None;
    }

    /// Returns the point to feed the cursor: the new point when plausible or confirmed, otherwise
    /// the last accepted point while the jump waits for confirmation.
    fn step(&mut self, x: f32, y: f32, frame_w: u32, frame_h: u32) -> (f32, f32) {
        let Some(last) = self.last else {
            self.last = Some((x, y));
            return (x, y);
        };
        if normalized_distance((x, y), last, frame_w, frame_h) <= SPIKE_THRESHOLD {
            self.last = Some((x, y));
            self.pending = None;
            return (x, y);
        }
        if let Some(pending) = self.pending
            && normalized_distance((x, y), pending, frame_w, frame_h) <= SPIKE_THRESHOLD
        {
            self.last = Some((x, y));
            self.pending = None;
            return (x, y);
        }
        self.pending = Some((x, y));
        last
    }
}

/// Euclidean step between two frame-pixel points, in frame-width/height fractions.
fn normalized_distance(a: (f32, f32), b: (f32, f32), frame_w: u32, frame_h: u32) -> f32 {
    let dx = (a.0 - b.0) / frame_w.max(1) as f32;
    let dy = (a.1 - b.1) / frame_h.max(1) as f32;
    (dx * dx + dy * dy).sqrt()
}

/// Drives the real cursor.
pub struct MouseController {
    enigo: Enigo,
    filter: OneEuroFilter2D,
    /// Main display size in pixels, asked of the OS at construction.
    display: (i32, i32),
    margin: f32,
    /// The webcam feed is not mirrored, so a hand moving right appears to move right in the frame
    /// while the person is moving it left. Mirroring the horizontal axis makes the cursor follow
    /// the hand the way a touch screen does.
    mirror_x: bool,
    /// Report where the cursor *would* go without touching the real one.
    dry_run: bool,
    /// Last coordinate mapped, for the status line and for `dry_run`.
    last_position: Option<(i32, i32)>,
    gestures: GestureTracker,
    spikes: SpikeGuard,
}

/// Frame pixels -> display pixels: mirror, apply the active-margin inset, then scale.
///
/// Returns fractional screen pixels so the caller can smooth before rounding.
fn map_point(
    raw_x: f32,
    raw_y: f32,
    frame: (u32, u32),
    display: (i32, i32),
    margin: f32,
    mirror_x: bool,
) -> (f32, f32) {
    // Frame pixels -> 0..1 across the frame.
    let mut x = raw_x / frame.0 as f32;
    let y = raw_y / frame.1 as f32;
    if mirror_x {
        x = 1.0 - x;
    }

    // The inset band in the middle of the frame owns the whole screen; anything outside it is
    // clamped to the edge, which is what makes the corners reachable.
    let span = 1.0 - 2.0 * margin;
    let x = ((x - margin) / span).clamp(0.0, 1.0);
    let y = ((y - margin) / span).clamp(0.0, 1.0);

    // Screen pixels, inset by one so the extreme position lands on the last addressable pixel.
    (x * (display.0 - 1) as f32, y * (display.1 - 1) as f32)
}

impl MouseController {
    /// Connects to the display and asks it for its size.
    pub fn new() -> Result<MouseController> {
        let enigo = Enigo::new(&Settings::default())
            .context("Failed to connect to the display for input injection")?;
        let display = enigo
            .main_display()
            .map_err(|why| anyhow!("Failed to read the display size ({why})"))?;
        if display.0 <= 0 || display.1 <= 0 {
            bail!("the display reported an unusable size {display:?}");
        }
        println!(
            "Controlling the main display at {}x{}",
            display.0, display.1
        );
        Ok(MouseController {
            enigo,
            filter: OneEuroFilter2D::new(),
            display,
            margin: ACTIVE_MARGIN,
            mirror_x: true,
            dry_run: false,
            last_position: None,
            gestures: GestureTracker::new(),
            spikes: SpikeGuard::new(),
        })
    }

    /// Replaces the smoothing parameters for both the cursor and the scroll midpoint.
    pub fn with_filter(mut self, min_cutoff: f64, beta: f64) -> Self {
        self.filter =
            OneEuroFilter2D::with_parameters(min_cutoff as f32, beta as f32, DEFAULT_D_CUTOFF);
        self.gestures.scroll_filter =
            OneEuroFilter2D::with_parameters(min_cutoff as f32, beta as f32, DEFAULT_D_CUTOFF);
        self
    }

    pub fn with_margin(mut self, margin: f32) -> Self {
        // Below 0.5 keeps `1 - 2 * margin` positive; the clamp stops a degenerate mapping.
        self.margin = margin.clamp(0.0, 0.45);
        self
    }

    /// Sets the palm-normalized pinch hysteresis: a pinch starts below `press` and releases
    /// above `release`.
    pub fn with_pinch_thresholds(mut self, press: f32, release: f32) -> Self {
        self.gestures.pinch_press = press.max(0.0);
        self.gestures.pinch_release = release.max(self.gestures.pinch_press);
        self
    }

    pub fn with_click_cooldown(mut self, cooldown: Duration) -> Self {
        self.gestures.click_cooldown = cooldown;
        self
    }

    pub fn with_drag_hold(mut self, hold: Duration) -> Self {
        self.gestures.drag_hold = hold;
        self
    }

    pub fn with_scroll_sensitivity(mut self, sensitivity: f64) -> Self {
        self.gestures.scroll_sensitivity = sensitivity.max(0.001);
        self
    }

    pub fn with_mirror(mut self, mirror: bool) -> Self {
        self.mirror_x = mirror;
        self
    }

    pub fn with_dry_run(mut self, dry_run: bool) -> Self {
        self.dry_run = dry_run;
        self
    }

    pub fn display_size(&self) -> (i32, i32) {
        self.display
    }

    /// The tuning actually in force, after clamping - so a banner can report what will happen
    /// rather than what was asked for.
    pub fn tuning(&self) -> String {
        format!(
            "1-Euro min_cutoff {:.2} Hz | inset {:.0}% each edge | pinch < {:.2} / > {:.2} | drag hold {} ms | scroll {:.1} px/tick",
            self.filter.min_cutoff(),
            self.margin * 100.0,
            self.gestures.pinch_press,
            self.gestures.pinch_release,
            self.gestures.drag_hold.as_millis(),
            self.gestures.scroll_sensitivity,
        )
    }

    /// Screen coordinate the cursor was last sent to, if pointing has engaged at all.
    pub fn last_position(&self) -> Option<(i32, i32)> {
        self.last_position
    }

    /// Maps a fingertip in frame pixels onto the display, smooths it, and moves the cursor there.
    ///
    /// The new coordinate is available afterwards through [`last_position`][Self::last_position],
    /// which is what the status line prints.
    pub fn map_and_move(
        &mut self,
        raw_x: f32,
        raw_y: f32,
        frame_w: u32,
        frame_h: u32,
    ) -> Result<()> {
        if frame_w == 0 || frame_h == 0 {
            bail!("cannot map onto the display from a {frame_w}x{frame_h} frame");
        }
        let (raw_x, raw_y) = self.spikes.step(raw_x, raw_y, frame_w, frame_h);
        let (target_x, target_y) = map_point(
            raw_x,
            raw_y,
            (frame_w, frame_h),
            self.display,
            self.margin,
            self.mirror_x,
        );

        let (smoothed_x, smoothed_y) = self.filter.filter(target_x, target_y, Instant::now());
        let position = (smoothed_x.round() as i32, smoothed_y.round() as i32);
        self.last_position = Some(position);

        if !self.dry_run {
            let (x, y) = position;
            self.enigo
                .move_mouse(x, y, Coordinate::Abs)
                .map_err(|why| anyhow!("Failed to move the cursor to ({x}, {y}) ({why})"))?;
        }
        Ok(())
    }

    /// Advances the gesture state machine by one frame and injects its input actions.
    ///
    /// A short pinch clicks on release; a pinch held past the drag threshold presses the left
    /// button and keeps holding it while the cursor follows the hand. Two fingers scroll the wheel
    /// without moving the cursor at all.
    pub fn update_gesture(
        &mut self,
        pinch: f32,
        posture: Posture,
        scroll_mid: (f32, f32),
        now: Instant,
    ) -> GestureOutcome {
        let outcome = self.gestures.update(pinch, posture, scroll_mid, now);
        if self.dry_run {
            return outcome;
        }
        if outcome.pressed {
            self.button(Direction::Press);
        }
        if outcome.released {
            self.button(Direction::Release);
        }
        if outcome.clicked {
            self.button(Direction::Click);
        }
        if outcome.scroll_ticks != 0
            && let Err(why) = self.enigo.scroll(outcome.scroll_ticks, Axis::Vertical)
        {
            eprintln!("Warning: scroll failed ({why})");
        }
        outcome
    }

    fn button(&mut self, direction: Direction) {
        if let Err(why) = self.enigo.button(Button::Left, direction) {
            eprintln!("Warning: left button {direction:?} failed ({why})");
        }
    }

    /// Forgets everything, for the frame after tracking drops out: the next sample is a new hand,
    /// not the old one that moved there, and a pinch held across the dropout is a new gesture.
    /// A drag is released so the button cannot stay stuck down.
    pub fn reset(&mut self) {
        self.filter.reset();
        self.spikes.reset();
        let was_dragging = self.gestures.dragging;
        self.gestures.reset();
        if needs_release(was_dragging, self.dry_run) {
            self.button(Direction::Release);
        }
        self.last_position = None;
    }
}

impl Drop for MouseController {
    fn drop(&mut self) {
        // Safety net: an early return or unwind must not strand a held drag button.
        self.reset();
    }
}

/// Whether tearing down tracking must inject a left-button release: only when a drag is holding
/// the button and the controller is actually driving the OS.
fn needs_release(was_dragging: bool, dry_run: bool) -> bool {
    was_dragging && !dry_run
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: (u32, u32) = (320, 240);
    const DISPLAY: (i32, i32) = (1920, 1080);
    const MID: (f32, f32) = (160.0, 120.0);

    /// Mirroring off, so the expectations below read as pure mapping arithmetic.
    fn mapped(x: f32, y: f32) -> (f32, f32) {
        map_point(x, y, FRAME, DISPLAY, ACTIVE_MARGIN, false)
    }

    fn pointing() -> Posture {
        Posture {
            index_extended: true,
            middle_extended: false,
            middle_folded: true,
            ring_folded: true,
            pinky_folded: true,
        }
    }

    fn scrolling() -> Posture {
        Posture {
            index_extended: true,
            middle_extended: true,
            middle_folded: false,
            ring_folded: true,
            pinky_folded: true,
        }
    }

    /// Stamps for frames `n` milliseconds after an arbitrary origin.
    fn clock() -> impl FnMut(u64) -> Instant {
        let origin = Instant::now();
        move |ms| origin + Duration::from_millis(ms)
    }

    #[test]
    fn the_inset_edges_own_the_screen_corners() {
        // 15% of 320 is 48 px, 15% of 240 is 36 px: pointing there reaches the extreme pixel.
        let (x, y) = mapped(48.0, 36.0);
        assert_eq!(
            (x.round() as i32, y.round() as i32),
            (0, 0),
            "top-left: {x}, {y}"
        );
        let (x, y) = mapped(272.0, 204.0);
        assert_eq!(
            (x.round() as i32, y.round() as i32),
            (1919, 1079),
            "bottom-right: {x}, {y}"
        );
    }

    #[test]
    fn pointing_past_the_frame_edge_clamps_to_the_screen_edge() {
        let (x, y) = mapped(0.0, 0.0);
        assert_eq!(
            (x, y),
            (0.0, 0.0),
            "the frame corner must not overshoot the display"
        );
        let (x, y) = mapped(320.0, 240.0);
        assert_eq!(
            (x.round() as i32, y.round() as i32),
            (1919, 1079),
            "far corner: {x}, {y}"
        );
    }

    #[test]
    fn the_frame_centre_is_the_screen_centre() {
        let (x, y) = mapped(160.0, 120.0);
        assert!(
            (x - 959.5).abs() < 0.001 && (y - 539.5).abs() < 0.001,
            "centre = {x}, {y}"
        );
    }

    #[test]
    fn mirroring_flips_only_the_horizontal_axis() {
        let left = map_point(48.0, 36.0, FRAME, DISPLAY, ACTIVE_MARGIN, true);
        let right = map_point(272.0, 36.0, FRAME, DISPLAY, ACTIVE_MARGIN, true);
        assert_eq!(
            (left.0.round() as i32, left.1.round() as i32),
            (1919, 0),
            "left edge of the frame -> right of the screen"
        );
        assert_eq!(
            (right.0.round() as i32, right.1.round() as i32),
            (0, 0),
            "right edge -> left of the screen"
        );
    }

    #[test]
    fn a_zero_margin_maps_the_frame_onto_the_whole_screen() {
        let (x, y) = map_point(320.0, 240.0, FRAME, DISPLAY, 0.0, false);
        assert_eq!(
            (x.round() as i32, y.round() as i32),
            (1919, 1079),
            "no inset: {x}, {y}"
        );
    }

    #[test]
    fn a_short_pinch_clicks_once_on_release() {
        let mut tracker = GestureTracker::new();
        let mut at = clock();
        tracker.update(0.7, pointing(), MID, at(0));
        tracker.update(0.7, pointing(), MID, at(33));

        // Two consecutive frames below the press threshold confirm the pinch.
        let first = tracker.update(0.2, pointing(), MID, at(50));
        assert!(!first.clicked && !first.pressed && !first.dragging);
        let down = tracker.update(0.2, pointing(), MID, at(66));
        assert!(!down.clicked && !down.pressed && !down.dragging);

        let up = tracker.update(0.7, pointing(), MID, at(140));
        assert!(up.clicked, "release before the hold threshold is a click");
        assert!(!up.pressed && !up.released);

        let after = tracker.update(0.7, pointing(), MID, at(160));
        assert!(!after.clicked, "the release edge fires exactly once");
    }

    #[test]
    fn a_sustained_pinch_presses_drags_and_releases() {
        let mut tracker = GestureTracker::new();
        let mut at = clock();
        tracker.update(0.7, pointing(), MID, at(0));
        tracker.update(0.7, pointing(), MID, at(33));

        let first = tracker.update(0.01, pointing(), MID, at(50));
        assert!(
            first.move_cursor && !first.pressed,
            "a single tight frame must not start a pinch"
        );
        let down = tracker.update(0.01, pointing(), MID, at(66));
        assert!(
            !down.move_cursor && !down.pressed,
            "a fresh pinch holds the cursor and is not a drag yet"
        );

        let press = tracker.update(0.01, pointing(), MID, at(286));
        assert!(press.pressed, "held 220 ms: press the left button");
        assert!(press.dragging && press.move_cursor);

        let moving = tracker.update(0.01, pointing(), MID, at(316));
        assert!(
            moving.move_cursor && !moving.pressed,
            "drag keeps moving, presses once"
        );

        let up = tracker.update(0.7, pointing(), MID, at(366));
        assert!(up.released, "release ends the drag");
        assert!(!up.clicked, "a drag must not also click");
        assert!(!up.dragging);
    }

    #[test]
    fn a_single_sub_threshold_frame_does_not_start_a_pinch() {
        let mut tracker = GestureTracker::new();
        let mut at = clock();
        tracker.update(0.7, pointing(), MID, at(0));
        tracker.update(0.7, pointing(), MID, at(33));

        // One noisy frame below the press threshold: not enough to pinch.
        let noise = tracker.update(0.20, pointing(), MID, at(50));
        assert!(!noise.pressed && !noise.clicked && !noise.dragging);
        assert!(noise.move_cursor, "the cursor keeps following the hand");

        // The finger opens again: nothing was started, so no click on the way out.
        let open = tracker.update(0.70, pointing(), MID, at(66));
        assert!(!open.clicked && !open.pressed && !open.dragging);

        // A second isolated tight frame is not a pinch either.
        let noise2 = tracker.update(0.20, pointing(), MID, at(100));
        assert!(!noise2.clicked);
        let open2 = tracker.update(0.70, pointing(), MID, at(133));
        assert!(!open2.clicked);
    }

    #[test]
    fn pinch_hysteresis_holds_between_the_two_thresholds() {
        let mut tracker = GestureTracker::new();
        let mut at = clock();
        tracker.update(0.7, pointing(), MID, at(0));
        tracker.update(0.7, pointing(), MID, at(33));

        // Two frames below the press threshold (0.35) start the pinch.
        let first = tracker.update(0.30, pointing(), MID, at(50));
        assert!(first.move_cursor);
        let confirmed = tracker.update(0.30, pointing(), MID, at(66));
        assert!(
            !confirmed.move_cursor,
            "the pinch is active after two frames"
        );

        // Drifting into the band between 0.35 and 0.45 keeps the pinch held.
        let band = tracker.update(0.40, pointing(), MID, at(100));
        assert!(
            !band.move_cursor,
            "still pinched inside the hysteresis band"
        );
        assert!(!band.pressed && !band.clicked);

        // Above 0.45 it releases, producing a click for this short hold.
        let released = tracker.update(0.46, pointing(), MID, at(140));
        assert!(
            released.clicked,
            "crossing the release threshold ends the pinch"
        );
        assert!(!released.pressed && !released.released);

        // Re-entering the band without dropping below 0.35 again does not re-pinch.
        let band_again = tracker.update(0.40, pointing(), MID, at(200));
        assert!(
            band_again.move_cursor,
            "0.40 is above the press threshold, so it does not start a new pinch"
        );

        // A single tight frame is debounced; the second confirms the new pinch.
        let single = tracker.update(0.30, pointing(), MID, at(233));
        assert!(single.move_cursor);
        let second = tracker.update(0.30, pointing(), MID, at(266));
        assert!(!second.move_cursor, "two tight frames start a new pinch");
    }

    #[test]
    fn releasing_a_dragging_pinch_emits_the_button_release() {
        let mut tracker = GestureTracker::new();
        let mut at = clock();
        tracker.update(0.7, pointing(), MID, at(0));
        tracker.update(0.7, pointing(), MID, at(33));
        tracker.update(0.30, pointing(), MID, at(50));
        tracker.update(0.30, pointing(), MID, at(66));
        let press = tracker.update(0.30, pointing(), MID, at(300));
        assert!(press.pressed && press.dragging);

        // Inside the hysteresis band the drag stays held and no release is emitted.
        let held = tracker.update(0.40, pointing(), MID, at(333));
        assert!(held.dragging && !held.released && !held.pressed);

        let up = tracker.update(0.50, pointing(), MID, at(366));
        assert!(up.released, "crossing the release threshold emits release");
        assert!(!up.dragging && !up.clicked);
    }

    #[test]
    fn two_fingers_scroll_vertically_without_moving_the_cursor() {
        let mut tracker = GestureTracker::new();
        let mut at = clock();
        tracker.update(0.7, scrolling(), (160.0, 100.0), at(0));
        let settled = tracker.update(0.7, scrolling(), (160.0, 100.0), at(33));
        assert_eq!(settled.gesture, Gesture::Scrolling);
        assert!(!settled.move_cursor, "scrolling locks the cursor");

        let mut ticks = 0;
        let mut y = 100.0;
        for ms in [66, 100, 133, 166, 200, 233] {
            y -= 15.0;
            let out = tracker.update(0.7, scrolling(), (160.0, y), at(ms));
            assert_eq!(out.gesture, Gesture::Scrolling);
            assert!(
                !out.move_cursor,
                "vertical scroll must not drift the cursor"
            );
            ticks += out.scroll_ticks;
        }
        assert!(ticks > 0, "moving the hand up scrolls up, ticks = {ticks}");

        // Let the smoothing catch up with the final height first: its tail is still a real upward
        // move. Then horizontal travel alone must not emit vertical ticks.
        let mut ms = 233;
        for _ in 0..20 {
            ms += 33;
            if tracker
                .update(0.7, scrolling(), (160.0, y), at(ms))
                .scroll_ticks
                == 0
            {
                break;
            }
        }
        let mut x = 160.0;
        for _ in 0..2 {
            ms += 33;
            x += 20.0;
            let out = tracker.update(0.7, scrolling(), (x, y), at(ms));
            assert_eq!(out.scroll_ticks, 0);
            assert!(!out.move_cursor);
        }
    }

    #[test]
    fn one_frame_posture_flickers_do_not_change_the_mode() {
        let mut tracker = GestureTracker::new();
        let mut at = clock();
        tracker.update(0.7, pointing(), MID, at(0));
        let pointing_frame = tracker.update(0.7, pointing(), MID, at(33));
        assert_eq!(pointing_frame.gesture, Gesture::Pointing);

        let flicker = tracker.update(0.7, scrolling(), (160.0, 100.0), at(66));
        assert_eq!(
            flicker.gesture,
            Gesture::Pointing,
            "a single scrolling frame is ignored"
        );
        assert_eq!(flicker.scroll_ticks, 0);

        let back = tracker.update(0.7, pointing(), MID, at(100));
        assert_eq!(back.gesture, Gesture::Pointing);

        // Two consecutive scrolling frames are still inside the pointing hold...
        let first = tracker.update(0.7, scrolling(), (160.0, 100.0), at(133));
        let second = tracker.update(0.7, scrolling(), (160.0, 100.0), at(166));
        assert_eq!(first.gesture, Gesture::Pointing);
        assert_eq!(second.gesture, Gesture::Pointing);
        // ...and the third consecutive non-pointing frame commits the scrolling mode.
        let committed = tracker.update(0.7, scrolling(), (160.0, 100.0), at(200));
        assert_eq!(committed.gesture, Gesture::Scrolling);
    }

    #[test]
    fn noisy_one_or_two_frame_flickers_do_not_interrupt_pointing() {
        let mut tracker = GestureTracker::new();
        let mut at = clock();
        tracker.update(0.7, pointing(), MID, at(0));
        let active = tracker.update(0.7, pointing(), MID, at(33));
        assert_eq!(active.gesture, Gesture::Pointing);
        assert!(active.move_cursor);

        // A single non-pointing frame keeps pointing active and the cursor moving.
        let one = tracker.update(0.7, Posture::default(), MID, at(66));
        assert_eq!(one.gesture, Gesture::Pointing);
        assert!(
            one.move_cursor,
            "a 1-frame flicker must not freeze the cursor"
        );

        // Back to pointing resets the pending count.
        let back = tracker.update(0.7, pointing(), MID, at(100));
        assert_eq!(back.gesture, Gesture::Pointing);

        // Two consecutive non-pointing frames are still tolerated.
        let first = tracker.update(0.7, Posture::default(), MID, at(133));
        let second = tracker.update(0.7, Posture::default(), MID, at(166));
        assert_eq!(first.gesture, Gesture::Pointing);
        assert_eq!(second.gesture, Gesture::Pointing);
        assert!(
            second.move_cursor,
            "a 2-frame flicker must not freeze the cursor"
        );

        // The third consecutive non-pointing frame lets go and freezes the cursor.
        let third = tracker.update(0.7, Posture::default(), MID, at(200));
        assert_eq!(third.gesture, Gesture::Idle);
        assert!(
            !third.move_cursor,
            "three non-pointing frames freeze the cursor"
        );
    }

    #[test]
    fn resetting_a_drag_releases_the_held_button() {
        // The pause/quit/lost-hand path resets the controller; only a real drag with a live
        // controller needs the injected release, and a dry run must never touch the OS.
        assert!(needs_release(true, false));
        assert!(!needs_release(true, true));
        assert!(!needs_release(false, false));

        let mut tracker = GestureTracker::new();
        let mut at = clock();
        tracker.update(0.7, pointing(), MID, at(0));
        tracker.update(0.7, pointing(), MID, at(33));
        tracker.update(0.3, pointing(), MID, at(50));
        tracker.update(0.3, pointing(), MID, at(66));
        let press = tracker.update(0.3, pointing(), MID, at(300));
        assert!(press.pressed && tracker.dragging);

        tracker.reset();
        assert!(!tracker.dragging, "reset clears the held button state");
        let after = tracker.update(0.7, pointing(), MID, at(333));
        assert!(!after.dragging && !after.released && !after.pressed);
    }

    #[test]
    fn a_long_pinch_without_an_intermediate_frame_still_drags() {
        let mut tracker = GestureTracker::new();
        let mut at = clock();
        tracker.update(0.7, pointing(), MID, at(0));
        tracker.update(0.7, pointing(), MID, at(33));
        tracker.update(0.01, pointing(), MID, at(50));
        tracker.update(0.01, pointing(), MID, at(66));

        // Release arrives after the hold threshold without a frame in between.
        let up = tracker.update(0.7, pointing(), MID, at(400));
        assert!(up.pressed && up.released);
        assert!(!up.clicked);
    }

    #[test]
    fn a_single_frame_spike_is_rejected_until_confirmed() {
        let mut guard = SpikeGuard::new();
        assert_eq!(guard.step(160.0, 120.0, 320, 240), (160.0, 120.0));
        assert_eq!(guard.step(162.0, 121.0, 320, 240), (162.0, 121.0));

        // 98 px horizontally is > 0.25 frame widths: a teleport, so hold the last point.
        let held = guard.step(260.0, 120.0, 320, 240);
        assert_eq!(held, (162.0, 121.0), "the spike must not reach the cursor");

        // The next frame lands back near the hand: the spike never happened.
        assert_eq!(guard.step(163.0, 121.0, 320, 240), (163.0, 121.0));
        assert_eq!(guard.step(164.0, 121.0, 320, 240), (164.0, 121.0));
    }

    #[test]
    fn a_sustained_two_frame_jump_is_accepted() {
        let mut guard = SpikeGuard::new();
        assert_eq!(guard.step(40.0, 120.0, 320, 240), (40.0, 120.0));

        // First frame of a genuine jump is held...
        assert_eq!(guard.step(240.0, 120.0, 320, 240), (40.0, 120.0));
        // ...and the following frame near the same place confirms it.
        assert_eq!(guard.step(242.0, 121.0, 320, 240), (242.0, 121.0));

        // Normal motion continues immediately after confirmation.
        assert_eq!(guard.step(243.0, 121.0, 320, 240), (243.0, 121.0));
    }

    #[test]
    fn a_reset_lets_the_next_sample_seed_without_confirmation() {
        let mut guard = SpikeGuard::new();
        guard.step(40.0, 120.0, 320, 240);
        guard.reset();
        assert_eq!(guard.step(300.0, 30.0, 320, 240), (300.0, 30.0));
    }
}
