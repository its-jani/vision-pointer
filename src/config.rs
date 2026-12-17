//! External configuration loaded from the platform config directory.
//!
//! The daemon owns a small TOML file (`vision-pointer/config.toml` under `APPDATA` or
//! `XDG_CONFIG_HOME`) holding the values that used to be constants: which camera to open, the
//! pointer calibration, and the idle throttle. A missing file is generated with commented
//! defaults on first run; CLI flags override whatever the file says.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Default global shortcut that toggles pause/resume.
pub const DEFAULT_HOTKEY: &str = "Ctrl+Alt+P";

/// Runtime tuning, one field per knob that used to be a constant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Camera device index handed to the capture backend.
    pub camera_index: u32,
    /// Fraction of the frame, measured from each edge, that maps outside the screen.
    pub active_margin: f32,
    /// Palm-normalized thumb-to-index gap below which a pinch presses.
    pub pinch_press_ratio: f32,
    /// Palm-normalized gap above which a held pinch releases (hysteresis: looser than press).
    pub pinch_release_ratio: f32,
    /// Shortest spacing between injected clicks, in milliseconds.
    pub pinch_cooldown_ms: u64,
    /// A pinch held at least this long becomes a drag, in milliseconds.
    pub drag_hold_ms: u64,
    /// Smoothed two-finger travel (frame pixels) per scroll wheel tick.
    pub scroll_sensitivity: f64,
    /// 1-Euro position cutoff at zero velocity, in Hz.
    pub min_cutoff: f64,
    /// 1-Euro response to hand speed, in cutoff Hz per pixel/second.
    pub beta: f64,
    /// Seconds without a hand before the pipeline throttles to ~10 FPS.
    pub idle_timeout_secs: u64,
    /// Mirror the horizontal axis so the cursor follows the hand like a touch screen.
    pub invert_x: bool,
    /// Start with pointer tracking paused; resume from the tray or the hotkey.
    pub start_paused: bool,
    /// Global shortcut that toggles pause/resume, e.g. `Ctrl+Alt+P`.
    pub toggle_hotkey: String,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            camera_index: 0,
            active_margin: 0.15,
            pinch_press_ratio: 0.35,
            pinch_release_ratio: 0.45,
            pinch_cooldown_ms: 300,
            drag_hold_ms: 220,
            scroll_sensitivity: 15.0,
            min_cutoff: 1.2,
            beta: 0.015,
            idle_timeout_secs: 3,
            invert_x: true,
            start_paused: false,
            toggle_hotkey: DEFAULT_HOTKEY.to_string(),
        }
    }
}

impl Config {
    /// Clamps values that would produce a degenerate mapping or filter.
    pub fn sanitize(&mut self) {
        self.active_margin = self.active_margin.clamp(0.0, 0.45);
        self.pinch_press_ratio = self.pinch_press_ratio.clamp(0.0, 1.0);
        self.pinch_release_ratio = self.pinch_release_ratio.clamp(0.0, 2.0);
        // Hysteresis needs the release edge at or above the press edge.
        self.pinch_release_ratio = self.pinch_release_ratio.max(self.pinch_press_ratio);
        self.scroll_sensitivity = self.scroll_sensitivity.max(0.001);
        self.min_cutoff = self.min_cutoff.max(0.0);
        self.beta = self.beta.max(0.0);
        self.toggle_hotkey = self.toggle_hotkey.trim().to_string();
        if self.toggle_hotkey.is_empty() {
            self.toggle_hotkey = DEFAULT_HOTKEY.to_string();
        }
    }
}

/// `APPDATA` on Windows, `XDG_CONFIG_HOME` (or `~/.config`) elsewhere, then
/// `vision-pointer/config.toml`.
pub fn default_path() -> PathBuf {
    std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from))
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
        .unwrap_or_else(|| PathBuf::from("."))
        .join("vision-pointer")
        .join("config.toml")
}

/// Path the daemon reads and writes: an explicit `--config` path, or [`default_path`].
pub fn resolve_path(path: Option<&Path>) -> PathBuf {
    path.map_or_else(default_path, Path::to_path_buf)
}

/// Reads `path`, or the platform default when `path` is `None`. A missing file is created from
/// [`default_toml`]; unusable files are reported with their path and fail the run.
pub fn load(path: Option<&Path>) -> Result<Config> {
    let path = resolve_path(path);
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => {
            if let Err(why) = write_default(&path) {
                eprintln!(
                    "Warning: could not write default configuration to {} ({why}); using defaults",
                    path.display()
                );
            } else {
                println!("Wrote default configuration to {}", path.display());
            }
            return Ok(Config::default());
        }
        Err(why) => {
            return Err(why).with_context(|| format!("Failed to read {}", path.display()));
        }
    };

    let mut config: Config =
        toml::from_str(&text).with_context(|| format!("Failed to parse {}", path.display()))?;
    config.sanitize();
    Ok(config)
}

fn write_default(path: &Path) -> Result<()> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create {}", parent.display()))?;
    }
    fs::write(path, default_toml()).with_context(|| format!("Failed to write {}", path.display()))
}

/// Commented file written on first run. Values are interpolated from [`Config::default`] so the
/// template cannot drift from the code.
pub fn default_toml() -> String {
    let defaults = Config::default();
    format!(
        r#"# vision-pointer configuration (generated on first run).
# Restart the daemon after editing.

# Camera device index passed to the capture backend.
camera_index = {camera_index}

# Fraction of each frame edge that maps outside the screen (0.0 - 0.45).
active_margin = {active_margin:.3}

# Palm-normalized thumb/index gap (gap / wrist-to-middle-MCP) below which a pinch presses.
pinch_press_ratio = {pinch_press_ratio:.2}

# Gap above which a held pinch releases; looser than the press threshold (hysteresis).
pinch_release_ratio = {pinch_release_ratio:.2}

# Minimum spacing between clicks, in milliseconds.
pinch_cooldown_ms = {pinch_cooldown_ms}

# A pinch held at least this long becomes a drag, in milliseconds.
drag_hold_ms = {drag_hold_ms}

# Smoothed two-finger travel (frame pixels) per scroll wheel tick.
scroll_sensitivity = {scroll_sensitivity:.1}

# 1-Euro filter cutoff at rest, in Hz. Higher tracks faster; lower smooths more.
min_cutoff = {min_cutoff:.3}

# 1-Euro speed response: extra cutoff per pixel/second of movement.
beta = {beta:.3}

# Seconds without a hand before the pipeline throttles to ~10 FPS.
idle_timeout_secs = {idle_timeout_secs}

# Mirror the horizontal axis so the cursor follows the hand like a touch screen.
invert_x = {invert_x}

# Start paused; resume from the tray menu or the global hotkey.
start_paused = {start_paused}

# Global shortcut that toggles pause/resume.
toggle_hotkey = "{toggle_hotkey}"
"#,
        camera_index = defaults.camera_index,
        active_margin = defaults.active_margin,
        pinch_press_ratio = defaults.pinch_press_ratio,
        pinch_release_ratio = defaults.pinch_release_ratio,
        pinch_cooldown_ms = defaults.pinch_cooldown_ms,
        drag_hold_ms = defaults.drag_hold_ms,
        scroll_sensitivity = defaults.scroll_sensitivity,
        min_cutoff = defaults.min_cutoff,
        beta = defaults.beta,
        idle_timeout_secs = defaults.idle_timeout_secs,
        invert_x = defaults.invert_x,
        start_paused = defaults.start_paused,
        toggle_hotkey = defaults.toggle_hotkey,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f32, expected: f32) -> bool {
        (actual - expected).abs() < f32::EPSILON
    }

    #[test]
    fn defaults_match_the_calibrated_pointer() {
        let config = Config::default();
        assert_eq!(config.camera_index, 0);
        assert!(close(config.active_margin, 0.15));
        assert!(close(config.pinch_press_ratio, 0.35));
        assert!(close(config.pinch_release_ratio, 0.45));
        assert_eq!(config.pinch_cooldown_ms, 300);
        assert_eq!(config.drag_hold_ms, 220);
        assert_eq!(config.scroll_sensitivity, 15.0);
        assert_eq!(config.min_cutoff, 1.2);
        assert_eq!(config.beta, 0.015);
        assert_eq!(config.idle_timeout_secs, 3);
        assert!(config.invert_x);
        assert!(!config.start_paused);
        assert_eq!(config.toggle_hotkey, DEFAULT_HOTKEY);
    }

    #[test]
    fn default_config_serializes_and_round_trips() {
        let config = Config::default();
        let text = toml::to_string(&config).expect("serialize defaults");
        let parsed: Config = toml::from_str(&text).expect("parse serialized defaults");
        assert_eq!(parsed, config);
    }

    #[test]
    fn the_generated_template_parses_back_to_the_defaults() {
        let parsed: Config = toml::from_str(&default_toml()).expect("template is valid TOML");
        assert_eq!(parsed, Config::default());
        assert!(default_toml().contains('#'), "the template is commented");
    }

    #[test]
    fn partial_toml_keeps_the_other_defaults() {
        let parsed: Config =
            toml::from_str("camera_index = 2\nactive_margin = 0.3\n").expect("partial TOML");
        assert_eq!(parsed.camera_index, 2);
        assert!(close(parsed.active_margin, 0.3));
        assert_eq!(
            parsed.pinch_press_ratio,
            Config::default().pinch_press_ratio
        );
        assert_eq!(
            parsed.pinch_release_ratio,
            Config::default().pinch_release_ratio
        );
        assert_eq!(parsed.drag_hold_ms, Config::default().drag_hold_ms);
        assert_eq!(
            parsed.scroll_sensitivity,
            Config::default().scroll_sensitivity
        );
        assert_eq!(parsed.invert_x, Config::default().invert_x);
    }

    #[test]
    fn out_of_range_values_are_clamped() {
        let mut config = Config {
            active_margin: 2.0,
            pinch_press_ratio: 5.0,
            pinch_release_ratio: -1.0,
            scroll_sensitivity: 0.0,
            min_cutoff: -5.0,
            beta: -1.0,
            ..Config::default()
        };
        config.sanitize();
        assert!(close(config.active_margin, 0.45));
        assert!(close(config.pinch_press_ratio, 1.0));
        assert!(
            close(config.pinch_release_ratio, 1.0),
            "release is clamped and never tighter than press"
        );
        assert_eq!(config.scroll_sensitivity, 0.001);
        assert_eq!(config.min_cutoff, 0.0);
        assert_eq!(config.beta, 0.0);
    }

    #[test]
    fn blank_hotkey_falls_back_to_the_default() {
        let mut config = Config {
            toggle_hotkey: "   ".to_string(),
            ..Config::default()
        };
        config.sanitize();
        assert_eq!(config.toggle_hotkey, DEFAULT_HOTKEY);
    }

    #[test]
    fn pinch_hysteresis_is_clamped_so_release_is_never_tighter_than_press() {
        let mut config = Config {
            pinch_press_ratio: 0.6,
            pinch_release_ratio: 0.3,
            ..Config::default()
        };
        config.sanitize();
        assert!(close(config.pinch_release_ratio, 0.6));
    }

    #[test]
    fn old_pinch_threshold_key_is_ignored_and_new_ratios_take_defaults() {
        // Config files written before palm-normalized pinch still parse: the unknown old key is
        // ignored, and serde's container default fills the new hysteresis fields.
        let parsed: Config =
            toml::from_str("pinch_threshold = 0.045\n").expect("old TOML still parses");
        assert_eq!(
            parsed.pinch_press_ratio,
            Config::default().pinch_press_ratio
        );
        assert_eq!(
            parsed.pinch_release_ratio,
            Config::default().pinch_release_ratio
        );
    }

    #[test]
    fn a_missing_file_is_created_with_the_defaults() {
        let dir =
            std::env::temp_dir().join(format!("vision-pointer-config-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("nested").join("config.toml");

        let loaded = load(Some(&path)).expect("missing config is generated");

        assert_eq!(loaded, Config::default());
        assert!(path.is_file(), "{} was not written", path.display());
        let _ = fs::remove_dir_all(&dir);
    }
}
