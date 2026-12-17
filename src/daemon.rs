//! System tray icon, global pause/resume hotkey, and the control state shared with the capture
//! loop.
//!
//! The tray and hotkey need an OS event loop on the thread that creates them, so they live on a
//! dedicated control thread. The capture loop polls [`Control`] every frame: pausing resets the
//! pointer (which releases a held drag button) and parks the capture loop until resumed.

use anyhow::{Context, Result, anyhow};
use global_hotkey::GlobalHotKeyEvent;
use global_hotkey::GlobalHotKeyManager;
use global_hotkey::HotKeyState;
use global_hotkey::hotkey::HotKey;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, TrayIcon, TrayIconBuilder};

/// How often the control thread drains OS messages and syncs the tray with the capture loop.
const CONTROL_POLL_INTERVAL: Duration = Duration::from_millis(50);
/// Generated icon edge length in pixels.
const ICON_SIZE: u32 = 32;
/// Active tracking: green.
const ICON_ACTIVE: [u8; 4] = [46, 204, 113, 255];
/// Paused or no hand tracked: amber.
const ICON_IDLE: [u8; 4] = [241, 196, 15, 255];

/// Pause/quit/activity flags shared between the control thread and the capture loop.
pub struct Control {
    paused: AtomicBool,
    quit: AtomicBool,
    active: AtomicBool,
}

impl Control {
    pub fn new(start_paused: bool) -> Self {
        Self {
            paused: AtomicBool::new(start_paused),
            quit: AtomicBool::new(false),
            active: AtomicBool::new(false),
        }
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Relaxed);
        if paused {
            self.active.store(false, Ordering::Relaxed);
        }
    }

    /// Flips pause state and returns whether tracking is now paused.
    pub fn toggle_pause(&self) -> bool {
        let paused = !self.is_paused();
        self.set_paused(paused);
        paused
    }

    /// Marks whether a hand is currently tracked; paused always reads as inactive.
    pub fn set_active(&self, active: bool) {
        self.active
            .store(active && !self.is_paused(), Ordering::Relaxed);
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed) && !self.is_paused()
    }

    pub fn request_quit(&self) {
        self.quit.store(true, Ordering::Relaxed);
    }

    pub fn is_quit_requested(&self) -> bool {
        self.quit.load(Ordering::Relaxed)
    }
}

/// Parses a config hotkey spec such as `Ctrl+Alt+P`.
pub fn parse_hotkey(spec: &str) -> Result<HotKey> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(anyhow!(
            "toggle_hotkey is empty; expected something like \"Ctrl+Alt+P\""
        ));
    }
    trimmed
        .parse::<HotKey>()
        .map_err(|why| anyhow!("invalid toggle_hotkey {trimmed:?}: {why}"))
}

/// Spawns the tray/hotkey thread. Fails fast on an unparseable hotkey; tray or hotkey registration
/// problems at runtime are reported without stopping cursor control.
pub fn spawn(control: Arc<Control>, config_path: PathBuf, hotkey_spec: &str) -> Result<()> {
    let hotkey = parse_hotkey(hotkey_spec)?;
    let spec = hotkey_spec.trim().to_string();
    std::thread::Builder::new()
        .name("vision-pointer-tray".into())
        .spawn(move || {
            if let Err(why) = run_control(&control, &config_path, hotkey, &spec) {
                eprintln!("Warning: tray controls unavailable: {why:#}");
            }
        })
        .context("Failed to start the tray control thread")?;
    Ok(())
}

fn run_control(
    control: &Control,
    config_path: &Path,
    hotkey: HotKey,
    hotkey_spec: &str,
) -> Result<()> {
    #[cfg(target_os = "linux")]
    gtk::init().map_err(|why| anyhow!("GTK init failed: {why}"))?;

    let pause_item = MenuItem::with_id("toggle-pause", "Pause Tracking", true, None);
    let config_item = MenuItem::with_id("open-config", "Open Config File", true, None);
    let quit_item = MenuItem::with_id("quit", "Quit", true, None);
    let menu = Menu::new();
    menu.append_items(&[
        &pause_item,
        &PredefinedMenuItem::separator(),
        &config_item,
        &quit_item,
    ])
    .map_err(|why| anyhow!("menu build failed: {why}"))?;

    let tray: TrayIcon = TrayIconBuilder::new()
        .with_tooltip(tooltip(false, false, hotkey_spec))
        .with_icon(icon_for(false))
        .with_menu(Box::new(menu))
        .with_menu_on_left_click(true)
        .build()
        .map_err(|why| anyhow!("tray icon failed: {why}"))?;

    let manager =
        GlobalHotKeyManager::new().map_err(|why| anyhow!("global hotkey manager failed: {why}"))?;
    if let Err(why) = manager.register(hotkey) {
        eprintln!("Warning: could not register global hotkey {hotkey_spec} ({why})");
    }

    let mut shown_paused = false;
    let mut shown_active = false;
    loop {
        pump_messages();
        while let Ok(event) = MenuEvent::receiver().try_recv() {
            if event.id == *pause_item.id() {
                control.toggle_pause();
            } else if event.id == *config_item.id() {
                open_config(config_path);
            } else if event.id == *quit_item.id() {
                control.request_quit();
            }
        }
        while let Ok(event) = GlobalHotKeyEvent::receiver().try_recv() {
            if event.id == hotkey.id() && event.state == HotKeyState::Pressed {
                control.toggle_pause();
            }
        }
        if control.is_quit_requested() {
            break;
        }

        let paused = control.is_paused();
        let active = control.is_active();
        if paused != shown_paused || active != shown_active {
            shown_paused = paused;
            shown_active = active;
            pause_item.set_text(if paused {
                "Resume Tracking"
            } else {
                "Pause Tracking"
            });
            let _ = tray.set_icon(Some(icon_for(active)));
            let _ = tray.set_tooltip(Some(tooltip(paused, active, hotkey_spec)));
        }
        std::thread::sleep(CONTROL_POLL_INTERVAL);
    }

    drop(tray);
    let _ = manager.unregister(hotkey);
    Ok(())
}

/// Generated RGBA tray icon: green while tracking, amber while paused or idle.
fn icon_rgba(active: bool) -> Vec<u8> {
    let color = if active { ICON_ACTIVE } else { ICON_IDLE };
    let mut pixels = vec![0u8; (ICON_SIZE * ICON_SIZE * 4) as usize];
    let center = (ICON_SIZE as f32 - 1.0) / 2.0;
    let radius = ICON_SIZE as f32 / 2.0 - 2.0;
    for y in 0..ICON_SIZE {
        for x in 0..ICON_SIZE {
            let dx = x as f32 - center;
            let dy = y as f32 - center;
            if dx * dx + dy * dy <= radius * radius {
                let offset = ((y * ICON_SIZE + x) * 4) as usize;
                pixels[offset..offset + 4].copy_from_slice(&color);
            }
        }
    }
    pixels
}

fn icon_for(active: bool) -> Icon {
    Icon::from_rgba(icon_rgba(active), ICON_SIZE, ICON_SIZE)
        .expect("fixed icon dimensions are valid")
}

fn tooltip(paused: bool, active: bool, hotkey_spec: &str) -> String {
    let state = if paused {
        "paused"
    } else if active {
        "tracking"
    } else {
        "idle"
    };
    format!("vision-pointer - {state} (toggle: {hotkey_spec})")
}

fn open_config(path: &Path) {
    let spawned = if cfg!(target_os = "windows") {
        std::process::Command::new("explorer").arg(path).spawn()
    } else if cfg!(target_os = "macos") {
        std::process::Command::new("open").arg(path).spawn()
    } else {
        std::process::Command::new("xdg-open").arg(path).spawn()
    };
    if let Err(why) = spawned {
        eprintln!(
            "Warning: could not open config file {} ({why})",
            path.display()
        );
    }
}

/// Drains pending OS messages once without blocking.
#[cfg(target_os = "windows")]
fn pump_messages() {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        DispatchMessageW, MSG, PM_REMOVE, PeekMessageW, TranslateMessage,
    };
    // SAFETY: `msg` is a valid MSG buffer and these calls only inspect the current thread's queue.
    unsafe {
        let mut msg: MSG = std::mem::zeroed();
        while PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

#[cfg(target_os = "linux")]
fn pump_messages() {
    while gtk::events_pending() {
        gtk::main_iteration_do(false);
    }
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn pump_messages() {}

#[cfg(test)]
mod tests {
    use super::*;
    use global_hotkey::hotkey::{Code, Modifiers};

    #[test]
    fn hotkey_spec_parses_ctrl_alt_p() {
        let hotkey = parse_hotkey("Ctrl+Alt+P").expect("default hotkey parses");
        assert_eq!(hotkey.mods, Modifiers::CONTROL | Modifiers::ALT);
        assert_eq!(hotkey.key, Code::KeyP);
        assert_eq!(
            parse_hotkey("  ctrl + alt + p  ").expect("spaced lowercase parses"),
            hotkey
        );
        assert!(parse_hotkey("Ctrl+Alt+NotAKey").is_err());
        assert!(parse_hotkey("   ").is_err());
    }

    #[test]
    fn pause_and_resume_toggle_the_control_state() {
        let control = Control::new(false);
        assert!(!control.is_paused());
        assert!(!control.is_active());

        control.set_active(true);
        assert!(control.is_active());

        assert!(control.toggle_pause(), "first toggle pauses");
        assert!(control.is_paused());
        assert!(!control.is_active(), "pausing clears activity");
        control.set_active(true);
        assert!(!control.is_active(), "paused stays inactive");

        assert!(!control.toggle_pause(), "second toggle resumes");
        assert!(!control.is_paused());
        control.set_active(true);
        assert!(control.is_active());

        control.request_quit();
        assert!(control.is_quit_requested());

        let started_paused = Control::new(true);
        assert!(started_paused.is_paused());
        assert!(!started_paused.toggle_pause());
    }

    #[test]
    fn tray_icon_is_green_when_active_and_amber_otherwise() {
        let green = icon_rgba(true);
        let amber = icon_rgba(false);
        let len = (ICON_SIZE * ICON_SIZE * 4) as usize;
        assert_eq!(green.len(), len);
        assert_eq!(amber.len(), len);

        let center = (((ICON_SIZE / 2) * ICON_SIZE + ICON_SIZE / 2) * 4) as usize;
        assert_eq!(&green[center..center + 4], &ICON_ACTIVE);
        assert_eq!(&amber[center..center + 4], &ICON_IDLE);
        assert_eq!(green[3], 0, "corner is transparent");
        assert_eq!(amber[3], 0, "corner is transparent");
    }
}
