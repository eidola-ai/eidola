//! Circadian — Eidola's theme.
//!
//! Two axes, resolved together in [`resolve`] and applied by
//! [`apply`]:
//!
//! - **Day/night** ([`AppearanceSetting`], config key `appearance`): which
//!   palette family is active. `system` (default) tracks the OS light/dark
//!   appearance; `day` / `night` pin one family; `auto` follows the sun —
//!   day is between (timezone-approximated) sunrise and sunset, or the
//!   fixed 06:00–18:00 window without geography.
//! - **Time of day** ([`TimeOfDayTint`], config key `time_of_day_tint`):
//!   `on` follows the sun — the palette takes on the [`LightCharacter`] of
//!   the light right now: bluish around sunrise, neutral at solar
//!   noon/midnight, warm orange around sunset. `off` pins the character to
//!   the user's `light_character` config choice instead.
//!
//! **Geography from the timezone** ([`crate::solar`]): the IANA zone name
//! resolves to representative coordinates via the OS's own tzdb tables,
//! and the sunrise equation turns those into today's [`DayPhases`] — no
//! location permission, no network. [`canonical_hour`] then warps wall
//! time so actual sunrise lands at canonical 06:00 and sunset at 18:00,
//! and the fixed slot table reads unchanged on the warped clock. The
//! tinted slots hug the sun's events (±2 canonical hours — the transitions
//! are brief in real light): Dawn (04–06, night+cool), Sunrise (06–08,
//! day+cool), Day (08–16, long neutral), Sunset (16–18, day+warm),
//! Dusk (18–20, night+warm), Night (20–04, long neutral) — six palettes
//! anchored to the real solar day, so December's sunset character arrives
//! near 16:30 and June's near 20:30. Zones without coordinates (`UTC`,
//! `Etc/*`) and polar no-event days degrade to the fixed clock schedule
//! ([`DayPhases::Clock`]). The tinted variants are *derived*, not
//! hand-authored: every color of the neutral palette is blended a few
//! percent toward a per-family blue/ember anchor ([`tinted`]), so the
//! palettes can't drift apart as colors are tuned — except that the day
//! variants tint the near-white paper grounds at a reduced amount
//! ([`DAY_PAPER_SOFT_TINT`]), keeping the sheet continuous with neutral
//! day while the cast reads in the chrome and mid-tones.
//!
//! The driver that puts a palette on screen is shared with the phone app
//! (`eidola_gui_common::theme`). What is here is what only the desktop can
//! tell it: the local civil time, and the sun where the timezone puts it.
//!
//! The base palettes are **neutral** — the light has no cool/warm character
//! at solar noon or solar midnight. Character is applied *only* in the ±2h
//! windows around sunrise and sunset (see `tinted` / `tint_spec`), where the
//! palette shifts cool toward dawn and warm toward dusk. This is the theme's
//! bid at "rootedness" — the chrome tracks the character of real light
//! through the embodied day. The two anchors are fixed backgrounds chosen
//! for the product's "good paper at noon, reading lamp at midnight" feel:
//!
//! - **Day**: `#ffffff` — a neutral near-white paper. Warmth in the base
//!   lives in a few accent *foregrounds* (warm-brown chip labels), never in
//!   the page ground or the chrome; the ground only takes a cast under the
//!   sunrise/sunset tint.
//! - **Night**: `#15191e` (21,25,30) — a cool blue-grey dark. Night
//!   *surfaces* (cards, chips, borders, rows) follow the blue-grey ramp of
//!   the anchor, while *text* stays warm-grey and the brand stays warm
//!   orange — the warm-on-cool tension is deliberate (lamplight on a dark
//!   desk), so don't "fix" it by cooling the foregrounds.
//!
//! An earlier iteration seeded these palettes from the marketing site; the
//! site is no longer the reference — these anchors are.
//!
//! The body font is **Newsreader** (SIL OFL 1.1), shipped as the upstream
//! `productiontype/Newsreader` 16pt static instances and embedded into the
//! binary. We ship six faces — Regular / Italic / Medium / SemiBold / Bold /
//! BoldItalic — because gpui's macOS text system does **not** apply
//! variable-font weight axes: each registered TTF is one face with the
//! properties of its default instance, and `font_kit::matching::find_best_match`
//! picks the closest face per weight request. With only a variable upright +
//! italic registered, every weight request resolved to Regular; with the
//! statics it resolves correctly (prose headings MEDIUM, **bold** BOLD, etc.).
//! Medium (500) is the prose heading weight (see `space_view::prose_style`);
//! without the static face a 500 request would fall back to Regular.
//!
//! Family names: the 16pt statics report `Newsreader 16pt` as their
//! typographic family (nid 16 — the SemiBold needs nid 16 to override its
//! nid 1 = `Newsreader 16pt SemiBold`, which is the canonical workaround for
//! the OS/2 4-style-per-family limit on Windows). The variable TTFs from
//! `google/fonts` reported the family as `Newsreader` and were a different
//! family bucket; we no longer ship them. License text is at
//! `assets/fonts/OFL.txt` in `eidola-theme`, which embeds the faces.

// Re-exported: the palette constructors and the driver's `theme` command
// speak this type; it lives in app-core config because it is also the
// persisted `light_character` setting.
pub use eidola_app_core::config::LightCharacter;
use gpui::{App, Global};

use eidola_gui_common::theme::ThemeHost;
pub use eidola_gui_common::theme::{
    INPUT_PY, apply, apply_fixed, button_label, chrome_override_for_test, font_scale,
    observe_window_appearance, set_settings, settings, start_clock, wire_config,
};
pub use eidola_theme::{
    DayPhases, FONT_FAMILY, ThemeSettings, canonical_hour, character_for_hour, resolve,
};

/// The coordinates of the zone last looked up: the only part of the solar
/// computation worth keeping, since it scans a file. The zone's name is read
/// again each time (a cheap readlink), so travel is picked up.
#[derive(Default)]
struct ZoneCache(Option<(String, Option<(f64, f64)>)>);

impl Global for ZoneCache {}

/// Install the shared driver on this desktop's clock. Call once after
/// `gpui_component::init`.
pub fn install(cx: &mut App) {
    let installed = eidola_gui_common::theme::install(
        ThemeHost {
            now: |sun, cx| {
                let now = local_now();
                let phases = if sun {
                    current_phases(&now, cx)
                } else {
                    DayPhases::Clock
                };
                (now.minutes, phases)
            },
            faces: None,
        },
        cx,
    );
    if let Err(e) = installed {
        eprintln!("eidola-gui: failed to register the Newsreader fonts: {e}");
    }
}

/// A snapshot of local civil time, from `libc::localtime_r` (no chrono
/// dependency; the circadian schedule is about the user's local day,
/// unlike the Record's UTC timestamps).
struct LocalNow {
    /// Minutes since local midnight.
    minutes: f32,
    /// Unix seconds — the solar equation's time input.
    unix: i64,
    /// The current UTC offset, for mapping solar events into local time.
    utc_offset_secs: i32,
}

fn local_now() -> LocalNow {
    let unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let secs = unix as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    // Safety: `secs` and `tm` are valid for the duration of the call.
    unsafe { libc::localtime_r(&secs, &mut tm) };
    LocalNow {
        minutes: (tm.tm_hour * 60 + tm.tm_min) as f32 + tm.tm_sec as f32 / 60.0,
        unix,
        utc_offset_secs: tm.tm_gmtoff as i32,
    }
}

/// Today's [`DayPhases`] from the system timezone, memoizing the tzdb
/// coordinate lookup per zone name in [`ZoneCache`].
fn current_phases(now: &LocalNow, cx: &mut App) -> DayPhases {
    let Some(zone) = crate::solar::system_zone_name() else {
        return DayPhases::Clock;
    };
    let cache = cx.default_global::<ZoneCache>();
    let coords = match &cache.0 {
        Some((cached_zone, coords)) if *cached_zone == zone => *coords,
        _ => {
            let coords = crate::solar::zone_coordinates(&zone);
            cache.0 = Some((zone, coords));
            coords
        }
    };
    let Some((lat, lon)) = coords else {
        return DayPhases::Clock;
    };
    match crate::solar::solar_events(lat, lon, now.unix, now.utc_offset_secs) {
        crate::solar::SolarEvents::Normal { sunrise, sunset } => {
            DayPhases::Solar { sunrise, sunset }
        }
        crate::solar::SolarEvents::PolarDay => DayPhases::PolarDay,
        crate::solar::SolarEvents::PolarNight => DayPhases::PolarNight,
    }
}
