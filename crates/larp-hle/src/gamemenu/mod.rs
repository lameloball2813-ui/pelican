//! The game menu: a trainer in the style of the classic GTA V menus (a
//! banner, a page title with the row count, a column of rows with the
//! picked one lit, toggles, ‹ choices › and a footer), drawn over the game
//! by `larp_gpu::overlay` and driven by F4 or RB + d-pad left, the arrows
//! or d-pad, Enter / A and Backspace / Escape / B.
//!
//! What its rows do is done by the title's own code on the title's thread
//! ([`game`], ported from mandy; [`features`], after modpapi/scripthook-vi's
//! trainer). `LARP_GAME_MENU=0` turns it all off.

mod charswap;
mod devcmd;
mod features;
pub mod game;
mod mem;
mod paint;
mod peds;
mod vehicles;

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub use game::install;

/// The menu's actions, as bits of what is held.
pub const UP: u32 = 1;
pub const DOWN: u32 = 2;
pub const LEFT: u32 = 4;
pub const RIGHT: u32 = 8;
pub const CONFIRM: u32 = 0x10;
pub const BACK: u32 = 0x20;
pub const TOGGLE: u32 = 0x40;

const REPEAT_AFTER: Duration = Duration::from_millis(350);
const REPEAT_EVERY: Duration = Duration::from_millis(85);
/// How often the open menu is painted again for what changes on its own (the clock, the place).
const REFRESH: Duration = Duration::from_millis(500);
/// Saved places the Teleport page offers.
const PLACES: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    Main,
    Player,
    Characters,
    CharGroup(u8),
    Weapons,
    Vehicle,
    Spawner,
    SpawnClass(u8),
    CheatVehicles,
    Teleport,
    TimeWeather,
    World,
    Misc,
    About,
}

impl Page {
    fn title(self) -> &'static str {
        match self {
            Page::Main => "MAIN MENU",
            Page::Player => "PLAYER OPTIONS",
            Page::Characters => "CHANGE CHARACTER",
            Page::CharGroup(i) => peds::GROUPS.get(i as usize).copied().unwrap_or("CHARACTERS"),
            Page::Weapons => "WEAPON OPTIONS",
            Page::Vehicle => "VEHICLE OPTIONS",
            Page::Spawner => "VEHICLE SPAWNER",
            Page::SpawnClass(i) => spawn_classes().get(i as usize).copied().unwrap_or("VEHICLES"),
            Page::CheatVehicles => "CHEAT VEHICLES",
            Page::Teleport => "TELEPORT OPTIONS",
            Page::TimeWeather => "TIME & WEATHER",
            Page::World => "WORLD OPTIONS",
            Page::Misc => "MISC OPTIONS",
            Page::About => "ABOUT",
        }
    }
}

/// The vehicle classes the spawner offers (trains are left out: they need rails).
fn spawn_classes() -> Vec<&'static str> {
    vehicles::CLASSES.iter().copied().filter(|c| *c != "Rail").collect()
}

/// What a row does.
#[derive(Clone)]
enum Kind {
    /// Opens a page.
    Open(Page),
    /// Does something once.
    Act(fn()),
    /// On or off.
    Toggle { get: fn() -> bool, set: fn(bool) },
    /// One of `count`, changed with left and right (and Enter: the next).
    Choice { get: fn() -> usize, count: usize, name: fn(usize) -> String, set: fn(usize) },
    /// Text only.
    Info(fn() -> String),
    /// A feature of [`features`], by its id.
    Feat(&'static str),
    /// A vehicle to spawn: its model key and model name.
    Spawn(u64, &'static str),
    /// A character to play as: its model key, shown name and model name.
    Become(u64, &'static str, &'static str),
}

#[derive(Clone)]
struct Item {
    label: String,
    kind: Kind,
    help: &'static str,
}

fn item(label: impl Into<String>, kind: Kind, help: &'static str) -> Item {
    Item { label: label.into(), kind, help }
}

fn feat(id: &'static str) -> Item {
    match features::feature(id) {
        Some(f) => item(f.label, Kind::Feat(id), f.help),
        None => item(format!("? {id}"), Kind::Info(String::new), ""),
    }
}

fn feats(ids: &[&'static str]) -> Vec<Item> {
    ids.iter().map(|id| feat(id)).collect()
}

/// The hour the time page's row shows and sets.
static HOUR: Mutex<Option<usize>> = Mutex::new(None);
/// The wanted level the Player page's row shows before the game answers.
static WANTED_PICK: Mutex<Option<usize>> = Mutex::new(None);

fn vehicle_cheat(n: u32) {
    game::ask(game::Request::Cheat(game::CHEAT_VEHICLES + n));
}

fn items(page: Page) -> Vec<Item> {
    use Kind::*;
    match page {
        Page::Main => vec![
            item("Player", Open(Page::Player), "God mode, health, wanted level, movement."),
            item("Change Character", Open(Page::Characters), "Play as any of the game's 1,100+ characters and animals."),
            item("Weapons", Open(Page::Weapons), "Ammo and weapon loadouts."),
            item("Vehicle Spawner", Open(Page::Spawner), "Any of the game's 300+ vehicles, by class."),
            item("Vehicle", Open(Page::Vehicle), "Repair, god mode, boost, doors, lights."),
            item("Teleport", Open(Page::Teleport), "Waypoint, steps, saved places."),
            item("Time & Weather", Open(Page::TimeWeather), "Clock, slow motion, weather."),
            item("World", Open(Page::World), "Traffic, pedestrians, police, explosions."),
            item("Misc", Open(Page::Misc), "Camera, colour filters, radio."),
            item("About", Open(Page::About), "What this menu is and what it can do."),
        ],
        Page::Player => {
            let mut v = vec![
                item(
                    "God Mode",
                    Toggle { get: game::god, set: game::set_god },
                    "You can't be hurt. Kept on after you die or switch character.",
                ),
                feat("heal"),
                item(
                    "Health & Armour Cheat",
                    Act(|| game::ask(game::Request::Cheat(game::CHEAT_HEALTH))),
                    "The game's own health and armour cheat.",
                ),
            ];
            v.extend(feats(&["keep_health", "max_health", "no_damage"]));
            v.push(item(
                "Wanted Level",
                Choice {
                    get: || {
                        let w = game::wanted();
                        if w >= 0 { w as usize } else { WANTED_PICK.lock().unwrap_or_else(|e| e.into_inner()).unwrap_or(0) }
                    },
                    count: 7,
                    name: |n| if n == 0 { "None".into() } else { "★".repeat(n) },
                    set: |n| {
                        *WANTED_PICK.lock().unwrap_or_else(|e| e.into_inner()) = Some(n);
                        game::ask(game::Request::Wanted(n as i32));
                    },
                },
                "Left and right set the stars.",
            ));
            v.push(item("Clear Wanted Level", Act(|| game::ask(game::Request::Wanted(0))), "The police lose interest."));
            v.push(item(
                "Never Wanted",
                Toggle { get: game::never_wanted, set: game::set_never_wanted },
                "The wanted level is cleared whenever it rises.",
            ));
            v.extend(feats(&[
                "wanted_off",
                "police_ignore",
                "everyone_ignore",
                "invisible",
                "no_ragdoll",
                "stamina",
                "fast_run",
                "jump",
                "launch",
                "breath",
                "ability",
                "freeze",
                "no_collision",
                "clean",
                "extinguish",
                "bring_second",
                "suicide",
            ]));
            v
        }
        Page::Characters => {
            let mut v: Vec<Item> = [("player_story000_01", "Be Jason"), ("player_story000_00", "Be Lucia")]
                .iter()
                .filter_map(|(model, label)| {
                    peds::PEDS.iter().find(|p| p.2 == *model).map(|p| item(*label, Become(p.3, p.1, p.2), "Back to a story character, at once."))
                })
                .collect();
            v.push(feat("niko"));
            for (i, group) in peds::GROUPS.iter().enumerate() {
                let count = peds::PEDS.iter().filter(|p| p.0 == *group).count();
                if count > 0 {
                    v.push(item(format!("{group} ({count})"), Open(Page::CharGroup(i as u8)), "Pick one to play as them."));
                }
            }
            v
        }
        Page::CharGroup(i) => {
            let group = peds::GROUPS.get(i as usize).copied().unwrap_or("");
            peds::PEDS
                .iter()
                .filter(|p| p.0 == group)
                .map(|p| {
                    item(
                        p.1,
                        Become(p.3, p.1, p.2),
                        "Become them at once, where you stand, in their own clothes.",
                    )
                })
                .collect()
        }
        Page::Weapons => feats(&["inf_ammo", "refill", "keep_ammo", "loadout", "give_loadout", "drop_weapon"]),
        Page::Vehicle => {
            let mut v = vec![
                item("Vehicle Spawner", Open(Page::Spawner), "Any of the game's vehicles."),
                item("Cheat Vehicles", Open(Page::CheatVehicles), "The game's nine vehicle cheats."),
            ];
            v.extend(feats(&[
                "veh_repair",
                "veh_autofix",
                "veh_god",
                "veh_wash",
                "veh_boost_speed",
                "veh_boost",
                "veh_stop",
                "veh_flip",
                "veh_power",
                "veh_seatbelt",
                "veh_burnout",
                "veh_nogravity",
                "veh_invisible",
                "veh_launch",
                "veh_lights",
                "veh_fullbeam",
                "veh_hazards",
                "veh_interior",
                "veh_handbrake",
                "veh_engine_off",
                "veh_doors_open",
                "veh_doors_shut",
                "veh_doors_break",
                "veh_tyres_burst",
                "veh_tyres_fix",
                "veh_own",
                "veh_extinguish",
                "veh_explode",
            ]));
            v
        }
        Page::Spawner => spawn_classes()
            .iter()
            .enumerate()
            .map(|(i, class)| {
                let count = vehicles::VEHICLES.iter().filter(|v| v.0 == *class).count();
                item(format!("{class} ({count})"), Open(Page::SpawnClass(i as u8)), "Pick a vehicle: it appears in front of you.")
            })
            .collect(),
        Page::SpawnClass(i) => {
            let class = spawn_classes().get(i as usize).copied().unwrap_or("");
            vehicles::VEHICLES
                .iter()
                .filter(|v| v.0 == class)
                .map(|v| item(v.1, Spawn(v.3, v.2), "Spawns it in front of you, by the game's own vehicle spawn."))
                .collect()
        }
        Page::CheatVehicles => {
            let mut v = Vec::new();
            for n in 0..game::VEHICLE_CHEATS {
                let f: fn() = match n {
                    0 => || vehicle_cheat(0),
                    1 => || vehicle_cheat(1),
                    2 => || vehicle_cheat(2),
                    3 => || vehicle_cheat(3),
                    4 => || vehicle_cheat(4),
                    5 => || vehicle_cheat(5),
                    6 => || vehicle_cheat(6),
                    7 => || vehicle_cheat(7),
                    _ => || vehicle_cheat(8),
                };
                v.push(item(format!("Cheat Vehicle {}", n + 1), Act(f), "One of the game's nine vehicle cheats, in front of you."));
            }
            v
        }
        Page::Teleport => {
            let mut v = vec![
                item(
                    "Position",
                    Info(|| match game::position() {
                        Some([x, y, z]) => format!("{x:.0}, {y:.0}, {z:.0}"),
                        None => "-".into(),
                    }),
                    "Where you are in the world.",
                ),
            ];
            v.extend(feats(&["tp_waypoint", "tp_waypoint_off", "tp_step", "tp_forward", "tp_up", "tp_down", "tp_second"]));
            let saves: [fn(); PLACES] = [
                || game::ask(game::Request::Remember(0)),
                || game::ask(game::Request::Remember(1)),
                || game::ask(game::Request::Remember(2)),
                || game::ask(game::Request::Remember(3)),
                || game::ask(game::Request::Remember(4)),
            ];
            let loads: [fn(); PLACES] = [|| teleport_saved(0), || teleport_saved(1), || teleport_saved(2), || teleport_saved(3), || teleport_saved(4)];
            for slot in 0..PLACES {
                v.push(item(format!("Save Place {}", slot + 1), Act(saves[slot]), "Remembers where you stand (kept between starts)."));
                v.push(item(format!("Go To Place {}", slot + 1), Act(loads[slot]), "Back to the place you saved."));
            }
            v
        }
        Page::TimeWeather => {
            let mut v = vec![
                item(
                    "Hour",
                    Choice {
                        get: || HOUR.lock().unwrap_or_else(|e| e.into_inner()).or(game::clock().map(|(h, _)| h as usize)).unwrap_or(12),
                        count: 24,
                        name: |h| format!("{h:02}:00"),
                        set: |h| {
                            *HOUR.lock().unwrap_or_else(|e| e.into_inner()) = Some(h);
                            game::ask(game::Request::Time { hour: h as i32, minute: 0 });
                        },
                    },
                    "Left and right set the time of day.",
                ),
                item(
                    "Clock",
                    Info(|| match game::clock() {
                        Some((h, m)) => format!("{h:02}:{m:02}"),
                        None => "-".into(),
                    }),
                    "The game's time of day now.",
                ),
            ];
            v.extend(feats(&["hour_plus", "hour_minus"]));
            v.push(item("Freeze Time", Toggle { get: game::paused, set: |on| game::ask(game::Request::ClockPaused(on)) }, "The clock stops."));
            v.push(item("Sync With PC Clock", Toggle { get: game::clock_sync, set: game::set_clock_sync }, "The game's time follows yours."));
            v.extend(feats(&["time_scale", "pause_world", "weather", "weather_hold", "weather_random", "weather_free"]));
            v
        }
        Page::World => feats(&["traffic", "peds", "flee", "no_cops", "no_trains", "no_boats", "clear_area", "stop_fires", "explosion"]),
        Page::Misc => feats(&["no_shake", "filter", "filter_strength", "clear_fx", "radio_next"]),
        Page::About => vec![
            item("Pelican", Info(|| "F4".into()), "Opens with F4, or RB + d-pad left on a pad."),
            item(
                "Status",
                Info(|| game::why_off().map_or_else(|| "Ready".into(), |w| w)),
                "Whether the menu could hook the game.",
            ),
            item(
                "Credits",
                Info(|| "mandy, El1xr, ScriptHook VI".into()),
                "Game hooks from mandy (GPL-3.0); natives and tested calls from modpapi/scripthook-vi (NativeDB CC BY 4.0).",
            ),
        ],
    }
}

fn teleport_saved(slot: usize) {
    match game::saved(slot) {
        Some(to) => game::ask(game::Request::Teleport(to)),
        None => game::say(format!("No place saved in slot {} yet", slot + 1)),
    }
}

struct State {
    /// The pages opened, each with its cursor and first row shown.
    stack: Vec<(Page, usize)>,
    held: u32,
    since: Instant,
    repeated_at: Instant,
    painted_at: Instant,
    last_number: u64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static OPEN: AtomicBool = AtomicBool::new(false);

pub fn is_open() -> bool {
    OPEN.load(Ordering::Relaxed)
}

/// What a page shows, for the painter.
pub(crate) struct Shown {
    pub title: &'static str,
    pub rows: Vec<(String, Value)>,
    pub cursor: usize,
    pub help: String,
    pub footer: String,
}

pub(crate) enum Value {
    None,
    Open,
    Toggle(bool),
    Choice(String),
    Info(String),
}

fn shown(s: &State) -> Shown {
    let (page, cursor) = *s.stack.last().unwrap();
    let rows = items(page);
    let help = rows.get(cursor).map(|r| r.help.to_owned()).unwrap_or_default();
    let (_, last) = game::last();
    Shown {
        title: page.title(),
        rows: rows
            .iter()
            .map(|r| {
                let v = match &r.kind {
                    Kind::Open(_) => Value::Open,
                    Kind::Act(_) => Value::None,
                    Kind::Toggle { get, .. } => Value::Toggle(get()),
                    Kind::Choice { get, name, .. } => Value::Choice(name(get())),
                    Kind::Info(f) => Value::Info(f()),
                    Kind::Feat(id) => match features::feature(id).map(|f| &f.kind) {
                        Some(features::Kind::Toggle { .. }) => Value::Toggle(features::is_on(id)),
                        Some(features::Kind::Number { .. }) => Value::Choice(features::shown(id)),
                        _ => Value::None,
                    },
                    Kind::Spawn(_, model) => Value::Info((*model).to_owned()),
                    Kind::Become(_, _, model) => Value::Info((*model).to_owned()),
                };
                (r.label.clone(), v)
            })
            .collect(),
        cursor,
        help,
        footer: last,
    }
}

fn paint_now(s: &mut State) {
    s.painted_at = Instant::now();
    s.last_number = game::last().0;
    if crate::settings::is_open() {
        return;
    }
    paint::show(shown(s));
}

fn act(s: &mut State, act: u32) {
    let (page, cursor) = *s.stack.last().unwrap();
    let rows = items(page);
    let n = rows.len().max(1);
    let row = rows.get(cursor).cloned();
    match act {
        UP => s.stack.last_mut().unwrap().1 = (cursor + n - 1) % n,
        DOWN => s.stack.last_mut().unwrap().1 = (cursor + 1) % n,
        BACK => {
            if s.stack.len() > 1 {
                s.stack.pop();
            } else {
                close(s);
                return;
            }
        }
        LEFT | RIGHT | CONFIRM => match row.map(|r| r.kind) {
            Some(Kind::Open(p)) if act == CONFIRM => s.stack.push((p, 0)),
            Some(Kind::Act(f)) if act == CONFIRM => f(),
            Some(Kind::Toggle { get, set }) => set(!get()),
            Some(Kind::Choice { get, count, set, .. }) => {
                let now = get();
                set(if act == LEFT { (now + count - 1) % count } else { (now + 1) % count });
            }
            Some(Kind::Spawn(key, _)) if act == CONFIRM => game::ask(game::Request::Spawn(key)),
            Some(Kind::Become(key, name, _)) if act == CONFIRM => features::become_model(key, name),
            Some(Kind::Feat(id)) => match features::feature(id).map(|f| &f.kind) {
                Some(features::Kind::Act(_)) if act == CONFIRM => features::run(id),
                Some(features::Kind::Toggle { .. }) => features::switch(id),
                Some(features::Kind::Number { .. }) => features::step(id, if act == LEFT { -1 } else { 1 }),
                _ => {}
            },
            _ => {}
        },
        _ => {}
    }
}

fn close(s: &mut State) {
    s.stack.truncate(1);
    OPEN.store(false, Ordering::Relaxed);
    if !crate::settings::is_open() {
        larp_gpu::overlay::hide();
    }
}

/// One poll of the host's input: `held` is what is held now ([`UP`] ...),
/// `settings_open` whether the settings menu has the input. True while the
/// menu has the input (the game is then given none).
pub fn input(held: u32, settings_open: bool) -> bool {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.get_or_insert_with(|| State {
        stack: vec![(Page::Main, 0)],
        held: 0,
        since: Instant::now(),
        repeated_at: Instant::now(),
        painted_at: Instant::now(),
        last_number: 0,
    });
    if settings_open {
        // The settings menu took over: this one closes without touching its picture.
        OPEN.store(false, Ordering::Relaxed);
        s.held = held;
        return false;
    }
    let pressed = held & !s.held;
    if pressed != 0 || held != s.held {
        s.since = Instant::now();
        s.repeated_at = s.since;
    }
    s.held = held;
    if pressed & TOGGLE != 0 {
        if is_open() {
            close(s);
        } else {
            OPEN.store(true, Ordering::Relaxed);
            paint_now(s);
        }
        return true;
    }
    if !is_open() {
        return false;
    }
    let mut changed = false;
    for bit in [UP, DOWN, LEFT, RIGHT, CONFIRM, BACK] {
        if pressed & bit != 0 {
            act(s, bit);
            changed = true;
        }
    }
    // Held directions repeat.
    let now = Instant::now();
    let dirs = held & (UP | DOWN | LEFT | RIGHT);
    if pressed == 0 && dirs != 0 && now - s.since >= REPEAT_AFTER && now - s.repeated_at >= REPEAT_EVERY {
        s.repeated_at = now;
        for bit in [UP, DOWN, LEFT, RIGHT] {
            if dirs & bit != 0 {
                act(s, bit);
                changed = true;
            }
        }
    }
    if !is_open() {
        return true;
    }
    if changed || game::last().0 != s.last_number || now - s.painted_at >= REFRESH {
        paint_now(s);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_names_a_feature_that_exists() {
        let mut pages = vec![
            Page::Main,
            Page::Player,
            Page::Characters,
            Page::Weapons,
            Page::Vehicle,
            Page::Spawner,
            Page::CheatVehicles,
            Page::Teleport,
            Page::TimeWeather,
            Page::World,
            Page::Misc,
            Page::About,
        ];
        pages.extend((0..spawn_classes().len()).map(|i| Page::SpawnClass(i as u8)));
        pages.extend((0..peds::GROUPS.len()).filter(|&i| peds::PEDS.iter().any(|p| p.0 == peds::GROUPS[i])).map(|i| Page::CharGroup(i as u8)));
        let mut spawns = 0;
        for page in pages {
            let rows = items(page);
            assert!(!rows.is_empty(), "{page:?} is empty");
            for row in rows {
                if let Kind::Feat(id) = row.kind {
                    assert!(features::feature(id).is_some(), "{page:?}: no feature {id}");
                }
                if let Kind::Spawn(..) = row.kind {
                    spawns += 1;
                }
            }
        }
        assert!(spawns > 300, "{spawns} vehicles");
    }
}
