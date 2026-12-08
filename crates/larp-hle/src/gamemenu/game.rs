//! The game menu's actions, done by the title's own code on the title's own
//! thread. Ported from mandy (ProjectLeonida/mandy,
//! `crates/leonida-loader/src/game_actions.rs`, `natives.rs` and
//! `apps/leonida/src/game_actions.rs`, GPL-3.0), whose native call context
//! and model keys are kylepelham/El1xr's findings (GPL-3.0) and whose
//! native hashes are modpapi/scripthook-vi's database (CC BY 4.0).
//!
//! The title has a cheat system of its own: a function reads the pad once a
//! frame, and typed cheats go through the title's deferred-call queue. The
//! one call of that function becomes a call of [`frame_hook`], which calls it
//! and then hands the same queue a function of ours: what the menu asked for
//! is done there, where the title runs its own cheats, never on a thread of
//! ours.
//!
//! Every place in the title is named by a short pattern of its bytes (`??`:
//! any byte) that must be in its code exactly once, never by an address.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use super::mem;

// ------------------------------------------------------------------ places

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Site {
    /// The `call` (its first byte) of the cheat input function, in the update step that wraps it.
    HookCall,
    /// The cheat input function: reads the pad, once a frame.
    CheatsUpdate,
    /// The title's deferred call: `(queue, closure)`.
    Defer,
    /// Runs cheat `*index`: `(index: *const u32)`, through the table.
    CheatDispatch,
    /// The table of the sixteen cheat handlers.
    CheatTable,
    /// The global that holds the player's ped.
    PlayerPed,
    /// Sets a ped's wanted level: `(ped, level, bool, bool, bool)`.
    WantedSet,
    /// The wanted state of an entity: `(entity id) -> pointer or null`.
    WantedGet,
    /// Number: where the level is in the wanted state.
    WantedLevelAt,
    /// Sets the time of day: `(hour, minute, second)`.
    ClockSet,
    /// The clock's time: hour, minute, second (`i32` each).
    ClockTime,
    /// The byte that stops the clock.
    ClockPaused,
    /// Forces a weather type now: `(type index, flags)`.
    WeatherForce,
    /// Lets the weather run again: `()`.
    WeatherClear,
    /// The weather state; its first `u32` is the number of types.
    Weather,
    WeatherPrev,
    WeatherNext,
    WeatherForced,
    /// The global that points at the weather types (0x38 bytes each, the name's hash first).
    WeatherTypes,
    /// The global that holds the vehicle the player is in, null on foot.
    PlayerVehicle,
    /// The number of buckets of the model table (`u32`): model key -> model index.
    ModelBucketCount,
    /// The model table's buckets, 0x58 bytes each: `+0xc` count, `+0x10` keys (`u64`), `+0x20` indices (`u32`).
    ModelBuckets,
    /// The global that points at the bits of the model indices in use.
    ModelBits,
    /// The global that points at the model infos, one pointer per index.
    ModelInfos,
    /// The global with the stride of that table (`u32`).
    ModelStride,
}

const SITES: usize = Site::ModelStride as usize + 1;
const MODEL_BUCKET: usize = 0x58;
const MODEL_NONE: u32 = 0x3F_FFFF;
const CHEAT_QUEUE: u32 = 4;
const CHEATS: u32 = 16;
const ENTITY_ID_AT: usize = 0x9c;
#[allow(dead_code)]
const ENTITY_POSITION_AT: usize = 0x70;
const ENTITY_FORWARD_AT: usize = 0x50;
const WEATHER_TYPE_STRIDE: usize = 0x38;

#[derive(Clone, Copy)]
enum Take {
    At(usize),
    Back(usize),
    Rel { at: usize, next: usize },
    Number(usize),
}

struct Place {
    what: &'static str,
    pattern: &'static str,
    takes: &'static [(Site, Take)],
}

const PLACES: &[Place] = &[
    Place {
        what: "the update step that reads the cheat buttons",
        pattern: "48 83 EC 28 E8 07 00 00 00 B0 01 48 83 C4 28 C3 56 57 53 48 83 EC 30 8B 35",
        takes: &[(Site::HookCall, Take::At(4)), (Site::CheatsUpdate, Take::At(16))],
    },
    Place {
        what: "the deferred call of a typed cheat",
        pattern: "B9 04 00 00 00 4C 8D 0D ?? ?? ?? ?? C6 05 ?? ?? ?? ?? 01 48 89 02 4C 89 42 08 4C 8D 05 ?? ?? ?? ?? \
                  4C 89 4A 10 C7 00 00 00 00 00 4C 89 42 18 E8 ?? ?? ?? ??",
        takes: &[(Site::Defer, Take::Rel { at: 48, next: 52 })],
    },
    Place {
        what: "the cheat dispatcher",
        pattern: "8B 01 48 8D 48 F0 48 83 F9 03 73 0C 48 8D 0D ?? ?? ?? ?? 80 34 08 01 C3 48 8D 0D ?? ?? ?? ?? 48 FF 24 C1",
        takes: &[(Site::CheatDispatch, Take::At(0)), (Site::CheatTable, Take::Rel { at: 27, next: 31 })],
    },
    Place {
        what: "the function that gives the player's position",
        pattern: "48 83 EC 38 48 8B 05 ?? ?? ?? ?? 48 89 CA 48 85 C0 74 1B C5 F8 28 40 70",
        takes: &[(Site::PlayerPed, Take::Rel { at: 7, next: 11 })],
    },
    Place {
        what: "the function that sets a ped's wanted level",
        pattern: "8B 9E 9C 00 00 00 40 8A AC 24 ?? ?? ?? ?? 89 D7 45 89 C7 45 89 CD 89 D9 E8 ?? ?? ?? ?? 48 85 C0 \
                  0F 84 ?? ?? ?? ?? 44 8B A0 ?? ?? 00 00",
        takes: &[
            (Site::WantedSet, Take::Back(39)),
            (Site::WantedGet, Take::Rel { at: 25, next: 29 }),
            (Site::WantedLevelAt, Take::Number(41)),
        ],
    },
    Place {
        what: "the function that sets the time of day",
        pattern: "56 57 53 48 83 EC 50 C5 FC 10 05 ?? ?? ?? ?? 45 89 C1 41 89 D0 89 CA 48 8D 74 24 30 48 8D 0D ?? ?? ?? ?? 48 8D 3D",
        takes: &[(Site::ClockSet, Take::At(0)), (Site::ClockTime, Take::Rel { at: 31, next: 35 })],
    },
    Place {
        what: "the function that gives the length of a game minute",
        pattern: "80 3D ?? ?? ?? ?? 00 8B 05 ?? ?? ?? ?? 75 ?? C5 FA 10 05 ?? ?? ?? ?? C5 F0 57 C9 31 C9 C5 FA 59",
        takes: &[(Site::ClockPaused, Take::Rel { at: 2, next: 7 })],
    },
    Place {
        what: "the function that forces a weather type",
        pattern: "56 57 48 83 EC 28 39 0D ?? ?? ?? ?? 76 ?? 89 D6 89 CF E8 ?? ?? ?? ?? 89 F2 89 F9 C7 05 ?? ?? ?? ?? \
                  00 00 00 00 83 E2 02 D1 EA E8 ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? \
                  89 3D ?? ?? ?? ?? 89 3D ?? ?? ?? ?? 89 3D ?? ?? ?? ??",
        takes: &[
            (Site::WeatherForce, Take::At(0)),
            (Site::Weather, Take::Rel { at: 8, next: 12 }),
            (Site::WeatherPrev, Take::Rel { at: 61, next: 65 }),
            (Site::WeatherNext, Take::Rel { at: 67, next: 71 }),
            (Site::WeatherForced, Take::Rel { at: 73, next: 77 }),
        ],
    },
    Place {
        what: "the function that lets the weather run again",
        pattern: "48 83 EC 28 C5 F0 57 C9 B9 FF FF FF FF 41 B0 01 C7 05 ?? ?? ?? ?? FF FF FF FF E8",
        takes: &[(Site::WeatherClear, Take::At(0))],
    },
    Place {
        what: "a read of the current weather type's name",
        pattern: "48 8B 0D ?? ?? ?? ?? 48 8D 54 24 ?? 66 41 B8 00 80 C5 F8 2E 05 ?? ?? ?? ?? 0F 97 C0 48 81 C6 ?? ?? ?? ?? \
                  8B 84 87 ?? ?? 00 00 48 6B C0 38 8B 04 01",
        takes: &[(Site::WeatherTypes, Take::Rel { at: 3, next: 7 })],
    },
    Place {
        what: "the function that records the vehicle the player is in",
        pattern: "56 57 48 83 EC 38 48 89 CE 48 8D 0D ?? ?? ?? ?? 48 89 F2 E8 ?? ?? ?? ?? 48 85 F6 0F 84 ?? ?? ?? ?? \
                  48 89 F1 E8 ?? ?? ?? ?? 84 C0 0F 85",
        takes: &[(Site::PlayerVehicle, Take::Rel { at: 12, next: 16 })],
    },
    Place {
        what: "the lookup of a model by its key",
        pattern: "56 57 55 53 48 85 C9 74 ?? 44 8B 15 ?? ?? ?? ?? 4D 85 D2 74 ?? 49 89 D1 48 89 C8 31 D2 49 F7 F2                   4C 8D 15 ?? ?? ?? ?? 48 6B D2 58 42 8B 44 12 0C",
        takes: &[(Site::ModelBucketCount, Take::Rel { at: 12, next: 16 }), (Site::ModelBuckets, Take::Rel { at: 35, next: 39 })],
    },
    Place {
        what: "the model info of a model index",
        pattern: "81 E1 FF FF 3F 00 81 F9 FF FF 3F 00 74 ?? 48 8B 05 ?? ?? ?? ?? 89 CA 41 89 C9 C1 EA 03 41 83 E1 07                   44 0F B6 04 10 48 8B 05 ?? ?? ?? ?? 48 85 C0 0F 94 C2 45 0F A3 C8 73 ?? 84 D2 75 ?? 0F AF 0D ?? ?? ?? ?? 48 8B 04 08",
        takes: &[
            (Site::ModelBits, Take::Rel { at: 17, next: 21 }),
            (Site::ModelInfos, Take::Rel { at: 41, next: 45 }),
            (Site::ModelStride, Take::Rel { at: 64, next: 68 }),
        ],
    },
];

/// A byte pattern: `None` for `??`.
struct Pattern(Vec<Option<u8>>);

impl Pattern {
    fn parse(text: &str) -> Option<Pattern> {
        let bytes: Option<Vec<Option<u8>>> = text
            .split_ascii_whitespace()
            .map(|t| if t == "??" { Some(None) } else { u8::from_str_radix(t, 16).ok().map(Some) })
            .collect();
        let bytes = bytes?;
        (bytes.first().is_some_and(Option::is_some)).then_some(Pattern(bytes))
    }

    /// Offsets of the pattern in `code`, at most `most` of them.
    fn find(&self, code: &[u8], most: usize) -> Vec<usize> {
        let first = self.0[0].unwrap_or(0);
        let len = self.0.len();
        let mut out = Vec::new();
        if code.len() < len {
            return out;
        }
        let last = code.len() - len;
        for at in memchr::memchr_iter(first, &code[..=last]) {
            if self.0.iter().zip(&code[at..at + len]).all(|(p, b)| p.is_none_or(|p| p == *b)) {
                out.push(at);
                if out.len() >= most {
                    break;
                }
            }
        }
        out
    }
}

#[derive(Clone, Debug, Default)]
pub struct Sites {
    found: [Option<usize>; SITES],
    pub missing: Vec<String>,
}

impl Sites {
    pub fn get(&self, site: Site) -> Option<usize> {
        self.found[site as usize]
    }

    pub fn count(&self) -> usize {
        self.found.iter().flatten().count()
    }

    pub fn has(&self, sites: &[Site]) -> bool {
        sites.iter().all(|s| self.get(*s).is_some())
    }
}

fn resolve(code: &[(usize, &[u8])], image_size: usize) -> Sites {
    let mut sites = Sites::default();
    for place in PLACES {
        let Some(pattern) = Pattern::parse(place.pattern) else {
            sites.missing.push(format!("{}: its pattern does not read", place.what));
            continue;
        };
        let mut hits = Vec::new();
        for (section, &(start, bytes)) in code.iter().enumerate() {
            for offset in pattern.find(bytes, 2) {
                hits.push((section, start + offset));
            }
        }
        let (section, at) = match hits.as_slice() {
            [one] => *one,
            [] => {
                sites.missing.push(format!("{}: not in this executable", place.what));
                continue;
            }
            _ => {
                sites.missing.push(format!("{}: there more than once", place.what));
                continue;
            }
        };
        let (start, bytes) = code[section];
        let here = &bytes[at - start..];
        let u32_at = |offset: usize| -> Option<u32> { Some(u32::from_le_bytes(here.get(offset..offset + 4)?.try_into().ok()?)) };
        let taken: Option<Vec<(Site, usize)>> = place
            .takes
            .iter()
            .map(|&(site, take)| {
                let value = match take {
                    Take::At(offset) => at + offset,
                    Take::Back(offset) => at.checked_sub(offset).filter(|s| s.is_multiple_of(16))?,
                    Take::Rel { at: disp, next } => {
                        let target = (at + next) as i64 + i64::from(u32_at(disp)? as i32);
                        usize::try_from(target).ok().filter(|t| *t > 0 && *t < image_size)?
                    }
                    Take::Number(offset) => u32_at(offset)? as usize,
                };
                Some((site, value))
            })
            .collect();
        match taken {
            Some(taken) => taken.into_iter().for_each(|(site, value)| sites.found[site as usize] = Some(value)),
            None => sites.missing.push(format!("{}: it does not lead where it should", place.what)),
        }
    }
    sites
}

// ----------------------------------------------------------------- natives

/// `cmp dword [rcx + 10h], 0`: a native handler's check of its argument count.
const COUNT_CHECK: [u8; 4] = [0x83, 0x79, 0x10, 0x00];
const MOST_BEFORE: u32 = 0x20;

/// The title's natives by hash: (hash, offset of the handler), sorted.
#[derive(Default)]
struct Natives(Vec<(u64, u32)>);

impl Natives {
    fn find(&self, hash: u64) -> Option<u32> {
        self.0.binary_search_by_key(&hash, |e| e.0).ok().map(|i| self.0[i].1)
    }
}

fn error_hash(block: &[u8]) -> Option<u64> {
    let b = block.get(..16)?;
    let load = b[..2] == [0x48, 0x8B] && b[2] & 0xF8 == 0 && !matches!(b[2], 4 | 5);
    let movabs = b[3] == 0x48 && (0xB8..=0xBF).contains(&b[4]);
    let store = b[13..15] == [0x48, 0x89] && b[15] & 0xC7 == 0 && b[15] >> 3 == b[4] - 0xB8;
    (load && movabs && store).then(|| u64::from_le_bytes(b[5..13].try_into().unwrap()))
}

fn error_target(code: &[u8], at: usize) -> Option<usize> {
    let tail = code.get(at + 4..at + 14)?;
    for k in 0..tail.len() {
        if tail[k] == 0x78 {
            let rel = *tail.get(k + 1)? as i8;
            return (at + 4 + k + 2).checked_add_signed(rel as isize);
        }
        if tail[k] == 0x0F && tail.get(k + 1) == Some(&0x88) {
            let rel = i32::from_le_bytes(tail.get(k + 2..k + 6)?.try_into().ok()?);
            return (at + 4 + k + 6).checked_add_signed(rel as isize);
        }
    }
    None
}

fn functions_of(pdata: &[u8]) -> Vec<(u32, u32)> {
    let mut functions: Vec<(u32, u32)> = pdata
        .chunks_exact(12)
        .map(|e| (u32::from_le_bytes(e[..4].try_into().unwrap()), u32::from_le_bytes(e[4..8].try_into().unwrap())))
        .filter(|&(begin, end)| begin < end)
        .collect();
    functions.sort_unstable();
    functions
}

fn scan_natives(code: &[(usize, &[u8])], functions: &[(u32, u32)]) -> (Natives, usize) {
    let mut found: Vec<(u64, u32)> = Vec::new();
    for &(start, bytes) in code {
        for at in memchr::memmem::find_iter(bytes, &COUNT_CHECK) {
            let Some(hash) = error_target(bytes, at).and_then(|t| bytes.get(t..)).and_then(error_hash) else { continue };
            let Ok(rva) = u32::try_from(start + at) else { continue };
            let i = functions.partition_point(|f| f.0 <= rva);
            if i == 0 {
                continue;
            }
            let (begin, end) = functions[i - 1];
            if rva < end && rva - begin <= MOST_BEFORE {
                found.push((hash, begin));
            }
        }
    }
    found.sort_unstable();
    found.dedup();
    let mut natives = Natives::default();
    let mut repeated = 0;
    for group in found.chunk_by(|a, b| a.0 == b.0) {
        match group {
            [one] => natives.0.push(*one),
            _ => repeated += 1,
        }
    }
    (natives, repeated)
}

/// Natives by their hash (modpapi/scripthook-vi's database, CC BY 4.0).
const PLAYER_PED_ID: u64 = 0x6471_F11F_F69D_8A77;
const SET_ENTITY_INVINCIBLE: u64 = 0x3BD9_0347_5A3C_78C9;
const SET_ENTITY_COORDS: u64 = 0xF9F5_FD94_F97B_C258;
const CLEAR_PLAYER_WANTED_LEVEL: u64 = 0x6D73_8559_B1B4_6693;
const GET_ENTITY_COORDS: u64 = 0x6C66_0BB2_5792_A0F9;
const GET_VEHICLE_PED_IS_USING: u64 = 0xE5D1_5782_9F6B_52FE;
const VI_RAISE_PLAYER_WANTED_LEVEL: u64 = 0x88C9_7E5E_37D8_2C5F;

/// An entity's script reference: two slots.
pub type Ref = [u64; 2];

/// What a feature sees when it runs on the title's thread: the player's
/// reference and the vehicle the player uses, if any.
pub struct Ctx<'a> {
    game: &'a Game,
    pub ped: Ref,
    pub veh: Option<Ref>,
    pub frame: u64,
}

impl Ctx<'_> {
    /// A native by its hash, with its slots.
    pub fn call(&self, hash: u64, args: &[u64]) -> Result<[u64; 4], String> {
        // SAFETY: a `Ctx` is only made in `Game::work`, on the title's thread, from the deferred call.
        unsafe { self.game.native(hash, args) }
    }

    /// Where the model table keeps the model index of this key, the way the
    /// title's own lookup walks it.
    pub fn model_slot(&self, key: u64) -> Option<usize> {
        self.game.model_slot(key)
    }

    /// The model info of a model index, when that index is in use.
    pub fn model_info(&self, index: u32) -> Option<usize> {
        self.game.model_info(index)
    }

    /// The player's ped object, to see when the title makes a new one.
    pub fn player_object(&self) -> Option<usize> {
        self.game.ped()
    }

    /// Where the title's image is loaded.
    pub fn base(&self) -> usize {
        self.game.base
    }

    /// The player's vehicle when driving, else the player.
    pub fn target(&self) -> Ref {
        self.veh.unwrap_or(self.ped)
    }

    /// A vehicle of this model key in front of the player, by the spawn the
    /// game's vehicle cheats call.
    pub fn spawn(&self, key: u64) -> Result<(), String> {
        let spawn = self.game.spawn_function()?;
        // SAFETY: the function the title's vehicle cheats call with their model's key, taken from their code.
        let call: unsafe extern "win64" fn(u64) = unsafe { std::mem::transmute(spawn) };
        // SAFETY: what the title's vehicle cheats do on this thread.
        unsafe { call(key) };
        Ok(())
    }
}

/// Where a vehicle cheat's handler calls the spawn: `sub rsp, 28h; mov rcx, imm64; call rel32`.
fn spawn_call_target(code: &[u8], at: usize) -> Option<(u64, usize)> {
    let code = code.get(..19)?;
    if code[..6] != [0x48, 0x83, 0xEC, 0x28, 0x48, 0xB9] || code[14] != 0xE8 {
        return None;
    }
    let key = u64::from_le_bytes(code[6..14].try_into().ok()?);
    let rel = i32::from_le_bytes(code[15..19].try_into().ok()?);
    Some((key, (at + 19).checked_add_signed(rel as isize)?))
}

const NATIVE_SLOTS: usize = 32;

#[repr(C)]
struct CallContext {
    args: *mut u64,
    ret: *mut u64,
    count: i32,
    rest: [u32; 23],
}

#[repr(C, align(16))]
struct Slots([u64; NATIVE_SLOTS]);

/// # Safety
/// `entry` is a native handler of the title, called on a title thread with the arguments that native takes.
unsafe fn call_native(entry: usize, args: &[u64]) -> [u64; 4] {
    let mut slots = Slots([0; NATIVE_SLOTS]);
    let n = args.len().min(NATIVE_SLOTS);
    slots.0[..n].copy_from_slice(&args[..n]);
    let mut ret = Slots([0; NATIVE_SLOTS]);
    let mut context = CallContext { args: slots.0.as_mut_ptr(), ret: ret.0.as_mut_ptr(), count: n as i32, rest: [0; 23] };
    // SAFETY: the caller's contract: a handler, which takes one call context.
    let handler: unsafe extern "C" fn(*mut CallContext) = unsafe { std::mem::transmute(entry) };
    // SAFETY: as above; the context and its slots live through the call.
    unsafe { handler(&mut context) };
    [ret.0[0], ret.0[1], ret.0[2], ret.0[3]]
}

// ---------------------------------------------------------------- requests

/// What the menu asks the title's thread to do.
#[derive(Clone, Debug)]
pub enum Request {
    Cheat(u32),
    Wanted(i32),
    Time { hour: i32, minute: i32 },
    Hours(i32),
    ClockPaused(bool),
    Weather(u32),
    WeatherFree,
    God(bool),
    Teleport([f32; 3]),
    Lift(f32),
    Forward(f32),
    /// The player's place in the world into a save slot.
    Remember(usize),
    /// A vehicle of this model key, by the game's own spawn.
    Spawn(u64),
    /// A menu feature: done on the title's thread with the player at hand.
    Do(fn(&Ctx) -> Result<String, String>),
}

/// The weather names the menu offers, looked up in the title's table by their hash.
pub const WEATHER_NAMES: [&str; 9] =
    ["EXTRASUNNY", "CLEAR", "CLOUDS", "OVERCAST", "FOGGY", "RAIN", "THUNDER", "SMOG", "WINDY"];
pub const CHEAT_HEALTH: u32 = 2;
pub const CHEAT_VEHICLES: u32 = 7;
pub const VEHICLE_CHEATS: u32 = 9;

/// Jenkins one-at-a-time of the lower-cased name.
pub(crate) fn joaat(name: &str) -> u32 {
    let mut h = 0u32;
    for c in name.to_ascii_lowercase().bytes() {
        h = h.wrapping_add(u32::from(c));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

#[repr(C)]
struct Closure {
    data: *mut u32,
    call: unsafe extern "C" fn(*mut u32),
    copy: unsafe extern "C" fn(*mut u32, *const u32),
    drop: unsafe extern "C" fn(*mut u32),
}

struct Game {
    base: usize,
    size: usize,
    sites: Sites,
    defer: unsafe extern "C" fn(u32, *const Closure),
    natives: Natives,
}

static GAME: OnceLock<Game> = OnceLock::new();
static CHEATS_UPDATE: AtomicUsize = AtomicUsize::new(0);
static QUEUE: Mutex<VecDeque<Request>> = Mutex::new(VecDeque::new());
static FRAMES: AtomicU64 = AtomicU64::new(0);
static IN_HOOK: AtomicBool = AtomicBool::new(false);
static BROKEN: AtomicBool = AtomicBool::new(false);
static TICKET: AtomicU64 = AtomicU64::new(0);
static WHY_OFF: Mutex<Option<String>> = Mutex::new(None);

// What is kept up, and what the menu shows.
static GOD: AtomicBool = AtomicBool::new(false);
static GOD_AT: AtomicU64 = AtomicU64::new(0);
static NEVER_WANTED: AtomicBool = AtomicBool::new(false);
static CLOCK_SYNC: AtomicBool = AtomicBool::new(false);
static WANTED: AtomicI32 = AtomicI32::new(-1);
static WORLD: Mutex<Option<[f32; 3]>> = Mutex::new(None);
static WORLD_AT: AtomicU64 = AtomicU64::new(0);
static SAVED: Mutex<[Option<[f32; 3]>; 5]> = Mutex::new([None; 5]);
/// The last thing done or refused, for the menu's footer, and a number that rises with each.
static LAST: Mutex<String> = Mutex::new(String::new());
static LAST_NUMBER: AtomicU64 = AtomicU64::new(0);

const GOD_EVERY: u64 = 60;
const WORLD_EVERY: u64 = 15;

fn note(line: String) {
    tracing::info!(target: "game_menu", "{line}");
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = line;
    LAST_NUMBER.fetch_add(1, Ordering::Relaxed);
}

fn valid_time(hour: i32, minute: i32, second: i32) -> bool {
    (0..24).contains(&hour) && (0..60).contains(&minute) && (0..60).contains(&second)
}

fn local_time() -> (i32, i32) {
    unsafe extern "system" {
        fn GetLocalTime(time: *mut [u16; 8]);
    }
    let mut time = [0u16; 8];
    // SAFETY: fills the eight words of a SYSTEMTIME.
    unsafe { GetLocalTime(&mut time) };
    (i32::from(time[4]), i32::from(time[5]))
}

struct WeatherState {
    hashes: Vec<u32>,
    next: u32,
    forced: u32,
}

impl Game {
    fn at(&self, site: Site) -> Option<usize> {
        self.sites.get(site).map(|rva| self.base + rva)
    }

    fn ped(&self) -> Option<usize> {
        let ped = mem::read_u64(self.at(Site::PlayerPed)?)? as usize;
        (ped > 0x10000).then_some(ped)
    }

    fn model_slot(&self, key: u64) -> Option<usize> {
        let buckets = mem::read_u32(self.at(Site::ModelBucketCount)?)? as u64;
        if key == 0 || buckets == 0 {
            return None;
        }
        let bucket = self.at(Site::ModelBuckets)? + (key % buckets) as usize * MODEL_BUCKET;
        let count = mem::read_u32(bucket + 0xc)? as usize;
        let keys = mem::read_u64(bucket + 0x10)? as usize;
        let indices = mem::read_u64(bucket + 0x20)? as usize;
        if count == 0 || count > 0x10000 || keys == 0 || indices == 0 {
            return None;
        }
        let all = mem::read_vec(keys, count * 8)?;
        let at = all.chunks_exact(8).position(|k| u64::from_le_bytes(k.try_into().unwrap()) == key)?;
        Some(indices + at * 4)
    }

    fn model_info(&self, index: u32) -> Option<usize> {
        let index = index & MODEL_NONE;
        if index == MODEL_NONE {
            return None;
        }
        let bits = mem::read_u64(self.at(Site::ModelBits)?)? as usize;
        let byte = mem::read_vec(bits + (index >> 3) as usize, 1)?[0];
        if byte >> (index & 7) & 1 == 0 {
            return None;
        }
        let infos = mem::read_u64(self.at(Site::ModelInfos)?)? as usize;
        let stride = mem::read_u32(self.at(Site::ModelStride)?)? as usize;
        let info = mem::read_u64(infos + index as usize * stride)? as usize;
        (info > 0x10000).then_some(info)
    }

    fn forward(&self) -> Option<[f32; 3]> {
        mem::read_vector(self.ped()? + ENTITY_FORWARD_AT)
    }

    fn clock(&self) -> Option<(i32, i32, i32)> {
        let b = mem::read_vec(self.at(Site::ClockTime)?, 12)?;
        let n = |i: usize| i32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
        valid_time(n(0), n(1), n(2)).then(|| (n(0), n(1), n(2)))
    }

    fn paused(&self) -> Option<bool> {
        mem::read_vec(self.at(Site::ClockPaused)?, 1).map(|b| b[0] != 0)
    }

    fn weather(&self) -> Option<WeatherState> {
        let count = mem::read_u32(self.at(Site::Weather)?)? as usize;
        let types = mem::read_u64(self.at(Site::WeatherTypes)?)? as usize;
        if count == 0 || count > 256 || types < 0x10000 {
            return None;
        }
        let hashes = (0..count).map(|i| mem::read_u32(types + i * WEATHER_TYPE_STRIDE)).collect::<Option<Vec<u32>>>()?;
        Some(WeatherState {
            hashes,
            next: mem::read_u32(self.at(Site::WeatherNext)?)?,
            forced: mem::read_u32(self.at(Site::WeatherForced)?)?,
        })
    }

    /// The game's vehicle spawn and the model keys of its nine vehicle cheats,
    /// read from their code through the cheat table.
    fn spawn_targets(&self) -> Result<(usize, Vec<u64>), String> {
        let table = self.at(Site::CheatTable).ok_or("the game's cheat table was not found")?;
        let mut target = None;
        let mut keys = Vec::new();
        for slot in 0..CHEATS as usize {
            let Some(handler) = mem::read_u64(table + slot * 8).map(|v| v as usize) else { continue };
            if !(self.base..self.base + self.size).contains(&handler) {
                continue;
            }
            let Some(code) = mem::read_vec(handler, 19) else { continue };
            let Some((key, to)) = spawn_call_target(&code, handler) else { continue };
            if target.is_some_and(|t| t != to) {
                return Err("the vehicle cheats call different functions".into());
            }
            target = Some(to);
            keys.push(key);
        }
        match target {
            Some(to) if keys.len() >= 2 && (self.base..self.base + self.size).contains(&to) => Ok((to, keys)),
            _ => Err(format!("the game's vehicle spawn was not found ({} cheats of its form)", keys.len())),
        }
    }

    fn spawn_function(&self) -> Result<usize, String> {
        self.spawn_targets().map(|(to, _)| to)
    }

    /// # Safety
    /// On the title's thread, from the deferred call.
    unsafe fn native(&self, hash: u64, args: &[u64]) -> Result<[u64; 4], String> {
        let rva = self.natives.find(hash).ok_or_else(|| format!("native {hash:#018x} is not in this executable"))?;
        // SAFETY: a handler the scan found in the image; the rest is the caller's contract.
        Ok(unsafe { call_native(self.base + rva as usize, args) })
    }

    /// # Safety
    /// On the title's thread, from the deferred call.
    unsafe fn me(&self) -> Result<[u64; 2], String> {
        // SAFETY: forwarded; PLAYER_PED_ID takes no arguments.
        let me = unsafe { self.native(PLAYER_PED_ID, &[]) }?;
        if me[0] == 0 {
            return Err("there is no player yet".into());
        }
        Ok([me[0], me[1]])
    }

    /// # Safety
    /// On the title's thread, from the deferred call.
    unsafe fn ctx(&self) -> Result<Ctx<'_>, String> {
        // SAFETY: forwarded.
        let ped = unsafe { self.me() }?;
        // SAFETY: GET_VEHICLE_PED_IS_USING with the reference's two slots and no fallback.
        let veh = unsafe { self.native(GET_VEHICLE_PED_IS_USING, &[ped[0], ped[1], 0]) }
            .ok()
            .filter(|v| v[0] != 0)
            .map(|v| [v[0], v[1]]);
        Ok(Ctx { game: self, ped, veh, frame: FRAMES.load(Ordering::Relaxed) })
    }

    /// # Safety
    /// On the title's thread, from the deferred call.
    unsafe fn world_position(&self) -> Option<[f32; 3]> {
        // SAFETY: forwarded.
        let me = unsafe { self.me() }.ok()?;
        // SAFETY: GET_ENTITY_COORDS with the reference's two slots and its flag.
        let out = unsafe { self.native(GET_ENTITY_COORDS, &[me[0], me[1], 1]) }.ok()?;
        let place = [out[0] as u32, (out[0] >> 32) as u32, out[1] as u32].map(f32::from_bits);
        place.iter().all(|c| c.is_finite() && c.abs() < 1.0e6).then_some(place)
    }

    /// # Safety
    /// On the title's thread, from the deferred call.
    unsafe fn wanted_level(&self, ped: usize) -> Option<i32> {
        // SAFETY: the address of the title's function, found by its pattern.
        let get: unsafe extern "C" fn(u32) -> usize = unsafe { std::mem::transmute(self.at(Site::WantedGet)?) };
        let id = mem::read_u32(ped + ENTITY_ID_AT)?;
        // SAFETY: the title's own lookup, called as its wanted-level function calls it.
        let state = unsafe { get(id) };
        if state < 0x10000 {
            return None;
        }
        mem::read_u32(state + self.sites.get(Site::WantedLevelAt)?).map(|level| level as i32)
    }

    /// # Safety
    /// On the title's thread, from the deferred call.
    unsafe fn perform(&self, request: &Request) -> Result<String, String> {
        let missing = || "the game's code for it was not found".to_owned();
        match *request {
            Request::Cheat(number) => {
                if number >= CHEATS {
                    return Err(format!("cheat {number}: the game has {CHEATS} cheats"));
                }
                let (Some(dispatch), Some(table)) = (self.at(Site::CheatDispatch), self.at(Site::CheatTable)) else {
                    return Err(missing());
                };
                let handler = mem::read_u64(table + number as usize * 8).unwrap_or(0) as usize;
                if !(self.base..self.base + self.size).contains(&handler) {
                    return Err(format!("cheat {number}: the table's entry is not game code"));
                }
                self.ped().ok_or("there is no player yet")?;
                // SAFETY: the title's dispatcher, as it runs a typed cheat.
                let dispatch: unsafe extern "C" fn(*const u32) = unsafe { std::mem::transmute(dispatch) };
                // SAFETY: as above.
                unsafe { dispatch(&number) };
                Ok(format!("Game cheat {number} done"))
            }
            Request::Wanted(level) => {
                let level = level.clamp(0, 6);
                let ped = self.ped().ok_or("there is no player yet")?;
                let set = self.at(Site::WantedSet).ok_or_else(missing)?;
                // SAFETY: forwarded.
                let now = unsafe { self.wanted_level(ped) }.ok_or("the player has no wanted state")?;
                if now != level {
                    // SAFETY: the title's function, found by its pattern.
                    let set: unsafe extern "C" fn(usize, i32, u32, u32, u32) = unsafe { std::mem::transmute(set) };
                    // The flags the title's own two cheats pass: (0, 1, 1) to raise, (1, 1, 1) to lower.
                    // SAFETY: the title's function with the player's ped, as its cheats call it.
                    unsafe { set(ped, level, u32::from(level < now), 1, 1) };
                }
                if level == 0 && self.natives.find(CLEAR_PLAYER_WANTED_LEVEL).is_some() {
                    // SAFETY: forwarded; the reference's two slots.
                    if let Ok(me) = unsafe { self.me() } {
                        let _ = unsafe { self.native(CLEAR_PLAYER_WANTED_LEVEL, &[me[0], me[1]]) };
                    }
                }
                // SAFETY: forwarded.
                let mut after = unsafe { self.wanted_level(ped) }.unwrap_or(-1);
                if after < level && self.natives.find(VI_RAISE_PLAYER_WANTED_LEVEL).is_some() {
                    // The function above left the level where it was in the game (1.1.12 run): the
                    // script native that raises it (modpapi/scripthook-vi, seen working there).
                    // SAFETY: forwarded; the reference's two slots and the level.
                    if let Ok(me) = unsafe { self.me() } {
                        let _ = unsafe { self.native(VI_RAISE_PLAYER_WANTED_LEVEL, &[me[0], me[1], level as u64]) };
                    }
                    // SAFETY: forwarded.
                    after = unsafe { self.wanted_level(ped) }.unwrap_or(-1);
                }
                WANTED.store(after, Ordering::Relaxed);
                if after < level {
                    return Ok(format!("Wanted level {level} asked (the stars can take a moment)"));
                }
                Ok(format!("Wanted level {now} -> {after}"))
            }
            Request::Time { hour, minute } => {
                if !valid_time(hour, minute, 0) {
                    return Err(format!("{hour}:{minute:02} is not a time of day"));
                }
                let set = self.at(Site::ClockSet).ok_or_else(missing)?;
                // SAFETY: the title's own setter of the time of day.
                let set: unsafe extern "C" fn(i32, i32, i32) = unsafe { std::mem::transmute(set) };
                // SAFETY: three numbers in range.
                unsafe { set(hour, minute, 0) };
                Ok(format!("Time set to {hour:02}:{minute:02}"))
            }
            Request::Hours(by) => {
                let (hour, minute, _) = self.clock().ok_or("the clock does not read")?;
                // SAFETY: forwarded.
                unsafe { self.perform(&Request::Time { hour: (hour + by).rem_euclid(24), minute }) }
            }
            Request::ClockPaused(paused) => {
                let at = self.at(Site::ClockPaused).ok_or_else(missing)?;
                if !mem::write(at, &[u8::from(paused)]) {
                    return Err("the clock's switch could not be written".into());
                }
                Ok(if paused { "Time frozen" } else { "Time runs again" }.into())
            }
            Request::Weather(index) => {
                let weather = self.weather().ok_or("the weather is not loaded yet")?;
                if index as usize >= weather.hashes.len() {
                    return Err(format!("weather {index}: the game has {} types", weather.hashes.len()));
                }
                let force = self.at(Site::WeatherForce).ok_or_else(missing)?;
                // SAFETY: the title's own function.
                let force: unsafe extern "C" fn(u32, u32) = unsafe { std::mem::transmute(force) };
                // SAFETY: a type index below its count and no flag.
                unsafe { force(index, 0) };
                Ok("Weather set".into())
            }
            Request::WeatherFree => {
                let clear = self.at(Site::WeatherClear).ok_or_else(missing)?;
                // SAFETY: the title's own function, which takes nothing.
                let clear: unsafe extern "C" fn() = unsafe { std::mem::transmute(clear) };
                // SAFETY: as above.
                unsafe { clear() };
                Ok("Weather runs again".into())
            }
            Request::God(on) => {
                // SAFETY: forwarded.
                let me = unsafe { self.me() }?;
                // SAFETY: SET_ENTITY_INVINCIBLE with the reference's two slots and on or off.
                unsafe { self.native(SET_ENTITY_INVINCIBLE, &[me[0], me[1], u64::from(on)]) }?;
                Ok(format!("God mode {}", if on { "on" } else { "off" }))
            }
            Request::Teleport(to) => {
                // SAFETY: forwarded.
                let me = unsafe { self.me() }?;
                // The vehicle with the player in it, when driving.
                // SAFETY: GET_VEHICLE_PED_IS_USING with the reference's two slots and no fallback.
                let veh = unsafe { self.native(GET_VEHICLE_PED_IS_USING, &[me[0], me[1], 0]) }.ok().filter(|v| v[0] != 0);
                let who = veh.map_or(me, |v| [v[0], v[1]]);
                let [x, y, z] = to.map(f32::to_bits);
                let place = [u64::from(x) | u64::from(y) << 32, u64::from(z)];
                // SET_ENTITY_COORDS(entity, place, keep tasks, 3 flags, -1.0): with the first flag
                // false the game ends the ped's tasks on each call, which faulted when repeated
                // (modpapi/scripthook-vi's TRAINER.md, 2026-12-06); true keeps them.
                // SAFETY: SET_ENTITY_COORDS with its nine slots.
                unsafe {
                    self.native(
                        SET_ENTITY_COORDS,
                        &[who[0], who[1], place[0], place[1], 1, 0, 0, 0, u64::from((-1.0f32).to_bits())],
                    )
                }?;
                Ok(format!("Teleported to {:.0}, {:.0}, {:.0}", to[0], to[1], to[2]))
            }
            Request::Spawn(key) => {
                self.ped().ok_or("there is no player yet")?;
                let spawn = self.spawn_function()?;
                // SAFETY: the function the title's vehicle cheats call with their model's key.
                let call: unsafe extern "win64" fn(u64) = unsafe { std::mem::transmute(spawn) };
                // SAFETY: what the title's vehicle cheats do on this thread.
                unsafe { call(key) };
                Ok(super::features::vehicle_name(key).map_or_else(|| "Vehicle spawned".into(), |n| format!("{n} spawned")))
            }
            Request::Do(f) => {
                // SAFETY: forwarded.
                let ctx = unsafe { self.ctx() }?;
                f(&ctx)
            }
            Request::Lift(by) => {
                // SAFETY: forwarded.
                let [x, y, z] = unsafe { self.world_position() }.ok_or("the player's place does not read")?;
                // SAFETY: forwarded.
                unsafe { self.perform(&Request::Teleport([x, y, z + by])) }
            }
            Request::Forward(by) => {
                // SAFETY: forwarded.
                let [x, y, z] = unsafe { self.world_position() }.ok_or("the player's place does not read")?;
                let f = self.forward().ok_or("the player's facing does not read")?;
                let len = (f[0] * f[0] + f[1] * f[1]).sqrt();
                if len < 1.0e-3 {
                    return Err("the player's facing does not read".into());
                }
                // SAFETY: forwarded.
                unsafe { self.perform(&Request::Teleport([x + f[0] / len * by, y + f[1] / len * by, z + 1.0])) }
            }
            Request::Remember(slot) => {
                // SAFETY: forwarded.
                let here = unsafe { self.world_position() }.ok_or("the player's place does not read")?;
                let mut saved = SAVED.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(s) = saved.get_mut(slot) {
                    *s = Some(here);
                }
                save_places(&saved);
                Ok(format!("Saved place {} at {:.0}, {:.0}, {:.0}", slot + 1, here[0], here[1], here[2]))
            }
        }
    }

    /// # Safety
    /// On the title's thread, from the deferred call.
    unsafe fn work(&self) {
        let frame = FRAMES.load(Ordering::Relaxed);
        let asked: Vec<Request> = QUEUE.lock().unwrap_or_else(|e| e.into_inner()).drain(..).collect();
        for request in asked {
            // SAFETY: forwarded.
            match unsafe { self.perform(&request) } {
                Ok(line) => note(line),
                Err(why) => note(format!("Not done: {why}")),
            }
        }
        if let Some(ped) = self.ped()
            && self.sites.has(&[Site::WantedGet, Site::WantedLevelAt])
        {
            // SAFETY: forwarded.
            let level = unsafe { self.wanted_level(ped) }.unwrap_or(-1);
            WANTED.store(level, Ordering::Relaxed);
            if NEVER_WANTED.load(Ordering::Relaxed) && level > 0 {
                // SAFETY: forwarded.
                if let Err(why) = unsafe { self.perform(&Request::Wanted(0)) } {
                    tracing::debug!(target: "game_menu", "never wanted: {why}");
                }
            }
        }
        if frame >= WORLD_AT.load(Ordering::Relaxed) + WORLD_EVERY {
            WORLD_AT.store(frame, Ordering::Relaxed);
            // SAFETY: forwarded.
            let place = unsafe { self.world_position() };
            *WORLD.lock().unwrap_or_else(|e| e.into_inner()) = place;
        }
        if GOD.load(Ordering::Relaxed) && frame >= GOD_AT.load(Ordering::Relaxed) + GOD_EVERY {
            GOD_AT.store(frame, Ordering::Relaxed);
            // SAFETY: forwarded.
            let _ = unsafe { self.perform(&Request::God(true)) };
        }
        if CLOCK_SYNC.load(Ordering::Relaxed)
            && let Some((h, m, _)) = self.clock()
        {
            let (hour, minute) = local_time();
            if (h, m) != (hour, minute) {
                // SAFETY: forwarded.
                let _ = unsafe { self.perform(&Request::Time { hour, minute }) };
            }
        }
        if super::features::busy() {
            // SAFETY: forwarded.
            if let Ok(ctx) = unsafe { self.ctx() } {
                super::features::frame(&ctx);
            }
        }
        if super::devcmd::waiting(frame) {
            // SAFETY: forwarded.
            if let Ok(ctx) = unsafe { self.ctx() } {
                super::devcmd::frame(&ctx, self.base);
            }
        }
    }
}

/// A line for the footer and the log, from the features.
pub(crate) fn note_line(line: String) {
    note(line);
}

/// Whether the title's thread has something of ours to do this frame.
fn work_waits(frame: u64) -> bool {
    QUEUE.try_lock().is_ok_and(|q| !q.is_empty())
        || super::features::busy()
        || super::devcmd::waiting(frame)
        || frame.is_multiple_of(WORLD_EVERY)
        || (GOD.load(Ordering::Relaxed) && frame >= GOD_AT.load(Ordering::Relaxed) + GOD_EVERY)
}

/// The title's update step calls this in place of its cheat input function.
extern "C" fn frame_hook() {
    let update = CHEATS_UPDATE.load(Ordering::Relaxed);
    if update != 0 {
        // SAFETY: the title's own function, called where the title called it, with nothing.
        let update: unsafe extern "C" fn() = unsafe { std::mem::transmute(update) };
        unsafe { update() };
    }
    let Some(game) = GAME.get() else { return };
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    if BROKEN.load(Ordering::Relaxed) || !work_waits(frame) {
        return;
    }
    let closure = Closure { data: TICKET.as_ptr().cast(), call: deferred, copy: copy_ticket, drop: drop_ticket };
    IN_HOOK.store(true, Ordering::Relaxed);
    // SAFETY: the title's deferred call, as its cheat input function calls it for a typed cheat.
    unsafe { (game.defer)(CHEAT_QUEUE, &closure) };
    IN_HOOK.store(false, Ordering::Relaxed);
}

unsafe extern "C" fn deferred(_ticket: *mut u32) {
    let Some(game) = GAME.get() else { return };
    // SAFETY: this is the deferred call, on the title's thread.
    if catch_unwind(AssertUnwindSafe(|| unsafe { game.work() })).is_err() {
        BROKEN.store(true, Ordering::Relaxed);
        note("The menu's work in the game failed once; it is off until the next start".into());
    }
}

unsafe extern "C" fn copy_ticket(to: *mut u32, from: *const u32) {
    if !to.is_null() && !from.is_null() {
        // SAFETY: the queue's storage for one entry and our ticket: four bytes each.
        unsafe { to.write_unaligned(from.read_unaligned()) };
    }
}

unsafe extern "C" fn drop_ticket(_ticket: *mut u32) {}

// --------------------------------------------------------------- the menu's

pub fn enabled() -> bool {
    std::env::var("LARP_GAME_MENU").map(|v| v.trim() != "0").unwrap_or(true)
}

/// Finds the title's code and hooks its cheat update.
///
/// # Safety
/// `base` is the mapped image `info` describes, and none of its code runs yet.
pub unsafe fn install(base: usize, info: &larp_pe::ImageInfo) {
    let fits = |s: &&larp_pe::SectionInfo| u64::from(s.rva) + u64::from(s.virtual_size) <= u64::from(info.size_of_image);
    // SAFETY: sections of the mapped image, readable, which nothing writes now.
    let bytes = |s: &larp_pe::SectionInfo| unsafe {
        std::slice::from_raw_parts((base + s.rva as usize) as *const u8, s.virtual_size as usize)
    };
    let code: Vec<(usize, &[u8])> = info
        .sections
        .iter()
        .filter(|s| s.characteristics & 0x2000_0000 != 0)
        .filter(fits)
        .map(|s| (s.rva as usize, bytes(s)))
        .collect();
    let started = std::time::Instant::now();
    let sites = resolve(&code, info.size_of_image as usize);
    for line in &sites.missing {
        tracing::warn!(target: "game_menu", "game menu: not found: {line}");
    }
    let (Some(call), Some(update), Some(defer)) =
        (sites.get(Site::HookCall), sites.get(Site::CheatsUpdate), sites.get(Site::Defer))
    else {
        off("the game's cheat update was not found in this executable".into());
        return;
    };
    CHEATS_UPDATE.store(base + update, Ordering::Relaxed);
    // SAFETY: the call the pattern found, its bytes as the pattern has them; nothing runs yet.
    if let Err(e) = unsafe { larp_loader::call_site(base + call, &[0xE8, 0x07, 0, 0, 0], frame_hook as *const () as usize) } {
        CHEATS_UPDATE.store(0, Ordering::Relaxed);
        off(format!("the game's cheat update could not be hooked: {e}"));
        return;
    }
    let functions = info.sections.iter().filter(fits).find(|s| s.name == ".pdata").map(|s| functions_of(bytes(s)));
    let (natives, repeated) = scan_natives(&code, &functions.unwrap_or_default());
    tracing::info!(
        target: "game_menu",
        "game menu: on (F4, or RB + d-pad left): {} of {SITES} places and {} natives found ({repeated} repeated) in {} ms",
        sites.count(),
        natives.0.len(),
        started.elapsed().as_millis()
    );
    *SAVED.lock().unwrap_or_else(|e| e.into_inner()) = load_places();
    let _ = GAME.set(Game {
        base,
        size: info.size_of_image as usize,
        // SAFETY: the address of the title's deferred call, found by its pattern.
        defer: unsafe { std::mem::transmute::<usize, unsafe extern "C" fn(u32, *const Closure)>(base + defer) },
        sites,
        natives,
    });
}

fn off(why: String) {
    tracing::warn!(target: "game_menu", "game menu: game actions off: {why}");
    *WHY_OFF.lock().unwrap_or_else(|e| e.into_inner()) = Some(why);
}

/// Why the game actions do nothing, if they do not.
pub fn why_off() -> Option<String> {
    if let Some(why) = WHY_OFF.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        return Some(why);
    }
    if GAME.get().is_none() {
        return Some("the game menu's hook is not installed".into());
    }
    if BROKEN.load(Ordering::Relaxed) {
        return Some("stopped after an error (see the log)".into());
    }
    if FRAMES.load(Ordering::Relaxed) == 0 {
        return Some("waiting for the game to start".into());
    }
    None
}

/// A line for the menu's footer.
pub fn say(line: String) {
    note(line);
}

pub fn ask(request: Request) {
    if let Some(why) = why_off() {
        note(format!("Not done: {why}"));
        return;
    }
    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).push_back(request);
}

pub fn has_natives_for_god() -> bool {
    GAME.get().is_some_and(|g| g.natives.find(PLAYER_PED_ID).is_some() && g.natives.find(SET_ENTITY_INVINCIBLE).is_some())
}

pub fn god() -> bool {
    GOD.load(Ordering::Relaxed)
}

pub fn set_god(on: bool) {
    GOD.store(on, Ordering::Relaxed);
    GOD_AT.store(FRAMES.load(Ordering::Relaxed), Ordering::Relaxed);
    ask(Request::God(on));
}

pub fn never_wanted() -> bool {
    NEVER_WANTED.load(Ordering::Relaxed)
}

pub fn set_never_wanted(on: bool) {
    NEVER_WANTED.store(on, Ordering::Relaxed);
    note(if on { "Never wanted on" } else { "Never wanted off" }.into());
}

pub fn clock_sync() -> bool {
    CLOCK_SYNC.load(Ordering::Relaxed)
}

pub fn set_clock_sync(on: bool) {
    CLOCK_SYNC.store(on, Ordering::Relaxed);
    note(if on { "Time follows your PC's clock" } else { "Time is the game's again" }.into());
}

pub fn wanted() -> i32 {
    WANTED.load(Ordering::Relaxed)
}

pub fn clock() -> Option<(i32, i32)> {
    GAME.get()?.clock().map(|(h, m, _)| (h, m))
}

pub fn paused() -> bool {
    GAME.get().and_then(Game::paused).unwrap_or(false)
}

/// The weather the menu shows (an index of [`WEATHER_NAMES`]) and whether it is forced.
pub fn weather() -> Option<(Option<usize>, bool)> {
    let w = GAME.get()?.weather()?;
    let hash = w.hashes.get(w.next as usize).copied();
    let shown = hash.and_then(|h| WEATHER_NAMES.iter().position(|n| joaat(n) == h));
    Some((shown, w.forced != u32::MAX))
}

pub fn set_weather(choice: usize) {
    let Some(name) = WEATHER_NAMES.get(choice) else { return };
    let Some(game) = GAME.get() else {
        ask(Request::WeatherFree);
        return;
    };
    match game.weather() {
        Some(w) => match w.hashes.iter().position(|h| *h == joaat(name)) {
            Some(index) => ask(Request::Weather(index as u32)),
            None => note(format!("Not done: the game has no weather named {name}")),
        },
        None => note("Not done: the weather is not loaded yet".into()),
    }
}

pub fn position() -> Option<[f32; 3]> {
    *WORLD.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn saved(slot: usize) -> Option<[f32; 3]> {
    SAVED.lock().unwrap_or_else(|e| e.into_inner()).get(slot).copied().flatten()
}

pub fn last() -> (u64, String) {
    (LAST_NUMBER.load(Ordering::Relaxed), LAST.lock().unwrap_or_else(|e| e.into_inner()).clone())
}

fn places_file() -> Option<std::path::PathBuf> {
    std::env::var_os("LARP_DATA_DIR").map(|d| std::path::PathBuf::from(d).join("game-menu-places.txt"))
}

fn load_places() -> [Option<[f32; 3]>; 5] {
    let mut out = [None; 5];
    let Some(text) = places_file().and_then(|p| std::fs::read_to_string(p).ok()) else { return out };
    for line in text.lines() {
        let n: Vec<f32> = line.split_whitespace().filter_map(|w| w.parse().ok()).collect();
        if let [slot, x, y, z] = n[..]
            && (0.0..5.0).contains(&slot)
        {
            out[slot as usize] = Some([x, y, z]);
        }
    }
    out
}

fn save_places(places: &[Option<[f32; 3]>; 5]) {
    let Some(path) = places_file() else { return };
    let text: String = places
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.map(|[x, y, z]| format!("{i} {x} {y} {z}\n")))
        .collect();
    let _ = std::fs::write(path, text);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_pattern_reads() {
        for place in PLACES {
            assert!(Pattern::parse(place.pattern).is_some(), "{}", place.what);
        }
    }

    #[test]
    fn a_pattern_finds_its_bytes_with_wildcards() {
        let p = Pattern::parse("48 ?? 05").unwrap();
        assert_eq!(p.find(&[0, 0x48, 0x11, 0x05, 0x48, 0x22, 0x06], 4), vec![1]);
    }

    #[test]
    fn a_native_call_hands_its_handler_the_slots_and_the_count() {
        unsafe extern "C" fn adder(context: *mut CallContext) {
            // SAFETY: the context and slots of `call_native`, alive through the call.
            unsafe {
                let c = &*context;
                let args = std::slice::from_raw_parts(c.args, c.count as usize);
                *c.ret = args.iter().sum();
                *c.ret.add(1) = c.count as u64;
            }
        }
        // SAFETY: `adder` takes one call context.
        let out = unsafe { call_native(adder as usize, &[1, 2, 3]) };
        assert_eq!(out[0], 6);
        assert_eq!(out[1], 3);
    }

    #[test]
    fn joaat_of_a_weather_name() {
        assert_eq!(joaat("CLEAR"), joaat("clear"));
        assert_ne!(joaat("RAIN"), joaat("CLEAR"));
    }
}
