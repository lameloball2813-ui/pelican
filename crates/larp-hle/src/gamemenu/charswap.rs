//! Playing as any character model at once, with no loading, the way the game
//! itself switches between Jason and Lucia.
//!
//! The game's story characters ("persistent characters") each have a
//! definition whose model is looked up by name when the character's ped is
//! made. One of them (Shanese, a minor character) is borrowed: its model entry
//! is pointed at the model asked for, the character is made and owned by one
//! of the game's own script threads, then the game's character switch hands the
//! player to it, and the entry is put back. The new ped has the model's own
//! default look. Asking again releases the borrowed character first, so the
//! next model gets a fresh ped.
//!
//! Every address here is of the dumped build (`game_scarlett_master.exe`,
//! xboxsx-930); each function's first bytes are checked before it is called,
//! so another build only gets "not done".

use std::sync::Mutex;

use super::game::{self, Ctx};
use super::mem;

/// The borrowed character (Shanese).
const SLOT: u32 = 0xBF10_39AF;
/// Jason's and Lucia's character hashes, and the keys of their models.
pub const STORY: [(u32, &str, u64); 2] =
    [(0x072B_3FF4, "Jason", 0xFBF1_DAE4_1545_B75D), (0xD058_819F, "Lucia", 0x6B13_B6B4_3F95_9856)];

mod rva {
    /// () -> the character switch manager.
    pub const MANAGER: usize = 0x550_6990;
    /// (manager, character hash, 0, 1, 0, promise or null): the switch.
    pub const SWITCH: usize = 0x284_AA10;
    /// (character hash) -> its definition.
    pub const DEFINITION: usize = 0x4FC_D1C0;
    /// (registry, 0, definition hash) -> its index in the registry.
    pub const REGISTRY_FIND: usize = 0x52A_FEF0;
    /// (name hash) -> the name's record, whose first word is a cached model key.
    pub const NAME_RECORD: usize = 0x01A_3430;
    /// (&out handle, character hash, &owner thread id): makes the character.
    pub const CREATE: usize = 0x1C0_F6E0;
    /// (thread id) -> the script thread.
    pub const THREAD: usize = 0x4F6_1F30;
    /// A function of the game's script thread kind (its vtable's slot 0x58).
    pub const SCRIPT_THREAD_KIND: usize = 0x000_4870;
    /// The character registry (a pointer).
    pub const REGISTRY: usize = 0xA9E_C8E0;
    /// The script threads' table: u32 capacity, u32 count, entries pointer.
    pub const THREADS: usize = 0x98C_1840;
    /// (character holder) -> its ped object, or null.
    pub const PED_OF: usize = 0x4FD_EC90;
    /// (ped id) -> the ped's element, whose word at 0x18 is its inventory.
    pub const ELEMENT: usize = 0x50A_B0F0;
}

/// The first bytes of each function called, from the dumped build.
const PROLOGUES: [(usize, &[u8]); 10] = [
    (rva::MANAGER, &[0xB8, 0x58, 0x01, 0x00, 0x00, 0x48, 0x03, 0x05]),
    (rva::SWITCH, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54]),
    (rva::DEFINITION, &[0x56, 0x44, 0x8B, 0x05, 0xF8, 0x3B, 0x8E, 0x02]),
    (rva::REGISTRY_FIND, &[0x56, 0x57, 0x89, 0xD0, 0x4C, 0x6B, 0xC8, 0x38]),
    (rva::NAME_RECORD, &[0x56, 0x48, 0x8B, 0x05, 0xE0, 0xCA, 0xC8, 0x09]),
    (rva::CREATE, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48]),
    (rva::THREAD, &[0x56, 0x48, 0x83, 0xEC, 0x20, 0x85, 0xC9, 0x75]),
    (rva::SCRIPT_THREAD_KIND, &[0xB0, 0x01, 0xC3, 0xCC]),
    (rva::PED_OF, &[0x48, 0x85, 0xC9, 0x74, 0x5F, 0x8B, 0x91, 0xB0]),
    (rva::ELEMENT, &[0x89, 0xC8, 0x25, 0x00, 0x00, 0x3E, 0x00, 0x3D]),
];

mod n {
    pub const GET_ENTITY_MODEL: u64 = 0x6DEF_2C9A_2589_560C;
    pub const GET_ENTITY_COORDS: u64 = 0x6C66_0BB2_5792_A0F9;
    pub const SET_ENTITY_COORDS: u64 = 0xF9F5_FD94_F97B_C258;
    pub const GET_PLAYER_INDEX: u64 = 0x26A8_372B_B81C_7A4F;
    pub const VI_GET_PLAYER_CHARACTER_HASH: u64 = 0x6BB6_83FC_651C_CE47;
    pub const DELETE_PERSCHAR: u64 = 0xB2A0_083F_0388_3A4B;
    pub const FORCE_DESPAWN_PERSCHAR: u64 = 0x093C_2D78_84DF_B077;
    pub const VI_GET_PERSISTENT_CHARACTER: u64 = 0xCFF4_391A_EED2_20A9;
    pub const GET_PERSCHAR_PED_INDEX: u64 = 0x9351_E011_CE38_F58E;
    pub const GET_ATTRIBUTE_RANK: u64 = 0xD6FB_F21F_5B37_1DC1;
    pub const SET_ATTRIBUTE_BASE_RANK: u64 = 0xA2B8_2B1A_A25E_D1FD;
    pub const GET_PED_MAX_HEALTH: u64 = 0x17CD_B10C_B8FF_5BE9;
    pub const SET_PED_MAX_HEALTH: u64 = 0xB0CB_E62C_0A09_C873;
    pub const GET_ENTITY_HEALTH: u64 = 0x158C_3F08_7DC9_7878;
    pub const SET_ENTITY_HEALTH: u64 = 0x7420_54EA_53D8_9812;
    pub const GET_PED_COMBAT_ATTRIBUTE: u64 = 0x91D6_1B1C_33D4_DFA6;
    pub const SET_PED_COMBAT_ATTRIBUTES: u64 = 0xF86A_1FE6_6088_6B8C;
    pub const GET_PED_BRAWLING_STYLE: u64 = 0xBBA0_13AE_1394_A641;
    pub const SET_PED_BRAWLING_STYLE: u64 = 0xD773_2A92_7457_C33B;
    pub const GET_PED_INTERACTION_PERSONALITY: u64 = 0x4507_736D_2852_C381;
    pub const SET_PED_INTERACTION_PERSONALITY: u64 = 0xF8EF_A055_DB37_D109;
    pub const IS_PLAYER_BEING_ARRESTED: u64 = 0x9C3A_7C8B_37E7_C516;
    pub const IS_PED_BEING_ARRESTED: u64 = 0xBA01_2977_6F5F_60C5;
    pub const IS_PED_CUFFED: u64 = 0x436E_F97A_8B1A_A64C;
    pub const IS_PED_DEAD_OR_DYING: u64 = 0x7736_AFC7_CCE8_2124;
    pub const GET_PED_CONFIG_FLAG: u64 = 0x376D_4AEC_811A_CEE7;
    pub const SET_PED_CONFIG_FLAG: u64 = 0x40BE_3B9C_E6EC_01B3;
    pub const GET_ENTITY_HEADING: u64 = 0x91D0_AAF8_3DCF_226A;
    pub const SET_ENTITY_HEADING: u64 = 0xBA3B_9AE4_30D4_63F9;
    pub const SET_ENTITY_VISIBLE: u64 = 0x37B2_7ED0_E86B_4B03;
    pub const SET_ENTITY_COLLISION: u64 = 0xF6BA_C473_0990_7DF6;
    pub const FREEZE_ENTITY_POSITION: u64 = 0x294E_68AB_8261_0485;
    pub const IS_PED_USING_ANY_SCENARIO: u64 = 0x7F07_AEBC_A854_B5CF;
    pub const GET_SCENARIO_POINT_PED_IS_USING: u64 = 0x90AD_CA65_2086_6CCA;
    pub const DOES_SCENARIO_POINT_EXIST: u64 = 0x6918_6B2E_7BEB_8A53;
    pub const TASK_USE_SCENARIO_POINT: u64 = 0xB495_7DE3_3325_19CD;
}

/// How many of the ped's attribute ranks (health, stamina, ...) are carried over.
const ATTRIBUTES: u64 = 8;
/// Ped flags a story character has and a borrowed ped lacks (melee and the like).
const FLAGS: [u64; 5] = [13, 179, 180, 186, 264];
/// How many combat attributes are carried over.
const COMBAT: u64 = 100;

#[derive(Clone, Copy, PartialEq)]
enum Stage {
    /// Leave the borrowed character and release it.
    Start,
    /// Make it again with the new model and switch to it.
    Make,
    /// Put the new ped where the player was.
    Place,
}

struct Job {
    key: u64,
    name: String,
    stage: Stage,
    at: u64,
    /// The last frame to wait for the new ped.
    until: u64,
    pos: Option<[u64; 2]>,
    heading: Option<u64>,
    /// The ped left behind, and the scenario point (leaning, sitting, ...) it was using.
    from: [u64; 2],
    scenario: Option<u64>,
}

static JOB: Mutex<Option<Job>> = Mutex::new(None);
/// The borrowed character's handle while it is made, to release it.
static MADE: Mutex<Option<[u64; 2]>> = Mutex::new(None);
/// The borrowed character's model words and what they said, until its new ped is made.
static WAS: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
/// The story character the player last was, whose inventory and strength go with them.
static HOME: Mutex<u32> = Mutex::new(STORY[0].0);
/// The borrowed ped's inventory word and what it held before the home inventory was lent to it.
static LENT: Mutex<Option<(usize, u64)>> = Mutex::new(None);
/// The story character's ped, hidden where it stood while the player is someone else.
static HIDDEN: Mutex<Option<[u64; 2]>> = Mutex::new(None);
/// How the home character fights (brawling style) and its interaction personality,
/// read while it is the player. Jason's are known before he is first read.
static STYLE: Mutex<(u64, u64)> = Mutex::new((0x080B_4E9B, 0x48C5_8E62));

/// Hides (or shows again) a ped left behind, so the new one stands in its place.
fn hide(c: &Ctx, ped: [u64; 2], hidden: bool) {
    let on = u64::from(!hidden);
    let _ = c.call(n::FREEZE_ENTITY_POSITION, &[ped[0], ped[1], u64::from(hidden)]);
    let _ = c.call(n::SET_ENTITY_COLLISION, &[ped[0], ped[1], on, on, 0]);
    let _ = c.call(n::SET_ENTITY_VISIBLE, &[ped[0], ped[1], on]);
}

fn unhide(c: &Ctx) {
    if let Some(p) = HIDDEN.lock().unwrap_or_else(|e| e.into_inner()).take() {
        hide(c, p, false);
    }
}

fn put_back() {
    for (w, v) in WAS.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
        mem::write(w, &v.to_le_bytes());
    }
}

/// Asks for a change; one asked for while another runs is let go, so two never overlap.
pub fn ask(key: u64, name: &str) -> bool {
    let mut job = JOB.lock().unwrap_or_else(|e| e.into_inner());
    if job.is_some() {
        return false;
    }
    *job = Some(Job { key, name: name.to_owned(), stage: Stage::Start, at: 0, until: 0, pos: None, heading: None, from: [0; 2], scenario: None });
    true
}

pub fn busy() -> bool {
    JOB.try_lock().is_ok_and(|j| j.is_some()) || LENT.try_lock().is_ok_and(|l| l.is_some())
}

fn yes(r: Result<[u64; 4], String>) -> bool {
    r.is_ok_and(|r| r[0] & 0xff != 0)
}

/// Every frame while the home inventory is lent: it is handed back the moment
/// the game may tear the borrowed ped's inventory down (an arrest, a death, or
/// the game switching the player away), since two peds share it. The home
/// character's way of fighting is kept on the ped as well.
fn watch(c: &Ctx) {
    if LENT.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
        return;
    }
    let me = c.ped;
    let ending = yes(c.call(n::IS_PLAYER_BEING_ARRESTED, &[me[0], me[1], 1]))
        || yes(c.call(n::IS_PED_BEING_ARRESTED, &[me[0], me[1]]))
        || yes(c.call(n::IS_PED_CUFFED, &[me[0], me[1]]))
        || yes(c.call(n::IS_PED_DEAD_OR_DYING, &[me[0], me[1], 1]))
        || character(c).is_ok_and(|now| now != SLOT);
    if ending {
        give_back();
        tracing::info!(target: "game_menu", "character swap: the inventory was handed back (arrest, death or switch)");
        return;
    }
    if c.frame.is_multiple_of(15) {
        let (style, personality) = *STYLE.lock().unwrap_or_else(|e| e.into_inner());
        if c.call(n::GET_PED_BRAWLING_STYLE, &[me[0], me[1]]).is_ok_and(|r| r[0] & 0xffff_ffff != style) {
            let _ = c.call(n::SET_PED_BRAWLING_STYLE, &[me[0], me[1], style]);
        }
        if c.call(n::GET_PED_INTERACTION_PERSONALITY, &[me[0], me[1]]).is_ok_and(|r| r[0] & 0xffff_ffff != personality) {
            let _ = c.call(n::SET_PED_INTERACTION_PERSONALITY, &[me[0], me[1], personality]);
        }
    }
}

/// The 16 bytes the game's handle functions read with aligned loads.
#[repr(C, align(16))]
struct Handle([u64; 2]);

fn image_ok(base: usize) -> bool {
    PROLOGUES.iter().all(|(at, bytes)| mem::read_vec(base + at, bytes.len()).is_some_and(|b| b == *bytes))
}

/// # Safety
/// `base + rva` is a function of the title, checked by `image_ok`, taking up to six integer arguments.
unsafe fn call(base: usize, rva: usize, a: [u64; 6]) -> u64 {
    let f: unsafe extern "win64" fn(u64, u64, u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(base + rva) };
    unsafe { f(a[0], a[1], a[2], a[3], a[4], a[5]) }
}

fn character(c: &Ctx) -> Result<u32, String> {
    let player = c.call(n::GET_PLAYER_INDEX, &[])?[0] as u32;
    Ok(c.call(n::VI_GET_PLAYER_CHARACTER_HASH, &[u64::from(player)])?[0] as u32)
}

fn switch(c: &Ctx, to: u32) {
    let base = c.base();
    // SAFETY: on the title's thread; the image was checked.
    unsafe {
        let manager = call(base, rva::MANAGER, [0; 6]);
        call(base, rva::SWITCH, [manager, u64::from(to), 0, 1, 0, 0]);
    }
}

/// A running script thread of the game's own kind, to own the character.
fn owner(base: usize) -> Option<u32> {
    let table = base + rva::THREADS;
    let capacity = mem::read_u32(table)?.min(4096) as usize;
    let entries = mem::read_u64(table + 8)? as usize;
    let kind = (base + rva::SCRIPT_THREAD_KIND) as u64;
    (0..capacity).find_map(|i| {
        let id = mem::read_u32(entries + i * 16)?;
        if id == 0 {
            return None;
        }
        // SAFETY: the title's own lookup of a thread by its id.
        let thread = unsafe { call(base, rva::THREAD, [u64::from(id), 0, 0, 0, 0, 0]) } as usize;
        if thread == 0 {
            return None;
        }
        let vtable = mem::read_u64(thread)? as usize;
        let state = mem::read_vec(thread + 0x344, 1)?[0];
        let resources = mem::read_u64(thread + 0x378)?;
        (mem::read_u64(vtable + 0x58)? == kind && state != 7 && resources != 0 && resources != u64::MAX).then_some(id)
    })
}

/// Where the borrowed character's model is looked up: its model entry and its
/// name's record, each with a cached model key first.
fn model_words(base: usize) -> Result<[usize; 2], String> {
    let lost = || "the character data was not found".to_string();
    // SAFETY: the title's own lookups, on its thread; the image was checked.
    let def = unsafe { call(base, rva::DEFINITION, [u64::from(SLOT), 0, 0, 0, 0, 0]) } as usize;
    if def == 0 {
        return Err(lost());
    }
    let def_hash = mem::read_u32(def + 0x10).ok_or_else(lost)?;
    let registry = mem::read_u64(base + rva::REGISTRY).filter(|r| *r != 0).ok_or_else(lost)?;
    let index = unsafe { call(base, rva::REGISTRY_FIND, [registry, 0, u64::from(def_hash), 0, 0, 0]) } as u32;
    if index == u32::MAX {
        return Err(lost());
    }
    let entries = mem::read_u64(registry as usize + 0x20).ok_or_else(lost)? as usize;
    let entry = mem::read_u64(entries + index as usize * 8).filter(|e| *e != 0).ok_or_else(lost)? as usize;
    let model = mem::read_u64(entry + 0x10).filter(|m| *m != 0).ok_or_else(lost)? as usize;
    let name = mem::read_u32(model + 0x20).ok_or_else(lost)?;
    let record = unsafe { call(base, rva::NAME_RECORD, [u64::from(name), 0, 0, 0, 0, 0]) } as usize;
    if record == 0 {
        return Err(lost());
    }
    Ok([model, record])
}

/// The inventory word of a character's ped (its element's word at 0x18), if its ped is there.
fn inventory_word(base: usize, who: u32) -> Option<usize> {
    // SAFETY: the title's own lookups, on its thread; the image was checked.
    let def = unsafe { call(base, rva::DEFINITION, [u64::from(who), 0, 0, 0, 0, 0]) } as usize;
    let instance = mem::read_u64(def.checked_add(0x180).filter(|_| def != 0)?).filter(|i| *i != 0)? as usize;
    let holder = mem::read_u64(instance + 0x38).filter(|h| *h != 0)?;
    let ped = unsafe { call(base, rva::PED_OF, [holder, 0, 0, 0, 0, 0]) } as usize;
    if ped == 0 {
        return None;
    }
    let id = mem::read_u32(ped + 0x9c)?;
    let element = unsafe { call(base, rva::ELEMENT, [u64::from(id), 0, 0, 0, 0, 0]) } as usize;
    (element != 0).then_some(element + 0x18)
}

/// Gives the borrowed ped the home character's inventory (weapons, ammo, items,
/// money). The game hands each character its own inventory as it switches, so
/// the switch is done once more, home and back in one frame, and the inventory
/// is lent right after it, before anything reads it.
fn lend(c: &Ctx) -> Result<(), String> {
    let base = c.base();
    let home = *HOME.lock().unwrap_or_else(|e| e.into_inner());
    switch(c, home);
    switch(c, SLOT);
    let theirs = inventory_word(base, home).and_then(|w| mem::read_u64(w)).filter(|v| *v != 0);
    let mine = inventory_word(base, SLOT);
    let (Some(theirs), Some(mine)) = (theirs, mine) else {
        return Err("the inventory was not found".into());
    };
    let was = mem::read_u64(mine).ok_or("the inventory was not found")?;
    if !mem::write(mine, &theirs.to_le_bytes()) {
        return Err("the inventory could not be lent".into());
    }
    *LENT.lock().unwrap_or_else(|e| e.into_inner()) = Some((mine, was));
    Ok(())
}

/// Puts the borrowed ped's own inventory back, so the home one is never let go with it.
fn give_back() {
    if let Some((w, v)) = LENT.lock().unwrap_or_else(|e| e.into_inner()).take() {
        mem::write(w, &v.to_le_bytes());
    }
}

/// Health and the strength ranks of the home character, onto the player's ped.
fn copy_strength(c: &Ctx) {
    let home = *HOME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(pc) = c.call(n::VI_GET_PERSISTENT_CHARACTER, &[u64::from(home)]) else { return };
    let Ok(from) = c.call(n::GET_PERSCHAR_PED_INDEX, &[pc[0], pc[1]]) else { return };
    let (from, to) = ([from[0], from[1]], c.ped);
    if from == [0, 0] {
        return;
    }
    for i in 0..ATTRIBUTES {
        if let Ok(r) = c.call(n::GET_ATTRIBUTE_RANK, &[from[0], from[1], i]) {
            let _ = c.call(n::SET_ATTRIBUTE_BASE_RANK, &[to[0], to[1], i, r[0] & 0xffff_ffff]);
        }
    }
    // The ped flags and combat settings the player's melee goes by.
    for f in FLAGS {
        if let Ok(v) = c.call(n::GET_PED_CONFIG_FLAG, &[from[0], from[1], f, 0]) {
            let _ = c.call(n::SET_PED_CONFIG_FLAG, &[to[0], to[1], f, v[0] & 0xff]);
        }
    }
    for i in 0..COMBAT {
        if let Ok(v) = c.call(n::GET_PED_COMBAT_ATTRIBUTE, &[from[0], from[1], i]) {
            let _ = c.call(n::SET_PED_COMBAT_ATTRIBUTES, &[to[0], to[1], i, v[0] & 0xff]);
        }
    }
    let (style, personality) = *STYLE.lock().unwrap_or_else(|e| e.into_inner());
    let _ = c.call(n::SET_PED_BRAWLING_STYLE, &[to[0], to[1], style]);
    let _ = c.call(n::SET_PED_INTERACTION_PERSONALITY, &[to[0], to[1], personality]);
    if let Ok(m) = c.call(n::GET_PED_MAX_HEALTH, &[from[0], from[1]]) {
        let _ = c.call(n::SET_PED_MAX_HEALTH, &[to[0], to[1], m[0] & 0xffff_ffff]);
    }
    if let Ok(h) = c.call(n::GET_ENTITY_HEALTH, &[from[0], from[1]]) {
        let _ = c.call(n::SET_ENTITY_HEALTH, &[to[0], to[1], h[0] & 0xffff_ffff, 0, 0, 0, 0]);
    }
}

fn release(c: &Ctx) {
    give_back();
    if let Some(h) = MADE.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let _ = c.call(n::DELETE_PERSCHAR, &h);
        let _ = c.call(n::FORCE_DESPAWN_PERSCHAR, &h);
    }
}

fn make(c: &Ctx, key: u64) -> Result<(), String> {
    let base = c.base();
    let id = owner(base).ok_or("no game script is running to own the character")?;
    let words = model_words(base)?;
    put_back();
    *WAS.lock().unwrap_or_else(|e| e.into_inner()) = words.iter().map(|w| (*w, mem::read_u64(*w).unwrap_or(0))).collect();
    for w in words {
        if !mem::write(w, &key.to_le_bytes()) {
            put_back();
            return Err("the character data could not be written".into());
        }
    }
    let mut handle = Handle([0; 2]);
    let owner_id = Handle([u64::from(id), 0]);
    // SAFETY: on the title's thread; the image was checked; both buffers outlive the calls.
    unsafe {
        call(base, rva::CREATE, [&mut handle as *mut Handle as u64, u64::from(SLOT), &owner_id as *const Handle as u64, 0, 0, 0]);
    }
    if handle.0 != [0, 0] {
        *MADE.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle.0);
    }
    // The ped is made during the switch, or a few frames later when the
    // character was made before: the words go back once it is there.
    switch(c, SLOT);
    tracing::info!(target: "game_menu", "character swap: owner {id:#x}, handle {:#x} {:#x}", handle.0[0], handle.0[1]);
    Ok(())
}

/// On the title's thread, every frame while a change is asked for.
pub fn frame(c: &Ctx) {
    let mut job = JOB.lock().unwrap_or_else(|e| e.into_inner());
    let Some(j) = job.as_mut() else {
        drop(job);
        watch(c);
        return;
    };
    if c.frame < j.at {
        return;
    }
    let result: Result<Option<String>, String> = (|| match j.stage {
        Stage::Start => {
            if !image_ok(c.base()) {
                return Err("this build of the game is not the one this was made for".into());
            }
            j.pos = c.call(n::GET_ENTITY_COORDS, &[c.ped[0], c.ped[1], 1]).ok().map(|r| [r[0], r[1]]);
            j.heading = c.call(n::GET_ENTITY_HEADING, &[c.ped[0], c.ped[1]]).ok().map(|r| r[0] & 0xffff_ffff);
            j.from = c.ped;
            if c.call(n::IS_PED_USING_ANY_SCENARIO, &[c.ped[0], c.ped[1], 0]).is_ok_and(|r| r[0] & 0xff != 0) {
                j.scenario = c.call(n::GET_SCENARIO_POINT_PED_IS_USING, &[c.ped[0], c.ped[1], 0]).ok().map(|r| r[0]).filter(|p| *p != 0);
            }
            let now = character(c)?;
            if let Some(story) = STORY.iter().find(|s| s.0 == now) {
                *HOME.lock().unwrap_or_else(|e| e.into_inner()) = story.0;
                let style = c.call(n::GET_PED_BRAWLING_STYLE, &[c.ped[0], c.ped[1]]).map(|r| r[0] & 0xffff_ffff);
                let personality = c.call(n::GET_PED_INTERACTION_PERSONALITY, &[c.ped[0], c.ped[1]]).map(|r| r[0] & 0xffff_ffff);
                if let (Ok(style), Ok(personality)) = (style, personality) {
                    if style != 0 && personality != 0 {
                        *STYLE.lock().unwrap_or_else(|e| e.into_inner()) = (style, personality);
                    }
                }
            }
            if let Some(story) = STORY.iter().find(|s| s.2 == j.key) {
                if now == story.0 {
                    return Ok(Some(format!("Already {}", story.1)));
                }
                give_back();
                unhide(c);
                *HOME.lock().unwrap_or_else(|e| e.into_inner()) = story.0;
                switch(c, story.0);
                release(c);
                j.stage = Stage::Place;
                j.at = c.frame + 2;
                j.until = c.frame + 180;
                return Ok(None);
            }
            if now == SLOT {
                // Off the borrowed character first, so it can be let go.
                give_back();
                switch(c, *HOME.lock().unwrap_or_else(|e| e.into_inner()));
            }
            release(c);
            j.stage = Stage::Make;
            j.at = c.frame + 30;
            Ok(None)
        }
        Stage::Make => {
            make(c, j.key)?;
            j.stage = Stage::Place;
            j.at = c.frame + 2;
            j.until = c.frame + 180;
            Ok(None)
        }
        Stage::Place => {
            let model = c.call(n::GET_ENTITY_MODEL, &[c.ped[0], c.ped[1]])?[0];
            if model != j.key && c.frame < j.until {
                // The player's reference catches up with the switch a few frames later.
                j.at = c.frame + 5;
                return Ok(None);
            }
            put_back();
            if model != j.key {
                return Err(format!("the game did not make {} (the player's model is {model:#018x})", j.name));
            }
            let story = STORY.iter().any(|s| s.2 == j.key);
            let lent = if story { Ok(()) } else { lend(c) };
            // The ped left behind (a story character) is hidden where it stood, so
            // the new one takes its place instead of being pushed behind it.
            if j.from != [0, 0] && j.from != c.ped && !story && STORY.iter().any(|s| s.0 == *HOME.lock().unwrap_or_else(|e| e.into_inner())) {
                let mut hidden = HIDDEN.lock().unwrap_or_else(|e| e.into_inner());
                if hidden.is_none() {
                    hide(c, j.from, true);
                    *hidden = Some(j.from);
                }
            }
            if let Some(p) = j.pos {
                let _ = c.call(n::SET_ENTITY_COORDS, &[c.ped[0], c.ped[1], p[0], p[1], 1, 0, 0, 0, u64::from((-1.0f32).to_bits())]);
            }
            if let Some(h) = j.heading {
                let _ = c.call(n::SET_ENTITY_HEADING, &[c.ped[0], c.ped[1], h]);
            }
            if !story {
                copy_strength(c);
            }
            // Carry on with what the old ped was doing (leaning on a rail, sitting, ...).
            if let Some(point) = j.scenario {
                if c.call(n::DOES_SCENARIO_POINT_EXIST, &[point]).is_ok_and(|r| r[0] & 0xff != 0) {
                    let _ = c.call(n::TASK_USE_SCENARIO_POINT, &[c.ped[0], c.ped[1], point, 0, 0, 1, 1, 0, 0, u64::from((-1.0f32).to_bits()), 1, 0]);
                }
            }
            Ok(Some(match lent {
                Ok(()) => format!("You are now {}", j.name),
                Err(why) => format!("You are now {} ({why})", j.name),
            }))
        }
    })();
    match result {
        Ok(None) => {}
        Ok(Some(line)) => {
            game::note_line(line);
            *job = None;
        }
        Err(why) => {
            put_back();
            tracing::info!(target: "game_menu", "character swap: {why}");
            game::note_line(format!("Not done: {why}"));
            *job = None;
        }
    }
}
