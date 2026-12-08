//! The menu's features that go through the title's script natives: what each
//! row does, on the title's thread, and the ones held every few frames.
//!
//! The natives, their argument layouts and which of them behave in the game
//! come from modpapi/scripthook-vi: its NativeDB (CC BY 4.0, build
//! 1794606036) and its trainer's notes of what ran in the game
//! (`docs/TRAINER.md`, GPL-3.0). An entity reference and a vector take two
//! slots each (x and y packed in the first); a float is its bits in a slot.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::game::{self, Ctx, Ref};
use super::vehicles::VEHICLES;

type R = Result<String, String>;

/// Natives by their hash (modpapi/scripthook-vi's NativeDB, CC BY 4.0).
mod n {
    pub const GET_ENTITY_COORDS: u64 = 0x6C66_0BB2_5792_A0F9;
    pub const SET_ENTITY_COORDS: u64 = 0xF9F5_FD94_F97B_C258;
    pub const GET_ENTITY_FORWARD_VECTOR: u64 = 0xA44F_6468_DBED_263F;
    pub const SET_ENTITY_HEALTH: u64 = 0x7420_54EA_53D8_9812;
    pub const GET_ENTITY_HEALTH: u64 = 0x158C_3F08_7DC9_7878;
    pub const GET_ENTITY_MAX_HEALTH: u64 = 0x92E8_F3C3_EA28_A89F;
    pub const SET_PED_MAX_HEALTH: u64 = 0xB0CB_E62C_0A09_C873;
    pub const SET_DISABLE_PLAYER_WANTED_LEVEL: u64 = 0xC6E0_04E4_798B_2EC7;
    pub const SET_EVERYONE_IGNORE_PLAYER: u64 = 0x76DA_47AD_CB9C_F589;
    pub const SET_POLICE_IGNORE_PLAYER: u64 = 0x3CDC_5451_252F_7504;
    pub const SET_ENTITY_VISIBLE: u64 = 0x37B2_7ED0_E86B_4B03;
    pub const SET_PED_CAN_RAGDOLL: u64 = 0xA95A_B1D5_4ED7_C88F;
    pub const SET_ENTITY_CAN_BE_DAMAGED: u64 = 0x46F1_79E0_F2F9_2ADD;
    pub const RESTORE_PED_STAMINA: u64 = 0x7640_5DE0_98A9_7F2F;
    pub const GET_PED_MAX_STAMINA: u64 = 0x49EC_11AA_34BD_501D;
    pub const SET_PED_MOVE_RATE_OVERRIDE: u64 = 0x5AF5_C62E_F7A4_07F0;
    pub const FREEZE_ENTITY_POSITION: u64 = 0x294E_68AB_8261_0485;
    pub const SET_ENTITY_COLLISION: u64 = 0xF6BA_C473_0990_7DF6;
    pub const CLEAR_PED_BLOOD_DAMAGE: u64 = 0x5A5B_A7E8_701D_D98A;
    pub const CLEAR_PED_WETNESS: u64 = 0x255B_C181_638D_F889;
    pub const STOP_ENTITY_FIRE: u64 = 0x3BF3_E167_7C6F_8AE2;
    pub const SET_PED_MAX_TIME_UNDERWATER: u64 = 0xD726_1ADD_945B_D73A;
    pub const SET_PED_MAX_TIME_IN_WATER: u64 = 0xF99D_EEC2_BC37_AE96;
    pub const VI_CHARGE_SPECIAL_ABILITY: u64 = 0x8C63_A232_9E25_363C;
    pub const VI_GET_SECONDARY_PLAYER_PED: u64 = 0xDA47_D31E_9BE2_9968;
    pub const SET_PED_INFINITE_AMMO_CLIP: u64 = 0x4943_58BE_0455_E1F9;
    pub const REFILL_AMMO_IN_CURRENT_PED_WEAPON: u64 = 0x543F_AA0B_F5D5_4848;
    pub const SET_PED_AMMO_BY_TYPE: u64 = 0xEE18_9281_A02E_1E0F;
    pub const GIVE_WEAPON_COLLECTION_TO_PED: u64 = 0x338D_A2FB_7665_FB50;
    pub const MAKE_PED_DROP_WEAPON: u64 = 0x1AFD_2C98_310B_39A2;
    pub const SET_VEHICLE_FIXED: u64 = 0x562E_51A9_867E_ED7D;
    pub const SET_VEHICLE_ENGINE_HEALTH: u64 = 0x74B9_AB10_7423_A466;
    pub const SET_VEHICLE_BODY_HEALTH: u64 = 0x0D73_985F_AA33_551B;
    pub const SET_VEHICLE_PETROL_TANK_HEALTH: u64 = 0x1C41_36B3_954D_6E71;
    pub const GET_VEHICLE_ENGINE_HEALTH: u64 = 0xBC4D_DF7E_6F24_0053;
    pub const GET_VEHICLE_BODY_HEALTH: u64 = 0x81CC_3E91_BDEE_C47A;
    pub const SET_VEHICLE_DIRT_LEVEL: u64 = 0x116E_A2F5_8A73_CB9F;
    pub const SET_ENTITY_INVINCIBLE: u64 = 0x3BD9_0347_5A3C_78C9;
    pub const SET_VEHICLE_STRONG: u64 = 0x3607_7FC2_54CE_AAEA;
    pub const SET_VEHICLE_TYRES_CAN_BURST: u64 = 0xCAEF_901A_142F_5B16;
    pub const SET_VEHICLE_CAN_BE_VISIBLY_DAMAGED: u64 = 0x17EE_ABE3_B407_ECE5;
    pub const SET_VEHICLE_ENGINE_ON: u64 = 0x3465_D187_49B3_05EB;
    pub const SET_VEHICLE_FORWARD_SPEED: u64 = 0x60ED_0918_0606_D50B;
    pub const SET_VEHICLE_ON_GROUND_PROPERLY: u64 = 0xFE1F_80AD_8D9C_CCDA;
    pub const SET_VEHICLE_LIGHTS: u64 = 0x6AD3_5182_9D60_F5F1;
    pub const SET_VEHICLE_DOOR_OPEN: u64 = 0x5B98_DBED_AAF3_1C6D;
    pub const SET_VEHICLE_DOORS_SHUT: u64 = 0xA4EE_0DA5_5B00_329B;
    pub const SET_VEHICLE_DOOR_BROKEN: u64 = 0x5E39_287F_6999_30DF;
    pub const SET_PED_CAN_BE_KNOCKED_OFF_VEHICLE: u64 = 0xE4B8_83B7_859A_CA96;
    pub const SET_VEHICLE_GRAVITY: u64 = 0x588A_DBCC_60B3_3179;
    pub const SET_VEHICLE_TYRE_BURST: u64 = 0x7EBE_F0D1_E7E8_8C8D;
    pub const SET_VEHICLE_TYRE_FIXED: u64 = 0xE96D_F8FD_94B9_3678;
    pub const EXPLODE_VEHICLE: u64 = 0x13A8_9628_8A23_1261;
    pub const SET_VEHICLE_HANDBRAKE: u64 = 0x3B16_68EF_6E41_AE51;
    pub const SET_VEHICLE_FULLBEAM: u64 = 0x9408_EC23_8C9C_66B2;
    pub const SET_VEHICLE_INDICATOR_LIGHTS: u64 = 0x1561_A233_A564_614A;
    pub const SET_VEHICLE_INTERIORLIGHT: u64 = 0x0A0E_B658_A091_99B2;
    pub const SET_ENTITY_VELOCITY: u64 = 0x9169_2E90_E366_4484;
    pub const MODIFY_VEHICLE_TOP_SPEED: u64 = 0x8B35_3295_CA52_6C73;
    pub const SET_VEHICLE_HAS_BEEN_OWNED_BY_PLAYER: u64 = 0x12C6_863A_44A5_C057;
    pub const SET_VEHICLE_IS_STOLEN: u64 = 0x200D_A365_93CD_037E;
    pub const IS_WAYPOINT_ACTIVE: u64 = 0x3954_A11B_DFD4_E440;
    pub const GET_WAYPOINT_COORDS: u64 = 0x3C08_78C4_D64C_F2F8;
    pub const SET_WAYPOINT_OFF: u64 = 0xFDF2_CBC6_0573_BE17;
    pub const ADD_TO_CLOCK_TIME: u64 = 0x88FE_2CC9_5483_DAE3;
    pub const SET_CLOCK_TIME: u64 = 0x04D2_1127_C5AD_3A60;
    pub const GET_CLOCK_HOURS: u64 = 0x3D4E_6E66_37D3_0DF7;
    pub const GET_CLOCK_MINUTES: u64 = 0x47DC_2440_B1E9_DDCE;
    pub const SET_TIME_SCALE: u64 = 0xAF7A_B7A9_697D_509F;
    pub const SET_WEATHER_TYPE: u64 = 0x01F6_A4A5_A6E8_B0E5;
    pub const SET_RANDOM_WEATHER_TYPE: u64 = 0x1354_C38D_91A5_8041;
    pub const CLEAR_OVERRIDE_WEATHER: u64 = 0x9001_C33C_7F5C_670E;
    pub const CLEAR_WEATHER_TYPE_PERSIST: u64 = 0xECE1_B516_27A2_01A3;
    pub const SET_ALL_RANDOM_PEDS_FLEE_THIS_FRAME: u64 = 0xD0E2_14F5_2A3E_6759;
    pub const CLEAR_AREA: u64 = 0x1588_2A4E_C477_D569;
    pub const ADD_EXPLOSION: u64 = 0x6256_DACF_8290_A709;
    pub const STOP_FIRE_IN_RANGE: u64 = 0x42BD_E8F7_24C7_0DB8;
    pub const SET_CREATE_RANDOM_COPS: u64 = 0xFDB2_AC92_EFD1_974D;
    pub const SET_RANDOM_TRAINS: u64 = 0x817D_5675_EEA9_3911;
    pub const SET_RANDOM_BOATS: u64 = 0xB1C9_2478_0BB2_BB92;
    pub const SET_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME: u64 = 0x03D8_4ECC_9F9C_8B14;
    pub const SET_RANDOM_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME: u64 = 0x6F1E_15F3_E06E_2BBB;
    pub const SET_PARKED_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME: u64 = 0xC729_E2B5_0120_5689;
    pub const SET_PED_DENSITY_MULTIPLIER_THIS_FRAME: u64 = 0x20E1_0293_D13A_DD21;
    pub const SET_SCENARIO_PED_DENSITY_MULTIPLIER_THIS_FRAME: u64 = 0x5E3F_C767_85AA_9EBC;
    pub const STOP_GAMEPLAY_CAM_SHAKING: u64 = 0x6F04_9A06_1F21_BC2D;
    pub const SKIP_RADIO_FORWARD: u64 = 0x71D1_63DA_9224_4226;
    pub const SET_TRANSITION_TIMECYCLE_MODIFIER: u64 = 0x0B7E_27F3_006D_85F6;
    pub const SET_TIMECYCLE_MODIFIER_STRENGTH: u64 = 0x3AB3_C0C8_0248_B363;
    pub const CLEAR_TIMECYCLE_MODIFIER: u64 = 0x29CB_6E04_F1C0_B50D;
    pub const ANIMPOSTFX_STOP_ALL: u64 = 0xB39B_02DE_99A9_F5F2;
    pub const IS_MODEL_VALID: u64 = 0xF848_F103_C6D3_7271;
    pub const IS_MODEL_A_PED: u64 = 0x292E_8225_3C0F_6216;
}

// ---------------------------------------------------------- player model

/// A model key: the low 64 bits of MurmurHash3_x64_128 (seed 0) of the
/// lower-cased name (El1xr's finding; Austin Appleby's public-domain hash).
pub fn model_key(name: &str) -> u64 {
    let data = name.to_ascii_lowercase().into_bytes();
    const C1: u64 = 0x87c3_7b91_1142_53d5;
    const C2: u64 = 0x4cf5_ad43_2745_937f;
    fn fmix(mut k: u64) -> u64 {
        k ^= k >> 33;
        k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
        k ^= k >> 33;
        k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        k ^ (k >> 33)
    }
    let mix1 = |k: u64| k.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
    let mix2 = |k: u64| k.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
    let (mut h1, mut h2) = (0u64, 0u64);
    let blocks = data.chunks_exact(16);
    let tail = blocks.remainder();
    for block in blocks {
        h1 ^= mix1(u64::from_le_bytes(block[..8].try_into().unwrap()));
        h1 = h1.rotate_left(27).wrapping_add(h2).wrapping_mul(5).wrapping_add(0x52dc_e729);
        h2 ^= mix2(u64::from_le_bytes(block[8..].try_into().unwrap()));
        h2 = h2.rotate_left(31).wrapping_add(h1).wrapping_mul(5).wrapping_add(0x3849_5ab5);
    }
    let word = |bytes: &[u8]| bytes.iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b));
    if tail.len() > 8 {
        h2 ^= mix2(word(&tail[8..]));
    }
    if !tail.is_empty() {
        h1 ^= mix1(word(&tail[..tail.len().min(8)]));
    }
    h1 ^= data.len() as u64;
    h2 ^= data.len() as u64;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 = fmix(h1);
    h2 = fmix(h2);
    h1.wrapping_add(h2)
}

/// A change of the player's model asked for: (key, shown name).
static BECOME: Mutex<Option<(u64, String)>> = Mutex::new(None);

/// Asks to play as the model with this key, at once (see `charswap`).
pub fn become_model(key: u64, name: &str) {
    if !ready() {
        return;
    }
    *BECOME.lock().unwrap_or_else(|e| e.into_inner()) = Some((key, name.to_owned()));
}

fn yes(r: [u64; 4]) -> bool {
    r[0] & 0xFF != 0
}

fn step_become(c: &Ctx) {
    let asked = BECOME.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some((key, name)) = asked {
        let story = super::charswap::STORY.iter().any(|s| s.2 == key);
        let checked = if story {
            Ok(())
        } else if !c.call(n::IS_MODEL_VALID, &[key]).is_ok_and(yes) {
            Err(format!("the game has no model {name}"))
        } else if !c.call(n::IS_MODEL_A_PED, &[key]).is_ok_and(yes) {
            Err(format!("{name} is not a character model"))
        } else {
            Ok(())
        };
        match checked {
            Ok(()) => {
                if !super::charswap::ask(key, &name) {
                    game::note_line("Still changing, one moment".into());
                }
            }
            Err(why) => game::note_line(format!("Not done: {why}")),
        }
    }
    super::charswap::frame(c);
}

/// Names Niko Bellic could have in the game's files, built as model names
/// are (prefix, name, suffix); each is asked of the game by its key.
fn niko_names() -> Vec<String> {
    const BASES: &[&str] = &["niko", "nikobellic", "niko_bellic", "bellic", "nbellic", "n_bellic", "roman", "romanbellic", "roman_bellic"];
    const PRE: &[&str] =
        &["", "cs_", "ig_", "player_", "p_", "csb_", "u_m_y_", "u_m_m_", "a_m_y_", "mp_", "cs_story_", "player_story_", "s_m_y_"];
    const SUF: &[&str] = &["", "_00", "_01", "_02", "_0", "_1", "_m", "_ig", "_cs", "_p"];
    let mut v: Vec<String> =
        BASES.iter().flat_map(|b| PRE.iter().flat_map(move |p| SUF.iter().map(move |s| format!("{p}{b}{s}")))).collect();
    v.sort();
    v.dedup();
    v
}

fn look_for_niko(c: &Ctx) -> R {
    let names = niko_names();
    let mut found = Vec::new();
    for name in &names {
        if yes(c.call(n::IS_MODEL_VALID, &[model_key(name)])?) {
            found.push(name.clone());
        }
    }
    tracing::info!(target: "game_menu", "niko search: {} names asked, found {found:?}", names.len());
    match found.first() {
        Some(name) => {
            let name = name.clone();
            let key = model_key(&name);
            *BECOME.lock().unwrap_or_else(|e| e.into_inner()) = Some((key, name.clone()));
            Ok(format!("Found {name}!"))
        }
        None => Ok(format!("No Niko: the game knows none of {} names he could have", names.len())),
    }
}

// ------------------------------------------------------------------ helpers

fn fl(x: f32) -> u64 {
    u64::from(x.to_bits())
}

fn bo(b: bool) -> u64 {
    u64::from(b)
}

fn pack(p: [f32; 3]) -> [u64; 2] {
    [u64::from(p[0].to_bits()) | u64::from(p[1].to_bits()) << 32, u64::from(p[2].to_bits())]
}

fn vec3(r: [u64; 4]) -> [f32; 3] {
    [f32::from_bits(r[0] as u32), f32::from_bits((r[0] >> 32) as u32), f32::from_bits(r[1] as u32)]
}

fn int(r: [u64; 4]) -> i32 {
    r[0] as u32 as i32
}

fn float(r: [u64; 4]) -> f32 {
    f32::from_bits(r[0] as u32)
}

/// A native on an entity, then the other slots.
fn on(c: &Ctx, hash: u64, e: Ref, rest: &[u64]) -> Result<[u64; 4], String> {
    let mut a = Vec::with_capacity(2 + rest.len());
    a.extend_from_slice(&e);
    a.extend_from_slice(rest);
    c.call(hash, &a)
}

fn veh(c: &Ctx) -> Result<Ref, String> {
    c.veh.ok_or_else(|| "get in a vehicle first".to_owned())
}

fn pos(c: &Ctx, e: Ref) -> Result<[f32; 3], String> {
    let p = vec3(on(c, n::GET_ENTITY_COORDS, e, &[1])?);
    if p.iter().all(|v| v.is_finite() && v.abs() < 1.0e6) { Ok(p) } else { Err("the position does not read".into()) }
}

fn forward(c: &Ctx, e: Ref) -> Result<[f32; 3], String> {
    let f = vec3(on(c, n::GET_ENTITY_FORWARD_VECTOR, e, &[])?);
    let len = (f[0] * f[0] + f[1] * f[1]).sqrt();
    if len.is_finite() && len > 1.0e-3 { Ok([f[0] / len, f[1] / len, 0.0]) } else { Err("the facing does not read".into()) }
}

/// SET_ENTITY_COORDS keeping the ped's tasks (the first flag), as the
/// reference trainer found it does not fault when repeated.
fn move_to(c: &Ctx, e: Ref, p: [f32; 3]) -> Result<(), String> {
    let p2 = pack(p);
    on(c, n::SET_ENTITY_COORDS, e, &[p2[0], p2[1], 1, 0, 0, 0, fl(-1.0)]).map(|_| ())
}

fn ahead(c: &Ctx, by: f32) -> Result<[f32; 3], String> {
    let p = pos(c, c.ped)?;
    let f = forward(c, c.ped)?;
    Ok([p[0] + f[0] * by, p[1] + f[1] * by, p[2]])
}

fn done(s: &str) -> R {
    Ok(s.to_owned())
}

fn quiet() -> R {
    Ok(String::new())
}

fn onoff(what: &str, on: bool) -> R {
    Ok(format!("{what} {}", if on { "on" } else { "off" }))
}

// ------------------------------------------------------------------- tables

/// The weather types the game knows, by the joaat of their names (the
/// reference trainer's list: the types scripts set, then the base types).
pub const WEATHERS: &[(&str, u32)] = &[
    ("Sunny", 0x614A_1F91),
    ("Clear", 0xCF3A_0F21),
    ("Bright Sun", 0x57F5_3C65),
    ("Clear (Autumn)", 0xA073_0CC0),
    ("High Pressure", 0xF144_4588),
    ("High Pressure 2", 0xF5A8_7B65),
    ("Mixed", 0xE606_165B),
    ("Clouds", 0x30FD_AF5C),
    ("Overcast", 0xBB89_8D2D),
    ("Overcast 2", 0x5EBC_0DF0),
    ("Dark Overcast", 0x19D4_F1D9),
    ("Misty", 0x5974_E8E5),
    ("Fog", 0xD61B_DE01),
    ("Fog 2", 0x9033_FF87),
    ("Very Foggy", 0x6563_BA05),
    ("Drizzle", 0x995C_7F44),
    ("Shower", 0xE726_79D5),
    ("Rain", 0x54A6_9840),
    ("Thunder", 0xB677_829F),
    ("Thunderstorm", 0x7C1C_4A13),
    ("Hail", 0x75A9_E268),
    ("Hurricane", 0x320D_0951),
    ("Hurricane 2", 0x0365_3F47),
    ("Sandstorm", 0xB17F_6111),
];

/// The game's colour grades the reference trainer names (timecycle
/// modifiers, by name): the looks of ZiZc3/VI-Patch's filter.
const FILTERS: &[(&str, &str)] = &[
    ("Off", ""),
    ("Vice Neon", "MISSION_Prolgue_intro19"),
    ("Miami Pink", "TC_MOD_Volume_Test"),
    ("Golden Hour", "MISSION_Prolgue_intro24"),
    ("Synthwave", "MISSION_Prolgue_intro18"),
    ("Noir", "Game_MeditationEndFail_Dark"),
    ("Old Film", "Overlay_DroneDesat"),
    ("Night Vision", "EquipmentNightVision_Dark"),
];

/// The ammo types scripts pass (joaat), for the refill.
const AMMO_TYPES: &[u32] = &[
    0x743D_4F54, 0x0D05_319F, 0x6C7D_23B8, 0x9008_3D3B, 0x4C98_087B, 0xF84B_15C2, 0x6435_6159, 0x8328_416B, 0x57BD_498F,
    0x6AA1_343F, 0x6D31_94F3, 0x2144_350E, 0x5633_F9D5, 0x785B_097B, 0x7BCB_8955, 0x7EE6_CAA1, 0x9AAA_64AC,
];

/// Weapon collections scripts give, most used first (names where known).
const LOADOUTS: &[(&str, u32)] = &[
    ("Default loadout", 0xAFEF_2A99),
    ("Loadout A", 0x8DB3_5C42),
    ("Loadout B", 0xADBC_0C67),
    ("Loadout C", 0x34C4_B39F),
    ("Loadout D", 0x8085_641C),
    ("Loadout E", 0xF2B9_74F6),
    ("Loadout F", 0x9311_DED4),
    ("Loadout G", 0x836B_DE17),
    ("Loadout H", 0x6741_638E),
    ("Loadout I", 0xA44F_E437),
    ("Loadout J", 0x514C_6E15),
    ("Loadout K", 0xAD84_84F0),
    ("Loadout L", 0xF522_A594),
    ("Fists or knife", 0x9D55_58E1),
    ("Melee", 0x3B8F_078A),
];
const LOADOUT_SET: u32 = 0x0665_32DD;

pub fn vehicle_name(key: u64) -> Option<&'static str> {
    VEHICLES.iter().find(|v| v.3 == key).map(|v| v.1)
}

// ----------------------------------------------------------------- features

pub enum Kind {
    Act(fn(&Ctx) -> R),
    /// Applied on each switch; with `every` > 0 applied again every that many frames while on.
    Toggle { every: u64, apply: fn(&Ctx, bool) -> R },
    /// A number (or a list, with `show`), applied on each change; with
    /// `every` > 0 applied again every that many frames while not `default`.
    Number { min: f32, max: f32, step: f32, default: f32, every: u64, show: fn(f32) -> String, apply: fn(&Ctx, f32) -> R },
}

pub struct Feature {
    pub id: &'static str,
    pub label: &'static str,
    pub help: &'static str,
    pub kind: Kind,
}

const fn act(id: &'static str, label: &'static str, help: &'static str, f: fn(&Ctx) -> R) -> Feature {
    Feature { id, label, help, kind: Kind::Act(f) }
}

const fn toggle(id: &'static str, label: &'static str, help: &'static str, every: u64, apply: fn(&Ctx, bool) -> R) -> Feature {
    Feature { id, label, help, kind: Kind::Toggle { every, apply } }
}

#[allow(clippy::too_many_arguments)]
const fn number(
    id: &'static str,
    label: &'static str,
    help: &'static str,
    (min, max, step, default): (f32, f32, f32, f32),
    every: u64,
    show: fn(f32) -> String,
    apply: fn(&Ctx, f32) -> R,
) -> Feature {
    Feature { id, label, help, kind: Kind::Number { min, max, step, default, every, show, apply } }
}

fn list_name(names: &[(&str, u32)], v: f32) -> String {
    names.get(v as usize).map_or("?", |n| n.0).to_owned()
}

fn store(_: &Ctx, _: f32) -> R {
    quiet()
}

/// Every feature, by its id; the pages in `mod.rs` list them.
pub static FEATURES: &[Feature] = &[
    // ------------------------------------------------------------ player
    act("heal", "Heal", "Full health.", |c| {
        let max = int(on(c, n::GET_ENTITY_MAX_HEALTH, c.ped, &[0])?);
        on(c, n::SET_ENTITY_HEALTH, c.ped, &[max as u32 as u64, 0, 0, 0, 0])?;
        done("Healed")
    }),
    toggle("keep_health", "Keep Health Full", "Heals you whenever you lose health.", 20, |c, on_| {
        if on_ {
            let max = int(on(c, n::GET_ENTITY_MAX_HEALTH, c.ped, &[0])?);
            if int(on(c, n::GET_ENTITY_HEALTH, c.ped, &[])?) < max {
                on(c, n::SET_ENTITY_HEALTH, c.ped, &[max as u32 as u64, 0, 0, 0, 0])?;
            }
        }
        quiet()
    }),
    act("max_health", "Max Health 200", "Raises your max health to the game's limit (200) and heals.", |c| {
        on(c, n::SET_PED_MAX_HEALTH, c.ped, &[200])?;
        on(c, n::SET_ENTITY_HEALTH, c.ped, &[200, 0, 0, 0, 0])?;
        done("Max health 200")
    }),
    toggle("no_damage", "Can't Be Damaged", "Nothing can hurt you (a second kind of god mode).", 45, |c, b| {
        on(c, n::SET_ENTITY_CAN_BE_DAMAGED, c.ped, &[bo(!b)])?;
        onoff("Can't be damaged", b)
    }),
    toggle("wanted_off", "Disable Police", "The wanted system is off: no stars at all.", 45, |c, b| {
        on(c, n::SET_DISABLE_PLAYER_WANTED_LEVEL, c.ped, &[bo(b)])?;
        onoff("Wanted system disabled", b)
    }),
    toggle("police_ignore", "Police Ignore You", "Cops don't react to you.", 45, |c, b| {
        on(c, n::SET_POLICE_IGNORE_PLAYER, c.ped, &[bo(b)])?;
        onoff("Police ignore you", b)
    }),
    toggle("everyone_ignore", "Everyone Ignores You", "Nobody reacts to you.", 45, |c, b| {
        on(c, n::SET_EVERYONE_IGNORE_PLAYER, c.ped, &[bo(b)])?;
        onoff("Everyone ignores you", b)
    }),
    toggle("invisible", "Invisible", "You can't be seen (by you either).", 45, |c, b| {
        on(c, n::SET_ENTITY_VISIBLE, c.ped, &[bo(!b)])?;
        onoff("Invisible", b)
    }),
    toggle("no_ragdoll", "No Ragdoll", "You don't fall over when hit.", 45, |c, b| {
        on(c, n::SET_PED_CAN_RAGDOLL, c.ped, &[bo(!b)])?;
        onoff("No ragdoll", b)
    }),
    toggle("stamina", "Infinite Stamina", "Sprint forever.", 20, |c, b| {
        if b {
            let max = float(on(c, n::GET_PED_MAX_STAMINA, c.ped, &[])?);
            on(c, n::RESTORE_PED_STAMINA, c.ped, &[fl(max)])?;
        }
        quiet()
    }),
    toggle("fast_run", "Fast Run", "Runs and walks at the fastest the game allows (1.15x).", 1, |c, b| {
        on(c, n::SET_PED_MOVE_RATE_OVERRIDE, c.ped, &[fl(if b { 1.15 } else { 1.0 })])?;
        quiet()
    }),
    toggle("breath", "Unlimited Breath", "Stay underwater as long as you like.", 60, |c, b| {
        let t = if b { 100_000.0 } else { 30.0 };
        on(c, n::SET_PED_MAX_TIME_UNDERWATER, c.ped, &[fl(t)])?;
        on(c, n::SET_PED_MAX_TIME_IN_WATER, c.ped, &[fl(t)])?;
        quiet()
    }),
    toggle("ability", "Keep Ability Charged", "Your special ability meter stays full.", 30, |c, b| {
        if b {
            for t in 0..2 {
                on(c, n::VI_CHARGE_SPECIAL_ABILITY, c.ped, &[t, fl(1.0), 1, 0])?;
            }
        }
        quiet()
    }),
    toggle("freeze", "Freeze Position", "You can't move.", 0, |c, b| {
        on(c, n::FREEZE_ENTITY_POSITION, c.ped, &[bo(b)])?;
        onoff("Frozen", b)
    }),
    toggle("no_collision", "No Collision", "Walk through things (you may fall through the ground).", 45, |c, b| {
        on(c, n::SET_ENTITY_COLLISION, c.ped, &[bo(!b), bo(!b), 0])?;
        onoff("No collision", b)
    }),
    act("jump", "Super Jump", "A hop up into the air.", |_| {
        launch(5.0);
        quiet()
    }),
    act("launch", "Launch Up", "Throws you high into the air. The fall hurts without god mode.", |_| {
        launch(12.0);
        done("Up you go")
    }),
    act("clean", "Clean Up", "Washes off blood and water.", |c| {
        on(c, n::CLEAR_PED_BLOOD_DAMAGE, c.ped, &[])?;
        on(c, n::CLEAR_PED_WETNESS, c.ped, &[])?;
        done("Cleaned up")
    }),
    act("extinguish", "Put Out Fire", "Stops you burning.", |c| {
        on(c, n::STOP_ENTITY_FIRE, c.ped, &[0, 1])?;
        done("Fire out")
    }),
    act("suicide", "Suicide", "Kills you.", |c| {
        on(c, n::SET_ENTITY_HEALTH, c.ped, &[0, 0, 0, 0, 0])?;
        quiet()
    }),
    act("bring_second", "Bring Other Character", "Brings the other story character in front of you.", |c| {
        let o = c.call(n::VI_GET_SECONDARY_PLAYER_PED, &[])?;
        let o = [o[0], o[1]];
        if o[0] == 0 || o == c.ped {
            return Err("there is no other character now".into());
        }
        move_to(c, o, ahead(c, 4.0)?)?;
        done("Brought the other character")
    }),
    // ------------------------------------------------------------ weapons
    toggle("inf_ammo", "Infinite Ammo", "Never reload: the clip stays full.", 45, |c, b| {
        on(c, n::SET_PED_INFINITE_AMMO_CLIP, c.ped, &[bo(b)])?;
        onoff("Infinite ammo", b)
    }),
    act("refill", "Refill Ammo", "Every ammo type to its maximum.", |c| {
        refill(c)?;
        done("Ammo refilled")
    }),
    toggle("keep_ammo", "Keep Ammo Full", "Refills your ammo every few seconds.", 120, |c, b| {
        if b {
            refill(c)?;
        }
        quiet()
    }),
    number(
        "loadout",
        "Loadout",
        "Pick a weapon set, then Give Loadout. A loadout replaces the weapons you carry.",
        (0.0, (LOADOUTS.len() - 1) as f32, 1.0, 0.0),
        0,
        |v| list_name(LOADOUTS, v),
        store,
    ),
    act("give_loadout", "Give Loadout", "Gives the loadout picked above (replaces your weapons).", |c| {
        let pick = LOADOUTS.get(value("loadout") as usize).ok_or("no loadout picked")?;
        on(c, n::GIVE_WEAPON_COLLECTION_TO_PED, c.ped, &[u64::from(pick.1), u64::from(LOADOUT_SET)])?;
        Ok(format!("{} given (weapons can take a moment)", pick.0))
    }),
    act("drop_weapon", "Drop Weapon", "Drops the weapon in your hands.", |c| {
        on(c, n::MAKE_PED_DROP_WEAPON, c.ped, &[1, 0, 0, 0])?;
        done("Weapon dropped")
    }),
    // ------------------------------------------------------------ vehicle
    act("veh_repair", "Repair Vehicle", "Fixes all damage.", |c| {
        let v = veh(c)?;
        on(c, n::SET_VEHICLE_FIXED, v, &[])?;
        for h in [n::SET_VEHICLE_ENGINE_HEALTH, n::SET_VEHICLE_BODY_HEALTH, n::SET_VEHICLE_PETROL_TANK_HEALTH] {
            on(c, h, v, &[fl(1.0)])?;
        }
        done("Vehicle repaired")
    }),
    act("veh_wash", "Wash Vehicle", "Removes the dirt.", |c| {
        on(c, n::SET_VEHICLE_DIRT_LEVEL, veh(c)?, &[fl(0.0)])?;
        done("Vehicle washed")
    }),
    toggle("veh_god", "Indestructible", "Your vehicle can't be damaged or burst its tyres.", 45, |c, b| {
        let Some(v) = c.veh else { return quiet() };
        on(c, n::SET_ENTITY_INVINCIBLE, v, &[bo(b)])?;
        on(c, n::SET_VEHICLE_STRONG, v, &[bo(b)])?;
        on(c, n::SET_VEHICLE_TYRES_CAN_BURST, v, &[bo(!b)])?;
        on(c, n::SET_VEHICLE_CAN_BE_VISIBLY_DAMAGED, v, &[bo(!b)])?;
        quiet()
    }),
    toggle("veh_autofix", "Auto Repair", "Repairs your vehicle as soon as it's damaged.", 30, |c, b| {
        let (true, Some(v)) = (b, c.veh) else { return quiet() };
        let engine = float(on(c, n::GET_VEHICLE_ENGINE_HEALTH, v, &[])?);
        let body = float(on(c, n::GET_VEHICLE_BODY_HEALTH, v, &[])?);
        if engine < 0.99 || body < 0.99 {
            on(c, n::SET_VEHICLE_FIXED, v, &[])?;
        }
        quiet()
    }),
    number(
        "veh_boost_speed",
        "Boost Speed",
        "How fast Boost sends you (m/s).",
        (10.0, 150.0, 10.0, 50.0),
        0,
        |v| format!("{v:.0} m/s"),
        store,
    ),
    act("veh_boost", "Boost", "Shoots your vehicle forward.", |c| {
        on(c, n::SET_VEHICLE_FORWARD_SPEED, veh(c)?, &[fl(value("veh_boost_speed")), 0])?;
        quiet()
    }),
    act("veh_stop", "Stop Dead", "Stops your vehicle at once.", |c| {
        on(c, n::SET_VEHICLE_FORWARD_SPEED, veh(c)?, &[fl(0.0), 0])?;
        quiet()
    }),
    act("veh_flip", "Flip Upright", "Puts your vehicle back on its wheels.", |c| {
        on(c, n::SET_VEHICLE_ON_GROUND_PROPERLY, veh(c)?, &[1, 0, 0])?;
        done("Flipped upright")
    }),
    number(
        "veh_power",
        "Engine Power",
        "Extra engine power in percent (0 = normal). Kept on any vehicle you drive.",
        (0.0, 300.0, 25.0, 0.0),
        60,
        |v| if v == 0.0 { "Normal".into() } else { format!("+{v:.0}%") },
        |c, v| {
            if let Some(car) = c.veh {
                on(c, n::MODIFY_VEHICLE_TOP_SPEED, car, &[fl(v)])?;
            }
            quiet()
        },
    ),
    toggle("veh_seatbelt", "Seatbelt", "You never fall off a bike or fly out of the windscreen.", 45, |c, b| {
        on(c, n::SET_PED_CAN_BE_KNOCKED_OFF_VEHICLE, c.ped, &[bo(b)])?;
        onoff("Seatbelt", b)
    }),
    toggle("veh_engine_off", "Engine Off", "Turns the engine off (on again when switched back).", 0, |c, b| {
        on(c, n::SET_VEHICLE_ENGINE_ON, veh(c)?, &[bo(!b), 1, 0])?;
        onoff("Engine", !b)
    }),
    toggle("veh_burnout", "Burnout Mode", "Holds the car in place: accelerate to spin the wheels.", 1, |c, b| {
        if let (true, Some(v)) = (b, c.veh) {
            let z = pack([0.0, 0.0, 0.0]);
            on(c, n::SET_ENTITY_VELOCITY, v, &[z[0], z[1]])?;
        }
        quiet()
    }),
    toggle("veh_nogravity", "No Gravity", "Your vehicle floats.", 45, |c, b| {
        if let Some(v) = c.veh {
            on(c, n::SET_VEHICLE_GRAVITY, v, &[bo(!b)])?;
        }
        quiet()
    }),
    toggle("veh_invisible", "Invisible Vehicle", "Your vehicle can't be seen.", 45, |c, b| {
        if let Some(v) = c.veh {
            on(c, n::SET_ENTITY_VISIBLE, v, &[bo(!b)])?;
        }
        quiet()
    }),
    act("veh_launch", "Launch Vehicle", "Throws your vehicle up into the air.", |c| {
        let up = pack([0.0, 0.0, 25.0]);
        on(c, n::SET_ENTITY_VELOCITY, veh(c)?, &[up[0], up[1]])?;
        quiet()
    }),
    number(
        "veh_lights",
        "Lights",
        "Headlights: normal, off or on.",
        (0.0, 2.0, 1.0, 0.0),
        0,
        |v| ["Normal", "Off", "On"][v as usize % 3].into(),
        |c, v| {
            on(c, n::SET_VEHICLE_LIGHTS, veh(c)?, &[v as u64])?;
            quiet()
        },
    ),
    toggle("veh_fullbeam", "Full Beam", "High beams.", 0, |c, b| {
        on(c, n::SET_VEHICLE_FULLBEAM, veh(c)?, &[bo(b)])?;
        quiet()
    }),
    toggle("veh_hazards", "Hazard Lights", "Both indicators flash.", 0, |c, b| {
        let v = veh(c)?;
        on(c, n::SET_VEHICLE_INDICATOR_LIGHTS, v, &[0, bo(b)])?;
        on(c, n::SET_VEHICLE_INDICATOR_LIGHTS, v, &[1, bo(b)])?;
        quiet()
    }),
    toggle("veh_interior", "Interior Light", "The light inside.", 0, |c, b| {
        on(c, n::SET_VEHICLE_INTERIORLIGHT, veh(c)?, &[bo(b)])?;
        quiet()
    }),
    toggle("veh_handbrake", "Handbrake", "Holds the handbrake on.", 15, |c, b| {
        if let Some(v) = c.veh {
            on(c, n::SET_VEHICLE_HANDBRAKE, v, &[bo(b)])?;
        }
        quiet()
    }),
    act("veh_doors_open", "Open All Doors", "Opens every door, the bonnet and the boot.", |c| {
        let v = veh(c)?;
        for d in 0..6 {
            on(c, n::SET_VEHICLE_DOOR_OPEN, v, &[d, 0, 1])?;
        }
        quiet()
    }),
    act("veh_doors_shut", "Close All Doors", "Shuts every door.", |c| {
        on(c, n::SET_VEHICLE_DOORS_SHUT, veh(c)?, &[1])?;
        quiet()
    }),
    act("veh_doors_break", "Break Off Doors", "Rips every door off.", |c| {
        let v = veh(c)?;
        for d in 0..6 {
            on(c, n::SET_VEHICLE_DOOR_BROKEN, v, &[d, 0])?;
        }
        quiet()
    }),
    act("veh_tyres_burst", "Burst Tyres", "Pops every tyre.", |c| {
        let v = veh(c)?;
        for t in 0..8 {
            on(c, n::SET_VEHICLE_TYRE_BURST, v, &[t, 1, fl(1000.0)])?;
        }
        quiet()
    }),
    act("veh_tyres_fix", "Fix Tyres", "Fixes every tyre.", |c| {
        let v = veh(c)?;
        for t in 0..8 {
            on(c, n::SET_VEHICLE_TYRE_FIXED, v, &[t])?;
        }
        quiet()
    }),
    act("veh_own", "Make It Yours", "Marks the vehicle as owned, not stolen.", |c| {
        let v = veh(c)?;
        on(c, n::SET_VEHICLE_HAS_BEEN_OWNED_BY_PLAYER, v, &[1])?;
        on(c, n::SET_VEHICLE_IS_STOLEN, v, &[0])?;
        done("The vehicle is yours")
    }),
    act("veh_extinguish", "Put Out Vehicle Fire", "Stops your vehicle burning.", |c| {
        on(c, n::STOP_ENTITY_FIRE, veh(c)?, &[0, 1])?;
        quiet()
    }),
    act("veh_explode", "Explode Vehicle", "Blows it up (get out first!).", |c| {
        on(c, n::EXPLODE_VEHICLE, veh(c)?, &[1, 0, 0, 0])?;
        quiet()
    }),
    // ------------------------------------------------------------ teleport
    act("tp_waypoint", "Teleport To Waypoint", "Set a waypoint on the map first. Takes your vehicle along.", |c| {
        if c.call(n::IS_WAYPOINT_ACTIVE, &[])?[0] & 0xFF == 0 {
            return Err("set a waypoint on the map first".into());
        }
        let w = vec3(c.call(n::GET_WAYPOINT_COORDS, &[])?);
        let me = pos(c, c.target())?;
        let z = if w[2] != 0.0 && w[2].is_finite() { w[2] } else { me[2] };
        move_to(c, c.target(), [w[0], w[1], z])?;
        Ok(format!("Teleported to the waypoint ({:.0}, {:.0})", w[0], w[1]))
    }),
    act("tp_waypoint_off", "Remove Waypoint", "Clears the map waypoint.", |c| {
        c.call(n::SET_WAYPOINT_OFF, &[])?;
        done("Waypoint removed")
    }),
    number("tp_step", "Step Size", "How far the steps below go.", (5.0, 500.0, 5.0, 10.0), 0, |v| format!("{v:.0} m"), store),
    act("tp_forward", "Step Forward", "The way you face, by the step size.", |c| {
        let t = c.target();
        let p = pos(c, t)?;
        let f = forward(c, t)?;
        let d = value("tp_step");
        move_to(c, t, [p[0] + f[0] * d, p[1] + f[1] * d, p[2]])?;
        quiet()
    }),
    act("tp_up", "Step Up", "Straight up, by the step size.", |c| {
        let t = c.target();
        let p = pos(c, t)?;
        move_to(c, t, [p[0], p[1], p[2] + value("tp_step")])?;
        quiet()
    }),
    act("tp_down", "Step Down", "Straight down, by the step size.", |c| {
        let t = c.target();
        let p = pos(c, t)?;
        move_to(c, t, [p[0], p[1], p[2] - value("tp_step")])?;
        quiet()
    }),
    act("tp_second", "Go To Other Character", "Teleports you to the other story character.", |c| {
        let o = c.call(n::VI_GET_SECONDARY_PLAYER_PED, &[])?;
        let o = [o[0], o[1]];
        if o[0] == 0 || o == c.ped {
            return Err("there is no other character now".into());
        }
        let q = pos(c, o)?;
        if q[2] > 2000.0 {
            return Err("the other character is parked off the map: bring them to you instead".into());
        }
        move_to(c, c.target(), [q[0] + 1.0, q[1], q[2]])?;
        done("Teleported to the other character")
    }),
    // ------------------------------------------------------------ time
    act("hour_plus", "Forward One Hour", "", |c| {
        c.call(n::ADD_TO_CLOCK_TIME, &[1, 0, 0])?;
        quiet()
    }),
    act("hour_minus", "Back One Hour", "", |c| {
        let h = int(c.call(n::GET_CLOCK_HOURS, &[])?);
        let m = int(c.call(n::GET_CLOCK_MINUTES, &[])?);
        c.call(n::SET_CLOCK_TIME, &[((h + 23) % 24) as u64, m.clamp(0, 59) as u64, 0, 0])?;
        quiet()
    }),
    number(
        "time_scale",
        "Slow Motion",
        "Game speed: 100% is normal.",
        (0.1, 1.0, 0.1, 1.0),
        1,
        |v| format!("{:.0}%", v * 100.0),
        |c, v| {
            c.call(n::SET_TIME_SCALE, &[fl(v)])?;
            quiet()
        },
    ),
    toggle("pause_world", "Pause World", "Everything stops; the menu still works.", 1, |c, b| {
        c.call(n::SET_TIME_SCALE, &[fl(if b { 0.0 } else { value("time_scale") })])?;
        quiet()
    }),
    // ------------------------------------------------------------ weather
    number(
        "weather",
        "Weather",
        "Left and right change the weather now.",
        (0.0, (WEATHERS.len() - 1) as f32, 1.0, 0.0),
        0,
        |v| list_name(WEATHERS, v),
        |c, v| {
            set_weather(c, v)?;
            Ok(format!("Weather: {}", list_name(WEATHERS, v)))
        },
    ),
    toggle("weather_hold", "Lock Weather", "Keeps the weather picked above.", 60, |c, b| {
        if b {
            set_weather(c, value("weather"))?;
        }
        quiet()
    }),
    act("weather_random", "Random Weather", "", |c| {
        c.call(n::SET_RANDOM_WEATHER_TYPE, &[0, 0])?;
        done("Random weather")
    }),
    act("weather_free", "Let Weather Run", "The game picks the weather again.", |c| {
        set_off("weather_hold");
        c.call(n::CLEAR_OVERRIDE_WEATHER, &[])?;
        c.call(n::CLEAR_WEATHER_TYPE_PERSIST, &[])?;
        done("The weather runs again")
    }),
    // ------------------------------------------------------------ world
    number(
        "traffic",
        "Traffic",
        "How many cars drive around (100% is normal).",
        (0.0, 3.0, 0.25, 1.0),
        1,
        |v| format!("{:.0}%", v * 100.0),
        |c, v| {
            for h in [
                n::SET_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME,
                n::SET_RANDOM_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME,
                n::SET_PARKED_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME,
            ] {
                c.call(h, &[fl(v)])?;
            }
            quiet()
        },
    ),
    number(
        "peds",
        "Pedestrians",
        "How many people walk around (100% is normal).",
        (0.0, 3.0, 0.25, 1.0),
        1,
        |v| format!("{:.0}%", v * 100.0),
        |c, v| {
            c.call(n::SET_PED_DENSITY_MULTIPLIER_THIS_FRAME, &[fl(v)])?;
            c.call(n::SET_SCENARIO_PED_DENSITY_MULTIPLIER_THIS_FRAME, &[fl(v)])?;
            quiet()
        },
    ),
    toggle("flee", "Everyone Flees", "People run away from you.", 1, |c, b| {
        if b {
            on(c, n::SET_ALL_RANDOM_PEDS_FLEE_THIS_FRAME, c.ped, &[])?;
        }
        quiet()
    }),
    toggle("no_cops", "No Random Police", "No police cars and cops around town.", 60, |c, b| {
        c.call(n::SET_CREATE_RANDOM_COPS, &[bo(!b)])?;
        quiet()
    }),
    toggle("no_trains", "No Trains", "", 60, |c, b| {
        c.call(n::SET_RANDOM_TRAINS, &[bo(!b)])?;
        quiet()
    }),
    toggle("no_boats", "No Boats", "", 60, |c, b| {
        c.call(n::SET_RANDOM_BOATS, &[bo(!b)])?;
        quiet()
    }),
    act("clear_area", "Clear Area", "Removes cars and people within 50 m.", |c| {
        let p = pack(pos(c, c.ped)?);
        c.call(n::CLEAR_AREA, &[p[0], p[1], fl(50.0), 0x0B5C_0583])?;
        done("Area cleared")
    }),
    act("stop_fires", "Put Out Fires", "Puts out every fire within 50 m.", |c| {
        let p = pack(pos(c, c.ped)?);
        c.call(n::STOP_FIRE_IN_RANGE, &[p[0], p[1], fl(50.0)])?;
        done("Fires out")
    }),
    act("explosion", "Explosion Ahead", "Something blows up 12 m in front of you.", |c| {
        let p = pack(ahead(c, 12.0)?);
        c.call(n::ADD_EXPLOSION, &[p[0], p[1], 0, fl(1.0), 1, 0, fl(1.0)])?;
        quiet()
    }),
    // ------------------------------------------------------------ misc
    toggle("no_shake", "No Camera Shake", "", 1, |c, b| {
        if b {
            c.call(n::STOP_GAMEPLAY_CAM_SHAKING, &[1])?;
        }
        quiet()
    }),
    number(
        "filter",
        "Colour Filter",
        "The game's own colour grades.",
        (0.0, (FILTERS.len() - 1) as f32, 1.0, 0.0),
        0,
        |v| FILTERS.get(v as usize).map_or("?", |f| f.0).into(),
        |c, v| {
            apply_filter(c, v)?;
            quiet()
        },
    ),
    number(
        "filter_strength",
        "Filter Strength",
        "",
        (0.1, 2.0, 0.1, 1.0),
        0,
        |v| format!("{:.0}%", v * 100.0),
        |c, _| {
            apply_filter(c, value("filter"))?;
            quiet()
        },
    ),
    act("clear_fx", "Clear Screen Effects", "Stops the game's screen effects and filters.", |c| {
        c.call(n::ANIMPOSTFX_STOP_ALL, &[])?;
        c.call(n::CLEAR_TIMECYCLE_MODIFIER, &[])?;
        done("Screen effects cleared")
    }),
    act("radio_next", "Next Radio Station", "", |c| {
        c.call(n::SKIP_RADIO_FORWARD, &[])?;
        quiet()
    }),
    // ------------------------------------------------------------ character
    act(
        "niko",
        "Look For Niko Bellic",
        "Asks the game for 1,170 names Niko could have. If he is there, you become him.",
        look_for_niko,
    ),
];

fn refill(c: &Ctx) -> Result<(), String> {
    let _ = on(c, n::REFILL_AMMO_IN_CURRENT_PED_WEAPON, c.ped, &[]);
    for &t in AMMO_TYPES {
        on(c, n::SET_PED_AMMO_BY_TYPE, c.ped, &[u64::from(t), 9999, 0])?;
    }
    Ok(())
}

fn set_weather(c: &Ctx, v: f32) -> Result<(), String> {
    let (_, hash) = WEATHERS.get(v as usize).ok_or("no such weather")?;
    // (hash, 1, 1, 0, 0.0, 0, 1): the form the game's scripts use most.
    c.call(n::SET_WEATHER_TYPE, &[u64::from(*hash), 1, 1, 0, fl(0.0), 0, 1]).map(|_| ())
}

fn apply_filter(c: &Ctx, v: f32) -> Result<(), String> {
    match FILTERS.get(v as usize) {
        Some((_, name)) if !name.is_empty() => {
            c.call(n::SET_TRANSITION_TIMECYCLE_MODIFIER, &[u64::from(game::joaat(name)), fl(0.0)])?;
            c.call(n::SET_TIMECYCLE_MODIFIER_STRENGTH, &[fl(value("filter_strength"))])?;
        }
        _ => {
            c.call(n::CLEAR_TIMECYCLE_MODIFIER, &[])?;
        }
    }
    Ok(())
}

// -------------------------------------------------------------------- state

#[derive(Clone, Copy, PartialEq)]
enum Pending {
    None,
    Run,
    Switch,
    Change,
}

#[derive(Clone, Copy)]
struct Slot {
    on: bool,
    value: f32,
    pending: Pending,
    last: u64,
}

static SLOTS: Mutex<Vec<Slot>> = Mutex::new(Vec::new());
static BUSY: AtomicBool = AtomicBool::new(false);
/// A rise of the player in progress: (speed up in m/s, height of the feet, when last moved).
static LAUNCH: Mutex<Option<(f32, f32, Instant)>> = Mutex::new(None);

fn slots() -> std::sync::MutexGuard<'static, Vec<Slot>> {
    let mut s = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    if s.is_empty() {
        *s = FEATURES
            .iter()
            .map(|f| Slot {
                on: false,
                value: match f.kind {
                    Kind::Number { default, .. } => default,
                    _ => 0.0,
                },
                pending: Pending::None,
                last: 0,
            })
            .collect();
    }
    s
}

fn index(id: &str) -> Option<usize> {
    FEATURES.iter().position(|f| f.id == id)
}

pub fn feature(id: &str) -> Option<&'static Feature> {
    FEATURES.iter().find(|f| f.id == id)
}

fn held(f: &Feature, s: &Slot) -> bool {
    match f.kind {
        Kind::Toggle { every, .. } => s.on && every > 0,
        Kind::Number { every, default, .. } => every > 0 && s.value != default,
        Kind::Act(_) => false,
    }
}

fn update_busy(s: &[Slot]) {
    let busy = s.iter().zip(FEATURES).any(|(s, f)| s.pending != Pending::None || held(f, s));
    BUSY.store(busy, Ordering::Relaxed);
}

/// Whether the title's thread has feature work this frame.
pub fn busy() -> bool {
    BUSY.load(Ordering::Relaxed)
        || LAUNCH.try_lock().is_ok_and(|l| l.is_some())
        || BECOME.try_lock().is_ok_and(|b| b.is_some())
        || super::charswap::busy()
}

fn ready() -> bool {
    if let Some(why) = game::why_off() {
        game::note_line(format!("Not done: {why}"));
        return false;
    }
    true
}

fn mark(id: &str, change: impl FnOnce(&mut Slot)) {
    let Some(i) = index(id) else { return };
    let mut s = slots();
    change(&mut s[i]);
    update_busy(&s);
}

pub fn is_on(id: &str) -> bool {
    index(id).is_some_and(|i| slots()[i].on)
}

pub fn value(id: &str) -> f32 {
    index(id).map_or(0.0, |i| slots()[i].value)
}

pub fn shown(id: &str) -> String {
    match feature(id).map(|f| &f.kind) {
        Some(Kind::Number { show, .. }) => show(value(id)),
        _ => String::new(),
    }
}

pub fn run(id: &str) {
    if ready() {
        mark(id, |s| s.pending = Pending::Run);
    }
}

pub fn switch(id: &str) {
    if ready() {
        mark(id, |s| {
            s.on = !s.on;
            s.pending = Pending::Switch;
        });
    }
}

fn set_off(id: &str) {
    mark(id, |s| s.on = false);
}

/// One step of a number left (-1) or right (+1); lists wrap around.
pub fn step(id: &str, dir: i32) {
    let Some(Kind::Number { min, max, step, .. }) = feature(id).map(|f| &f.kind) else { return };
    let (min, max, step) = (*min, *max, *step);
    if !ready() {
        return;
    }
    mark(id, |s| {
        let list = step == 1.0 && min == 0.0;
        let next = s.value + step * dir as f32;
        s.value = if list {
            if next > max + 0.01 { min } else if next < min - 0.01 { max } else { next }
        } else {
            next.clamp(min, max)
        };
        s.value = (s.value / step).round() * step;
        s.pending = Pending::Change;
    });
}

fn launch(speed: f32) {
    let mut l = LAUNCH.lock().unwrap_or_else(|e| e.into_inner());
    if l.is_none() {
        // The height is filled in on the title's thread.
        *l = Some((speed, f32::NAN, Instant::now()));
    }
}

/// The rise of a launch or jump: the ped is moved up frame by frame (the
/// game holds a ped on foot to the ground against a velocity), slowing as
/// under gravity; the fall is the game's own.
fn step_launch(c: &Ctx) {
    let mut l = LAUNCH.lock().unwrap_or_else(|e| e.into_inner());
    let Some((speed, z, at)) = l.as_mut() else { return };
    if c.veh.is_some() {
        *l = None;
        return;
    }
    let Ok(p) = pos(c, c.ped) else {
        *l = None;
        return;
    };
    if z.is_nan() {
        // GET_ENTITY_COORDS gives the centre, SET_ENTITY_COORDS takes the feet: about 1 m apart.
        *z = p[2] - 1.0;
    }
    let dt = at.elapsed().as_secs_f32().clamp(0.0, 0.1);
    *at = Instant::now();
    *z += *speed * dt;
    *speed -= 9.8 * dt;
    if *speed <= 0.0 || move_to(c, c.ped, [p[0], p[1], *z]).is_err() {
        *l = None;
    }
}

/// On the title's thread, from the menu's deferred work: what was asked, then
/// what is held.
pub fn frame(c: &Ctx) {
    let work: Vec<(usize, Pending, bool, f32)> = {
        let mut s = slots();
        let mut work = Vec::new();
        for (i, (slot, f)) in s.iter_mut().zip(FEATURES).enumerate() {
            let due = held(f, slot)
                && match f.kind {
                    Kind::Toggle { every, .. } | Kind::Number { every, .. } => c.frame >= slot.last + every,
                    Kind::Act(_) => false,
                };
            if slot.pending != Pending::None || due {
                work.push((i, slot.pending, slot.on, slot.value));
                slot.pending = Pending::None;
                slot.last = c.frame;
            }
        }
        update_busy(&s);
        work
    };
    for (i, pending, on_, v) in work {
        let f = &FEATURES[i];
        let asked = pending != Pending::None;
        let result = match f.kind {
            Kind::Act(run) => run(c),
            Kind::Toggle { apply, .. } => apply(c, on_),
            Kind::Number { apply, .. } => apply(c, v),
        };
        match result {
            Ok(line) if asked && !line.is_empty() => game::note_line(line),
            Ok(_) => {}
            Err(why) if asked => game::note_line(format!("Not done: {why}")),
            Err(why) => {
                // A held feature that fails stops, so it does not fail every frame.
                tracing::debug!(target: "game_menu", "{}: {why}", f.id);
                if matches!(f.kind, Kind::Toggle { .. }) && !why.contains("vehicle") {
                    set_off(f.id);
                    game::note_line(format!("{} turned off: {why}", f.label));
                }
            }
        }
    }
    step_launch(c);
    step_become(c);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_unique() {
        for (i, f) in FEATURES.iter().enumerate() {
            assert!(FEATURES[..i].iter().all(|g| g.id != f.id), "{}", f.id);
        }
    }

    #[test]
    fn weather_hashes_are_the_joaat_of_their_names() {
        assert_eq!(game::joaat("SUNNY"), 0x614A_1F91);
        assert_eq!(game::joaat("THUNDERSTORM"), 0x7C1C_4A13);
        assert_eq!(game::joaat("AM_Clear"), 0xCF3A_0F21);
    }

    #[test]
    fn model_keys_match_the_game() {
        assert_eq!(model_key("cs_mandy"), 0x9546_0BFD_B390_7738);
        assert_eq!(model_key("player_story000_00"), 0x6B13_B6B4_3F95_9856);
        for (_, _, name, key) in super::super::peds::PEDS {
            assert_eq!(model_key(name), *key, "{name}");
        }
        assert_eq!(niko_names().len(), 1170);
    }

    #[test]
    fn a_vector_packs_x_and_y_in_one_slot() {
        let p = pack([1.0, 2.0, 3.0]);
        assert_eq!(vec3([p[0], p[1], 0, 0]), [1.0, 2.0, 3.0]);
    }
}
