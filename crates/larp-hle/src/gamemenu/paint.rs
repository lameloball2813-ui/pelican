//! The game menu's picture: a classic trainer column on the left of the
//! screen (a blue banner, a black page bar with the row count, rows on a
//! see-through black, the picked row white with dark text, a footer and a
//! help box), painted with GDI on the processor when something changes and
//! blended over the game by `larp_gpu::overlay` (everything outside the
//! column fully see-through). The layout is that of a 1920 x 1080
//! reference, scaled to the output's height.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

use super::{Shown, Value};

type Rgb = (u8, u8, u8);
type Font = (&'static str, u32, i32);

const HEAD_FACE: &str = "Bahnschrift SemiBold Condensed";
const BODY_FACE: &str = "Bahnschrift";

const BANNER_TOP: Rgb = (0x2D, 0x7B, 0xE0);
const BANNER_BOTTOM: Rgb = (0x0E, 0x3A, 0x8C);
const WHITE: Rgb = (0xFF, 0xFF, 0xFF);
const INK: Rgb = (0x0B, 0x0B, 0x0F);
const BLACK: Rgb = (0x00, 0x00, 0x00);
const PAGE_BAR: Rgb = (0x05, 0x05, 0x08);
const ROW: Rgb = (0x08, 0x08, 0x0C);
const ACCENT: Rgb = (0x6F, 0xB6, 0xFF);
const DIM: Rgb = (0xB4, 0xB8, 0xC2);
const OK: Rgb = (0x5C, 0xD6, 0x7A);
const BAD: Rgb = (0xFF, 0x8A, 0x8A);

/// Reference measures (1920 x 1080).
const LEFT: f32 = 48.0;
const TOP: f32 = 48.0;
const WIDTH: f32 = 440.0;
const BANNER_H: f32 = 104.0;
const BAR_H: f32 = 38.0;
const ROW_H: f32 = 40.0;
const FOOT_H: f32 = 34.0;
const VISIBLE: usize = 12;

pub(super) fn show(v: Shown) {
    larp_gpu::overlay::show_painted(Arc::new(move |w, h| paint(&v, w, h)));
}

fn paint(v: &Shown, w: u32, h: u32) -> Option<(u32, u32, Vec<[u8; 4]>)> {
    if w < 160 || h < 120 {
        return None;
    }
    let k = h as f32 / 1080.0;
    let mut c = Canvas::new(w, h)?;
    let s = |x: f32| x * k;
    let (x0, x1) = (s(LEFT), s(LEFT + WIDTH));
    let pad = s(16.0);
    let mut y = s(TOP);

    // The banner.
    c.gradient_v(x0, y, x1, y + s(BANNER_H), BANNER_TOP, BANNER_BOTTOM, 235);
    c.rect(x0, y + s(BANNER_H) - s(3.0), x1, y + s(BANNER_H), ACCENT, 255);
    let title_font: Font = (HEAD_FACE, s(58.0) as u32, 600);
    let tw = c.width("Pelican", title_font);
    c.text((x0 + x1) / 2.0 - tw / 2.0, y + s(BANNER_H) / 2.0, "Pelican", title_font, WHITE);
    y += s(BANNER_H);

    // The page bar: the title and the row count.
    c.rect(x0, y, x1, y + s(BAR_H), PAGE_BAR, 240);
    let bar_font: Font = (HEAD_FACE, s(22.0) as u32, 600);
    c.text(x0 + pad, y + s(BAR_H) / 2.0, v.title, bar_font, ACCENT);
    let count = format!("{}/{}", v.cursor + 1, v.rows.len().max(1));
    c.text_right(x1 - pad, y + s(BAR_H) / 2.0, &count, bar_font, WHITE);
    y += s(BAR_H);

    // The rows, scrolled so the cursor shows.
    let first = v.cursor.saturating_sub(VISIBLE - 1).min(v.rows.len().saturating_sub(VISIBLE));
    let row_font: Font = (BODY_FACE, s(21.0) as u32, 400);
    let value_font: Font = (BODY_FACE, s(20.0) as u32, 400);
    for (i, (label, value)) in v.rows.iter().enumerate().skip(first).take(VISIBLE) {
        let picked = i == v.cursor;
        let (bg, alpha, fg) = if picked { (WHITE, 245, INK) } else { (ROW, 190, WHITE) };
        c.rect(x0, y, x1, y + s(ROW_H), bg, alpha);
        let mid = y + s(ROW_H) / 2.0;
        let room = WIDTH * k - pad * 2.0;
        let label_text = c.fitted(label, row_font, room * 0.62);
        c.text(x0 + pad, mid, &label_text, row_font, fg);
        let right = x1 - pad;
        match value {
            Value::None => {}
            Value::Open => {
                c.text_right(right, mid, "›", (BODY_FACE, s(30.0) as u32, 600), fg);
            }
            Value::Toggle(on) => {
                let b = s(20.0);
                let (bx, by) = (right - b, mid - b / 2.0);
                c.rect(bx, by, bx + b, by + b, if picked { INK } else { WHITE }, 255);
                let inner = s(2.5);
                c.rect(bx + inner, by + inner, bx + b - inner, by + b - inner, if picked { WHITE } else { ROW }, 255);
                if *on {
                    let dot = s(5.0);
                    c.rect(bx + dot, by + dot, bx + b - dot, by + b - dot, if picked { (0x1F, 0x8F, 0x3E) } else { OK }, 255);
                }
            }
            Value::Choice(text) => {
                let shown = if picked { format!("‹ {text} ›") } else { text.clone() };
                let t = c.fitted(&shown, value_font, room * 0.45);
                c.text_right(right, mid, &t, value_font, fg);
            }
            Value::Info(text) => {
                let t = c.fitted(text, value_font, room * 0.45);
                c.text_right(right, mid, &t, value_font, if picked { INK } else { DIM });
            }
        }
        y += s(ROW_H);
    }

    // The footer: arrows when there is more than fits.
    c.rect(x0, y, x1, y + s(FOOT_H), PAGE_BAR, 240);
    let arrows = match (first > 0, first + VISIBLE < v.rows.len()) {
        (true, true) => "▲ ▼",
        (true, false) => "▲",
        (false, true) => "▼",
        (false, false) => "◆",
    };
    let foot_font: Font = (BODY_FACE, s(18.0) as u32, 400);
    let aw = c.width(arrows, foot_font);
    c.text((x0 + x1) / 2.0 - aw / 2.0, y + s(FOOT_H) / 2.0, arrows, foot_font, WHITE);
    y += s(FOOT_H) + s(8.0);

    // The help box: what the row does, and what the game last answered.
    let help_font: Font = (BODY_FACE, s(18.0) as u32, 400);
    let mut lines = c.wrap(&v.help, help_font, WIDTH * k - pad * 2.0);
    let footer = v.footer.trim();
    let footer_lines = if footer.is_empty() { Vec::new() } else { c.wrap(footer, help_font, WIDTH * k - pad * 2.0) };
    lines.truncate(3);
    let line_h = s(24.0);
    let box_h = s(12.0) + line_h * (lines.len() + footer_lines.len().min(2)) as f32 + s(8.0);
    c.rect(x0, y, x1, y + box_h, PAGE_BAR, 215);
    c.rect(x0, y, x0 + s(4.0), y + box_h, ACCENT, 255);
    let mut ly = y + s(10.0) + line_h / 2.0;
    for line in &lines {
        c.text(x0 + pad, ly, line, help_font, WHITE);
        ly += line_h;
    }
    let colour = if footer.starts_with("Not done") { BAD } else { OK };
    for line in footer_lines.iter().take(2) {
        c.text(x0 + pad, ly, line, help_font, colour);
        ly += line_h;
    }
    let _ = BLACK;
    Some((w, h, c.finish()))
}

// ---------------------------------------------------------------- GDI canvas

#[repr(C)]
struct BitmapInfoHeader {
    size: u32,
    width: i32,
    height: i32,
    planes: u16,
    bit_count: u16,
    compression: u32,
    size_image: u32,
    x_pels_per_meter: i32,
    y_pels_per_meter: i32,
    clr_used: u32,
    clr_important: u32,
}

#[repr(C)]
struct BitmapInfo {
    header: BitmapInfoHeader,
    colors: [u32; 1],
}

#[repr(C)]
struct GdiSize {
    cx: i32,
    cy: i32,
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn CreateCompatibleDC(hdc: *mut c_void) -> *mut c_void;
    fn DeleteDC(hdc: *mut c_void) -> i32;
    fn CreateDIBSection(
        hdc: *mut c_void,
        info: *const BitmapInfo,
        usage: u32,
        bits: *mut *mut c_void,
        section: *mut c_void,
        offset: u32,
    ) -> *mut c_void;
    fn SelectObject(hdc: *mut c_void, object: *mut c_void) -> *mut c_void;
    fn DeleteObject(object: *mut c_void) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn CreateFontW(
        height: i32,
        width: i32,
        escapement: i32,
        orientation: i32,
        weight: i32,
        italic: u32,
        underline: u32,
        strikeout: u32,
        charset: u32,
        out_precision: u32,
        clip_precision: u32,
        quality: u32,
        pitch_and_family: u32,
        face: *const u16,
    ) -> *mut c_void;
    fn SetBkMode(hdc: *mut c_void, mode: i32) -> i32;
    fn SetTextColor(hdc: *mut c_void, color: u32) -> u32;
    fn TextOutW(hdc: *mut c_void, x: i32, y: i32, text: *const u16, count: i32) -> i32;
    fn GetTextExtentPoint32W(hdc: *mut c_void, text: *const u16, count: i32, size: *mut GdiSize) -> i32;
    fn GdiFlush() -> i32;
}

const TRANSPARENT: i32 = 1;
const ANTIALIASED_QUALITY: u32 = 4;
const DEFAULT_CHARSET: u32 = 1;

/// A DIB section to paint on, with an alpha of our own for each pixel: the
/// boxes set it, and GDI's text (which leaves the alpha byte of what it
/// touched at 0) is made solid inside them in [`Canvas::finish`]; what no
/// box covers stays see-through.
struct Canvas {
    dc: *mut c_void,
    bitmap: *mut c_void,
    old: *mut c_void,
    bits: *mut u8,
    w: i32,
    h: i32,
    alpha: Vec<u8>,
    fonts: HashMap<Font, *mut c_void>,
}

impl Canvas {
    fn new(w: u32, h: u32) -> Option<Canvas> {
        let info = BitmapInfo {
            header: BitmapInfoHeader {
                size: size_of::<BitmapInfoHeader>() as u32,
                width: w as i32,
                height: -(h as i32),
                planes: 1,
                bit_count: 32,
                compression: 0,
                size_image: 0,
                x_pels_per_meter: 0,
                y_pels_per_meter: 0,
                clr_used: 0,
                clr_important: 0,
            },
            colors: [0],
        };
        // SAFETY: a DC and a DIB section of our own, released in `drop`.
        unsafe {
            let dc = CreateCompatibleDC(std::ptr::null_mut());
            if dc.is_null() {
                return None;
            }
            let mut bits: *mut c_void = std::ptr::null_mut();
            let bitmap = CreateDIBSection(dc, &info, 0, &mut bits, std::ptr::null_mut(), 0);
            if bitmap.is_null() || bits.is_null() {
                DeleteDC(dc);
                return None;
            }
            let old = SelectObject(dc, bitmap);
            SetBkMode(dc, TRANSPARENT);
            Some(Canvas {
                dc,
                bitmap,
                old,
                bits: bits.cast(),
                w: w as i32,
                h: h as i32,
                alpha: vec![0; (w * h) as usize],
                fonts: HashMap::new(),
            })
        }
    }

    fn px(&mut self) -> &mut [u8] {
        // SAFETY: the DIB section's pixels, ours while the canvas lives; GDI's drawing is finished first.
        unsafe {
            GdiFlush();
            std::slice::from_raw_parts_mut(self.bits, (self.w * self.h * 4) as usize)
        }
    }

    fn font(&mut self, (face, px, weight): Font) -> *mut c_void {
        *self.fonts.entry((face, px, weight)).or_insert_with(|| {
            let name: Vec<u16> = face.encode_utf16().chain([0]).collect();
            // SAFETY: a font of our own, deleted in `drop`.
            unsafe {
                CreateFontW(-(px.max(6) as i32), 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET, 0, 0, ANTIALIASED_QUALITY, 0, name.as_ptr())
            }
        })
    }

    fn width(&mut self, text: &str, font: Font) -> f32 {
        let f = self.font(font);
        let wide: Vec<u16> = text.encode_utf16().collect();
        let mut size = GdiSize { cx: 0, cy: 0 };
        // SAFETY: our DC and font; the text and size are ours.
        unsafe {
            SelectObject(self.dc, f);
            GetTextExtentPoint32W(self.dc, wide.as_ptr(), wide.len() as i32, &mut size);
        }
        size.cx as f32
    }

    /// Text at `x` with its middle at `mid`.
    fn text(&mut self, x: f32, mid: f32, text: &str, font: Font, (r, g, b): Rgb) {
        let f = self.font(font);
        let wide: Vec<u16> = text.encode_utf16().collect();
        let top = mid - font.1 as f32 * 0.62;
        // SAFETY: our DC and font; the text is ours.
        unsafe {
            SelectObject(self.dc, f);
            SetTextColor(self.dc, u32::from(r) | u32::from(g) << 8 | u32::from(b) << 16);
            TextOutW(self.dc, x.round() as i32, top.round() as i32, wide.as_ptr(), wide.len() as i32);
        }
    }

    fn text_right(&mut self, right: f32, mid: f32, text: &str, font: Font, rgb: Rgb) {
        let w = self.width(text, font);
        self.text(right - w, mid, text, font, rgb);
    }

    fn fitted(&mut self, text: &str, font: Font, room: f32) -> String {
        if self.width(text, font) <= room {
            return text.to_owned();
        }
        let chars: Vec<char> = text.chars().collect();
        for n in (0..chars.len()).rev() {
            let cut = chars[..n].iter().collect::<String>().trim_end().to_owned() + "…";
            if self.width(&cut, font) <= room {
                return cut;
            }
        }
        String::new()
    }

    fn wrap(&mut self, text: &str, font: Font, room: f32) -> Vec<String> {
        let mut lines = Vec::new();
        let mut line = String::new();
        for word in text.split_whitespace() {
            let next = if line.is_empty() { word.to_owned() } else { format!("{line} {word}") };
            if self.width(&next, font) <= room || line.is_empty() {
                line = next;
            } else {
                lines.push(std::mem::take(&mut line));
                line = word.to_owned();
            }
        }
        if !line.is_empty() {
            lines.push(line);
        }
        lines
    }

    /// A box of `rgb`, `alpha` solid, over what is there.
    fn rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, (r, g, b): Rgb, alpha: u8) {
        let (w, h) = (self.w, self.h);
        let (ya, yb) = ((y0.round() as i32).max(0), (y1.round() as i32).min(h));
        let (xa, xb) = ((x0.round() as i32).max(0), (x1.round() as i32).min(w));
        let px = self.px();
        for y in ya..yb {
            for x in xa..xb {
                let i = (y * w + x) as usize * 4;
                px[i] = b;
                px[i + 1] = g;
                px[i + 2] = r;
                px[i + 3] = 255;
            }
        }
        for y in ya..yb {
            for x in xa..xb {
                self.alpha[(y * w + x) as usize] = alpha;
            }
        }
    }

    /// A box shaded from `top` to `bottom`.
    fn gradient_v(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, top: Rgb, bottom: Rgb, alpha: u8) {
        let (ya, yb) = (y0.round() as i32, y1.round() as i32);
        let span = (yb - ya).max(1) as f32;
        for y in ya..yb {
            let t = (y - ya) as f32 / span;
            let mix = |a: u8, b: u8| (f32::from(a) + (f32::from(b) - f32::from(a)) * t).round() as u8;
            self.rect(x0, y as f32, x1, y as f32 + 1.0, (mix(top.0, bottom.0), mix(top.1, bottom.1), mix(top.2, bottom.2)), alpha);
        }
    }

    /// The picture as RGBA: see-through where no box is, GDI's letters solid.
    fn finish(mut self) -> Vec<[u8; 4]> {
        let alpha = std::mem::take(&mut self.alpha);
        self.px()
            .chunks_exact(4)
            .zip(alpha)
            .map(|(p, a)| match a {
                0 => [0, 0, 0, 0],
                // GDI drew here: a letter.
                _ if p[3] == 0 => [p[2], p[1], p[0], 255],
                _ => [p[2], p[1], p[0], a],
            })
            .collect()
    }
}

impl Drop for Canvas {
    fn drop(&mut self) {
        // SAFETY: objects created by `new` and `font`, deselected before deletion.
        unsafe {
            SelectObject(self.dc, self.old);
            for &f in self.fonts.values() {
                DeleteObject(f);
            }
            DeleteObject(self.bitmap);
            DeleteDC(self.dc);
        }
    }
}
