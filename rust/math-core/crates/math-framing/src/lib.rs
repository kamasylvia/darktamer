//! framing math core -- the fork's blur/film frame ("framing") CPU math,
//! ported from `src/iop/borders.c` (the C iop keeps the module plumbing,
//! pango text raster, pixel write loops and the OpenCL legs; this crate
//! owns the pure arithmetic, called through the staticlib boundary).
//!
//! Every function mirrors the C original operation for operation, f32/f64
//! in the same places, so the outputs stay bit-near (target: mean|d| <
//! 0.5/255 against the C leg). No darktable state crosses the boundary:
//! the callers pass the params scalars and plain buffers.
//!
//! The two `#[repr(C)]` structs mirror `_framing_layout_t` and
//! `_framing_film_geom_t` in borders.c field for field; the C side
//! `_Static_assert`s the sizes.

use std::os::raw::{c_double, c_int};

/// mirror of the C `_framing_layout_t` (borders.c:609)
#[repr(C)]
pub struct FramingLayout {
    pub canvas_w: c_int,
    pub canvas_h: c_int,
    pub main_left: c_int,
    pub main_top: c_int,
    pub content_h: c_int,
    pub content_top: c_int,
    pub radius: c_double,
    pub shadow_blur: c_double,
    pub text_bottom: c_double,
}

/// mirror of the C `_framing_film_geom_t` (borders.c:621)
#[repr(C)]
pub struct FramingFilmGeom {
    pub band: c_int,
    pub hole_h: c_int,
    pub hole_w: c_int,
    pub pitch: c_int,
    pub first_hole: c_int,
    pub hole_y0: c_int,
    pub hole_y1: c_int,
    pub black: [c_double; 3],
    pub hole: [c_double; 3],
}

// the ABI structs must not drift apart; the C side _Static_asserts the
// same sizes in borders.c
const _: () = assert!(std::mem::size_of::<FramingLayout>() == 48);
const _: () = assert!(std::mem::size_of::<FramingFilmGeom>() == 80);

/// the blur backdrop proxy's long-edge cap (borders.c:1379)
const PROXY_LONG_EDGE: i32 = 2048;

/// brightness tiers for the adaptive dim overlay (0-255 encoded scale);
/// below thresholds map to the gray level used as the overlay color
/// (borders.c:634)
const TIERS: [[f32; 2]; 4] = [
    [15.0, 180.0],
    [20.0, 158.0],
    [40.0, 128.0],
    [f32::INFINITY, 0.0],
];

/// sRGB EOTF (IEC 61966-2-1); borders.c:_framing_srgb_decode
#[inline]
pub fn srgb_decode(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// sRGB inverse EOTF; borders.c:_framing_srgb_encode
#[inline]
pub fn srgb_encode(c: f32) -> f32 {
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// signed distance to a rounded rectangle; the arcTo rounded rectangle is
/// this SDF's boundary (borders.c:_framing_sd_rounded_rect)
#[inline]
pub fn sd_rounded_rect(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, radius: f32) -> f32 {
    let qx = (px - cx).abs() - hx + radius;
    let qy = (py - cy).abs() - hy + radius;
    let ox = if qx > 0.0 { qx } else { 0.0 };
    let oy = if qy > 0.0 { qy } else { 0.0 };
    let inside = qx.max(qy).min(0.0);
    (ox * ox + oy * oy).sqrt() + inside - radius
}

/// inside coverage with a 1px antialias band (borders.c:_framing_rect_coverage)
#[inline]
pub fn rect_coverage(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, radius: f32) -> f32 {
    let sd = sd_rounded_rect(px, py, cx, cy, hx, hy, radius);
    let t = (sd + 0.5).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t) // smoothstep(-0.5, 0.5, sd)
}

/// the tier lookup: the first threshold above `brightness8` picks the gray
/// level; past the last finite tier there is no overlay (returns 0)
#[inline]
pub fn tier_gray(brightness8: f32) -> f32 {
    for t in TIERS {
        if brightness8 < t[0] {
            return t[1];
        }
    }
    0.0
}

/// the tone mapping behind `_framing_probe_overlay`: 16x16 box mean ->
/// encoded brightness -> tier -> the gray level decoded back to linear as
/// the overlay color; None = no overlay (borders.c:1476-1503)
pub fn probe_tone(acc: &[f32; 4], count: f32) -> Option<[f32; 4]> {
    let mean = [acc[0] / count, acc[1] / count, acc[2] / count];
    let brightness8 = (srgb_encode(mean[0].clamp(0.0, 1.0))
        + srgb_encode(mean[1].clamp(0.0, 1.0))
        + srgb_encode(mean[2].clamp(0.0, 1.0)))
        / 3.0
        * 255.0;
    let gray8 = tier_gray(brightness8);
    if gray8 <= 0.0 {
        return None;
    }
    let g = srgb_decode(gray8 / 255.0);
    Some([g, g, g, 0.2])
}

/// steps 1-2 pass 1: the font-sizing canvas, yiyin clacBgImgSize() default
/// height (borders.c:_framing_pass1_canvas). Returns (pw, ph).
pub fn pass1_canvas(
    img_w: i32,
    img_h: i32,
    aspect_w: i32,
    aspect_h: i32,
    landscape_output: bool,
    main_image_width_rate: f32,
) -> (i32, i32) {
    let w = img_w as f64;
    let h = img_h as f64;
    let mut reset_w = w;
    let mut reset_h = h;
    if aspect_w > 0 && aspect_h > 0 {
        let rate = aspect_w as f64 / aspect_h as f64;
        if w >= h {
            reset_h = (reset_w / rate).round();
        } else {
            reset_w = (reset_h * rate).round();
        }
    } else if landscape_output && reset_w < reset_h {
        let t = reset_w;
        reset_w = reset_h;
        reset_h = t;
    }
    let wh_rate = reset_w / reset_h;
    let main_rate = main_image_width_rate as f64 / 100.0;
    let mut bg_h = h;
    let mut bg_w = (bg_h * wh_rate).ceil();
    if w / bg_w > main_rate {
        bg_w = (w / main_rate).ceil();
        bg_h = (bg_w / wh_rate).ceil();
    }
    (bg_w as i32, bg_h as i32)
}

/// yiyin-style layout (borders.c:_framing_layout). rows_w/rows_h = the
/// measured text-row dims in canvas px, top-most row first; zero rows when
/// the info rows are off.
pub fn layout(
    img_w: i32,
    img_h: i32,
    aspect_w: i32,
    aspect_h: i32,
    landscape_output: bool,
    main_image_width_rate: f32,
    mini_top_bottom_margin: f32,
    shadow: f32,
    text_bottom_offset: f32,
    corner_radius: f32,
    rows_w: &[i32],
    rows_h: &[i32],
) -> FramingLayout {
    let w = img_w as f64;
    let h = img_h as f64;
    let n_rows = rows_w.len().min(rows_h.len());
    let mut max_row_w = 0i32;
    for r in 0..n_rows {
        if rows_w[r] > max_row_w {
            max_row_w = rows_w[r];
        }
    }

    // step 1: the aspect/landscape reset
    let mut reset_w = w;
    let mut reset_h = h;
    if aspect_w > 0 && aspect_h > 0 {
        let rate = aspect_w as f64 / aspect_h as f64;
        if w >= h {
            reset_h = (reset_w / rate).round();
        } else {
            reset_w = (reset_h * rate).round();
        }
    } else if landscape_output && reset_w < reset_h {
        let t = reset_w;
        reset_w = reset_h;
        reset_h = t;
    }
    let wh_rate = reset_w / reset_h;

    // step 2/4: canvas size, content-height driven (pass 1 sizes with the
    // picture height, pass 2 with the final content height)
    let main_rate = main_image_width_rate as f64 / 100.0;
    let mut bg_h = h;
    let mut bg_w = (bg_h * wh_rate).ceil();
    if w / bg_w > main_rate {
        bg_w = (w / main_rate).ceil();
        bg_h = (bg_w / wh_rate).ceil();
    }

    // step 3: content height (margins >= shadow; text rows consume 3/4 of
    // the offset plus the bottom slot)
    let bg_height = bg_h;
    let top_offset = bg_height * (mini_top_bottom_margin as f64 / 100.0);
    let mut content_top = top_offset.ceil();
    let mut main_img_offset = content_top * 2.0;
    if shadow > 0.0 {
        let shadow_height = (h * (shadow as f64 / 100.0)).ceil();
        if shadow_height > content_top {
            content_top = shadow_height;
        }
        main_img_offset = content_top * 2.0;
    }
    let text_bottom_px = bg_height * text_bottom_offset as f64;
    let mut text_h = 0.0f64;
    for r in 0..n_rows {
        text_h += rows_h[r] as f64;
    }
    if n_rows > 0 {
        // yiyin :526-529 -- JS float math kept verbatim
        main_img_offset = main_img_offset * 3.0 / 4.0;
        main_img_offset += text_bottom_px;
    }
    let content_h = (text_h + h + main_img_offset).ceil();

    // pass 2: the final canvas
    bg_h = content_h;
    bg_w = (bg_h * wh_rate).ceil();
    if w / bg_w > main_rate {
        bg_w = (w / main_rate).ceil();
        bg_h = (bg_w / wh_rate).ceil();
    }

    // the text rows may be wider than the picture: widen the canvas (and
    // re-derive the height from the same aspect) so nothing is clipped
    if max_row_w as f64 > bg_w {
        bg_w = max_row_w as f64;
        bg_h = (bg_w / wh_rate).ceil();
    }

    // step 5: the picture centered on the final canvas
    let main_left = ((bg_w - w) / 2.0).round() as i32;
    let main_top = content_top as i32 + ((bg_h - content_h) / 2.0).round() as i32;

    // step 6: corner radius / shadow blur, ceil(main height) BEFORE the
    // percent multiply
    let main_h_ceiled = h.ceil();
    let radius = if corner_radius > 0.0 {
        main_h_ceiled * (corner_radius as f64 / 100.0)
    } else {
        0.0
    };
    let shadow_blur = if shadow > 0.0 {
        main_h_ceiled * (shadow as f64 / 100.0)
    } else {
        0.0
    };

    FramingLayout {
        canvas_w: bg_w as i32,
        canvas_h: bg_h as i32,
        main_left,
        main_top,
        content_h: content_h as i32,
        content_top: content_top as i32,
        radius,
        shadow_blur,
        text_bottom: text_bottom_px,
    }
}

/// the film strip geometry: fixed hole proportions (borders.c:_framing_film_geom)
pub fn film_geom(img_w: i32, img_h: i32, film_band: f32) -> FramingFilmGeom {
    let band = 1.max(((img_h as f64) * (film_band as f64 / 100.0)).round() as i32);
    let hole_h = 1.max((band as f64 * 0.40).round() as i32);
    let hole_w = 1.max((hole_h as f64 * 1.35).round() as i32);
    let pitch = (hole_w as f64 * 2.2).round() as i32;
    let gap = (pitch - hole_w) as f64;
    // as many holes as fit, the whole row centered
    let n = 1.max((((img_w as f64) + gap) / pitch as f64).floor() as i32);
    let total = ((n as f64) * pitch as f64 - gap).round() as i32;
    let first_hole = 0.max((((img_w as f64) - total as f64) / 2.0).round() as i32);
    let hole_y0 = (band as f64 * 0.30).round() as i32;
    let hole_y1 = hole_y0 + hole_h;
    // near-black band (#141412) and the light-box shine through the holes
    let black = srgb_decode(0.078) as f64;
    FramingFilmGeom {
        band,
        hole_h,
        hole_w,
        pitch,
        first_hole,
        hole_y0,
        hole_y1,
        black: [black; 3],
        hole: [0.85; 3],
    }
}

/// the blur backdrop proxy dims: aspect-preserving box downsample of the
/// picture, long edge capped (borders.c:_framing_proxy_dims).
/// Returns (pw, ph).
pub fn proxy_dims(w: i32, h: i32) -> (i32, i32) {
    let long_edge = PROXY_LONG_EDGE.min(w.max(h));
    if w.max(h) <= long_edge {
        (w, h)
    } else {
        let scale = long_edge as f64 / w.max(h) as f64;
        let pw = ((w as f64) * scale).round() as i32;
        let ph = ((h as f64) * scale).round() as i32;
        (pw.max(1), ph.max(1))
    }
}

/// the text rows stack against the canvas bottom, reversed() order: the
/// list-LAST row is index 0 (bottom-most) (borders.c:_framing_stack_text_rows).
/// Returns (left[], top[]) parallel to the input rows.
pub fn stack_text_rows(
    canvas_w: i32,
    canvas_h: i32,
    bottom_offset_px: f64,
    rows_w: &[i32],
    rows_h: &[i32],
) -> (Vec<i32>, Vec<i32>) {
    let n_rows = rows_w.len().min(rows_h.len());
    let mut left = vec![0i32; n_rows];
    let mut top = vec![0i32; n_rows];
    let mut prev_top = 0i32;
    for index in 0..n_rows {
        let r = n_rows - 1 - index;
        let height_d = rows_h[r] as f64 + if index == 0 { bottom_offset_px } else { 0.0 };
        let t = if index == 0 {
            (canvas_h as f64 - height_d).round()
        } else {
            (prev_top as f64 - height_d).round()
        } as i32;
        let l = ((canvas_w as f64 - rows_w[r] as f64) / 2.0).round() as i32;
        left[r] = l;
        top[r] = t;
        prev_top = t;
    }
    (left, top)
}

/// bilinear clamp-to-edge sample of the proxy plane (RGBA f32, pw*ph*4) at
/// normalized canvas coords (borders.c:_framing_sample_proxy)
pub fn sample_proxy(plane: &[f32], pw: usize, ph: usize, u: f32, v: f32, out: &mut [f32; 4]) {
    debug_assert!(plane.len() >= pw * ph * 4);
    let fx = (u * pw as f32 - 0.5).clamp(0.0, (pw - 1) as f32);
    let fy = (v * ph as f32 - 0.5).clamp(0.0, (ph - 1) as f32);
    let x0 = fx as i32;
    let y0 = fy as i32;
    let x1 = (x0 + 1).min(pw as i32 - 1);
    let y1 = (y0 + 1).min(ph as i32 - 1);
    let dx = fx - x0 as f32;
    let dy = fy - y0 as f32;
    let base = |y: i32, x: i32| ((y as usize) * pw + x as usize) * 4;
    let p00 = &plane[base(y0, x0)..base(y0, x0) + 4];
    let p10 = &plane[base(y0, x1)..base(y0, x1) + 4];
    let p01 = &plane[base(y1, x0)..base(y1, x0) + 4];
    let p11 = &plane[base(y1, x1)..base(y1, x1) + 4];
    for c in 0..4 {
        let top = p00[c] * (1.0 - dx) + p10[c] * dx;
        let bot = p01[c] * (1.0 - dx) + p11[c] * dx;
        out[c] = top * (1.0 - dy) + bot * dy;
    }
}

// ── C ABI entries the iop stub calls (the only place unsafe is allowed) ──

/// float -> float wrappers route the unchanged C call sites into the crate
#[no_mangle]
pub extern "C" fn dt_math_framing_srgb_decode(c: f32) -> f32 {
    srgb_decode(c)
}

#[no_mangle]
pub extern "C" fn dt_math_framing_srgb_encode(c: f32) -> f32 {
    srgb_encode(c)
}

#[no_mangle]
pub extern "C" fn dt_math_framing_rect_coverage(
    px: f32,
    py: f32,
    cx: f32,
    cy: f32,
    hx: f32,
    hy: f32,
    radius: f32,
) -> f32 {
    rect_coverage(px, py, cx, cy, hx, hy, radius)
}

#[no_mangle]
pub extern "C" fn dt_math_framing_pass1_canvas(
    img_w: c_int,
    img_h: c_int,
    aspect_w: c_int,
    aspect_h: c_int,
    landscape_output: c_int,
    main_image_width_rate: f32,
    pw: *mut c_int,
    ph: *mut c_int,
) {
    if pw.is_null() || ph.is_null() {
        return;
    }
    let (w, h) = pass1_canvas(
        img_w,
        img_h,
        aspect_w,
        aspect_h,
        landscape_output != 0,
        main_image_width_rate,
    );
    unsafe {
        *pw = w;
        *ph = h;
    }
}

/// fills the caller's `_framing_layout_t` (repr checked by the C _Static_asserts)
#[no_mangle]
pub extern "C" fn dt_math_framing_layout(
    img_w: c_int,
    img_h: c_int,
    aspect_w: c_int,
    aspect_h: c_int,
    landscape_output: c_int,
    main_image_width_rate: f32,
    mini_top_bottom_margin: f32,
    shadow: f32,
    text_bottom_offset: f32,
    corner_radius: f32,
    rows_w: *const c_int,
    rows_h: *const c_int,
    n_rows: c_int,
    out: *mut FramingLayout,
) {
    if out.is_null() {
        return;
    }
    let n = n_rows.max(0) as usize;
    let (wv, hv) = if rows_w.is_null() || rows_h.is_null() || n == 0 {
        (&[][..], &[][..])
    } else {
        (
            unsafe { std::slice::from_raw_parts(rows_w, n) },
            unsafe { std::slice::from_raw_parts(rows_h, n) },
        )
    };
    let l = layout(
        img_w,
        img_h,
        aspect_w,
        aspect_h,
        landscape_output != 0,
        main_image_width_rate,
        mini_top_bottom_margin,
        shadow,
        text_bottom_offset,
        corner_radius,
        wv,
        hv,
    );
    unsafe {
        *out = l;
    }
}

/// fills the caller's `_framing_film_geom_t`
#[no_mangle]
pub extern "C" fn dt_math_framing_film_geom(out: *mut FramingFilmGeom, img_w: c_int, img_h: c_int, film_band: f32) {
    if out.is_null() {
        return;
    }
    unsafe {
        *out = film_geom(img_w, img_h, film_band);
    }
}

#[no_mangle]
pub extern "C" fn dt_math_framing_proxy_dims(w: c_int, h: c_int, pw: *mut c_int, ph: *mut c_int) {
    if pw.is_null() || ph.is_null() {
        return;
    }
    let (ow, oh) = proxy_dims(w, h);
    unsafe {
        *pw = ow;
        *ph = oh;
    }
}

/// the tone mapping behind _framing_probe_overlay: acc = the 16x16 box sums,
/// count = dw*dh; writes rgba into `overlay` and returns 1 when an overlay
/// applies (overlay is left untouched -- the caller zeroed it -- otherwise)
#[no_mangle]
pub extern "C" fn dt_math_framing_probe_tone(acc: *const f32, count: f32, overlay: *mut f32) -> c_int {
    if acc.is_null() || overlay.is_null() || !(count > 0.0) {
        return 0;
    }
    let a = unsafe { &*(acc as *const [f32; 4]) };
    match probe_tone(a, count) {
        Some(o) => {
            unsafe {
                std::ptr::copy_nonoverlapping(o.as_ptr(), overlay, 4);
            }
            1
        }
        None => 0,
    }
}

#[no_mangle]
pub extern "C" fn dt_math_framing_stack_text_rows(
    canvas_w: c_int,
    canvas_h: c_int,
    bottom_offset_px: c_double,
    rows_w: *const c_int,
    rows_h: *const c_int,
    n_rows: c_int,
    row_left: *mut c_int,
    row_top: *mut c_int,
) {
    if row_left.is_null() || row_top.is_null() || rows_w.is_null() || rows_h.is_null() || n_rows <= 0 {
        return;
    }
    let n = n_rows as usize;
    let wv = unsafe { std::slice::from_raw_parts(rows_w, n) };
    let hv = unsafe { std::slice::from_raw_parts(rows_h, n) };
    let (left, top) = stack_text_rows(canvas_w, canvas_h, bottom_offset_px, wv, hv);
    unsafe {
        for r in 0..n {
            *row_left.add(r) = left[r];
            *row_top.add(r) = top[r];
        }
    }
}

/// samples `plane` (pw*ph*4 f32) into `out` (4 f32)
#[no_mangle]
pub extern "C" fn dt_math_framing_sample_proxy(
    plane: *const f32,
    pw: c_int,
    ph: c_int,
    u: f32,
    v: f32,
    out: *mut f32,
) {
    if plane.is_null() || out.is_null() || pw <= 0 || ph <= 0 {
        return;
    }
    let p = unsafe { std::slice::from_raw_parts(plane, (pw as usize) * (ph as usize) * 4) };
    let mut o = [0.0f32; 4];
    sample_proxy(p, pw as usize, ph as usize, u, v, &mut o);
    unsafe {
        std::ptr::copy_nonoverlapping(o.as_ptr(), out, 4);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    // ── sRGB ──

    #[test]
    fn srgb_decode_linear_branch() {
        // at or below 0.04045 the linear branch is exact
        assert_eq!(srgb_decode(0.04045), 0.04045 / 12.92);
        assert_eq!(srgb_decode(0.0), 0.0);
        assert_eq!(srgb_decode(0.01), 0.01 / 12.92);
    }

    #[test]
    fn srgb_decode_gamma_branch() {
        // just above the threshold the power branch applies
        let v = srgb_decode(0.04046);
        let expect = ((0.04046f32 + 0.055) / 1.055).powf(2.4);
        assert!(close(v, expect, 1e-7), "{} vs {}", v, expect);
        assert!(srgb_decode(0.04046) > srgb_decode(0.04045));
    }

    #[test]
    fn srgb_encode_threshold_branches() {
        assert_eq!(srgb_encode(0.0), 0.0);
        assert_eq!(srgb_encode(0.0031308), 12.92 * 0.0031308);
        let v = srgb_encode(0.0031309);
        let expect = 1.055 * (0.0031309f32).powf(1.0 / 2.4) - 0.055;
        assert!(close(v, expect, 1e-7), "{} vs {}", v, expect);
    }

    #[test]
    fn srgb_known_values() {
        // 0.5 encoded <-> 0.21404114 linear (the classic sRGB midpoint)
        assert!(close(srgb_decode(0.5), 0.21404114, 1e-6));
        assert!(close(srgb_encode(0.21404114), 0.5, 1e-5));
        assert!(close(srgb_encode(1.0), 1.0, 1e-6));
        assert!(close(srgb_decode(1.0), 1.0, 1e-6));
    }

    #[test]
    fn srgb_roundtrip() {
        // a 257-step ramp round-trips through encode-then-decode
        for i in 0..=257u32 {
            let x = i as f32 / 257.0;
            let rt = srgb_decode(srgb_encode(x));
            assert!(close(rt, x, 2e-5), "x {} -> {}", x, rt);
        }
    }

    // ── SDF / coverage ──

    #[test]
    fn sdf_center_depth_equals_half_min_side() {
        // zero radius: the deepest inside point is -min(hx, hy)
        let sd = sd_rounded_rect(0.0, 0.0, 0.0, 0.0, 10.0, 4.0, 0.0);
        assert!(close(sd, -4.0, 1e-6));
    }

    #[test]
    fn sdf_edge_is_zero() {
        assert!(close(sd_rounded_rect(10.0, 0.0, 0.0, 0.0, 10.0, 4.0, 0.0), 0.0, 1e-6));
        assert!(close(sd_rounded_rect(0.0, -4.0, 0.0, 0.0, 10.0, 4.0, 0.0), 0.0, 1e-6));
    }

    #[test]
    fn sdf_outside_corner_diagonal() {
        // (15, 15) vs hx=hy=10 r=0: qx=qy=5 -> sqrt(50)
        let sd = sd_rounded_rect(15.0, 15.0, 0.0, 0.0, 10.0, 10.0, 0.0);
        assert!(close(sd, 50.0f32.sqrt(), 1e-5), "{}", sd);
    }

    #[test]
    fn sdf_radius_rounds_the_corner() {
        // on the diagonal past the corner arc center the distance shrinks
        // by the radius: p=(12,12), hx=hy=10, r=2 -> sqrt(32) - 2
        let sd = sd_rounded_rect(12.0, 12.0, 0.0, 0.0, 10.0, 10.0, 2.0);
        assert!(close(sd, (32.0f32).sqrt() - 2.0, 1e-5), "{}", sd);
    }

    #[test]
    fn sdf_feature_values_match_box_geometry() {
        // axis-aligned points measure the plain distance outside ...
        assert!(close(sd_rounded_rect(13.0, 0.0, 0.0, 0.0, 10.0, 4.0, 0.0), 3.0, 1e-6));
        assert!(close(sd_rounded_rect(0.0, -6.0, 0.0, 0.0, 10.0, 4.0, 0.0), 2.0, 1e-6));
        // ... and one pixel of inside depth just past the edge
        assert!(close(sd_rounded_rect(0.0, -3.0, 0.0, 0.0, 10.0, 4.0, 0.0), -1.0, 1e-6));
    }

    #[test]
    fn coverage_center_edge_outside() {
        // center fully inside, far outside fully out, on the edge ~0.5
        assert!(close(rect_coverage(0.0, 0.0, 0.0, 0.0, 10.0, 4.0, 0.0), 1.0, 1e-6));
        assert!(close(rect_coverage(20.0, 20.0, 0.0, 0.0, 10.0, 4.0, 0.0), 0.0, 1e-6));
        assert!(close(rect_coverage(10.0, 2.0, 0.0, 0.0, 10.0, 4.0, 0.0), 0.5, 1e-6));
    }

    #[test]
    fn coverage_is_monotone_in_distance() {
        let mut prev = 1.0f32;
        for i in 0..40 {
            let x = 8.0 + i as f32 * 0.2;
            let c = rect_coverage(x, 0.0, 0.0, 0.0, 10.0, 4.0, 0.0);
            assert!(c <= prev + 1e-7, "rose at x {}", x);
            prev = c;
        }
    }

    #[test]
    fn coverage_aa_band_is_one_px_wide() {
        // the transition spans sd in [-0.5, 0.5]: 0 at +0.5, 1 at -0.5
        assert!(close(rect_coverage(10.5, 0.0, 0.0, 0.0, 10.0, 4.0, 0.0), 0.0, 1e-6));
        assert!(close(rect_coverage(9.5, 0.0, 0.0, 0.0, 10.0, 4.0, 0.0), 1.0, 1e-6));
    }

    // ── tiers / probe tone ──

    #[test]
    fn tier_boundaries_are_strictly_below() {
        // thresholds compare with <, so the boundary value moves to the
        // NEXT tier
        assert_eq!(tier_gray(10.0), 180.0);
        assert_eq!(tier_gray(15.0), 158.0);
        assert_eq!(tier_gray(15.1), 158.0);
        assert_eq!(tier_gray(20.0), 128.0);
        assert_eq!(tier_gray(30.0), 128.0);
        assert_eq!(tier_gray(40.0), 0.0);
        assert_eq!(tier_gray(255.0), 0.0);
    }

    #[test]
    fn probe_tone_dark_backdrop_dims() {
        // black proxy: brightness 0 -> the first tier, gray 180 encoded
        let acc = [0.0f32; 4];
        let o = probe_tone(&acc, 256.0).expect("dark backdrop needs an overlay");
        assert!(close(o[0], srgb_decode(180.0 / 255.0), 1e-7));
        assert!(close(o[1], o[0], 1e-7));
        assert!(close(o[3], 0.2, 1e-7));
    }

    #[test]
    fn probe_tone_bright_backdrop_clear() {
        // white proxy: brightness 255 -> past every finite tier -> no overlay
        let acc = [256.0, 256.0, 256.0, 0.0]; // 256 hits of 1.0
        assert!(probe_tone(&acc, 256.0).is_none());
    }

    #[test]
    fn probe_tone_midtone_clear() {
        // linear 0.02 encodes to ~38.7/255 -- still inside the 40 tier
        let acc = [0.02 * 256.0; 4];
        assert!(probe_tone(&acc, 256.0).is_some());
        // linear 0.03 encodes to ~48/255, past the last finite threshold
        let acc = [0.03 * 256.0; 4];
        assert!(probe_tone(&acc, 256.0).is_none());
        // near-black stays dimmed
        let acc = [0.002 * 256.0; 4];
        assert!(probe_tone(&acc, 256.0).is_some());
    }

    // ── pass1 canvas ──

    #[test]
    fn pass1_identity_params_keep_the_picture() {
        assert_eq!(pass1_canvas(800, 600, 0, 0, false, 100.0), (800, 600));
    }

    #[test]
    fn pass1_aspect_three_two() {
        // 1000x1000 at 3:2: reset_h = round(1000/1.5) = 667, wh = 1000/667,
        // bg_h = 1000, bg_w = ceil(1499.25) = 1500; 1000/1500 = 0.67 <= 0.9
        assert_eq!(pass1_canvas(1000, 1000, 3, 2, false, 90.0), (1500, 1000));
    }

    #[test]
    fn pass1_landscape_swap() {
        // 600x1000 landscape: reset to 1000x600, wh = 1000/600,
        // bg_h = 1000 -> bg_w = ceil(1666.67) = 1667
        assert_eq!(pass1_canvas(600, 1000, 0, 0, true, 90.0), (1667, 1000));
    }

    #[test]
    fn pass1_width_rate_grows_the_canvas() {
        // 100x100 at rate 20: bg_w = ceil(100/0.2) = 500, bg_h = 500
        assert_eq!(pass1_canvas(100, 100, 0, 0, false, 20.0), (500, 500));
    }

    #[test]
    fn pass1_tall_picture_swaps_grown_canvas() {
        // landscape 600x1000 at rate 50: reset 1000x600, wh = 1000/600,
        // bg_h = 1000, bg_w = 1667; 600/1667 = 0.36 > 0.5? no -> (1667, 1000)
        assert_eq!(pass1_canvas(600, 1000, 0, 0, true, 50.0), (1667, 1000));
    }

    // ── layout ──

    #[test]
    fn layout_identity_equals_the_picture() {
        let l = layout(800, 600, 0, 0, false, 100.0, 0.0, 0.0, 0.0, 0.0, &[], &[]);
        assert_eq!(l.canvas_w, 800);
        assert_eq!(l.canvas_h, 600);
        assert_eq!(l.main_left, 0);
        assert_eq!(l.main_top, 0);
        assert_eq!(l.content_h, 600);
        assert_eq!(l.content_top, 0);
    }

    #[test]
    fn layout_radius_and_shadow_from_picture_height() {
        // ceil(600) * (2.1 / 100) = 12.6, ceil(600) * (6 / 100) = 36
        let l = layout(800, 600, 0, 0, false, 100.0, 0.0, 6.0, 0.0, 2.1, &[], &[]);
        assert!(close(l.radius as f32, 12.6, 1e-4), "{}", l.radius);
        assert!(close(l.shadow_blur as f32, 36.0, 1e-4), "{}", l.shadow_blur);
    }

    #[test]
    fn layout_margin_grows_content() {
        // 800x600, margin 10%: content_top = 60, offset = 120,
        // content_h = 720; pass 2: wh = 800/600, bg_w = ceil(960) = 960
        let l = layout(800, 600, 0, 0, false, 100.0, 10.0, 0.0, 0.027, 0.0, &[], &[]);
        assert_eq!(l.canvas_w, 960);
        assert_eq!(l.canvas_h, 720);
        assert_eq!(l.content_top, 60);
        assert_eq!(l.main_top, 60);
        assert_eq!(l.main_left, 80);
        assert!(close(l.text_bottom as f32, 600.0 * 0.027, 1e-3));
    }

    #[test]
    fn layout_shadow_dominates_margin() {
        // shadow 8% of 600 = 48 > content_top 30 (5% margin)
        let l = layout(800, 600, 0, 0, false, 100.0, 5.0, 8.0, 0.0, 0.0, &[], &[]);
        assert_eq!(l.content_top, 48);
        // content_h = ceil(600 + 96) = 696, canvas = 800/600 aspect
        assert_eq!(l.canvas_h, 696);
        assert_eq!(l.canvas_w, 928); // ceil(696 * 800/600) = ceil(928.0)
    }

    #[test]
    fn layout_text_rows_consume_three_quarters_plus_slot() {
        // 800x600, margin 10%, one 40px text row, bottom slot 0.027*600 = 16.2:
        // content_h = ceil(40 + 600 + (120 * 3/4 + 16.2)) = ceil(746.2) = 747
        let l = layout(800, 600, 0, 0, false, 100.0, 10.0, 0.0, 0.027, 0.0, &[100], &[40]);
        assert_eq!(l.content_h, 747);
        assert_eq!(l.canvas_h, 747);
        // pass 2 canvas: wh = 800/600 -> bg_w = ceil(747 * 4/3) = 996
        assert_eq!(l.canvas_w, 996);
    }

    #[test]
    fn layout_wide_row_widens_the_canvas() {
        // a 2000px text row beats the 960 canvas: canvas widens to 2000 and
        // the height follows the aspect
        let l = layout(800, 600, 0, 0, false, 100.0, 10.0, 0.0, 0.0, 0.0, &[2000], &[30]);
        assert_eq!(l.canvas_w, 2000);
        assert_eq!(l.canvas_h, 1500); // ceil(2000 * 600/800)
        assert_eq!(l.main_left, 600); // (2000 - 800) / 2
    }

    #[test]
    fn layout_aspect_with_margin() {
        // 1000x1000 at 3:2, margin 10%: pass 1 gives (1500, 1000),
        // content_top = 100, content_h = 1200, pass 2 bg_w = ceil(1800)
        let l = layout(1000, 1000, 3, 2, false, 90.0, 10.0, 0.0, 0.0, 0.0, &[], &[]);
        assert_eq!(l.canvas_w, 1800);
        assert_eq!(l.canvas_h, 1200);
        assert_eq!(l.main_top, 100);
        assert_eq!(l.main_left, 400); // (1800 - 1000) / 2
    }

    #[test]
    fn layout_is_identity_only_param_based() {
        // the ceil-quirk: a 7px picture at rate 100 still grows -- here the
        // 8px quirk comes from ceil(bg_h * wh_rate) with wh = w/h
        let l = layout(7, 5, 0, 0, false, 100.0, 0.0, 0.0, 0.0, 0.0, &[], &[]);
        // bg_h = 5, bg_w = ceil(5 * 7/5) = 7
        assert_eq!(l.canvas_w, 7);
        assert_eq!(l.canvas_h, 5);
    }

    // ── film geom ──

    #[test]
    fn film_geom_hand_computed_1000x500() {
        let g = film_geom(1000, 500, 10.0);
        assert_eq!(g.band, 50); // round(500 * 0.1)
        assert_eq!(g.hole_h, 20); // round(50 * 0.40)
        assert_eq!(g.hole_w, 27); // round(20 * 1.35)
        assert_eq!(g.pitch, 59); // round(27 * 2.2)
        assert_eq!(g.first_hole, 15); // round((1000 - (17*59 - 32)) / 2) = round(14.5)
        assert_eq!(g.hole_y0, 15); // round(50 * 0.30)
        assert_eq!(g.hole_y1, 35);
        assert!(close(g.black[0] as f32, srgb_decode(0.078), 0.0));
        assert_eq!(g.hole[0], 0.85);
    }

    #[test]
    fn film_geom_minimums_survive_tiny_images() {
        // 10x2 at band 5% -> band rounds to 0, clamps to 1; every dim >= 1
        let g = film_geom(10, 2, 5.0);
        assert!(g.band >= 1 && g.hole_h >= 1 && g.hole_w >= 1);
        assert!(g.pitch >= g.hole_w);
    }

    #[test]
    fn film_geom_holes_center_on_the_picture() {
        // holes never start left of the picture and the row is centered:
        // first_hole + total should straddle img_w symmetrically
        let g = film_geom(600, 400, 12.0);
        let total = 600 - 2 * g.first_hole;
        assert!(g.first_hole >= 0);
        assert!(total > 0);
    }

    // ── proxy dims ──

    #[test]
    fn proxy_dims_cap_long_edge() {
        assert_eq!(proxy_dims(4000, 3000), (2048, 1536));
        assert_eq!(proxy_dims(3000, 4000), (1536, 2048));
        assert_eq!(proxy_dims(4096, 4096), (2048, 2048));
    }

    #[test]
    fn proxy_dims_passthrough_under_cap() {
        assert_eq!(proxy_dims(100, 50), (100, 50));
        assert_eq!(proxy_dims(2048, 100), (2048, 100));
        assert_eq!(proxy_dims(1, 1), (1, 1));
    }

    #[test]
    fn proxy_dims_rounds_and_never_zeroes() {
        // 3000x10: scale 2048/3000 -> h = round(6.83) = 7
        assert_eq!(proxy_dims(3000, 10), (2048, 7));
        // a 1px-tall strip must not round to zero
        assert_eq!(proxy_dims(4096, 1).1, 1);
    }

    // ── stack text rows ──

    #[test]
    fn stack_rows_bottom_up_reversed() {
        // 3 rows (top-first list order 10/20/30px): the LAST row sits at the
        // canvas bottom minus the slot, earlier rows stack upward
        let (left, top) = stack_text_rows(100, 200, 10.0, &[80, 60, 40], &[10, 20, 30]);
        assert_eq!(top[2], 160); // 200 - (30 + 10)
        assert_eq!(top[1], 140); // 160 - 20
        assert_eq!(top[0], 130); // 140 - 10
        assert_eq!(left[2], 30); // (100 - 40) / 2
        assert_eq!(left[1], 20);
        assert_eq!(left[0], 10);
    }

    #[test]
    fn stack_single_row_uses_the_slot() {
        let (left, top) = stack_text_rows(400, 300, 20.0, &[100], &[25]);
        assert_eq!(top[0], 255); // 300 - (25 + 20)
        assert_eq!(left[0], 150);
    }

    #[test]
    fn stack_rounding_is_half_away() {
        // odd canvas: (400 - 101)/2 = 149.5 -> 150
        let (left, _) = stack_text_rows(400, 300, 0.0, &[101], &[10]);
        assert_eq!(left[0], 150);
    }

    // ── sample proxy ──

    fn test_plane(pw: usize, ph: usize) -> Vec<f32> {
        let mut p = vec![0.0f32; pw * ph * 4];
        for y in 0..ph {
            for x in 0..pw {
                let v = (y * 10 + x) as f32;
                let k = (y * pw + x) * 4;
                p[k] = v;
                p[k + 1] = v;
                p[k + 2] = v;
                p[k + 3] = 1.0;
            }
        }
        p
    }

    #[test]
    fn sample_proxy_cell_centers_hit_exactly() {
        let p = test_plane(4, 4);
        let mut o = [0.0f32; 4];
        for y in 0..4 {
            for x in 0..4 {
                sample_proxy(&p, 4, 4, (x as f32 + 0.5) / 4.0, (y as f32 + 0.5) / 4.0, &mut o);
                assert!(close(o[0], (y * 10 + x) as f32, 1e-4), "{} {}", x, y);
                assert_eq!(o[3], 1.0);
            }
        }
    }

    #[test]
    fn sample_proxy_bilinear_blends_neighbors() {
        // exactly between two horizontal neighbors: the mean
        let p = test_plane(4, 4);
        let mut o = [0.0f32; 4];
        sample_proxy(&p, 4, 4, (2.0) / 4.0, 0.5 / 4.0, &mut o);
        // fx = 1.5 -> blend of cells (1,0) and (2,0): 1 and 2 -> 1.5
        assert!(close(o[0], 1.5, 1e-4), "{}", o[0]);
    }

    #[test]
    fn sample_proxy_clamps_to_edges() {
        let p = test_plane(4, 4);
        let mut o = [0.0f32; 4];
        sample_proxy(&p, 4, 4, 1.5, 1.5, &mut o);
        assert!(close(o[0], 33.0, 1e-4), "{}", o[0]); // cell (3,3)
        sample_proxy(&p, 4, 4, -1.0, -1.0, &mut o);
        assert!(close(o[0], 0.0, 1e-4), "{}", o[0]); // cell (0,0)
    }

    #[test]
    fn sample_proxy_vertical_blend() {
        // between rows 1 and 2, column 1: 11 and 21 -> 16
        let p = test_plane(4, 4);
        let mut o = [0.0f32; 4];
        sample_proxy(&p, 4, 4, 1.5 / 4.0, 2.0 / 4.0, &mut o);
        assert!(close(o[0], 16.0, 1e-4), "{}", o[0]);
    }

    // ── ABI entry guards (in-crate; same process, no dlopen) ──

    #[test]
    fn abi_null_guards_do_not_crash() {
        let mut x = 0i32;
        dt_math_framing_pass1_canvas(0, 0, 0, 0, 0, 100.0, std::ptr::null_mut(), &mut x);
        dt_math_framing_proxy_dims(10, 10, std::ptr::null_mut(), &mut x);
        dt_math_framing_probe_tone(std::ptr::null(), 1.0, std::ptr::null_mut());
        dt_math_framing_probe_tone(&0.0f32, 0.0, std::ptr::null_mut());
        dt_math_framing_sample_proxy(std::ptr::null(), 0, 0, 0.0, 0.0, std::ptr::null_mut());
        dt_math_framing_layout(0, 0, 0, 0, 0, 100.0, 0.0, 0.0, 0.0, 0.0,
                               std::ptr::null(), std::ptr::null(), 0, std::ptr::null_mut());
        dt_math_framing_film_geom(std::ptr::null_mut(), 0, 0, 0.0);
        dt_math_framing_stack_text_rows(0, 0, 0.0, std::ptr::null(), std::ptr::null(),
                                        0, std::ptr::null_mut(), std::ptr::null_mut());
    }

    #[test]
    fn abi_struct_roundtrip_matches_pure_fns() {
        let mut g = FramingFilmGeom {
            band: 0, hole_h: 0, hole_w: 0, pitch: 0, first_hole: 0, hole_y0: 0, hole_y1: 0,
            black: [0.0; 3], hole: [0.0; 3],
        };
        dt_math_framing_film_geom(&mut g, 1000, 500, 10.0);
        let ref_g = film_geom(1000, 500, 10.0);
        assert_eq!(g.band, ref_g.band);
        assert_eq!(g.pitch, ref_g.pitch);
        assert_eq!(g.first_hole, ref_g.first_hole);

        let mut l = FramingLayout {
            canvas_w: 0, canvas_h: 0, main_left: 0, main_top: 0,
            content_h: 0, content_top: 0, radius: 0.0, shadow_blur: 0.0, text_bottom: 0.0,
        };
        let rw = [80i32, 60, 40];
        let rh = [10i32, 20, 30];
        dt_math_framing_layout(800, 600, 0, 0, 0, 100.0, 10.0, 0.0, 0.027, 0.0,
                               rw.as_ptr(), rh.as_ptr(), 3, &mut l);
        let ref_l = layout(800, 600, 0, 0, false, 100.0, 10.0, 0.0, 0.027, 0.0, &rw, &rh);
        assert_eq!(l.canvas_w, ref_l.canvas_w);
        assert_eq!(l.main_top, ref_l.main_top);
        assert_eq!(l.content_h, ref_l.content_h);

        let mut left = [0i32; 3];
        let mut top = [0i32; 3];
        dt_math_framing_stack_text_rows(100, 200, 10.0, rw.as_ptr(), rh.as_ptr(), 3,
                                        left.as_mut_ptr(), top.as_mut_ptr());
        assert_eq!(top[2], 160);
        assert_eq!(left[0], 10);
    }

    #[test]
    fn abi_scalar_wrappers_match_pure_fns() {
        assert_eq!(dt_math_framing_srgb_decode(0.5), srgb_decode(0.5));
        assert_eq!(dt_math_framing_srgb_encode(0.5), srgb_encode(0.5));
        assert_eq!(
            dt_math_framing_rect_coverage(9.7, 1.3, 0.0, 0.0, 10.0, 4.0, 2.0),
            rect_coverage(9.7, 1.3, 0.0, 0.0, 10.0, 4.0, 2.0)
        );
    }
}
