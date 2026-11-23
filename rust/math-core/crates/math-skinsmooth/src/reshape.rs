//! keypoint-driven local warp for portrait reshaping (beauty roadmap P3).
//!
//! "pull the jawline ring toward the face center": the ring is the set
//! of faceContour points below the face center; each ring point
//! carries a displacement toward the center, scattered through a
//! quadratic falloff kernel and gated by a feathered polygon mask
//! (pixels outside the contour are written back verbatim).
//!
//! displacement and gate are computed on a 1/8-resolution grid and
//! sampled bilinearly per output pixel. pure geometry over linear RGBA.

pub const MAX_PTS: usize = 64;

fn point_in_poly(px: f32, py: f32, xs: &[f32], ys: &[f32]) -> bool {
    let n = xs.len();
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        if ((ys[i] > py) != (ys[j] > py))
            && (px < (xs[j] - xs[i]) * (py - ys[i]) / (ys[j] - ys[i] + 1e-9) + xs[i])
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn dist_to_poly(px: f32, py: f32, xs: &[f32], ys: &[f32]) -> f32 {
    let n = xs.len();
    let mut best = f32::MAX;
    let mut j = n - 1;
    for i in 0..n {
        let (ax, ay) = (xs[i], ys[i]);
        let (bx, by) = (xs[j], ys[j]);
        let (ex, ey) = (bx - ax, by - ay);
        let len2 = ex * ex + ey * ey;
        let t = if len2 > 1e-9 {
            (((px - ax) * ex + (py - ay) * ey) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let qx = ax + t * ex;
        let qy = ay + t * ey;
        let d = ((px - qx) * (px - qx) + (py - qy) * (py - qy)).sqrt();
        best = best.min(d);
        j = i;
    }
    best
}

pub fn reshape_process(
    inp: &[f32],
    out: &mut [f32],
    iw: usize,
    ih: usize,
    ox: usize,
    oy: usize,
    width: usize,
    height: usize,
    contour: &[f32],
    n_pts: usize,
    cx: f32,
    cy: f32,
    strength: f32,
) {
    debug_assert!(inp.len() == iw * ih * 4);
    debug_assert!(out.len() == width * height * 4);

    if strength <= 0.0 || n_pts < 3 {
        for y in 0..height {
            for x in 0..width {
                let s = 4 * ((y + oy) * iw + (x + ox));
                let d = 4 * (y * width + x);
                for c in 0..4 {
                    out[d + c] = inp[s + c];
                }
            }
        }
        return;
    }

    // jawline ring: contour points below the face center
    let mut rx = vec![0.0f32; n_pts];
    let mut ry = vec![0.0f32; n_pts];
    let mut rdx = vec![0.0f32; n_pts];
    let mut rdy = vec![0.0f32; n_pts];
    let mut ring_n = 0usize;
    for i in 0..n_pts {
        let x = contour[2 * i] * iw as f32;
        let y = contour[2 * i + 1] * ih as f32;
        if y <= cy * ih as f32 {
            continue;
        }
        let ddx = cx * iw as f32 - x;
        let ddy = cy * ih as f32 - y;
        let dist = (ddx * ddx + ddy * ddy).sqrt().max(1e-6);
        // strength arrives normalized 0..1 from the iop; max pull is 3% of
        // the point's distance to the face center
        let mag = strength * 0.03 * dist;
        rx[ring_n] = x;
        ry[ring_n] = y;
        rdx[ring_n] = ddx / dist * mag;
        rdy[ring_n] = ddy / dist * mag;
        ring_n += 1;
    }
    if ring_n == 0 {
        for y in 0..height {
            for x in 0..width {
                let s = 4 * ((y + oy) * iw + (x + ox));
                let d = 4 * (y * width + x);
                for c in 0..4 {
                    out[d + c] = inp[s + c];
                }
            }
        }
        return;
    }

    // full contour polygon for the feathered gate (not just the jaw ring)
    let mut xs = vec![0.0f32; n_pts];
    let mut ys = vec![0.0f32; n_pts];
    for i in 0..n_pts {
        xs[i] = contour[2 * i] * iw as f32;
        ys[i] = contour[2 * i + 1] * ih as f32;
    }

    let gw = (iw / 8).max(32);
    let gh = (ih / 8).max(32);
    let mut dxg = vec![0.0f32; gw * gh];
    let mut dyg = vec![0.0f32; gw * gh];
    let mut gate = vec![0.0f32; gw * gh];

    let feather = (strength * 0.03 * (iw as f32).hypot(ih as f32) * 0.5).max(2.0);

    for gy in 0..gh {
        for gx in 0..gw {
            let pxg = (gx as f32 + 0.5) / gw as f32 * iw as f32;
            let pyg = (gy as f32 + 0.5) / gh as f32 * ih as f32;
            let mut ddx = 0.0f32;
            let mut ddy = 0.0f32;
            let mut wsum = 0.0f32;
            for i in 0..ring_n {
                let ddxp = pxg - rx[i];
                let ddyp = pyg - ry[i];
                let dist = (ddxp * ddxp + ddyp * ddyp).sqrt();
                let rr = (((rx[i] - cx * iw as f32)).powi(2)
                    + ((ry[i] - cy * ih as f32)).powi(2))
                .sqrt()
                    + 1e-4;
                let t = (dist / rr).clamp(0.0, 1.0);
                let wgt = (1.0 - t * t) * (1.0 - t * t);
                ddx += wgt * rdx[i];
                ddy += wgt * rdy[i];
                wsum += wgt;
            }
            if wsum > 1e-6 {
                ddx /= wsum;
                ddy /= wsum;
            }
            let g = if point_in_poly(pxg, pyg, &xs, &ys) {
                1.0
            } else {
                (1.0 - (dist_to_poly(pxg, pyg, &xs, &ys) / feather).clamp(0.0, 1.0)).max(0.0)
            };
            let idx = gy * gw + gx;
            dxg[idx] = ddx;
            dyg[idx] = ddy;
            gate[idx] = g;
        }
    }

    for y in 0..height {
        for x in 0..width {
            let sxp = (x + ox) as f32;
            let syp = (y + oy) as f32;
            let fx = sxp / iw as f32 * gw as f32 - 0.5;
            let fy = syp / ih as f32 * gh as f32 - 0.5;
            let gx0 = fx.floor().max(0.0) as usize;
            let gy0 = fy.floor().max(0.0) as usize;
            let gx1 = (gx0 + 1).min(gw - 1);
            let gy1 = (gy0 + 1).min(gh - 1);
            let tx = (fx - gx0 as f32).clamp(0.0, 1.0);
            let ty = (fy - gy0 as f32).clamp(0.0, 1.0);
            let i00 = gy0 * gw + gx0;
            let i01 = gy0 * gw + gx1;
            let i10 = gy1 * gw + gx0;
            let i11 = gy1 * gw + gx1;
            let g00 = gate[i00];
            let g = g00 * (1.0 - tx) * (1.0 - ty)
                + gate[i01] * tx * (1.0 - ty)
                + gate[i10] * (1.0 - tx) * ty
                + gate[i11] * tx * ty;
            let ddx = dxg[i00] * (1.0 - tx) * (1.0 - ty)
                + dxg[i01] * tx * (1.0 - ty)
                + dxg[i10] * (1.0 - tx) * ty
                + dxg[i11] * tx * ty;
            let ddy = dyg[i00] * (1.0 - tx) * (1.0 - ty)
                + dyg[i01] * tx * (1.0 - ty)
                + dyg[i10] * (1.0 - tx) * ty
                + dyg[i11] * tx * ty;

            let d = 4 * (y * width + x);
            if g <= 0.0 {
                let s = 4 * ((y + oy) * iw + (x + ox));
                for c in 0..4 {
                    out[d + c] = inp[s + c];
                }
                out[d + 3] = inp[s + 3];
                continue;
            }

            let fxs = sxp - ddx * g;
            let fys = syp - ddy * g;
            let ix0 = fxs.floor().max(0.0) as usize;
            let iy0 = fys.floor().max(0.0) as usize;
            let ix1 = (ix0 + 1).min(iw - 1);
            let iy1 = (iy0 + 1).min(ih - 1);
            let tx = fxs - ix0 as f32;
            let ty = fys - iy0 as f32;

            let s00 = 4 * (iy0 * iw + ix0);
            let s01 = 4 * (iy0 * iw + ix1);
            let s10 = 4 * (iy1 * iw + ix0);
            let s11 = 4 * (iy1 * iw + ix1);
            for c in 0..4 {
                let v = inp[s00 + c] * (1.0 - tx) * (1.0 - ty)
                    + inp[s01 + c] * tx * (1.0 - ty)
                    + inp[s10 + c] * (1.0 - tx) * ty
                    + inp[s11 + c] * tx * ty;
                out[d + c] = v;
            }
            out[d + 3] = inp[s00 + 3];
        }
    }
}

#[no_mangle]
pub extern "C" fn dt_math_reshape_process(
    inp: *const f32,
    out: *mut f32,
    iw: i32,
    ih: i32,
    ox: i32,
    oy: i32,
    width: i32,
    height: i32,
    contour: *const f32,
    n_pts: i32,
    center_x: f32,
    center_y: f32,
    strength: f32,
) {
    if inp.is_null() || out.is_null() || width <= 0 || height <= 0 || contour.is_null() {
        return;
    }
    let (iw, ih) = (iw as usize, ih as usize);
    let src = unsafe { std::slice::from_raw_parts(inp, iw * ih * 4) };
    let dst = unsafe {
        std::slice::from_raw_parts_mut(out, (width as usize) * (height as usize) * 4)
    };
    let cnt = (n_pts as usize).min(MAX_PTS);
    let pts = unsafe { std::slice::from_raw_parts(contour, cnt * 2) };
    reshape_process(src, dst, iw, ih, ox as usize, oy as usize, width as usize,
                    height as usize, pts, cnt, center_x, center_y, strength);
}
