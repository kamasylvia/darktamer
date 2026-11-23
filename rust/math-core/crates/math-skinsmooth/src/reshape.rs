//! keypoint-driven local warp for portrait reshaping (beauty roadmap
//! P3/P4).
//!
//! two independent displacement fields compose additively:
//!
//! - **jaw field** (P3): the ring of faceContour points below the face
//!   center is pulled toward the centroid, gated by a feathered polygon
//!   (pixels outside the contour are verbatim). unchanged since P3.
//! - **body field** (P4): warp operators derived from the body-pose
//!   joints -- translate discs (slim zones pull toward an axis) and
//!   anisotropic scale discs (lengthen/bust zones magnify locally,
//!   linearized around 1.0 for the backward map) -- gated by the
//!   subject mask (person silhouette), so background and fabric never
//!   move.
//!
//! displacement and gate are computed on a 1/8-resolution grid and
//! sampled bilinearly per output pixel. pure geometry over linear RGBA.
//! all zone geometry lives in [`body_ops`], a pure function over the
//! canonical joint slots, so synthetic-pose unit tests cover the whole
//! zone derivation without the Vision bridge.

pub const MAX_PTS: usize = 64;
pub const N_JOINTS: usize = 14;
pub const N_ZONES: usize = 9;
pub const MAX_OPS: usize = 48;

// canonical zone order shared with the iop params and the C ABI
pub const JAW: usize = 0;
pub const SHOULDERS: usize = 1;
pub const ARMS: usize = 2;
pub const WAIST: usize = 3;
pub const WAISTLINE: usize = 4;
pub const THIGHS: usize = 5;
pub const CALVES: usize = 6;
pub const NECK: usize = 7;
pub const BUST: usize = 8;

// canonical joint slots (the order dt_vision_get_body_joints() fills)
pub const J_NECK: usize = 0;
pub const J_ROOT: usize = 1;
pub const J_LSHOULDER: usize = 2;
pub const J_RSHOULDER: usize = 3;
pub const J_LHIP: usize = 4;
pub const J_RHIP: usize = 5;
pub const J_LKNEE: usize = 6;
pub const J_RKNEE: usize = 7;
pub const J_LANKLE: usize = 8;
pub const J_RANKLE: usize = 9;
pub const J_LELBOW: usize = 10;
pub const J_RELBOW: usize = 11;
pub const J_LWRIST: usize = 12;
pub const J_RWRIST: usize = 13;

const CONF_MIN: f32 = 0.25;

// one warp operator, packed 8 floats for the C ABI / CL buffer:
// [cx, cy, r, dx, dy, kx, ky, kind]. coordinates are normalized
// TOP-left; r, dx, dy are fractions of the image diagonal; kx/ky are
// linearized magnification around the disc center (1.0 = off);
// kind 0 = gated by the subject mask, 1 = ungated.
#[derive(Copy, Clone, Debug)]
pub struct Op {
    pub cx: f32,
    pub cy: f32,
    pub r: f32,
    pub dx: f32,
    pub dy: f32,
    pub kx: f32,
    pub ky: f32,
    pub kind: f32,
}

impl Op {
    fn translate(cx: f32, cy: f32, r: f32, dx: f32, dy: f32) -> Op {
        Op { cx, cy, r, dx, dy, kx: 1.0, ky: 1.0, kind: 0.0 }
    }
    fn scale(cx: f32, cy: f32, r: f32, kx: f32, ky: f32) -> Op {
        Op { cx, cy, r, dx: 0.0, dy: 0.0, kx, ky, kind: 0.0 }
    }
    fn pack(&self) -> [f32; 8] {
        [self.cx, self.cy, self.r, self.dx, self.dy, self.kx, self.ky, self.kind]
    }
}

fn joint(joints: &[f32], slot: usize) -> Option<(f32, f32, f32)> {
    let (x, y, c) = (joints[3 * slot], joints[3 * slot + 1], joints[3 * slot + 2]);
    if x.is_nan() || y.is_nan() || c < CONF_MIN {
        None
    } else {
        Some((x, y, c))
    }
}

fn pair(joints: &[f32], a: usize, b: usize) -> Option<((f32, f32), (f32, f32))> {
    let (ax, ay, _) = joint(joints, a)?;
    let (bx, by, _) = joint(joints, b)?;
    Some(((ax, ay), (bx, by)))
}

fn lerp(a: (f32, f32), b: (f32, f32), t: f32) -> (f32, f32) {
    (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
}

fn dist(a: (f32, f32), b: (f32, f32)) -> f32 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// limb slimming: two discs flanking the segment midpoint, pulled
/// toward the segment axis. `t` places the discs along the segment,
/// `half_w`/`radius` scale with the segment length.
fn limb_ops(
    out: &mut Vec<Op>,
    a: (f32, f32),
    b: (f32, f32),
    t: f32,
    half_w: f32,
    radius: f32,
    pull: f32,
) {
    let seg = (b.0 - a.0, b.1 - a.1);
    let len = seg.0.hypot(seg.1);
    if len < 1e-4 {
        return;
    }
    let p = (seg.0 / len, seg.1 / len); // along-axis unit
    let n = (-p.1, p.0); // perpendicular unit
    let c = lerp(a, b, t);
    for side in [-1.0f32, 1.0] {
        let d = (c.0 + n.0 * half_w * side, c.1 + n.1 * half_w * side);
        out.push(Op::translate(d.0, d.1, radius, -n.0 * pull * side, -n.1 * pull * side));
    }
}

/// derive the body warp operators from the canonical joints.
/// `strengths` are normalized 0..1 per zone (the iop sliders /100);
/// missing or low-confidence joints leave their zone out entirely.
pub fn body_ops(joints: &[f32], strengths: &[f32], out: &mut Vec<Op>) {
    out.clear();
    if joints.len() < N_JOINTS * 3 || strengths.len() < N_ZONES {
        return;
    }

    let ls = joint(joints, J_LSHOULDER);
    let rs = joint(joints, J_RSHOULDER);
    let lh = joint(joints, J_LHIP);
    let rh = joint(joints, J_RHIP);
    let (mid_sh, shoulder_w) = match (ls, rs) {
        (Some((ax, ay, _)), Some((bx, by, _))) => {
            let w = (ax - bx).hypot(ay - by);
            if w > 1e-3 {
                (((ax + bx) * 0.5, (ay + by) * 0.5), w)
            } else {
                return; // degenerate shoulders: every zone anchors on them
            }
        }
        _ => return,
    };

    // -- shoulders slim: pull each shoulder joint toward the spine mid
    if strengths[SHOULDERS] > 0.0 {
        for j in [ls, rs].into_iter().flatten() {
            let d = ((mid_sh.0 - j.0) * 0.035 * strengths[SHOULDERS],
                     (mid_sh.1 - j.1) * 0.035 * strengths[SHOULDERS]);
            out.push(Op::translate(j.0, j.1, shoulder_w * 0.55, d.0, d.1));
        }
    }

    // -- arms slim: upper arm and forearm discs pulled toward the arm axis
    if strengths[ARMS] > 0.0 {
        for (sh, el, wr) in [
            (ls, joint(joints, J_LELBOW), joint(joints, J_LWRIST)),
            (rs, joint(joints, J_RELBOW), joint(joints, J_RWRIST)),
        ] {
            if let (Some((sx, sy, _)), Some((ex, ey, _))) = (sh, el) {
                let s2 = (sx, sy);
                let e2 = (ex, ey);
                limb_ops(out, s2, e2, 0.5,
                         dist(s2, e2) * 0.22, dist(s2, e2) * 0.30,
                         0.05 * strengths[ARMS]);
                if let Some((wx, wy, _)) = wr {
                    let w2 = (wx, wy);
                    limb_ops(out, e2, w2, 0.5,
                             dist(e2, w2) * 0.20, dist(e2, w2) * 0.24,
                             0.05 * strengths[ARMS]);
                }
            }
        }
    }

    if let (Some((hlx, hly, _)), Some((hrx, hry, _))) = (lh, rh) {
        let h_l = (hlx, hly);
        let h_r = (hrx, hry);
        let mid_hip = lerp(h_l, h_r, 0.5);
        let torso_h = dist(mid_sh, mid_hip);

        // -- waist slim: two discs at the waist flanks pulled inward
        if strengths[WAIST] > 0.0 {
            let waist_c = lerp(mid_sh, mid_hip, 0.6);
            let half_w = shoulder_w * 0.42;
            for side in [-1.0f32, 1.0] {
                let d = (waist_c.0 + half_w * side, waist_c.1);
                out.push(Op::translate(d.0, d.1, half_w * 1.2,
                                       (waist_c.0 - d.0) * 0.5,
                                       0.0) /* pull horizontal only */);
            }
        }

        // -- waistline lengthen: vertical stretch over the torso middle
        if strengths[WAISTLINE] > 0.0 {
            let c = lerp(mid_sh, mid_hip, 0.5);
            out.push(Op::scale(c.0, c.1, torso_h * 0.34, 1.0,
                               1.0 + 0.09 * strengths[WAISTLINE]));
        }

        // -- thighs slim
        if strengths[THIGHS] > 0.0 {
            for (hip, knee) in [
                (h_l, joint(joints, J_LKNEE)),
                (h_r, joint(joints, J_RKNEE)),
            ] {
                if let Some((kx2, ky2, _)) = knee {
                    let k = (kx2, ky2);
                    limb_ops(out, hip, k, 0.4,
                             dist(hip, k) * 0.18, dist(hip, k) * 0.28,
                             0.06 * strengths[THIGHS]);
                }
            }
        }

        // -- calves slim
        if strengths[CALVES] > 0.0 {
            for (knee, ankle) in [
                (joint(joints, J_LKNEE), joint(joints, J_LANKLE)),
                (joint(joints, J_RKNEE), joint(joints, J_RANKLE)),
            ] {
                if let (Some((kx2, ky2, _)), Some((ax2, ay2, _))) = (knee, ankle) {
                    let k = (kx2, ky2);
                    let a = (ax2, ay2);
                    limb_ops(out, k, a, 0.5,
                             dist(k, a) * 0.16, dist(k, a) * 0.26,
                             0.06 * strengths[CALVES]);
                }
            }
        }

        // -- bust shaping (needs the pelvis root for the chest center)
        if strengths[BUST] > 0.0 {
            if let Some((rootx, rooty, _)) = joint(joints, J_ROOT) {
                let c = (mid_sh.0 + (rootx - mid_sh.0) * 0.3,
                         mid_sh.1 + (rooty - mid_sh.1) * 0.3);
                out.push(Op::scale(c.0, c.1, shoulder_w * 0.45,
                                   1.0 + 0.10 * strengths[BUST],
                                   1.0 + 0.03 * strengths[BUST]));
            }
        }
    }

    // -- neck lengthen (only needs the neck joint)
    if strengths[NECK] > 0.0 {
        if let Some((nx, ny, _)) = joint(joints, J_NECK) {
            let r = (dist((nx, ny), mid_sh) * 0.85).max(0.02);
            out.push(Op::scale(nx, ny, r, 1.0, 1.0 + 0.10 * strengths[NECK]));
        }
    }

    if out.len() > MAX_OPS {
        out.truncate(MAX_OPS);
    }
}

// -- field evaluation ------------------------------------------------------------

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

fn mask_sample(subj: &[f32], mw: usize, mh: usize, nx: f32, ny: f32) -> f32 {
    if mw <= 1 || mh <= 1 {
        return 1.0;
    }
    let fx = (nx * (mw - 1) as f32).clamp(0.0, (mw - 1) as f32);
    let fy = (ny * (mh - 1) as f32).clamp(0.0, (mh - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(mw - 1);
    let y1 = (y0 + 1).min(mh - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let a = subj[y0 * mw + x0];
    let b = subj[y0 * mw + x1];
    let c = subj[y1 * mw + x0];
    let d = subj[y1 * mw + x1];
    (a * (1.0 - tx) + b * tx) * (1.0 - ty) + (c * (1.0 - tx) + d * tx) * ty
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
    jaw: f32,
    ops: &[Op],
    subj: Option<(&[f32], usize, usize)>,
) {
    debug_assert!(inp.len() == iw * ih * 4);
    debug_assert!(out.len() == width * height * 4);

    // identity fast path: nothing enabled anywhere
    let has_jaw = jaw > 0.0 && n_pts >= 3;
    if !has_jaw && ops.is_empty() {
        copy_rect(inp, out, iw, ox, oy, width, height);
        return;
    }

    // -- jaw ring (P3, unchanged): contour points below the center,
    //    pulled toward it by up to 3% of their distance
    let mut rx = Vec::new();
    let mut ry = Vec::new();
    let mut rdx = Vec::new();
    let mut rdy = Vec::new();
    if has_jaw {
        for i in 0..n_pts {
            let x = contour[2 * i] * iw as f32;
            let y = contour[2 * i + 1] * ih as f32;
            if y <= cy * ih as f32 {
                continue;
            }
            let ddx = cx * iw as f32 - x;
            let ddy = cy * ih as f32 - y;
            let d = (ddx * ddx + ddy * ddy).sqrt().max(1e-6);
            let mag = jaw * 0.03 * d;
            rx.push(x);
            ry.push(y);
            rdx.push(ddx / d * mag);
            rdy.push(ddy / d * mag);
        }
    }
    let ring_n = rx.len();

    // full contour polygon for the feathered gate (not just the ring)
    let mut xs = Vec::with_capacity(n_pts);
    let mut ys = Vec::with_capacity(n_pts);
    if has_jaw {
        for i in 0..n_pts {
            xs.push(contour[2 * i] * iw as f32);
            ys.push(contour[2 * i + 1] * ih as f32);
        }
    }

    let diag = (iw as f32).hypot(ih as f32);
    let feather = (jaw * 0.03 * diag * 0.5).max(2.0);

    // displacement + gate on a 1/8 grid: both fields accumulate gated
    // contributions; pixels where the total gate is 0 stay verbatim
    let gw = (iw / 8).max(32);
    let gh = (ih / 8).max(32);
    let mut dxg = vec![0.0f32; gw * gh];
    let mut dyg = vec![0.0f32; gw * gh];
    let mut gate = vec![0.0f32; gw * gh];

    for gy in 0..gh {
        for gx in 0..gw {
            let pxg = (gx as f32 + 0.5) / gw as f32 * iw as f32;
            let pyg = (gy as f32 + 0.5) / gh as f32 * ih as f32;
            let nx = pxg / iw as f32;
            let ny = pyg / ih as f32;

            // body ops: quadratic falloff, subject-mask gate
            let mut bdx = 0.0f32;
            let mut bdy = 0.0f32;
            let mut bw = 0.0f32;
            for op in ops {
                let ddxp = pxg - op.cx * iw as f32;
                let ddyp = pyg - op.cy * ih as f32;
                let r = (op.r * diag).max(1.0);
                let d = ddxp.hypot(ddyp);
                if d > r {
                    continue;
                }
                let t = d / r;
                let w = (1.0 - t * t) * (1.0 - t * t);
                let mgate = match subj {
                    Some((m, mw, mh)) => mask_sample(m, mw, mh, nx, ny),
                    None => 1.0,
                };
                if mgate <= 1e-3 {
                    continue;
                }
                // translate: content moves by (dx,dy); scale: backward
                // map of a magnification m around c is p - (m-1)(p-c)
                bdx += w * (op.dx * diag + (op.kx - 1.0) * ddxp) * mgate;
                bdy += w * (op.dy * diag + (op.ky - 1.0) * ddyp) * mgate;
                bw += w * mgate;
            }

            // jaw ring: P3 normalized quadratic blend, polygon gate
            let mut jdx = 0.0f32;
            let mut jdy = 0.0f32;
            let mut jw = 0.0f32;
            for i in 0..ring_n {
                let ddxp = pxg - rx[i];
                let ddyp = pyg - ry[i];
                let d = ddxp.hypot(ddyp);
                let rr = (rx[i] - cx * iw as f32).hypot(ry[i] - cy * ih as f32) + 1e-4;
                let t = (d / rr).clamp(0.0, 1.0);
                let w = (1.0 - t * t) * (1.0 - t * t);
                jdx += w * rdx[i];
                jdy += w * rdy[i];
                jw += w;
            }
            if jw > 1e-6 {
                jdx /= jw;
                jdy /= jw;
            }
            let jgate = if has_jaw && !xs.is_empty() {
                if point_in_poly(pxg, pyg, &xs, &ys) {
                    1.0
                } else {
                    (1.0 - (dist_to_poly(pxg, pyg, &xs, &ys) / feather).clamp(0.0, 1.0)).max(0.0)
                }
            } else {
                0.0
            };

            let idx = gy * gw + gx;
            // each field carries its own gate baked in (jaw: polygon
            // feather; body: subject mask); `gate` is only the identity
            // threshold at sampling time
            dxg[idx] = jdx * jgate + bdx;
            dyg[idx] = jdy * jgate + bdy;
            let body_touch: f32 = if bw > 1e-6 { 1.0 } else { 0.0 };
            gate[idx] = body_touch.max(jgate);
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
            let g = gate[i00] * (1.0 - tx) * (1.0 - ty)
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
            let s = 4 * ((y + oy) * iw + (x + ox));
            if g <= 1e-4 {
                for c in 0..4 {
                    out[d + c] = inp[s + c];
                }
                continue;
            }

            let fxs = (sxp - ddx).clamp(0.0, (iw - 1) as f32);
            let fys = (syp - ddy).clamp(0.0, (ih - 1) as f32);
            let ix0 = fxs.floor() as usize;
            let iy0 = fys.floor() as usize;
            let ix1 = (ix0 + 1).min(iw - 1);
            let iy1 = (iy0 + 1).min(ih - 1);
            let txs = fxs - ix0 as f32;
            let tys = fys - iy0 as f32;

            let s00 = 4 * (iy0 * iw + ix0);
            let s01 = 4 * (iy0 * iw + ix1);
            let s10 = 4 * (iy1 * iw + ix0);
            let s11 = 4 * (iy1 * iw + ix1);
            for c in 0..4 {
                let v = inp[s00 + c] * (1.0 - txs) * (1.0 - tys)
                    + inp[s01 + c] * txs * (1.0 - tys)
                    + inp[s10 + c] * (1.0 - txs) * tys
                    + inp[s11 + c] * txs * tys;
                out[d + c] = v;
            }
            out[d + 3] = inp[s + 3];
        }
    }
}

fn copy_rect(inp: &[f32], out: &mut [f32], iw: usize, ox: usize, oy: usize,
             width: usize, height: usize) {
    for y in 0..height {
        for x in 0..width {
            let s = 4 * ((y + oy) * iw + (x + ox));
            let d = 4 * (y * width + x);
            for c in 0..4 {
                out[d + c] = inp[s + c];
            }
        }
    }
}

// -- C ABI -----------------------------------------------------------------------

/// build the body warp operators. returns the op count; `ops_out` must
/// hold at least MAX_OPS * 8 floats (packed as in [`Op`]).
#[no_mangle]
pub extern "C" fn dt_math_reshape_body_ops(
    joints: *const f32,
    strengths: *const f32,
    ops_out: *mut f32,
    cap: i32,
) -> i32 {
    if joints.is_null() || strengths.is_null() || ops_out.is_null() || cap < 1 {
        return 0;
    }
    let j = unsafe { std::slice::from_raw_parts(joints, N_JOINTS * 3) };
    let s = unsafe { std::slice::from_raw_parts(strengths, N_ZONES) };
    let mut ops = Vec::with_capacity(MAX_OPS);
    body_ops(j, s, &mut ops);
    let n = ops.len().min(cap as usize);
    for (i, op) in ops.iter().take(n).enumerate() {
        let packed = op.pack();
        unsafe {
            std::ptr::copy_nonoverlapping(packed.as_ptr(), ops_out.add(i * 8), 8);
        }
    }
    n as i32
}

/// full warp: jaw ring field (contour, may be null when jaw is off)
/// plus the body operator field (subject mask, may be null).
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
    jaw: f32,
    ops: *const f32,
    n_ops: i32,
    subj: *const f32,
    smw: i32,
    smh: i32,
) {
    if inp.is_null() || out.is_null() || width <= 0 || height <= 0 {
        return;
    }
    let (iw, ih) = (iw as usize, ih as usize);
    let src = unsafe { std::slice::from_raw_parts(inp, iw * ih * 4) };
    let dst = unsafe {
        std::slice::from_raw_parts_mut(out, (width as usize) * (height as usize) * 4)
    };
    let n_ops = n_ops.max(0) as usize;
    let mut op_list: Vec<Op> = Vec::with_capacity(n_ops);
    if !ops.is_null() && n_ops > 0 {
        let raw = unsafe { std::slice::from_raw_parts(ops, n_ops * 8) };
        for o in raw.chunks_exact(8) {
            op_list.push(Op {
                cx: o[0], cy: o[1], r: o[2], dx: o[3], dy: o[4],
                kx: o[5], ky: o[6], kind: o[7],
            });
        }
    }
    let cnt = (n_pts.max(0) as usize).min(MAX_PTS);
    let pts = if !contour.is_null() && cnt >= 3 {
        Some(unsafe { std::slice::from_raw_parts(contour, cnt * 2) })
    } else {
        None
    };
    let subj = if !subj.is_null() && smw > 1 && smh > 1 {
        Some((
            unsafe { std::slice::from_raw_parts(subj, (smw as usize) * (smh as usize)) },
            smw as usize,
            smh as usize,
        ))
    } else {
        None
    };
    reshape_process(
        src, dst, iw, ih, ox as usize, oy as usize, width as usize, height as usize,
        pts.unwrap_or(&[]), if pts.is_some() { cnt } else { 0 },
        center_x, center_y, jaw, &op_list, subj,
    );
}

// -- tests: synthetic poses, no Vision bridge needed -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// standing figure filling the frame: head top, neck, shoulders,
    /// hips, knees, ankles, arms hanging; normalized TOP-left coords
    fn standing_pose() -> Vec<f32> {
        let mut j = vec![f32::NAN; N_JOINTS * 3];
        let mut put = |slot: usize, x: f32, y: f32| {
            j[3 * slot] = x;
            j[3 * slot + 1] = y;
            j[3 * slot + 2] = 0.9;
        };
        put(J_NECK, 0.50, 0.22);
        put(J_ROOT, 0.50, 0.55);
        put(J_LSHOULDER, 0.38, 0.28);
        put(J_RSHOULDER, 0.62, 0.28);
        put(J_LHIP, 0.44, 0.55);
        put(J_RHIP, 0.56, 0.55);
        put(J_LKNEE, 0.45, 0.76);
        put(J_RKNEE, 0.55, 0.76);
        put(J_LANKLE, 0.45, 0.95);
        put(J_RANKLE, 0.55, 0.95);
        put(J_LELBOW, 0.36, 0.45);
        put(J_RELBOW, 0.64, 0.45);
        put(J_LWRIST, 0.35, 0.60);
        put(J_RWRIST, 0.65, 0.60);
        j
    }

    fn strengths(zones: &[(usize, f32)]) -> Vec<f32> {
        let mut s = vec![0.0f32; N_ZONES];
        for (z, v) in zones {
            s[*z] = *v;
        }
        s
    }

    #[test]
    fn ops_respect_strength_and_confidence() {
        let mut j = standing_pose();
        let mut ops = Vec::new();
        body_ops(&j, &strengths(&[]), &mut ops);
        assert!(ops.is_empty(), "zero strengths must produce no ops");

        body_ops(&j, &strengths(&[(WAIST, 1.0), (NECK, 1.0)]), &mut ops);
        assert_eq!(ops.len(), 3, "waist 2 + neck 1");
        let neck = ops.last().unwrap();
        assert!((neck.ky - 1.10).abs() < 1e-4, "neck ky = 1 + 0.10");
        assert_eq!(neck.kx, 1.0);

        // low confidence drops the zone
        j[3 * J_NECK + 2] = 0.1;
        body_ops(&j, &strengths(&[(NECK, 1.0)]), &mut ops);
        assert!(ops.is_empty(), "conf < 0.25 must drop the zone");

        // missing joints (NaN) drop the zone too
        j[3 * J_LSHOULDER] = f32::NAN;
        j[3 * J_RSHOULDER] = f32::NAN;
        body_ops(&j, &strengths(&[(WAIST, 1.0)]), &mut ops);
        assert!(ops.is_empty(), "NaN shoulders must drop dependent zones");
    }

    #[test]
    fn waist_pulls_inward() {
        let j = standing_pose();
        let mut ops = Vec::new();
        body_ops(&j, &strengths(&[(WAIST, 1.0)]), &mut ops);
        assert_eq!(ops.len(), 2);
        // left flank disc pulls right (+x), right flank pulls left (-x)
        let (l, r) = (ops[0], ops[1]);
        assert!(l.cx < 0.5 && r.cx > 0.5);
        assert!(l.dx > 0.0 && r.dx < 0.0);
        assert_eq!(l.dy, 0.0, "waist pull is horizontal only");
    }

    #[test]
    fn field_identity_outside_subject_mask() {
        // one strong translate op over the torso; mask = person column
        let ops = vec![Op::translate(0.5, 0.5, 0.30, 0.05, 0.0)];
        let (iw, ih) = (64usize, 64usize);
        let inp = vec![0.5f32; iw * ih * 4];
        let mut out = vec![0.0f32; iw * ih * 4];
        // subject mask: left half person, right half background
        let mut subj = vec![0.0f32; iw * ih];
        for y in 0..ih {
            for x in 0..iw / 2 {
                subj[y * iw + x] = 1.0;
            }
        }
        reshape_process(&inp, &mut out, iw, ih, 0, 0, iw, ih, &[], 0, 0.5, 0.5,
                        0.0, &ops, Some((&subj, iw, ih)));
        // background pixel (right half) must be verbatim
        let bg = 4 * (10 * iw + 56);
        assert_eq!(out[bg], inp[bg], "background pixel moved");
        // person pixel near the op center must have been displaced
        // (input uniform 0.5 -- displace via a patterned input instead)
        let mut inp2 = vec![0.0f32; iw * ih * 4];
        for i in 0..iw * ih {
            inp2[4 * i] = (i % 7) as f32 / 7.0;
        }
        let mut out2 = vec![0.0f32; iw * ih * 4];
        reshape_process(&inp2, &mut out2, iw, ih, 0, 0, iw, ih, &[], 0, 0.5, 0.5,
                        0.0, &ops, Some((&subj, iw, ih)));
        let person_px = 4 * (32 * iw + 20);
        assert_ne!(out2[person_px], inp2[person_px], "person pixel not warped");
        assert_eq!(out2[bg], inp2[bg], "background pixel moved (patterned)");
    }

    #[test]
    fn field_identity_when_all_off() {
        let (iw, ih) = (32usize, 32usize);
        let mut inp = vec![0.0f32; iw * ih * 4];
        for i in 0..iw * ih {
            for c in 0..4 {
                inp[4 * i + c] = (i + c) as f32 * 0.01;
            }
        }
        let mut out = vec![0.0f32; iw * ih * 4];
        reshape_process(&inp, &mut out, iw, ih, 0, 0, iw, ih, &[], 0, 0.5, 0.5,
                        0.0, &[], None);
        assert_eq!(inp, out);
    }

    #[test]
    fn c_abi_roundtrip() {
        let j = standing_pose();
        let s = strengths(&[(WAIST, 0.8), (BUST, 0.5)]);
        let mut packed = [0.0f32; MAX_OPS * 8];
        let n = dt_math_reshape_body_ops(j.as_ptr(), s.as_ptr(), packed.as_mut_ptr(),
                                         MAX_OPS as i32);
        assert_eq!(n, 3, "waist 2 + bust 1");
        // repack and process through the C ABI entry
        let (iw, ih) = (32usize, 32usize);
        let inp = vec![0.5f32; iw * ih * 4];
        let mut out = vec![0.0f32; iw * ih * 4];
        let mut subj = vec![1.0f32; iw * ih];
        dt_math_reshape_process(inp.as_ptr(), out.as_mut_ptr(), iw as i32, ih as i32,
                                0, 0, iw as i32, ih as i32,
                                std::ptr::null(), 0, 0.0, 0.0, 0.0,
                                packed.as_ptr(), n, subj.as_ptr(),
                                iw as i32, ih as i32);
        // any pixel is fine as long as it did not crash and wrote valid output
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
