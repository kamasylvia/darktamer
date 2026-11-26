// Box mean replicating the rust core's `box_mean_4ch` EXACTLY: the
// window shrinks at the borders and each pixel divides by the number of
// in-window hits (not a clamped-edge blur). The old chain used a Gaussian
// with a window of 3*sigma, a different filter whose covariance -- and
// hence `mag` -- could never match the CPU's, which is why the GPU leg
// classified every pixel as an edge and smoothed nothing (#24).
kernel void skinsmooth_box_h(read_only image2d_t in, write_only image2d_t out,
                             const int radius, const int width, const int height)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= width || y >= height) return;
  const int lo = max(0, x - radius);
  const int hi = min(width - 1, x + radius);
  float4 acc = (float4)(0.0f);
  for(int xx = lo; xx <= hi; xx++)
    acc += read_imagef(in, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE, (int2)(xx, y));
  write_imagef(out, (int2)(x, y), acc / (float)(hi - lo + 1));
}

kernel void skinsmooth_box_v(read_only image2d_t in, write_only image2d_t out,
                             const int radius, const int width, const int height)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= width || y >= height) return;
  const int lo = max(0, y - radius);
  const int hi = min(height - 1, y + radius);
  float4 acc = (float4)(0.0f);
  for(int yy = lo; yy <= hi; yy++)
    acc += read_imagef(in, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE, (int2)(x, yy));
  write_imagef(out, (int2)(x, y), acc / (float)(hi - lo + 1));
}

/*
    This file is part of darktable,

    darktable is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    darktable is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with darktable.  If not, see <http://www.gnu.org/licenses/>.
*/

// frequency-separation skin smoothing: separable blur for the low band,
// then one fused pass for high/blemish-repair/mix. the blemish pass runs
// a small window per pixel (R=4) over the magnitude map computed in
// registers from the freshly blurred low band.

kernel void skinsmooth_blur_h(read_only image2d_t in, write_only image2d_t out,
                              constant float *m, const int wdh,
                              const int width, const int height,
                              const int blocksize, local float *lo)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  const int lb = get_local_size(0);
  const int lx = get_local_id(0);
  const int begin = (x / lb) * lb - wdh;

  int l = lx + wdh;
  // the four channels are loaded into the shared window once; every
  // channel is then accumulated from that window and written as ONE
  // float4 -- the original loop wrote a scalar broadcast over the whole
  // pixel from inside the channel loop, so RGB were overwritten by the
  // alpha result and the vertical pass only ever blurred alpha
  for(int j = l; j < lb + 2 * wdh; j += lb)
  {
    const int xx = clamp(begin + j, 0, width - 1);
    const float4 v = read_imagef(in, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE,
                                 (int2)(xx, y));
    // the whole pipeline runs in log2 space (proportional contrast):
    // scene-linear skin high band is ~0.001 and invisible. the h pass
    // converts once, everything downstream stays log
    lo[j * 4 + 0] = log2(max(v.x, 1e-6f));
    lo[j * 4 + 1] = log2(max(v.y, 1e-6f));
    lo[j * 4 + 2] = log2(max(v.z, 1e-6f));
    lo[j * 4 + 3] = v.w;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if(x < width && y < height)
  {
    float4 acc = (float4)(0.0f);
    for(int k = 0; k < 2 * wdh + 1; k++)
    {
      const float4 w = (float4)(m[k]);
      acc += w * (float4)(lo[(lx + k) * 4 + 0], lo[(lx + k) * 4 + 1],
                          lo[(lx + k) * 4 + 2], lo[(lx + k) * 4 + 3]);
    }
    write_imagef(out, (int2)(x, y), acc);
  }
}

kernel void skinsmooth_blur_v(read_only image2d_t in, write_only image2d_t out,
                              constant float *m, const int wdh,
                              const int width, const int height,
                              const int blocksize, local float *lo)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  const int lb = get_local_size(1);
  const int ly = get_local_id(1);
  const int begin = (y / lb) * lb - wdh;

  int l = ly + wdh;
  // same fix as the horizontal pass: load the window once, accumulate
  // all four channels, write one float4
  for(int j = l; j < lb + 2 * wdh; j += lb)
  {
    const int yy = clamp(begin + j, 0, height - 1);
    const float4 v = read_imagef(in, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE,
                                 (int2)(x, yy));
    lo[j * 4 + 0] = v.x;
    lo[j * 4 + 1] = v.y;
    lo[j * 4 + 2] = v.z;
    lo[j * 4 + 3] = v.w;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if(x < width && y < height)
  {
    float4 acc = (float4)(0.0f);
    for(int k = 0; k < 2 * wdh + 1; k++)
    {
      const float4 w = (float4)(m[k]);
      acc += w * (float4)(lo[(ly + k) * 4 + 0], lo[(ly + k) * 4 + 1],
                          lo[(ly + k) * 4 + 2], lo[(ly + k) * 4 + 3]);
    }
    write_imagef(out, (int2)(x, y), acc);
  }
}

// guided-filter statistics: (logRGB, Y) into one image, Y*Y into the
// other -- three separable blur chains then give meanI/meanY/meanYY and
// the mix kernel combines them into the edge-aware low band
kernel void skinsmooth_prep(read_only image2d_t in, write_only image2d_t logimg,
                            write_only image2d_t yimg, write_only image2d_t chromaimg)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  float4 v = read_imagef(in, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE, (int2)(x, y));
  float4 lg = (float4)(log2(max(v.x, 1e-6f)), log2(max(v.y, 1e-6f)),
                       log2(max(v.z, 1e-6f)), 0.0f);
  const float yy = 0.22f * lg.x + 0.61f * lg.y + 0.17f * lg.z;
  lg.w = yy;
  write_imagef(logimg, (int2)(x, y), lg);
  write_imagef(yimg, (int2)(x, y), (float4)(yy * yy));
  // chroma = log(RGB) - Y: the component that carries redness and
  // uneven tone; averaged over a wider radius it evens those out
  float4 ch = lg - (float4)(yy);
  ch.w = 0.0f;
  write_imagef(chromaimg, (int2)(x, y), ch);
}

static inline float atten_window(const float mag, const float t, const float w)
{
  const float lo = t * (1.0f - w);
  const float hi = t * (1.0f + w);
  if(mag <= lo) return 1.0f;
  if(mag >= hi) return 0.0f;
  return 0.5f * (1.0f + cospi((mag - lo) / (hi - lo)));
}

static inline float soft_band(const float x, const float lo, const float hi)
{
  if(x <= lo) return 1.0f;
  if(x >= hi) return 0.0f;
  return 0.5f * (1.0f + cospi((x - lo) / (hi - lo)));
}

// traditional skin-tone gate from working-space RGB: rg-chromaticity
// ellipse around the skin cluster times a distance-from-grey saturation
// gate. 1 = skin-like, 0 = elsewhere. The ellipse only excludes wild
// hues; the saturation ramp completes by 0.03 because measured
// working-space skin sits at sat 0.02-0.04 -- the earlier 0.02-0.06
// ramp rejected half the face. Deep saturated red stays out via the
// saturation gate alone: an added Cr channel band overlapped real skin
// chroma and silenced the module. The Vision mask does the actual
// domain work (hair, fabric, background), so this gate only needs to
// be permissive. Must stay in sync with the Rust core (math-skinsmooth
// skin_factor) and the C fallback (_skin_factor).
static inline float skin_factor(const float r, const float g, const float b)
{
  const float s = r + g + b + 1e-9f;
  const float cr = r / s;
  const float cb = b / s;
  const float sat = native_sqrt((cr - 0.3333333f) * (cr - 0.3333333f)
                                + (cb - 0.3333333f) * (cb - 0.3333333f));
  const float dr = (cr - 0.44f) / 0.13f;
  const float db = (cb - 0.32f) / 0.10f;
  const float d = native_sqrt(dr * dr + db * db);
  // two jobs only: wild hues and deeply saturated red -- see the Rust
  // core for the measured rationale
  return soft_band(d, 1.2f, 2.0f) * soft_band(sat, 0.15f, 0.25f);
}

// bilinear sample of the exclusion mask (global float buffer, 1 = protect,
// full-frame normalized mapping exactly like the CPU/Rust sampler)
static inline float excl_sample(global const float *excl, const int emw, const int emh,
                                const float nx, const float ny)
{
  if(emw <= 1 || emh <= 1) return 0.0f;
  const float fx = nx * (emw - 1);
  const float fy = ny * (emh - 1);
  const int x0 = (int)fx;
  const int y0 = (int)fy;
  const int x1 = min(emw - 1, x0 + 1);
  const int y1 = min(emh - 1, y0 + 1);
  const float tx = fx - x0;
  const float ty = fy - y0;
  const float a = excl[y0 * emw + x0];
  const float b = excl[y0 * emw + x1];
  const float c = excl[y1 * emw + x0];
  const float d = excl[y1 * emw + x1];
  return a + (b - a) * tx + (c - a) * ty + (a - b - c + d) * tx * ty;
}

// the guided low band for one pixel (same formula as the mix body)
static inline float4 guided_low(read_only image2d_t in, read_only image2d_t meaniy,
                                read_only image2d_t meanyy, const int px, const int py,
                                const float edge_eps)
{
  float4 v = read_imagef(in, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE, (int2)(px, py));
  float4 li = (float4)(log2(max(v.x, 1e-6f)), log2(max(v.y, 1e-6f)),
                       log2(max(v.z, 1e-6f)), v.w);
  float4 mi = read_imagef(meaniy, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE, (int2)(px, py));
  float4 myy = read_imagef(meanyy, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE, (int2)(px, py));
  const float mean_y = mi.w;
  const float cov = fmax(myy.x - mean_y * mean_y, 0.0f);
  // shadow noise floor: ISO/read noise inflates the log-domain
  // covariance in dark skin and the guided filter then keeps the noise
  // as if it were an edge (the "only lit skin smooths" report) --
  // subtract the same coarse shot/read prior as the rust core
  const float y_lin = clamp(exp2(mean_y), 0.0f, 1.0f);
  const float noise_floor = 0.02f + 0.25f * (1.0f - y_lin) * (1.0f - y_lin);
  const float cov_sig = fmax(cov - noise_floor, 0.0f);
  const float ga = cov_sig / (cov_sig + edge_eps);
  float4 lo = ga * li + (mi - ga * (float4)(mean_y));
  lo.w = v.w;
  return lo;
}

kernel void skinsmooth_mix(read_only image2d_t in, read_only image2d_t meaniy,
                           read_only image2d_t meanyy, read_only image2d_t chromabig,
                           global const float *excl, global const float *boostbuf,
                           write_only image2d_t out,
                           const int iw, const int ih,
                           const int ox, const int oy,
                           const int width, const int height,
                           const float strength, const float t, const float w,
                           const float blemish, const float skingate,
                           const float protect, const float gscale,
                           const int emw, const int emh, const int R,
                           const float edge_eps, const float texture,
                           const float gm_ref,
                           const int roi_x, const int roi_y,
                           const int full_w, const int full_h)
{
  // the global ids cover the roi_out rectangle; the source pixel lives
  // at (x+ox, y+oy) inside the input roi (tiling overlap included)
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= width || y >= height) return;
  const int sx = x + ox;
  const int sy = y + oy;

  const size_t k = (size_t)sy * iw + sx;
  float4 i = read_imagef(in, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE, (int2)(sx, sy));
  // guided-filter low band: a = covY/(covY+eps) from the blurred Y
  // statistics, low = a*log(in) + meanI - a*meanY (chroma carried by
  // the per-channel meanI, edge-adaptivity by the scalar a)
  float4 li = (float4)(log2(max(i.x, 1e-6f)), log2(max(i.y, 1e-6f)),
                       log2(max(i.z, 1e-6f)), i.w);
  float4 mi = read_imagef(meaniy, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE, (int2)(sx, sy));
  float4 myy = read_imagef(meanyy, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE, (int2)(sx, sy));
  const float mean_y = mi.w;
  const float cov = fmax(myy.x - mean_y * mean_y, 0.0f);
  // shadow noise floor, same as the rust core / guided_low helper
  const float y_lin = clamp(exp2(mean_y), 0.0f, 1.0f);
  const float noise_floor = 0.02f + 0.25f * (1.0f - y_lin) * (1.0f - y_lin);
  const float cov_sig = fmax(cov - noise_floor, 0.0f);
  const float ga = cov_sig / (cov_sig + edge_eps);
  float4 lo = ga * li + (mi - ga * (float4)(mean_y));
  // low-band chroma replacement: blend the wide-radius chroma mean
  // (evens out redness/uneven tone) with the guided small-radius one
  // (follows lips/brow edges) by the same edge factor
  float4 cbig = read_imagef(chromabig, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE, (int2)(sx, sy));
  float4 chroma_guided = lo - (float4)(mean_y);
  float4 chroma_final = cbig + (chroma_guided - cbig) * ga;
  lo = (float4)(mean_y) + chroma_final;
  lo.w = i.w;
  float4 hi = li - lo;

  const float mag = fmax(fabs(hi.x), fmax(fabs(hi.y), fabs(hi.z)));
  float hmask = 1.0f;
  const float exclv = excl ? excl_sample(excl, emw, emh, ((float)(roi_x + sx) + 0.5f) / full_w,
                                         ((float)(roi_y + sy) + 0.5f) / full_h)
                           : 0.0f;
  // boost bands (under-eye / nasolabial, Ali's inverted mask2): the
  // attenuation runs STRONGER there -- infraorbital texture is what
  // users call "tired eyes" and the detail threshold keeps it otherwise
  const float boostv = (boostbuf && emw > 1 && emh > 1) ? excl_sample(boostbuf, emw, emh,
                                              ((float)(roi_x + sx) + 0.5f) / full_w,
                                              ((float)(roi_y + sy) + 0.5f) / full_h)
                                : 0.0f;


  // blemish detection: isolated large-amplitude spike over a locally
  // smooth area. window is Chebyshev 2R+1 excluding self.
  if(blemish > 0.0f && mag > t)
  {
    float sum = 0.0f, mx = 0.0f;
    int n = 0;
    const int y0 = max(0, sy - R), y1 = min(ih - 1, sy + R);
    const int x0 = max(0, sx - R), x1 = min(iw - 1, sx + R);
    for(int yy = y0; yy <= y1; yy++)
      for(int xx = x0; xx <= x1; xx++)
      {
        if(xx == sx && yy == sy) continue;
        float4 ni = read_imagef(in, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE, (int2)(xx, yy));
        float4 nmi = read_imagef(meaniy, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE, (int2)(xx, yy));
        float4 nmyy = read_imagef(meanyy, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE, (int2)(xx, yy));
        float4 nli = (float4)(log2(max(ni.x, 1e-6f)), log2(max(ni.y, 1e-6f)),
                              log2(max(ni.z, 1e-6f)), ni.w);
        const float nmy = nmi.w;
        const float ncov = fmax(nmyy.x - nmy * nmy, 0.0f);
        const float ny_lin = clamp(exp2(nmy), 0.0f, 1.0f);
        const float nfloor = 0.02f + 0.25f * (1.0f - ny_lin) * (1.0f - ny_lin);
        const float ncov_sig = fmax(ncov - nfloor, 0.0f);
        const float na = ncov_sig / (ncov_sig + edge_eps);
        float4 nlo = na * nli + (nmi - na * (float4)(nmy));
        float4 nh = nli - nlo;
        const float m2 = fmax(fabs(nh.x), fmax(fabs(nh.y), fabs(nh.z)));
        sum += m2; n++;
        if(m2 > mx) mx = m2;
      }
    if(n >= 8)
    {
      const float mean = sum / (float)n;
      const float contrast = mag / (mean + 1e-6f);
      const float isolation = mag / (mx + 1e-6f);
      const float gate = t * (0.5f + blemish);
      if(contrast >= 2.0f && isolation >= 0.7f && mag >= gate)
      {
        // skin-toned low-band context only: a catchlight sits on the
        // neutral iris/sclera and must survive; a pimple sits on skin.
        // face/person exclusion wins over the repair: bright dots on
        // tulle or velvet fold highlights are exactly the isolated
        // spikes this fires on, and they must not be median-filled.
        // chroma ratios are linear: undo the log before the gate
        const float skin_allow = 1.0f
                                 - skingate * (1.0f - skin_factor(exp2(lo.x), exp2(lo.y),
                                                                 exp2(lo.z)));
        if(skin_allow >= 0.5f && protect * exclv < 0.5f) hmask = 0.0f;
      }
    }
  }

  // chroma ratios are linear-space quantities: undo the log before the
  // gate (same as the rust core / the blemish gate above)
  const float allow = 1.0f - skingate * (1.0f - skin_factor(exp2(i.x), exp2(i.y), exp2(i.z)));
  // structure gate (same constants as the Rust core / C fallback):
  // coherent structures -- hair, fabric weave, fur, object edges -- keep
  // their high band; only low-gradient skin texture smooths
  // the low band is per-pixel now; the gradient samples the guided low
  // at the four neighbors (same formula, neighbor stats)
  float4 ln1 = guided_low(in, meaniy, meanyy, sx + 1, sy, edge_eps);
  float4 ln2 = guided_low(in, meaniy, meanyy, sx - 1, sy, edge_eps);
  float4 ln3 = guided_low(in, meaniy, meanyy, sx, sy + 1, edge_eps);
  float4 ln4 = guided_low(in, meaniy, meanyy, sx, sy - 1, edge_eps);
  const float gxr = 0.22f * ln1.x + 0.61f * ln1.y + 0.17f * ln1.z;
  const float gxl = 0.22f * ln2.x + 0.61f * ln2.y + 0.17f * ln2.z;
  const float gyr = 0.22f * ln3.x + 0.61f * ln3.y + 0.17f * ln3.z;
  const float gyl = 0.22f * ln4.x + 0.61f * ln4.y + 0.17f * ln4.z;
  const float gmag = sqrt((gxr - gxl) * (gxr - gxl) + (gyr - gyl) * (gyr - gyl));
  const float gsc = clamp(gscale, 0.02f, 1.5f);
  // relative to the frame's own gradient scale: an absolute band cannot
  // serve a 32 px preview and a 24 MP render (their medians differ ~50x)
  const float struct_allow = gm_ref > 1e-6f
      ? soft_band(gmag, 2.0f * gm_ref, 5.0f * gm_ref)
      : 1.0f;
  const float keep = strength * atten_window(mag, t, w) * hmask * allow
                     * struct_allow * (1.0f - protect * exclv)
                     * (1.0f - 0.6f * boostv);
  // texture restore: skin-gated fraction of the attenuated band back
  const float att = (1.0f - keep) + texture * 0.01f * keep * allow;
  // the mix ran in log2 space: back to linear before writing.
  // protected pixels write the INPUT back verbatim: the low-band
  // chroma replacement is a global transform and would otherwise bleed
  // face chroma into protected fabric across the border
  float4 sm = (float4)(exp2(lo.x + hi.x * att),
                       exp2(lo.y + hi.y * att),
                       exp2(lo.z + hi.z * att), i.w);
  const float pv = protect * exclv;
  float4 o = pv * i + (1.0f - pv) * sm;
  o.w = i.w;

  write_imagef(out, (int2)(x, y), o);
}
