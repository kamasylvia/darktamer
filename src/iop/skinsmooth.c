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

/* SKINSMOOTH -- frequency-separation skin smoothing with automatic
 * blemish repair.
 *
 * The math is the classic frequency-separation technique:
 *
 *   low  = blur(I, sigma(radius))
 *   high = I - low                       (per channel)
 *   mag  = max(|high_R|, |high_G|, |high_B|)   (shared window factor:
 *                                              per-channel windows would
 *                                              shift hue)
 *   g(mag) = raised-cosine soft window centered on the detail threshold:
 *            mag <= t*(1-w) -> 1 (attenuate), mag >= t*(1+w) -> 0 (keep)
 *   out  = low + high * (1 - strength * g)
 *
 * so low-amplitude high frequencies (blemishes, noise) are attenuated
 * while pores, hair and contours (large amplitude) pass through -- the
 * anti-plastic key.
 *
 * On top of the attenuation, isolated LARGE-amplitude high-frequency
 * blobs (pimples, spots: attenuating them would only soften them) are
 * detected and repaired outright: at such pixels the high band is
 * replaced by a local median of the surrounding high band, i.e. the
 * blemish is filled from the surrounding skin. Detection uses the
 * magnitude relative to the neighborhood maximum, plus a blob-size cap
 * so hair strands and contours are never touched.
 *
 * The module works in whatever RGB space the pipe feeds it (it is a
 * pure amplitude-domain filter); scene- and display-referred both work,
 * the threshold t is linear-rec2020-normalized by the pipe scale.
 * Spatial limiting rides darktable's standard blending masks.
 */

#include <gtk/gtk.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#include "bauhaus/bauhaus.h"
#include "common/box_filters.h"
#include "common/colorspaces.h"
#include "common/imagebuf.h"
#include "common/math.h"
#include "common/opencl.h"
#include "control/control.h"
#include "develop/develop.h"
#include "develop/imageop_gui.h"
#include "dtgtk/expander.h"
#include "dtgtk/paint.h"
#include "develop/imageop.h"
#include "develop/imageop_gui.h"
#include "develop/tiling.h"
#include "gui/accelerators.h"
#include "gui/gtk.h"
#include "iop/iop_api.h"
#include "common/vision_bridge.h"

DT_MODULE_INTROSPECTION(6, dt_iop_skinsmooth_params_t)

#define MAX_RADIUS 100
// median window radius for blemish repair (odd, in full-res px)
#define MEDIAN_RADIUS 4

typedef struct dt_iop_skinsmooth_params_t
{
  float radius;          // $MIN: 1.0 $MAX: 30.0 $DEFAULT: 6.0 $DESCRIPTION: "radius"
  float strength;        // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 60.0 $DESCRIPTION: "strength"
  float detail;          // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 70.0 $DESCRIPTION: "detail preserve"
  float blemish;         // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 40.0 $DESCRIPTION: "blemish repair"
  float skingate;        // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 100.0 $DESCRIPTION: "skin tone gate"
  float protect;         // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "face feature protect"
  float edge;            // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "edge preserve"
  float texture;         // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "texture restore"
  float spot;            // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "spot removal"
  // Blemish repair skips what is far darker than the skin, because a mole or
  // a tattoo is not a pimple (that test comes from lumen-raw's portrait
  // panel). Some faces want the moles gone too, so it is a switch instead of
  // a hard rule.
  gboolean moles;        // $DEFAULT: FALSE $DESCRIPTION: "blemish repair also removes moles"
} dt_iop_skinsmooth_params_t;

typedef struct dt_iop_skinsmooth_gui_data_t
{
  GtkWidget *radius, *strength, *detail, *blemish, *spot, *skingate, *protect, *edge, *texture;
  GtkWidget *moles;
  GtkWidget *extra_expander;
  GtkWidget *extra_toggle;
} dt_iop_skinsmooth_gui_data_t;

typedef struct dt_iop_skinsmooth_data_t
{
  float radius;
  float strength;
  float detail;
  float blemish;
  float skingate;
  float protect;
  float edge_eps;    // guided-filter edge threshold (log2 luminance var)
  float texture;     // 0..100 skin-texture restore fraction
  float spot;        // 0..100 low-frequency spot repair fraction
  gboolean moles;    // let blemish repair claim lesions far darker than skin
  // lazily fetched face-feature exclusion mask (Vision bridge), cached
  // per pipe node for this image
  float *excl;
  int32_t excl_w, excl_h;
  float *boost;
  int32_t boost_w, boost_h;
  // the slider-independent half of excl: outside the face oval plus the
  // strand ring. applied whatever "face feature protect" says, so turning
  // that slider down cannot start smoothing walls, hair or fabric
  float *excl_hard;
  int32_t excl_imgid;
  // repair domain for the blemish/spot sliders (Vision bridge), same
  // cache discipline as the mask above but fetched independently: the
  // repair gate must hold even with protect at 0 (no excl raster then)
  float *domain;
  float *domain_ref;   // strict ring twin, same dims (NULL together)
  float *crep;         // compact repair protection, same dims (NULL together)
  int32_t domain_w, domain_h;
  int32_t domain_imgid;
  // face diagonal in full-frame pixels at the pipe scale, cached per image
  // alongside the mask (drives the repair size bands in the Rust core)
  float fdiag;
  int32_t fdiag_imgid;
} dt_iop_skinsmooth_data_t;

typedef struct dt_iop_skinsmooth_global_data_t
{
  int kernel_skinsmooth_blur_h;
  int kernel_skinsmooth_blur_v;
  int kernel_skinsmooth_prep;
  int kernel_skinsmooth_mix;
  int kernel_skinsmooth_box_h;
  int kernel_skinsmooth_box_v;
} dt_iop_skinsmooth_global_data_t;

const char *name()
{
  return _("skinsmooth");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description(self, _("frequency-separation skin smoothing"
                                        " with automatic blemish repair"),
                                _("corrective"),
                                _("linear or non-linear, RGB, scene-referred"),
                                _("frequential, RGB"),
                                _("special, RGB, scene-referred"));
}

int flags()
{
  // WRITE_RASTER: this module already builds the skin domain every time it
  // runs, so it can publish it as a raster mask for any other module instead
  // of that being a second module with its own copy of the same geometry
  // (a standalone skinmask iop was tried and removed: it duplicated the
  // landmark work, could not be verified without the GUI-only advertise path,
  // and crashed on open). Scoping an exposure edit to "raster mask:
  // skinsmooth" now selects exactly the pixels this module considers skin.
  return IOP_FLAGS_INCLUDE_IN_STYLES | IOP_FLAGS_SUPPORTS_BLENDING
         | IOP_FLAGS_ALLOW_TILING | IOP_FLAGS_WRITE_RASTER;
}

int default_group()
{
  return IOP_GROUP_CORRECT | IOP_GROUP_EFFECTS;
}

int default_colorspace(dt_iop_module_t *self,
                       dt_dev_pixelpipe_t *pipe,
                       dt_dev_pixelpipe_iop_t *piece)
{
  return IOP_CS_RGB;
}

int legacy_params(dt_iop_module_t *self, const void *const old_params, const int old_version,
                  void **new_params, int32_t *new_size, int *new_version)
{
  // field-by-field migration: the old sizeof-minus-N memcpy trick
  // silently assumes the struct still has the OLD version's layout, and
  // every new slider turns that into an over-read of the stored blob.
  // v1 = 4 floats, v2 = +skingate, v3 = +protect, v4 = +edge +texture,
  // v5 = +spot, v6 = +moles
  if(old_version == 5)
  {
    // v5 is exactly v6 minus the trailing gboolean
    dt_iop_skinsmooth_params_t *p = calloc(1, sizeof(dt_iop_skinsmooth_params_t));
    memcpy(p, old_params, sizeof(dt_iop_skinsmooth_params_t) - sizeof(gboolean));
    p->moles = FALSE;
    *new_params = p;
    *new_size = sizeof(dt_iop_skinsmooth_params_t);
    *new_version = 6;
    return 0;
  }
  if(old_version >= 1 && old_version <= 4)
  {
    const float *o = (const float *)old_params;
    dt_iop_skinsmooth_params_t *p = calloc(1, sizeof(dt_iop_skinsmooth_params_t));
    p->radius = o[0];
    p->strength = o[1];
    p->detail = o[2];
    p->blemish = o[3];
    p->skingate = old_version >= 2 ? o[4] : 100.0f;
    p->protect = old_version >= 3 ? o[5] : 100.0f;
    if(old_version >= 4)
    {
      p->edge = o[6];
      p->texture = o[7];
    }
    else
    {
      p->edge = 50.0f;
      p->texture = 0.0f;
    }
    p->spot = 0.0f;
    p->moles = FALSE;
    *new_params = p;
    *new_size = sizeof(dt_iop_skinsmooth_params_t);
    *new_version = 6;
    return 0;
  }
  return 1;
}

void tiling_callback(dt_iop_module_t *self, dt_dev_pixelpipe_iop_t *piece,
                     const dt_iop_roi_t *roi_in, const dt_iop_roi_t *roi_out,
                     dt_develop_tiling_t *tiling)
{
  dt_iop_skinsmooth_data_t *d = piece->data;

  const int rad = (int)ceilf(d->radius * roi_in->scale / piece->iscale);

  // OVERLAP must cover the LARGEST neighbourhood any pass reads, not just
  // the guided blur. This module reaches much further than `rad`:
  //   - wide chroma box: rad*3
  //   - blemish repair ring: up to med_r*6 (30 px at the default radius)
  //   - repair background: masked box mean up to +-200 px, then the
  //     coherence windows up to +-80 and the weight blur up to +-27, a
  //     chained 307 px of validity shrink. the declared 288 below does
  //     not cover the last 19 px of that chain; it holds anyway because
  //     every repair decision in the strip is saturated (band interiors,
  //     full ramps -- the tile harness in math-skinsmooth pins the seam
  //     below 1e-3 with both sliders firing on the seam fixtures).
  // With overlap = wdh (~20) the repair passes read past the tile buffer
  // and the result showed seams at tile boundaries, worst in preview where
  // tiles are smallest -- that is the "tearing while zooming" report.
  const int gscale_t = MAX(1, (int)ceilf(roi_in->scale / piece->iscale));
  const int det_rad = MAX(2, (int)roundf(24.0f * (float)gscale_t));
  const int spot_reach = MAX(8, det_rad * 4) * 3;   // 288 at unit scale
  const int blemish_reach = MAX(24, (1 + (2 * rad) / 3) * 6);
  const int wdh = MAX(MAX(rad * 3, spot_reach), blemish_reach);

  tiling->factor = 2.5f;               // in + out + low + high
  tiling->factor_cl = 3.5f;            // in + out + tmp(low) + hi
  tiling->maxbuf = 1.0f;
  tiling->overhead = 0;
  tiling->overlap = wdh;
  tiling->align = 1;
}

// -- shared parameter math -------------------------------------------------

// -- shared parameter math -------------------------------------------------

// box-mean iterations -> equivalent gaussian sigma (highpass.c:108 cite)
static float _radius_sigma(const float radius_px)
{
  const int rad = MAX(1, (int)ceilf(radius_px));
  return sqrtf((rad * (rad + 1) * BOX_ITERATIONS + 2) / 3.0f);
}

// the raised-cosine attenuation window; t = detail threshold,
// w = fixed transition half-width ratio (soft window, no hard cut)
static inline float _atten_window(const float mag, const float t, const float w)
{
  const float lo = t * (1.0f - w);
  const float hi = t * (1.0f + w);
  if(mag <= lo) return 1.0f;
  if(mag >= hi) return 0.0f;
  return 0.5f * (1.0f + cosf((float)M_PI_F * (mag - lo) / (hi - lo)));
}

// -- CPU path ---------------------------------------------------------------

#ifndef HAVE_MATH_CORE

// soft falling band (1 below lo, 0 above hi, raised-cosine between) and
// its rising twin -- the same shape as _atten_window, used by the gate
static inline float _soft_band(const float x, const float lo, const float hi)
{
  if(x <= lo) return 1.0f;
  if(x >= hi) return 0.0f;
  return 0.5f * (1.0f + cosf((float)M_PI_F * (x - lo) / (hi - lo)));
}

static inline float _soft_rise(const float x, const float lo, const float hi)
{
  return 1.0f - _soft_band(x, lo, hi);
}

// traditional skin-tone gate from working-space RGB: rg-chromaticity
// ellipse around the skin cluster times a distance-from-grey saturation
// gate. 1 = skin-like, 0 = elsewhere. The ellipse only excludes wild
// hues and the saturation ramp completes by 0.03 (measured working-space
// skin sits at sat 0.02-0.04 -- the earlier ramps rejected half the
// face); deep saturated red stays out via the saturation gate alone.
// The Vision mask does the actual domain work. Chroma ratios keep hue
// roughly stable across the linear/display working spaces the module can
// run in. Must stay in sync with the Rust core (rust/math-core
// skin_factor) and the skinsmooth_mix kernel.
static inline float _skin_factor(const float r, const float g, const float b)
{
  const float s = r + g + b + 1e-9f;
  const float cr = r / s;
  const float cb = b / s;
  const float sat = sqrtf((cr - 1.0f / 3.0f) * (cr - 1.0f / 3.0f)
                          + (cb - 1.0f / 3.0f) * (cb - 1.0f / 3.0f));
  const float dr = (cr - 0.44f) / 0.13f;
  const float db = (cb - 0.32f) / 0.10f;
  const float d = sqrtf(dr * dr + db * db);
  // two jobs only: wild hues and deeply saturated red -- see the Rust
  // core for the measured rationale (shadow-skin allow was 0.29-0.51)
  return _soft_band(d, 1.2f, 2.0f) * _soft_band(sat, 0.15f, 0.25f);
}

// bilinear sample of the (bottom-left normalized) exclusion mask
static inline float _excl_sample(const float *const restrict excl, const int emw,
                                 const int emh, const float nx, const float ny)
{
  if(!excl || emw <= 1 || emh <= 1) return 0.0f;
  // the mask is raster top-left: sample rows directly
  const float fx = nx * (emw - 1);
  const float fy = ny * (emh - 1);
  const int x0 = (int)fx, y0 = (int)fy;
  const int x1 = MIN(emw - 1, x0 + 1), y1 = MIN(emh - 1, y0 + 1);
  const float tx = fx - x0, ty = fy - y0;
  const float a = excl[(size_t)y0 * emw + x0], b = excl[(size_t)y0 * emw + x1];
  const float c = excl[(size_t)y1 * emw + x0], dd = excl[(size_t)y1 * emw + x1];
  return a + (b - a) * tx + (c - a) * ty + (a - b - c + dd) * tx * ty;
}

// per-pixel mix: attenuation + isolated-blob repair. in/high/low are
// full 4ch float buffers (alpha passthrough), hmask is the repair mask
// produced by the blob pass (0 = repair here, 1 = keep); skingate mixes
// the per-pixel gate into the attenuation budget (0 = whole frame, 1 =
// skin-like chroma only); excl/protect multiply the attenuation budget
// down inside the Vision face-feature exclusion zones
static void _skin_mix(const float *const restrict in,
                      const float *const restrict low,
                      const float *const restrict high,
                      const float *const restrict hmask,
                      float *const restrict out,
                      const size_t npixels,
                      const int iw,
                      const int ih,
                      const int ox,
                      const int oy,
                      const int width,
                      const int height,
                      const float strength,
                      const float t,
                      const float w,
                      const float skingate,
                      const float protect,
                      const float texture,
                      const float *const restrict excl,
                      const int excl_w,
                      const int excl_h,
                      const float *const restrict boost,
                      const float gscale)
{
  const float beta = texture / 100.0f;
  // iterate the OUTPUT rectangle; the source pixel sits at (ox+x, oy+y)
  // inside the input roi (which carries the tiling overlap margin)
  DT_OMP_FOR()
  for(int py = 0; py < height; py++)
  {
    const int sy = py + oy;
    for(int px = 0; px < width; px++)
    {
    const int sx = px + ox;
    const size_t k = (size_t)sy * iw + sx;
    const size_t ko = (size_t)py * width + px;
    const float *i = in + 4 * k;
    const float *lo = low + 4 * k;
    const float *hi = high + 4 * k;
    const float mag = MAX(MAX(fabsf(hi[0]), fabsf(hi[1])), fabsf(hi[2]));
    const float g = _atten_window(mag, t, w);
    const float allow = 1.0f - skingate * (1.0f - _skin_factor(i[0], i[1], i[2]));
    // structure gate (same constants as the Rust core / mix kernel):
    // coherent structures -- hair, fabric weave, fur, object edges --
    // keep their high band; only low-gradient skin texture smooths
    const int xr = sx < iw - 1 ? sx + 1 : sx, xl = sx > 0 ? sx - 1 : sx;
    const int yr = sy < ih - 1 ? sy + 1 : sy, yl = sy > 0 ? sy - 1 : sy;
    const float lxr = 0.22f * low[4 * ((size_t)sy * iw + xr) + 0]
                      + 0.61f * low[4 * ((size_t)sy * iw + xr) + 1]
                      + 0.17f * low[4 * ((size_t)sy * iw + xr) + 2];
    const float lxl = 0.22f * low[4 * ((size_t)sy * iw + xl) + 0]
                      + 0.61f * low[4 * ((size_t)sy * iw + xl) + 1]
                      + 0.17f * low[4 * ((size_t)sy * iw + xl) + 2];
    const float lyr = 0.22f * low[4 * ((size_t)yr * iw + sx) + 0]
                      + 0.61f * low[4 * ((size_t)yr * iw + sx) + 1]
                      + 0.17f * low[4 * ((size_t)yr * iw + sx) + 2];
    const float lyl = 0.22f * low[4 * ((size_t)yl * iw + sx) + 0]
                      + 0.61f * low[4 * ((size_t)yl * iw + sx) + 1]
                      + 0.17f * low[4 * ((size_t)yl * iw + sx) + 2];
    const float gmag = sqrtf((lxr - lxl) * (lxr - lxl) + (lyr - lyl) * (lyr - lyl));
    const float struct_allow = _soft_band(gmag, 0.3f * gscale, 1.0f * gscale);
    const float exclv = excl ? _excl_sample(excl, excl_w, excl_h,
                                           ((float)sx + 0.5f) / iw,
                                           ((float)sy + 0.5f) / ih)
                             : 0.0f;
    const float boostv = boost ? _excl_sample(boost, excl_w, excl_h,
                                              ((float)sx + 0.5f) / iw,
                                              ((float)sy + 0.5f) / ih)
                               : 0.0f;
    const float keep = strength * g * hmask[k] * allow * struct_allow
                       * (1.0f - protect * exclv) * (1.0f - 0.6f * boostv);
    // texture restore: skin-gated fraction of the attenuated band back
    const float att = (1.0f - keep) + beta * keep * allow;
    // protected pixels write the INPUT back verbatim: the low-band
    // chroma replacement is a global transform and would otherwise
    // bleed face chroma into protected fabric across the border
    const float pv = protect * exclv;
    float *o = out + 4 * ko;
    for(int c = 0; c < 3; c++)
    {
      // low/high are log2: the mix runs there, convert back to linear
      const float smoothed = exp2f(lo[c] + hi[c] * att);
      o[c] = pv * i[c] + (1.0f - pv) * smoothed;
    }
    o[3] = i[3];
    }
  }
}

// detect isolated large-amplitude high-frequency blobs (pimples, spots)
// and mark them for repair; small scattered noise and connected structures
// (hair, contours) are left alone. mark = 1.0 keeps the high band,
// 0.0 replaces it with the local median of the high magnitude neighbors.
// The repair only fires on skin-toned low-band context: a catchlight sits
// on the neutral iris, a pimple on skin -- without this the eye highlights
// get median-filled away (skingate 0 keeps the old behavior).
static void _blemish_detect(float *const restrict high,
                            const float *const restrict low,
                            float *const restrict hmask,
                            const int width, const int height,
                            const float t,
                            const float blemish,
                            const float skingate,
                            const int R,
                            const float *const restrict excl,
                            const int excl_w, const int excl_h,
                            const float protect)
{
  if(blemish <= 0.0f)
  {
    for(size_t k = 0; k < (size_t)width * height; k++) hmask[k] = 1.0f;
    return;
  }

  const size_t npixels = (size_t)width * height;

  // magnitude map
  float *const mag = malloc(npixels * sizeof(float));
  for(size_t k = 0; k < npixels; k++)
  {
    const float *hi = high + 4 * k;
    mag[k] = MAX(MAX(fabsf(hi[0]), fabsf(hi[1])), fabsf(hi[2]));
  }

  DT_OMP_FOR()
  for(int y = 0; y < height; y++)
  {
    for(int x = 0; x < width; x++)
    {
      const size_t k = (size_t)y * width + x;
      const float m = mag[k];
      hmask[k] = 1.0f;
      // candidate blemish: above the keep threshold (the attenuation
      // window would not touch it) and strong in absolute terms
      if(m <= t * 1.0f) continue;

      // neighborhood stats (Chebyshev window 2R+1), excluding self
      float sum = 0.0f, sum2 = 0.0f, mx = 0.0f;
      int n = 0;
      const int y0 = MAX(0, y - R), y1 = MIN(height - 1, y + R);
      const int x0 = MAX(0, x - R), x1 = MIN(width - 1, x + R);
      for(int yy = y0; yy <= y1; yy++)
        for(int xx = x0; xx <= x1; xx++)
        {
          if(xx == x && yy == y) continue;
          const float v = mag[(size_t)yy * width + xx];
          sum += v; sum2 += v * v; n++;
          if(v > mx) mx = v;
        }
      if(n < 8) continue;
      const float mean = sum / n;
      const float var = sum2 / n - mean * mean;
      // isolated spike: self >> local mean AND local max (no equally
      // strong neighbor), over a locally smooth area (low variance)
      const float contrast = m / (mean + 1e-6f);
      const float isolation = m / (mx + 1e-6f);
      if(contrast < 2.0f || isolation < 0.7f || var > m * m) continue;

      // gated by the user's blemish strength (magnitude threshold ramps
      // with blemish: 0 -> never, 100 -> always above the soft floor)
      const float gate = t * (0.5f + blemish);
      if(m < gate) continue;

      // skin-toned context only (catchlights on the neutral iris/sclera
      // must survive; a pimple sits on skin)
      if(skingate > 0.0f)
      {
        // low is log2: chroma ratios need linear values
        const float skin_allow = 1.0f - skingate * (1.0f - _skin_factor(exp2f(low[4 * k]), exp2f(low[4 * k + 1]), exp2f(low[4 * k + 2])));
        if(skin_allow < 0.5f) continue;
      }

      // face/person exclusion wins over the repair: a bright dot on tulle
      // or a velvet fold highlight is exactly the kind of isolated spike
      // the detector fires on, and user testing refuses to median-fill it
      if(excl && protect * _excl_sample(excl, excl_w, excl_h,
                                        (x + 0.5f) / width, (y + 0.5f) / height) >= 0.5f)
        continue;

      hmask[k] = 0.0f;
    }
  }
  free(mag);

  // repair: replace the high band at marked spots with a local median of
  // the (unmarked) high band, per channel -- fills the blemish from the
  // surrounding skin
  const int R2 = R;
  float *const tmp = malloc(npixels * 4 * sizeof(float));
  memcpy(tmp, high, npixels * 4 * sizeof(float));
  DT_OMP_FOR()
  for(int y = 0; y < height; y++)
    for(int x = 0; x < width; x++)
    {
      const size_t k = (size_t)y * width + x;
      if(hmask[k] > 0.5f) continue;
      float med[3] = { 0.0f, 0.0f, 0.0f };
      for(int c = 0; c < 3; c++)
      {
        float vals[9 * 9];   // (2*MEDIAN_RADIUS+1)^2, MEDIAN_RADIUS = 4
        int n = 0;
        const int y0 = MAX(0, y - R2), y1 = MIN(height - 1, y + R2);
        const int x0 = MAX(0, x - R2), x1 = MIN(width - 1, x + R2);
        for(int yy = y0; yy <= y1; yy++)
          for(int xx = x0; xx <= x1; xx++)
          {
            const size_t kk = (size_t)yy * width + xx;
            if(hmask[kk] > 0.5f)   // only unblemished neighbors
              vals[n++] = tmp[4 * kk + c];
          }
        if(n > 0)
        {
          // small-n insertion sort + pick middle
          for(int a = 1; a < n; a++)
          {
            const float v = vals[a];
            int b = a - 1;
            while(b >= 0 && vals[b] > v) { vals[b + 1] = vals[b]; b--; }
            vals[b + 1] = v;
          }
          med[c] = vals[n / 2];
        }
      }
      high[4 * k + 0] = med[0];
      high[4 * k + 1] = med[1];
      high[4 * k + 2] = med[2];
    }
  free(tmp);
}

#endif // HAVE_MATH_CORE (CPU helpers)

#ifdef HAVE_MATH_CORE
// Rust math core (rust/math-core): the whole CPU pipeline lives there;
// declared here without a header -- the symbol comes from the staticlib
// linked into lib_darktable.
void dt_math_skinsmooth_process(const float *in, float *out, int iw, int ih,
                                int ox, int oy, int width, int height,
                                float radius, float strength, float detail,
                                float blemish, float skingate, float protect,
                                const float *excl, int excl_w, int excl_h,
                                const float *excl_hard,
                                const float *boost,
                                const float *domain, int domain_w, int domain_h,
                                const float *domain_ref,
                                const float *crep, int crep_w, int crep_h,
                                float gscale, float edge_eps, float texture, float spot,
                                float face_diag, int roi_x, int roi_y, int full_w, int full_h, int moles);
#endif

// face diagonal in full-frame pixels at the pipe scale: the repair size
// bands in the Rust core are fractions of this. falls back to the image
// long side when Vision found no face (or is unavailable), so both
// sliders still partition sizes on faceless images
static float _face_diag_px(dt_dev_pixelpipe_iop_t *piece, const int32_t imgid)
{
  float diag = 0.0f;
  float *pts = NULL;
  int32_t n = 0;
  float cx = 0.0f, cy = 0.0f;
  if(dt_vision_get_face_contour(imgid, &pts, &n, &cx, &cy) == DT_VISION_OK && pts && n >= 3)
  {
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    for(int32_t i = 0; i < n; i++)
    {
      x0 = MIN(x0, pts[2 * i]);
      x1 = MAX(x1, pts[2 * i]);
      y0 = MIN(y0, pts[2 * i + 1]);
      y1 = MAX(y1, pts[2 * i + 1]);
    }
    const float pw = (float)MAX(1, piece->pipe->processed_width);
    const float ph = (float)MAX(1, piece->pipe->processed_height);
    diag = sqrtf((x1 - x0) * pw * (x1 - x0) * pw + (y1 - y0) * ph * (y1 - y0) * ph);
  }
  g_free(pts);
  if(!(diag > 0.0f))
    diag = (float)MAX(piece->pipe->processed_width, piece->pipe->processed_height);
  return MAX(diag, 1.0f);
}

void process(dt_iop_module_t *self,
             dt_dev_pixelpipe_iop_t *piece,
             const void *const ivoid,
             void *const ovoid,
             const dt_iop_roi_t *const roi_in,
             const dt_iop_roi_t *const roi_out)
{
  if(!dt_iop_have_required_input_format(4, self, piece->colors,
                                        ivoid, ovoid, roi_in, roi_out))
    return;
  dt_iop_skinsmooth_data_t *d = piece->data;
  const float *const in = (float *)ivoid;
  float *out = (float *)ovoid;

  // the input roi includes the tiling overlap margin; the result is
  // written for the roi_out rectangle at its offset inside the input
  const int iw = roi_in->width;
  const int ih = roi_in->height;
  const int ox = roi_out->x - roi_in->x;
  const int oy = roi_out->y - roi_in->y;
  const int width = roi_out->width;
  const int height = roi_out->height;

  // the structure-gate thresholds scale with the pipe like the detail
  // threshold, so the darkroom preview gates match the export gate
  const float gscale = roi_in->scale / piece->iscale;

  // face-feature protection: fetch once per image per pipe node
  float *excl = NULL;
  int32_t ew = 0, eh = 0;
  const int32_t imgid = piece->pipe->image.id;
  // face scale for the repair size bands, cached per image next to the mask
  if(d->fdiag_imgid != imgid)
  {
    d->fdiag = _face_diag_px(piece, imgid);
    d->fdiag_imgid = imgid;
  }
  // fetch the masks whenever the module can act at all: the geometric half
  // (excl_hard) does not depend on the protect slider, so gating the fetch
  // on protect > 0 left it NULL at protect 0 and the smoothing ran with no
  // face boundary whatsoever
  // the mask is needed whenever the module smooths, when the protect slider is
  // up, AND when another module asked for the raster -- the published domain
  // comes from the same fetch, so gating it on the sliders alone left the
  // raster empty for a consumer while this module sat at strength 0
  const gboolean wants_raster = dt_iop_is_raster_mask_used(self, BLEND_RASTER_ID);
  if(d->strength > 0.0f || d->protect > 0.0f || wants_raster)
  {
    if(d->excl_imgid != imgid)
    {
      free(d->excl);
      d->excl = NULL;
      free(d->excl_hard);
      d->excl_hard = NULL;
      d->excl_w = d->excl_h = 0;
      free(d->boost);
      d->boost = NULL;
      d->boost_w = d->boost_h = 0;
      // unsupported/error -> NULL mask, remembered for this image
      dt_vision_get_exclusion_mask(imgid, &d->excl, &d->excl_w, &d->excl_h,
                                   &d->boost, &d->boost_w, &d->boost_h,
                                   &d->excl_hard);
      d->excl_imgid = imgid;
    }
    // the slider scales only the landmark half; excl_hard (outside the
    // face + strand ring) is passed separately and always applies
    if(d->excl)
    {
      excl = d->excl;
      ew = d->excl_w;
      eh = d->excl_h;
    }
  }
  // repair domain: fetched whenever either repair slider is live,
  // independent of the protect switch above
  float *domain = NULL, *domain_ref = NULL, *crep = NULL;
  int32_t dw = 0, dh = 0;
  if(d->blemish > 0.0f || d->spot > 0.0f)
  {
    if(d->domain_imgid != imgid)
    {
      free(d->domain);
      free(d->domain_ref);
      free(d->crep);
      d->domain = d->domain_ref = d->crep = NULL;
      d->domain_w = d->domain_h = 0;
      // unsupported/error -> NULL domains, remembered for this image
      int32_t rw = 0, rh = 0, cw = 0, ch = 0;
      dt_vision_get_repair_domain(imgid, &d->domain, &d->domain_w, &d->domain_h,
                                  &d->domain_ref, &rw, &rh, &d->crep, &cw, &ch);
      d->domain_imgid = imgid;
    }
    domain = d->domain;
    domain_ref = d->domain_ref;
    crep = d->crep;
    dw = d->domain_w;
    dh = d->domain_h;
  }

#ifdef HAVE_MATH_CORE
  // The exclusion mask is sampled in normalized image coordinates, and the
  // sample position is `roi_in->x + sx` -- that is, in the SCALED coordinate
  // space of the current ROI, not in full-frame pixels. Dividing it by the
  // full frame size therefore collapsed every sample into the top-left corner
  // of the mask, which is background, so protect read 1.0 everywhere and the
  // module did nothing. Measured on the darkroom preview: iw=667 with
  // gscale=0.105, i.e. the frame occupies 6376*0.105 = 669 scaled px, while
  // the divisor was 6376 -- a sample at sx=334 normalised to 0.05 instead of
  // 0.5. At 100% gscale is 1.0 and the two coincide, which is why one zoom
  // worked and the other did not.
  //
  // The mask is sampled at `roi_in->x + sx`, in the SCALED coordinate space of
  // this roi, so the divisor has to be the whole image in that same space.
  //
  // No single pipeline field carries that. Measured on two preview pipes of
  // the same frame: processed_width gave 861 while the tile was 861 against a
  // 6376x9568 frame; pipe->iwidth gave 178x122 against iw 861 (pre-rotation
  // width vs post-rotation roi); buf_in gave 6376x9568 in one pipe and
  // 861x1293 in the other. What holds in both is buf_in's own scale: buf_in
  // is the full image at buf_in->scale, so dividing by that scale returns to
  // unscaled pixels, and multiplying by roi_in->scale lands in the roi's
  // space. Checked against the log: 6376*(0.10472/1.0)=668 ~ iw 667, and
  // 861*(0.13518/0.13518)=861 = iw.
  const float bscale = (piece->buf_in.scale > 0.0f) ? piece->buf_in.scale : 1.0f;
  const float rscale = (roi_in->scale > 0.0f) ? roi_in->scale : 1.0f;
  const float to_roi = rscale / bscale;
  const int full_w = MAX(roi_in->width, (int)lrintf((float)piece->buf_in.width * to_roi));
  const int full_h = MAX(roi_in->height, (int)lrintf((float)piece->buf_in.height * to_roi));
  dt_math_skinsmooth_process(in, out, iw, ih, ox, oy, width, height,
                             d->radius * gscale, d->strength, d->detail,
                             d->blemish, d->skingate, d->protect, excl, ew, eh,
                             d->excl_hard, d->boost, domain, dw, dh, domain_ref, crep, dw, dh,
                             gscale, d->edge_eps, d->texture, d->spot,
                             d->fdiag, roi_in->x, roi_in->y,
                             full_w, full_h, d->moles);

  // publish the skin domain as a raster mask for other modules. The domain is
  // 1 - excl_hard, i.e. the face oval minus the strand ring and everything
  // BiSeNet calls not-skin -- the same set this module smooths, so a
  // downstream "raster mask: skinsmooth" means what it says. Only built when
  // some module actually asked for it: dt_iop_is_raster_mask_used() consults
  // the users table the pixelpipe fills before this run.
  if(dt_iop_is_raster_mask_used(self, BLEND_RASTER_ID) && d->excl_hard
     && d->excl_w > 1 && d->excl_h > 1)
  {
    float *const rmask = dt_iop_image_alloc(width, height, 1);
    if(rmask)
    {
      const int rw = d->excl_w, rh = d->excl_h;
      for(int y = 0; y < height; y++)
        for(int x = 0; x < width; x++)
        {
          // same mapping the exclusion sampler uses: roi offset in the roi's
          // scaled space, normalized against the frame as this roi sees it
          const float nx = ((float)(roi_in->x + x) + 0.5f) / (float)full_w;
          const float ny = ((float)(roi_in->y + y) + 0.5f) / (float)full_h;
          const float fx = CLAMPF(nx, 0.0f, 1.0f) * (rw - 1);
          const float fy = CLAMPF(ny, 0.0f, 1.0f) * (rh - 1);
          const int x0 = (int)fx, y0 = (int)fy;
          const int x1 = MIN(rw - 1, x0 + 1), y1 = MIN(rh - 1, y0 + 1);
          const float tx = fx - x0, ty = fy - y0;
          const float a = d->excl_hard[(size_t)y0 * rw + x0];
          const float b = d->excl_hard[(size_t)y0 * rw + x1];
          const float c = d->excl_hard[(size_t)y1 * rw + x0];
          const float e = d->excl_hard[(size_t)y1 * rw + x1];
          const float prot = a + (b - a) * tx + (c - a) * ty + (a - b - c + e) * tx * ty;
          rmask[(size_t)y * width + x] = 1.0f - CLAMPF(prot, 0.0f, 1.0f);
        }
      dt_iop_piece_set_raster(piece, rmask, roi_in, roi_out);
    }
  }
  else
    dt_iop_piece_clear_raster(piece, NULL);
#else
  const size_t npixels = (size_t)iw * ih;

  const int rad = MAX(1, (int)ceilf(d->radius * gscale));
  const int Rmed = MAX(2, (int)roundf(4.0f * rad / 6.0f));

  float *const low = malloc(npixels * 4 * sizeof(float));
  float *const high = malloc(npixels * 4 * sizeof(float));
  float *const hmask = malloc(npixels * sizeof(float));
  float *const stat1 = malloc(npixels * 4 * sizeof(float));
  float *const stat2 = malloc(npixels * 4 * sizeof(float));
  float *const chroma = malloc(npixels * 4 * sizeof(float));

  // work in log2 space (proportional contrast): scene-linear skin high
  // band is ~0.001 and smoothing it away is invisible. the color gates
  // still need linear ratios -- _skin_mix receives `in` unchanged and
  // converts the mixed result back with exp2 itself
  DT_OMP_FOR()
  for(size_t k = 0; k < npixels * 4; k++)
  {
    const float lg = log2f(MAX(in[k], 1e-6f));
    high[k] = lg; // temporary: log2(in) lives here until high is built
  }
  DT_OMP_FOR()
  for(size_t k = 0; k < npixels; k++)
  {
    const float y = 0.22f * high[4 * k] + 0.61f * high[4 * k + 1]
                    + 0.17f * high[4 * k + 2];
    low[4 * k + 3] = high[4 * k + 3];
    for(int c = 0; c < 3; c++)
    {
      low[4 * k + c] = high[4 * k + c];
      stat1[4 * k + c] = y;
      stat2[4 * k + c] = y * y;
      chroma[4 * k + c] = high[4 * k + c] - y;
    }
    chroma[4 * k + 3] = 0.0f;
  }
  dt_box_mean(low, ih, iw, 4, rad, 1);
  dt_box_mean(stat1, ih, iw, 4, rad, 1);
  dt_box_mean(stat2, ih, iw, 4, rad, 1);
  dt_box_mean(chroma, ih, iw, 4, rad * 3, 1);
  // guided combine: low currently holds meanI, high still holds log(in)
  DT_OMP_FOR()
  for(size_t k = 0; k < npixels; k++)
  {
    const float mean_y = stat1[4 * k];
    const float cov = MAX(0.0f, stat2[4 * k] - mean_y * mean_y);
    const float a = cov / (cov + d->edge_eps);
    const float y_here = 0.22f * high[4 * k] + 0.61f * high[4 * k + 1]
                         + 0.17f * high[4 * k + 2];
    for(int c = 0; c < 3; c++)
    {
      const float mean_ic = low[4 * k + c];
      const float b = mean_ic - a * mean_y;
      const float lg = high[4 * k + c];
      const float low_guided = a * lg + b;
      const float chroma_guided = low_guided - mean_y;
      const float chroma_final = chroma[4 * k + c]
                                 + (chroma_guided - chroma[4 * k + c]) * a;
      low[4 * k + c] = mean_y + chroma_final;
      high[4 * k + c] = lg - low[4 * k + c];
    }
  }

  // detail threshold: parameter 0..100 maps onto the high-band amplitude
  // range; the pipe scale keeps it resolution-independent
  // measured high-band magnitude on a real photo is 0.5-1.5 over skin
  const float t = (1.60f + (d->detail / 100.0f) * 0.35f) * gscale;
  const float w = 0.25f;
  const float strength = d->strength / 100.0f;

  _blemish_detect(high, low, hmask, iw, ih, t, d->blemish / 100.0f,
                  d->skingate / 100.0f, Rmed, excl, ew, eh, d->protect / 100.0f);

  _skin_mix(in, low, high, hmask, out, npixels, iw, ih, ox, oy, width, height,
            strength, t, w, d->skingate / 100.0f, d->protect / 100.0f,
            d->texture, excl, ew, eh, d->boost, gscale);

  free(hmask);
  free(chroma);
  free(stat2);
  free(stat1);
  free(high);
  free(low);
#endif
}

// -- OpenCL path -------------------------------------------------------------

#ifdef HAVE_OPENCL
static gint _cmp_float_asc(gconstpointer a, gconstpointer b, gpointer user_data)
{
  (void)user_data;
  const float fa = *(const float *)a, fb = *(const float *)b;
  return (fa > fb) - (fa < fb);
}

int process_cl(dt_iop_module_t *self, dt_dev_pixelpipe_iop_t *piece, cl_mem dev_in, cl_mem dev_out,
               const dt_iop_roi_t *const roi_in, const dt_iop_roi_t *const roi_out)
{
  dt_iop_skinsmooth_data_t *d = piece->data;
  dt_iop_skinsmooth_global_data_t *gd = self->global_data;

  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  cl_mem dev_low = NULL;
  cl_mem dev_high = NULL;
  cl_mem dev_log = NULL;
  cl_mem dev_log2 = NULL;
  cl_mem dev_chroma = NULL;
  cl_mem dev_m = NULL;
  cl_mem dev_vtmp = NULL;
  cl_mem dev_excl = NULL;
  cl_mem dev_boost = NULL;

  const int devid = piece->pipe->devid;
  // the input image covers the roi including the tiling overlap; the
  // mix writes the roi_out rectangle at its offset inside it
  const int iw = roi_in->width;
  const int ih = roi_in->height;
  const int ox = roi_out->x - roi_in->x;
  const int oy = roi_out->y - roi_in->y;
  const int width = roi_out->width;
  const int height = roi_out->height;
  const float gscale = roi_in->scale / piece->iscale;

  const int rad = MAX(1, (int)ceilf(d->radius * gscale));
  const float sigma = _radius_sigma(rad);

  // gaussian kernel weights (separable, matches the box-mean approximation
  // closely enough for the OpenCL leg at the same sigma)
  const int wdh = ceilf(3.0f * sigma);
  const int wd = 2 * wdh + 1;
  const size_t mat_size = (size_t)wd * sizeof(float);
  float *mat = malloc(mat_size);
  float *m = mat + wdh;
  float weight = 0.0f;
  for(int l = -wdh; l <= wdh; l++) weight += m[l] = expf(-(l * l) / (2.f * sigma * sigma));
  for(int l = -wdh; l <= wdh; l++) m[l] /= weight;

  // the CPU leg averages the wide chroma band with ONE box mean at 3x
  // the smoothing radius; three blur passes at 1x are NOT equivalent
  // (different sigma), which showed up as a 20/255 CPU-vs-CL drift over
  // 7% of the frame. build a second weight table at the wide radius so
  // both legs compute the same wide mean.
  const int rad_big = MAX(1, (int)ceilf(d->radius * 3.0f * gscale));
  const float sigma_big = _radius_sigma(rad_big);
  const int wdh_big = (int)ceilf(3.0f * sigma_big);
  const int wd_big = 2 * wdh_big + 1;
  const size_t mat_size_big = (size_t)wd_big * sizeof(float);
  float *mat_big = malloc(mat_size_big);
  if(mat_big != NULL)
  {
    float *mb = mat_big + wdh_big;
    float sum = 0.0f;
    for(int l = -wdh_big; l <= wdh_big; l++)
      sum += mb[l] = expf(-(l * l) / (2.f * sigma_big * sigma_big));
    for(int l = -wdh_big; l <= wdh_big; l++) mb[l] /= sum;
  }

  // measured high-band magnitude on a real photo is 0.5-1.5 over skin
  const float t = (1.60f + (d->detail / 100.0f) * 0.35f) * gscale;
  const float w = 0.25f;
  const float strength = d->strength / 100.0f;
  const float blemish = d->blemish / 100.0f;
  const float skingate = d->skingate / 100.0f;
  const float protect = d->protect / 100.0f;
  const float edge_eps = d->edge_eps;
  const float texture = d->texture;
  const int R = MAX(2, (int)roundf(4.0f * rad / 6.0f));

  // face-feature exclusion: same lazy cache as the CPU path
  float *excl = NULL;
  int32_t ew = 0, eh = 0;
  if(d->protect > 0.0f)
  {
    const int32_t imgid = piece->pipe->image.id;
    if(d->excl_imgid != imgid)
    {
      free(d->excl);
      d->excl = NULL;
      free(d->excl_hard);
      d->excl_hard = NULL;
      d->excl_w = d->excl_h = 0;
      free(d->boost);
      d->boost = NULL;
      d->boost_w = d->boost_h = 0;
      dt_vision_get_exclusion_mask(imgid, &d->excl, &d->excl_w, &d->excl_h,
                                   &d->boost, &d->boost_w, &d->boost_h,
                                   &d->excl_hard);
      d->excl_imgid = imgid;
    }
    if(d->excl)
    {
      excl = d->excl;
      ew = d->excl_w;
      eh = d->excl_h;
    }
  }
  if(excl)
  {
    dev_excl = dt_opencl_copy_host_to_device_constant(devid, (size_t)ew * eh * sizeof(float), excl);
    if(dev_excl == NULL)
    {
      // no device room for the exclusion mask: degrade to no protection
      excl = NULL;
      ew = eh = 0;
    }
  }
  float *boost = NULL;
  int32_t bw = 0, bh = 0;
  if(d->boost && d->excl)
  {
    boost = d->boost;
    bw = d->boost_w;
    bh = d->boost_h;
    dev_boost = dt_opencl_copy_host_to_device_constant(devid, (size_t)bw * bh * sizeof(float), boost);
    if(dev_boost == NULL)
    {
      // no device room: degrade to no boost
      boost = NULL;
      bw = bh = 0;
    }
  }

  dev_low = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
  if(dev_low == NULL) goto error;
  dev_high = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
  if(dev_high == NULL) goto error;
  dev_log = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
  if(dev_log == NULL) goto error;
  dev_log2 = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
  if(dev_log2 == NULL) goto error;
  dev_chroma = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
  if(dev_chroma == NULL) goto error;
  // vertical-pass scratch: an in-place read/write of the same image is
  // undefined across work-groups (neighbouring blocks may read rows the
  // current one has already overwritten)
  dev_vtmp = dt_opencl_alloc_device(devid, iw, ih, sizeof(float) * 4);
  if(dev_vtmp == NULL) goto error;
  dev_m = dt_opencl_copy_host_to_device_constant(devid, mat_size, mat);
  if(dev_m == NULL) goto error;

  // guided-filter statistics, over the full input roi so the tile
  // borders get a correct low band from the overlap margin:
  // prep writes (logRGB, Y) into dev_log and Y*Y into dev_log2; three
  // separable blur chains then give meanI (dev_low.rgb), meanY
  // (dev_low.w) and meanY*meanY (dev_high.r) -- the mix kernel combines
  // them into a = cov/(cov+eps) and low = a*log(in) + meanI - a*meanY
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_skinsmooth_prep,
    iw, ih,
    CLARG(dev_in), CLARG(dev_log), CLARG(dev_log2), CLARG(dev_chroma));
  if(err != CL_SUCCESS) goto error;

  // Guided statistics with the SAME box mean the rust core runs: `rad`
  // for meanI / meanY / meanYY and 3*rad for the wide chroma. The old
  // Gaussian chain was a different filter, its covariance never matched
  // the CPU, `mag` came out 2-7x too large and `atten_window` classified
  // every pixel as an edge -- the GPU leg smoothed nothing (#24).
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_skinsmooth_box_h, iw, ih,
    CLARG(dev_log), CLARG(dev_vtmp), CLARG(rad), CLARG(iw), CLARG(ih));
  if(err != CL_SUCCESS) goto error;
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_skinsmooth_box_v, iw, ih,
    CLARG(dev_vtmp), CLARG(dev_low), CLARG(rad), CLARG(iw), CLARG(ih));
  if(err != CL_SUCCESS) goto error;

  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_skinsmooth_box_h, iw, ih,
    CLARG(dev_log2), CLARG(dev_vtmp), CLARG(rad), CLARG(iw), CLARG(ih));
  if(err != CL_SUCCESS) goto error;
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_skinsmooth_box_v, iw, ih,
    CLARG(dev_vtmp), CLARG(dev_high), CLARG(rad), CLARG(iw), CLARG(ih));
  if(err != CL_SUCCESS) goto error;

  {
    const int rad_big_c = MAX(1, (int)ceilf((float)rad * 3.0f));
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_skinsmooth_box_h, iw, ih,
      CLARG(dev_chroma), CLARG(dev_vtmp), CLARG(rad_big_c), CLARG(iw), CLARG(ih));
    if(err != CL_SUCCESS) goto error;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_skinsmooth_box_v, iw, ih,
      CLARG(dev_vtmp), CLARG(dev_chroma), CLARG(rad_big_c), CLARG(iw), CLARG(ih));
    if(err != CL_SUCCESS) goto error;
  }

  // frame-level gradient scale for the structure gate. It must be measured
  // on the SAME band the rust core measures it on -- the box-blurred low
  // band, not the raw prepared log image. Reading dev_log (unsmoothed) gave
  // a reference far above the CPU's, so soft_band(gmag, 2*gm_ref, 5*gm_ref)
  // stayed near 1 and the GPU leg smoothed 1.65x more than the CPU.
  float gm_ref = 1.0f * gscale;
  {
    float *host_log = malloc((size_t)iw * (size_t)ih * 4 * sizeof(float));
    if(host_log && dt_opencl_finish_sync_pipe(devid, piece->pipe->type) == CL_SUCCESS
       && dt_opencl_copy_image_to_host(devid, host_log, dev_low, iw, ih,
                                       sizeof(float) * 4) == CL_SUCCESS)
    {
      // MEDIAN, not mean: the rust core uses the median of the sampled
      // gradients, and a mean is dragged upward by the few strong edges
      // in a portrait (measured: the mean put the gate's operating point
      // far enough off to make the CL leg smooth 8.3/255 against the
      // CPU's 5.0).
      size_t cap = 0;
      for(int yy = 1; yy + 1 < ih; yy += 4)
        for(int xx = 2; xx + 2 < iw; xx += 4) cap++;
      if(cap > 0)
      {
        float *sample = malloc(cap * sizeof(float));
        if(sample)
        {
          size_t n = 0;
          for(int yy = 1; yy + 1 < ih; yy += 4)
            for(int xx = 2; xx + 2 < iw; xx += 4)
            {
              const float *c0 = host_log + 4 * ((size_t)yy * iw + xx - 1);
              const float *c1 = host_log + 4 * ((size_t)yy * iw + xx + 1);
              const float *r0 = host_log + 4 * ((size_t)(yy - 1) * iw + xx);
              const float *r1 = host_log + 4 * ((size_t)(yy + 1) * iw + xx);
              const double l0 = 0.22 * c0[0] + 0.61 * c0[1] + 0.17 * c0[2];
              const double l1 = 0.22 * c1[0] + 0.61 * c1[1] + 0.17 * c1[2];
              const double l2 = 0.22 * r0[0] + 0.61 * r0[1] + 0.17 * r0[2];
              const double l3 = 0.22 * r1[0] + 0.61 * r1[1] + 0.17 * r1[2];
              sample[n++] = (float)sqrt((l1 - l0) * (l1 - l0) + (l3 - l2) * (l3 - l2));
            }
          if(n)
          {
            g_qsort_with_data(sample, n, sizeof(float),
                              (GCompareDataFunc)_cmp_float_asc, NULL);
            gm_ref = sample[n / 2];
          }
          free(sample);
        }
      }
    }
    free(host_log);
  }


  // full-frame geometry for the exclusion/boost sampling: the masks cover
  // the whole frame while the kernel runs one tile, same convention as
  // the Rust core (tile-relative sampling stretched the mask into every
  // tile and protection landed in the wrong place per tile)
  const int mask_roi_x = roi_in->x;
  const int mask_roi_y = roi_in->y;
  const int mask_full_w = piece->pipe->processed_width;
  const int mask_full_h = piece->pipe->processed_height;

  // mix: hi = in - low computed in the kernel; the blurred band lives in
  // dev_high after the v pass; blemish detection and the mix are fused in
  // that one pass (the repair window is small, R=4). the kernel covers
  // the roi_out rectangle and samples the input at the offset inside it
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_skinsmooth_mix,
    width, height,
    CLARG(dev_in), CLARG(dev_low), CLARG(dev_high), CLARG(dev_chroma), CLARG(dev_excl), CLARG(dev_boost), CLARG(dev_out),
    CLARG(iw), CLARG(ih), CLARG(ox), CLARG(oy), CLARG(width), CLARG(height),
    CLARG(strength), CLARG(t), CLARG(w),
    CLARG(blemish), CLARG(skingate), CLARG(protect),
    CLARG(gscale), CLARG(ew), CLARG(eh), CLARG(R), CLARG(edge_eps), CLARG(texture),
    CLARG(gm_ref), CLARG(mask_roi_x), CLARG(mask_roi_y), CLARG(mask_full_w), CLARG(mask_full_h));
  if(err != CL_SUCCESS) goto error;

error:
  dt_opencl_release_mem_object(dev_vtmp);
  dt_opencl_release_mem_object(dev_boost);
  dt_opencl_release_mem_object(dev_excl);
  dt_opencl_release_mem_object(dev_m);
  dt_opencl_release_mem_object(dev_log2);
  dt_opencl_release_mem_object(dev_log);
  dt_opencl_release_mem_object(dev_chroma);
  dt_opencl_release_mem_object(dev_high);
  dt_opencl_release_mem_object(dev_low);
  free(mat_big);
  free(mat);
  return err;
}
#endif

void commit_params(dt_iop_module_t *self, dt_iop_params_t *p1, dt_dev_pixelpipe_t *pipe,
                   dt_dev_pixelpipe_iop_t *piece)
{
  dt_iop_skinsmooth_params_t *p = (dt_iop_skinsmooth_params_t *)p1;
  dt_iop_skinsmooth_data_t *d = piece->data;

  d->radius = p->radius;
  d->strength = p->strength;
  d->detail = p->detail;
  d->blemish = p->blemish;
  d->skingate = p->skingate;
  d->protect = p->protect;
  // the slider is a 0..100 percentage; the filter wants a log2-luminance
  // variance floor. a = cov/(cov+eps), so a SMALLER eps keeps more
  // edges: edge 0 -> 0.1 (smooth across boundaries), edge 100 -> 1e-4
  // (hold any covariance as structure). the mapping used to run the
  // other way, which is why the slider only did anything at the very
  // top of its range and the default 50 already sat at the inert end.
  // measured log2 covariance on a real photo: skin sits at 0.1-0.7,
  // hair and fabric edges at 1-3. eps is on that scale, so edge 0 ->
  // 1.0 (smooth through boundaries), default 50 -> 0.30 (a = 0.25-0.70
  // over skin, 0.91 at a hard edge), edge 100 -> 0.08 (hold everything).
  d->edge_eps = 1.0f * powf(0.08f, p->edge / 100.0f);
  d->texture = p->texture;
  d->spot = p->spot;
  d->moles = p->moles;

#ifdef HAVE_OPENCL
  // the CL leg is retired: its mix kernel reimplements the smoothing with
  // a different algorithm than the Rust core (amplitude repair vs the
  // cross-scale detector, per-tile gm_ref median vs the windowed gate),
  // so tiled and untiled renders disagree with each other and with the
  // CPU leg by up to 65 levels. it stays compiled but never runs until
  // #24 reinstates it behind the tiled == untiled == CPU equivalence bar
  piece->process_cl_ready = FALSE;
#endif
}

void init_pipe(dt_iop_module_t *self, dt_dev_pixelpipe_t *pipe, dt_dev_pixelpipe_iop_t *piece)
{
  piece->data = calloc(1, sizeof(dt_iop_skinsmooth_data_t));
}

void cleanup_pipe(dt_iop_module_t *self, dt_dev_pixelpipe_t *pipe, dt_dev_pixelpipe_iop_t *piece)
{
  dt_iop_skinsmooth_data_t *d = piece->data;
  free(d->excl);
  free(d->excl_hard);
  free(d->boost);
  free(d->domain);
  free(d->domain_ref);
  free(d->crep);
  free(piece->data);
  piece->data = NULL;
}

void init_global(dt_iop_module_so_t *self)
{
  const int program = 201; // skinsmooth.cl, from programs.conf (fork slot above upstream entries)
  dt_iop_skinsmooth_global_data_t *gd = malloc(sizeof(dt_iop_skinsmooth_global_data_t));
  self->data = gd;
  gd->kernel_skinsmooth_blur_h = dt_opencl_create_kernel(program, "skinsmooth_blur_h");
  gd->kernel_skinsmooth_blur_v = dt_opencl_create_kernel(program, "skinsmooth_blur_v");
  gd->kernel_skinsmooth_prep = dt_opencl_create_kernel(program, "skinsmooth_prep");
  gd->kernel_skinsmooth_mix = dt_opencl_create_kernel(program, "skinsmooth_mix");
  gd->kernel_skinsmooth_box_h = dt_opencl_create_kernel(program, "skinsmooth_box_h");
  gd->kernel_skinsmooth_box_v = dt_opencl_create_kernel(program, "skinsmooth_box_v");
}

void cleanup_global(dt_iop_module_so_t *self)
{
  dt_iop_skinsmooth_global_data_t *gd = self->data;
  dt_opencl_free_kernel(gd->kernel_skinsmooth_blur_h);
  dt_opencl_free_kernel(gd->kernel_skinsmooth_blur_v);
  dt_opencl_free_kernel(gd->kernel_skinsmooth_prep);
  dt_opencl_free_kernel(gd->kernel_skinsmooth_mix);
  dt_opencl_free_kernel(gd->kernel_skinsmooth_box_h);
  dt_opencl_free_kernel(gd->kernel_skinsmooth_box_v);
  free(self->data);
  self->data = NULL;
}

// the advanced-section arrow toggle drives the dtgtk expander (same
// wiring as filmic's destination/display section)
static void _advanced_toggle_changed(GtkDarktableToggleButton *widget, dt_iop_module_t *self)
{
  dt_iop_skinsmooth_gui_data_t *g = self->gui_data;
  const gboolean active = gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(g->extra_toggle));
  dtgtk_expander_set_expanded(DTGTK_EXPANDER(g->extra_expander), active);
  dtgtk_togglebutton_set_paint(DTGTK_TOGGLEBUTTON(g->extra_toggle), dtgtk_cairo_paint_solid_arrow,
                               (active ? CPF_DIRECTION_DOWN : CPF_DIRECTION_LEFT), NULL);
}

void gui_update(dt_iop_module_t *self)
{
  dt_iop_skinsmooth_gui_data_t *g = (dt_iop_skinsmooth_gui_data_t *)self->gui_data;
  dt_iop_skinsmooth_params_t *p = (dt_iop_skinsmooth_params_t *)self->params;
  if(!g) return;
  // every control, not just the combo. dt_bauhaus_slider_from_params wires a
  // slider to self->params once, at gui_init; it does not re-read them. with
  // only the combo refreshed here, switching instances, undoing, or loading a
  // history entry left the sliders showing whatever the widget happened to
  // hold while the module processed with the stored params -- measured: the
  // panel read radius 30 / strength 100 / protect 100 on an image whose
  // history said 6 / 60 / 0, so dragging the sliders looked inert.
  if(g->radius)   dt_bauhaus_slider_set(g->radius, p->radius);
  if(g->strength) dt_bauhaus_slider_set(g->strength, p->strength);
  if(g->detail)   dt_bauhaus_slider_set(g->detail, p->detail);
  if(g->blemish)  dt_bauhaus_slider_set(g->blemish, p->blemish);
  if(g->spot)     dt_bauhaus_slider_set(g->spot, p->spot);
  if(g->skingate) dt_bauhaus_slider_set(g->skingate, p->skingate);
  if(g->protect)  dt_bauhaus_slider_set(g->protect, p->protect);
  if(g->edge)     dt_bauhaus_slider_set(g->edge, p->edge);
  if(g->texture)  dt_bauhaus_slider_set(g->texture, p->texture);
  if(g->moles)    dt_bauhaus_combobox_set(g->moles, p->moles ? 1 : 0);
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_skinsmooth_gui_data_t *g = IOP_GUI_ALLOC(skinsmooth);

  // self->widget is the module's container and nothing creates it for us:
  // dt_bauhaus_*_from_params adds every widget it builds with
  // dt_gui_box_add(self->widget, ...) (imageop_gui.c:139). leaving it NULL
  // made every one of those adds log "trying to add invalid widget to box"
  // and the whole panel ended up detached from the module -- which is why
  // the sliders could be dragged with the picture never changing.
  // dt_gui_vbox(NULL) would put a literal NULL into the widget list and log
  // "invalid widget"; the empty form expands to just the terminator.
  self->widget = dt_gui_vbox();

  g->radius = dt_bauhaus_slider_from_params(self, N_("radius"));
  gtk_widget_set_tooltip_text(g->radius, _("frequency-separation radius; larger smooths wider blemishes"));

  g->strength = dt_bauhaus_slider_from_params(self, N_("strength"));
  dt_bauhaus_slider_set_format(g->strength, "%");
  gtk_widget_set_tooltip_text(g->strength, _("how hard small-amplitude high frequencies are attenuated"));

  g->detail = dt_bauhaus_slider_from_params(self, N_("detail"));
  dt_bauhaus_slider_set_format(g->detail, "%");
  gtk_widget_set_tooltip_text(g->detail, _("amplitudes above this threshold (pores, hair, contours) are kept"));

  g->blemish = dt_bauhaus_slider_from_params(self, N_("blemish"));
  dt_bauhaus_slider_set_format(g->blemish, "%");
  gtk_widget_set_tooltip_text(g->blemish, _("detect isolated spots (pimples, marks) and fill them"
                                            " from the surrounding skin; 0 disables"));

  // blemish repair skips what is far darker than skin by default, because a
  // mole or a tattoo is not a pimple (the test comes from lumen-raw)
  g->moles = dt_bauhaus_combobox_from_params(self, N_("moles"));
  gtk_widget_set_tooltip_text(g->moles, _("also repair moles and other marks far darker than the "
                                          "skin; off by default, since a mole is not a blemish"));

  g->spot = dt_bauhaus_slider_from_params(self, N_("spot"));
  dt_bauhaus_slider_set_format(g->spot, "%");
  gtk_widget_set_tooltip_text(g->spot, _("remove compact pigment spots -- moles, birthmarks, "
                                         "stubborn marks -- that live in the low band, where the "
                                         "blemish repair cannot see them; the spot is pulled to the "
                                         "surrounding skin colour while the pore grain stays"));

  g->skingate = dt_bauhaus_slider_from_params(self, N_("skingate"));
  dt_bauhaus_slider_set_format(g->skingate, "%");
  gtk_widget_set_tooltip_text(g->skingate, _("restrict the smoothing to skin-like colors; "
                                             "100 leaves non-skin areas untouched, 0 smooths "
                                             "the whole frame"));

  g->protect = dt_bauhaus_slider_from_params(self, N_("protect"));
  dt_bauhaus_slider_set_format(g->protect, "%");
  gtk_widget_set_tooltip_text(g->protect, _("restrict the smoothing to the detected face: "
                                            "eyes, brows and lips stay untouched and everything "
                                            "outside the face (hands, body, clothes, hair) is "
                                            "left alone; images without a detected face fall "
                                            "back to the skin-tone gate"));

  g->edge = dt_bauhaus_slider_from_params(self, N_("edge"));
  dt_bauhaus_slider_set_format(g->edge, "%");
  gtk_widget_set_tooltip_text(g->edge, _("how strongly edges (lashes, brows, strands) stop the "
                                         "smoothing: the guided low band keeps them while "
                                         "lower values smooth across them"));

  g->texture = dt_bauhaus_slider_from_params(self, N_("texture"));
  dt_bauhaus_slider_set_format(g->texture, "%");
  gtk_widget_set_tooltip_text(g->texture, _("add part of the skin-gated high band back on top of "
                                            "the smoothing so strongly smoothed skin keeps its "
                                            "pore grain; 0 keeps the plain separation mix"));

  // the pixel-cake philosophy: three sliders up front, the calibration
  // knobs collapsed into a folded advanced section. the dtgtk expander
  // has no built-in click handling -- the arrow toggle in the header
  // drives it (same wiring as filmic's destination/display section)
  GtkWidget *advanced = dt_gui_vbox();
  const GtkWidget *advanced_widgets[] = { g->radius,     g->detail, g->skingate,
                                          g->protect,    g->edge };
  for(guint i = 0; i < G_N_ELEMENTS(advanced_widgets); i++)
  {
    GtkWidget *w = (GtkWidget *)advanced_widgets[i];
    g_object_ref(w);
    GtkContainer *parent = GTK_CONTAINER(gtk_widget_get_parent(w));
    gtk_container_remove(parent, w);
    gtk_container_add(GTK_CONTAINER(advanced), w);
    g_object_unref(w);
  }
  g->extra_toggle = dtgtk_togglebutton_new(dtgtk_cairo_paint_solid_arrow, CPF_DIRECTION_LEFT, NULL);
  g_signal_connect(G_OBJECT(g->extra_toggle), "toggled", G_CALLBACK(_advanced_toggle_changed), self);
  g->extra_expander = dtgtk_expander_new(
      dt_gui_hbox(dt_ui_section_label_new(C_("section", "advanced")), g->extra_toggle), advanced);
  dtgtk_expander_set_expanded(DTGTK_EXPANDER(g->extra_expander), FALSE);
  dt_gui_box_add(self->widget, g->extra_expander);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-tabs on; indent-mode cstyle;
// clang-format on
