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

// skin domain as a raster mask source (beauty roadmap, fork-only).
// the module itself is an identity pass; when a downstream module
// selects "raster mask: skinmask", the skin domain from the Vision
// bridge (per-face BiSeNet class maps: skin/nose/neck legal, hair,
// cloth, eyes, lips protected) is rasterized into a mask the pixelpipe
// hands to that module (imageop.h: dt_iop_piece_set_raster, resolved in
// pixelpipe_hb.c dt_dev_get_raster_mask -- the same path rasterfile
// uses). images without a detected face fall back to the subject mask
// intersected with a soft skin-chroma gate; without either the mask is
// empty and consumers stay inert.

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <gtk/gtk.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "bauhaus/bauhaus.h"
#include "common/interpolation.h"
#include "control/control.h"
#include "develop/develop.h"
#include "develop/imageop.h"
#include "develop/imageop_gui.h"
#include "gui/accelerators.h"
#include "gui/gtk.h"
#include "iop/iop_api.h"

DT_MODULE_INTROSPECTION(1, dt_iop_skinmask_params_t)

#include "common/vision_bridge.h"

typedef struct dt_iop_skinmask_params_t
{
  float feather;
  // $MIN: 0.0 $MAX: 10.0 $DEFAULT: 2.0 $DESCRIPTION: "feather (px)"
} dt_iop_skinmask_params_t;

typedef struct dt_iop_skinmask_gui_data_t
{
  GtkWidget *feather;
} dt_iop_skinmask_gui_data_t;

typedef struct dt_iop_skinmask_data_t
{
  float feather;
  // per-image Vision cache (setup from the pixelpipe thread, consumed
  // there too -- same pattern as skinsmooth's exclusion mask)
  int32_t imgid;
  float *domain;  // continuous 0..1 skin domain at analysis resolution
  int32_t dw, dh;
} dt_iop_skinmask_data_t;

const char *name()
{
  return _("skinmask");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description(self, _("skin domain as a raster mask source"),
                                _("technical"),
                                _("linear or non-linear, RGB"),
                                _("non-linear, RGB"),
                                _("special, RGB, scene-referred"));
}

int flags()
{
  // identity pass for the image data; the mask output is the point.
  // no ALLOW_TILING: the domain resamples from a fixed-resolution
  // cached raster, so tiles would each pay the full resample cost
  return IOP_FLAGS_INCLUDE_IN_STYLES | IOP_FLAGS_SUPPORTS_BLENDING;
}

int default_group()
{
  return IOP_GROUP_EFFECTS | IOP_GROUP_TECHNICAL;
}

int default_colorspace(dt_iop_module_t *self, dt_dev_pixelpipe_t *pipe,
                       dt_dev_pixelpipe_iop_t *piece)
{
  return IOP_CS_RGB;
}

int legacy_params(dt_iop_module_t *self, const void *const old_params, const int old_version,
                  void **new_params, int32_t *new_size, int *new_version)
{
  if(old_version == 1)
  {
    *new_params = malloc(sizeof(dt_iop_skinmask_params_t));
    memcpy(*new_params, old_params, sizeof(dt_iop_skinmask_params_t));
    *new_size = sizeof(dt_iop_skinmask_params_t);
    *new_version = 1;
    return 0;
  }
  return 1;
}

void init_pipe(dt_iop_module_t *self, dt_dev_pixelpipe_t *pipe, dt_dev_pixelpipe_iop_t *piece)
{
  piece->data = calloc(1, sizeof(dt_iop_skinmask_data_t));
}

void cleanup_pipe(dt_iop_module_t *self, dt_dev_pixelpipe_t *pipe,
                  dt_dev_pixelpipe_iop_t *piece)
{
  dt_iop_skinmask_data_t *d = piece->data;
  free(d->domain);
  free(piece->data);
  piece->data = NULL;
}

void commit_params(dt_iop_module_t *self, dt_iop_params_t *p1, dt_dev_pixelpipe_t *pipe,
                   dt_dev_pixelpipe_iop_t *piece)
{
  dt_iop_skinmask_params_t *p = (dt_iop_skinmask_params_t *)p1;
  dt_iop_skinmask_data_t *d = piece->data;
  d->feather = p->feather;
}

// build the continuous skin domain for this image: BiSeNet legal
// classes when the parser ran (face + neck), else subject-mask pixels
// that pass a skin-chroma gate. cached per imgid in piece data.
static void _refresh_domain(dt_iop_module_t *self, dt_dev_pixelpipe_iop_t *piece,
                            const float *const in, const dt_iop_roi_t *roi_in)
{
  dt_iop_skinmask_data_t *d = piece->data;
  const int32_t imgid = piece->pipe->image.id;
  if(d->imgid == imgid) return;

  free(d->domain);
  d->domain = NULL;
  d->dw = d->dh = 0;
  d->imgid = imgid;

  dt_vision_result_t *vr = NULL;
  if(dt_vision_analyze(imgid, &vr) != DT_VISION_OK || !vr) return;

  const int tw = 512, th = 512;  // domain raster resolution
  float *dom = calloc((size_t)tw * th, sizeof(float));
  if(!dom)
  {
    dt_vision_result_free(vr);
    return;
  }

  if(vr->skin_mask && vr->skin_w > 1 && vr->skin_h > 1)
  {
    // dt_vision_result_t.skin_mask is the PROTECT raster (1 = outside
    // the legal classes, see vision_bridge.c); invert to a domain
    for(int y = 0; y < th; y++)
      for(int x = 0; x < tw; x++)
      {
        const float fx = ((x + 0.5f) / tw) * (vr->skin_w - 1);
        const float fy = ((y + 0.5f) / th) * (vr->skin_h - 1);
        const int x0 = (int)fx, y0 = (int)fy;
        const int x1 = MIN(vr->skin_w - 1, x0 + 1), y1 = MIN(vr->skin_h - 1, y0 + 1);
        const float tx = fx - x0, ty = fy - y0;
        const float a = vr->skin_mask[(size_t)y0 * vr->skin_w + x0];
        const float b = vr->skin_mask[(size_t)y0 * vr->skin_w + x1];
        const float c = vr->skin_mask[(size_t)y1 * vr->skin_w + x0];
        const float e = vr->skin_mask[(size_t)y1 * vr->skin_w + x1];
        const float prot = a + (b - a) * tx + (c - a) * ty + (a - b - c + e) * tx * ty;
        dom[y * tw + x] = 1.0f - CLAMPF(prot, 0.0f, 1.0f);
      }
  }
  else if(vr->subject_mask && vr->subject_w > 1 && vr->subject_h > 1
          && in && roi_in && roi_in->width > 1)
  {
    // no face: subject silhouette whose local chroma looks like skin.
    // the gate is deliberately loose (hue distance + a saturation band)
    // -- the semantic answer is unavailable, this is the documented
    // approximation
    const int iw = roi_in->width, ih = roi_in->height;
    for(int y = 0; y < th; y++)
      for(int x = 0; x < tw; x++)
      {
        const int sx = MIN(iw - 1, (int)((x + 0.5f) / tw * iw));
        const int sy = MIN(ih - 1, (int)((y + 0.5f) / th * ih));
        const float r = fmaxf(in[4 * (sy * iw + sx)], 0.0f);
        const float g = fmaxf(in[4 * (sy * iw + sx) + 1], 0.0f);
        const float b = fmaxf(in[4 * (sy * iw + sx) + 2], 0.0f);
        const float mx = fmaxf(r, fmaxf(g, b));
        const float mn = fminf(r, fminf(g, b));
        const float sat = mx > 1e-5f ? (mx - mn) / mx : 0.0f;
        // loose skin band: red hue dominant, moderate saturation
        const float skin = (r > g && r > b && sat > 0.08f && sat < 0.62f) ? 1.0f : 0.0f;
        const float fx = ((x + 0.5f) / tw) * (vr->subject_w - 1);
        const float fy = ((y + 0.5f) / th) * (vr->subject_h - 1);
        const int x0 = (int)fx, y0 = (int)fy;
        const int x1 = MIN(vr->subject_w - 1, x0 + 1), y1 = MIN(vr->subject_h - 1, y0 + 1);
        const float tx = fx - x0, ty = fy - y0;
        const float a = vr->subject_mask[(size_t)y0 * vr->subject_w + x0];
        const float bb = vr->subject_mask[(size_t)y0 * vr->subject_w + x1];
        const float cc = vr->subject_mask[(size_t)y1 * vr->subject_w + x0];
        const float ee = vr->subject_mask[(size_t)y1 * vr->subject_w + x1];
        const float subj = a + (bb - a) * tx + (cc - a) * ty + (a - bb - cc + ee) * tx * ty;
        dom[y * tw + x] = CLAMPF(subj, 0.0f, 1.0f) * skin;
      }
  }
  dt_vision_result_free(vr);

  d->domain = dom;
  d->dw = tw;
  d->dh = th;
}

// box-blur the resampled raster by the feather radius (separable,
// in place via a scratch copy). feather 0 keeps the hard edge.
static void _feather(float *m, const int w, const int h, const int r)
{
  if(r <= 0 || w < 2 || h < 2) return;
  float *tmp = malloc((size_t)w * h * sizeof(float));
  if(!tmp) return;
  const float norm = 1.0f / (2 * r + 1);
  // horizontal
  for(int y = 0; y < h; y++)
  {
    const int row = y * w;
    float acc = 0.0f;
    for(int i = 0; i < r; i++) acc += m[row + MIN(i, w - 1)];
    for(int x = 0; x < w; x++)
    {
      acc += m[row + MIN(x + r, w - 1)];
      tmp[row + x] = acc * norm;
      acc -= m[row + MAX(x - r, 0)];
    }
  }
  // vertical
  for(int x = 0; x < w; x++)
  {
    float acc = 0.0f;
    for(int i = 0; i < r; i++) acc += tmp[MIN(i, h - 1) * w + x];
    for(int y = 0; y < h; y++)
    {
      acc += tmp[MIN(y + r, h - 1) * w + x];
      m[y * w + x] = acc * norm;
      acc -= tmp[MAX(y - r, 0) * w + x];
    }
  }
  free(tmp);
}

void process(dt_iop_module_t *self, dt_dev_pixelpipe_iop_t *piece, const void *const ivoid,
             void *const ovoid, const dt_iop_roi_t *const roi_in,
             const dt_iop_roi_t *const roi_out)
{
  if(!dt_iop_have_required_input_format(4, self, piece->colors, ivoid, ovoid, roi_in,
                                        roi_out))
    return;
  const float *const in = (const float *const)ivoid;
  float *const out = (float *const)ovoid;
  dt_iop_skinmask_data_t *d = piece->data;

  // identity image pass, exact roi copy (get the data through first)
  for(int y = 0; y < roi_out->height; y++)
  {
    const int sy = y + roi_out->y - roi_in->y;
    memcpy(out + (size_t)y * roi_out->width * 4,
           in + ((size_t)sy * roi_in->width + (roi_out->x - roi_in->x)) * 4,
           (size_t)roi_out->width * 4 * sizeof(float));
  }

  // mask output on demand: same request test rasterfile uses
  const gboolean request = dt_iop_is_raster_mask_used(piece->module, BLEND_RASTER_ID);
  if(!request)
  {
    dt_iop_piece_clear_raster(piece, NULL);
    return;
  }

  _refresh_domain(self, piece, in, roi_in);
  if(!d->domain || d->dw < 2 || d->dh < 2)
  {
    dt_iop_piece_clear_raster(piece, NULL);
    return;
  }

  // resample the cached domain to the roi rectangle, feather, hand it
  // to the pixelpipe -- consumers read it through dt_dev_get_raster_mask
  float *mask = dt_iop_image_alloc(roi_out->width, roi_out->height, 1);
  if(!mask)
  {
    dt_iop_piece_clear_raster(piece, NULL);
    return;
  }
  const float fscale = roi_out->scale > 0.0f ? roi_out->scale : 1.0f;
  const int fr = MAX(0, (int)roundf(d->feather * fscale));
  for(int y = 0; y < roi_out->height; y++)
    for(int x = 0; x < roi_out->width; x++)
    {
      // the domain raster is normalized over the full image; roi_out
      // carries its offset in image space
      const float nx = ((float)(roi_out->x + x) + 0.5f) / (piece->pipe->iwidth * fscale);
      const float ny = ((float)(roi_out->y + y) + 0.5f) / (piece->pipe->iheight * fscale);
      const float fx = CLAMPF(nx, 0.0f, 1.0f) * (d->dw - 1);
      const float fy = CLAMPF(ny, 0.0f, 1.0f) * (d->dh - 1);
      const int x0 = (int)fx, y0 = (int)fy;
      const int x1 = MIN(d->dw - 1, x0 + 1), y1 = MIN(d->dh - 1, y0 + 1);
      const float tx = fx - x0, ty = fy - y0;
      const float a = d->domain[(size_t)y0 * d->dw + x0];
      const float b = d->domain[(size_t)y0 * d->dw + x1];
      const float c = d->domain[(size_t)y1 * d->dw + x0];
      const float e = d->domain[(size_t)y1 * d->dw + x1];
      mask[(size_t)y * roi_out->width + x]
        = a + (b - a) * tx + (c - a) * ty + (a - b - c + e) * tx * ty;
    }
  _feather(mask, roi_out->width, roi_out->height, fr);
  dt_iop_piece_set_raster(piece, mask, roi_in, roi_out);
}

void gui_update(dt_iop_module_t *self)
{
  dt_iop_skinmask_gui_data_t *g = (dt_iop_skinmask_gui_data_t *)self->gui_data;
  dt_iop_skinmask_params_t *p = (dt_iop_skinmask_params_t *)self->params;
  dt_bauhaus_slider_set(g->feather, p->feather);
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_skinmask_gui_data_t *g = IOP_GUI_ALLOC(skinmask);
  g->feather = dt_bauhaus_slider_from_params(self, "feather");
  gtk_widget_set_tooltip_text(g->feather,
                              _("soften the mask edge in pixels; 0 keeps the "
                                "segmentation boundary hard"));
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
