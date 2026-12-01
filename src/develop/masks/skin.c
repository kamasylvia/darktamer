/*
    This file is part of darktable,
    Copyright (C) 2026 darktable developers.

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

// the skin domain as a mask element: the face oval minus the strand ring minus
// every BiSeNet class that is not skin -- the same set skinsmooth acts on, taken
// from the same dt_vision_get_exclusion_mask() call. Adding one of these to a
// module's mask scopes that module to skin without depending on a skinsmooth
// instance existing or on either module's place in the pixelpipe.
//
// The element stores NO pixels. It is recomputed from the Vision bridge when
// the group renders, exactly as skinsmooth does per process() call, and the
// bridge's own on-disk cache makes a repeat call cheap. That deliberately keeps
// it out of the .dtdata sidecar, the view grid and the AI object edit session:
// there is nothing to edit and nothing to lose if the cache is cleared.

#include "common/darktable.h"
#include "common/vision_bridge.h"
#include "control/control.h"
#include "develop/imageop.h"
#include "develop/masks.h"

#include <stdarg.h>

// whether this image has a domain at all. The panel asks before adding the
// element so the user gets a message instead of an empty mask; the render path
// asks nothing and simply contributes zero where there is no face.
gboolean dt_masks_skin_available(const dt_iop_module_t *module)
{
  if(!module || !module->dev) return FALSE;
  float *excl = NULL, *hard = NULL, *boost = NULL;
  int32_t ew = 0, eh = 0, bw = 0, bh = 0;
  const gboolean ok
      = dt_vision_get_exclusion_mask(module->dev->image_storage.id,
                                     &excl, &ew, &eh, &boost, &bw, &bh, &hard)
        == DT_VISION_OK
        && excl && ew > 1 && eh > 1;
  free(excl);
  free(hard);
  free(boost);
  return ok;
}

// the row's name. Not optional: dt_masks_assign_unique_name() dedups by
// comparing names, so a form that names itself nothing collides with every
// other one and the search for a free number never ends
static void _skin_set_form_name(dt_masks_form_t *const form, const size_t nb)
{
  // the prefix must match _kind_name in blend_gui.c, which strips it from the
  // text its row shows
  snprintf(form->name, sizeof(form->name), "%s #%d", _("skin domain"), (int)nb);
}

// no face in the shot: the domain is empty, so the element contributes nothing
// rather than turning into a full-frame mask
static int _skin_empty(float *const buffer, const dt_iop_roi_t *const roi)
{
  const size_t npix = (size_t)roi->width * roi->height;
  for(size_t k = 0; k < npix; k++) buffer[k] = 0.0f;
  return 1;
}

// one line per call, appended to a fixed file. A GUI launch has no usable
// stderr, so the sampling geometry cannot be read back from the terminal; this
// is the only way to see what the darkroom actually passes in.
static void _skin_log(const char *fmt, ...)
{
  static const char *on = NULL;
  if(!on) on = g_getenv("DT_SKINDBG_FILE");
  if(!on || !*on) return;
  FILE *f = g_fopen(on, "a");
  if(!f) return;
  va_list ap;
  va_start(ap, fmt);
  vfprintf(f, fmt, ap);
  va_end(ap);
  fclose(f);
}

static int _skin_get_mask_roi(const dt_iop_module_t *const module,
                              const dt_dev_pixelpipe_iop_t *const piece,
                              dt_masks_form_t *const form,
                              const dt_iop_roi_t *const roi,
                              float *const buffer,
                              dt_masks_extent_t *const extent)
{
  if(!module || !roi || !buffer) return 0;
  (void)form;
  (void)extent;

  // the image the pipe is rendering, not the one the darkroom has open: a
  // headless export and a second-window pinned dev both render a pipe whose
  // image is not darktable.develop's, and module->dev is NULL there
  const dt_imgid_t imgid = piece ? piece->pipe->image.id
                                 : (module->dev ? module->dev->image_storage.id : NO_IMGID);
  if(!dt_is_valid_imgid(imgid)) return _skin_empty(buffer, roi);

  float *excl = NULL, *hard = NULL, *boost = NULL;
  int32_t ew = 0, eh = 0, bw = 0, bh = 0;
  if(dt_vision_get_exclusion_mask(imgid,
                                  &excl, &ew, &eh, &boost, &bw, &bh, &hard)
       != DT_VISION_OK
     || !excl || ew < 2 || eh < 2)
  {
    free(excl);
    free(hard);
    free(boost);
    dt_print(DT_DEBUG_MASKS, "[masks] skin form %d: no domain for image %d",
             form ? form->formid : -1, (int)imgid);
    return _skin_empty(buffer, roi);
  }

  // the geometric half is the domain: the face oval minus the strand ring
  // minus the semantic non-skin classes. The landmark discs live in `excl`,
  // not here, so a mask scoped to this smooths the nose and the lips -- which
  // is what "skin" means.
  const float *const src = hard ? hard : excl;

  // frame size in this roi's space, carried back to the image the Vision
  // analysis saw -- which is the WHOLE image, not the pipe's input: a crop
  // upstream makes pipe->iwidth smaller than the frame, and normalizing by it
  // would stretch the domain over the crop. piece->buf_in.scale is the
  // module input against that whole image, so buf_in.width * (roi->scale /
  // buf_in.scale) is the frame in this roi's pixels. This is the same
  // mapping skinsmooth uses for its own mask sampling (src/iop/skinsmooth.c).
  const float bscale = (piece && piece->buf_in.scale > 0.0f) ? piece->buf_in.scale : 1.0f;
  const float rscale = (roi->scale > 0.0f) ? roi->scale : 1.0f;
  const float to_roi = rscale / bscale;
  const int fw = MAX(roi->width,
                     (int)lrintf((float)(piece ? piece->buf_in.width : roi->width) * to_roi));
  const int fh = MAX(roi->height,
                     (int)lrintf((float)(piece ? piece->buf_in.height : roi->height) * to_roi));

  if(g_getenv("DT_SKINDBG") || g_getenv("DT_SKINDBG_FILE"))
  {
    _skin_log("imgid=%d roi x=%d y=%d w=%d h=%d scale=%.4f"
              " | buf_in w=%d h=%d scale=%.4f | to_roi=%.4f fw=%d fh=%d"
              " | iw=%d ih=%d iscale=%.4f | raster %dx%d\n",
              (int)imgid, roi->x, roi->y, roi->width, roi->height, roi->scale,
              piece ? piece->buf_in.width : -1, piece ? piece->buf_in.height : -1,
              piece ? piece->buf_in.scale : -1.0f, to_roi, fw, fh,
              piece ? piece->iwidth : -1, piece ? piece->iheight : -1,
              piece ? piece->iscale : -1.0f, ew, eh);
    dt_print(DT_DEBUG_ALWAYS,
             "[skindbg] imgid=%d roi x=%d y=%d w=%d h=%d scale=%.4f"
             " | buf_in w=%d h=%d scale=%.4f | to_roi=%.4f fw=%d fh=%d"
             " | iw=%d ih=%d iscale=%.4f | raster %dx%d\n",
             (int)imgid, roi->x, roi->y, roi->width, roi->height, roi->scale,
             piece ? piece->buf_in.width : -1, piece ? piece->buf_in.height : -1,
             piece ? piece->buf_in.scale : -1.0f, to_roi, fw, fh,
             piece ? piece->iwidth : -1, piece ? piece->iheight : -1,
             piece ? piece->iscale : -1.0f, ew, eh);
  }

  for(int y = 0; y < roi->height; y++)
    for(int x = 0; x < roi->width; x++)
    {
      const float nx = ((float)(roi->x + x) + 0.5f) / (float)MAX(1, fw);
      const float ny = ((float)(roi->y + y) + 0.5f) / (float)MAX(1, fh);
      const float fx = CLAMPF(nx, 0.0f, 1.0f) * (ew - 1);
      const float fy = CLAMPF(ny, 0.0f, 1.0f) * (eh - 1);
      const int x0 = (int)fx, y0 = (int)fy;
      const int x1 = MIN(ew - 1, x0 + 1), y1 = MIN(eh - 1, y0 + 1);
      const float tx = fx - x0, ty = fy - y0;
      const float a = src[(size_t)y0 * ew + x0];
      const float b = src[(size_t)y0 * ew + x1];
      const float c = src[(size_t)y1 * ew + x0];
      const float e = src[(size_t)y1 * ew + x1];
      const float prot = a + (b - a) * tx + (c - a) * ty + (a - b - c + e) * tx * ty;
      // hand the raw 0..1 domain to the group compositor; opacity and the
      // per-element invert are applied there like any other element
      buffer[(size_t)y * roi->width + x] = 1.0f - CLAMPF(prot, 0.0f, 1.0f);
    }

  free(excl);
  free(hard);
  free(boost);

  // diagnosis: the element's own output, so a mask that does not match what
  // the domain holds can be told apart from one the compositor mangled
  const char *dumpdir = g_getenv("DT_SKINDBG_DUMP");
  if(dumpdir && *dumpdir)
  {
    char fn[PATH_MAX];
    snprintf(fn, sizeof(fn), "%s/skinroi_%dx%d.pgm", dumpdir, roi->width, roi->height);
    FILE *f = g_fopen(fn, "wb");
    if(f)
    {
      fprintf(f, "P5\n%d %d\n255\n", roi->width, roi->height);
      for(int y = 0; y < roi->height; y++)
        for(int x = 0; x < roi->width; x++)
        {
          const unsigned char v
            = (unsigned char)CLAMPF(buffer[(size_t)y * roi->width + x] * 255.0f, 0.0f, 255.0f);
          fputc(v, f);
        }
      fclose(f);
      dt_print(DT_DEBUG_ALWAYS, "[skindbg] wrote %s\n", fn);
    }
  }
  return 1;
}

// Every callback here is an inert implementation rather than NULL, though only
// two of them have to be.
//
// The group code guards most vtable entries with `if(form->functions &&
// form->functions->get_area)` and so on, but two are called through a check on
// the TABLE only, not the member:
//
//   masks.c:2852   if(form->functions)
//                    rep = form->functions->mouse_moved(...);
//   group.c:398    sel->functions->post_expose(...);     // no check at all
//
// A table with NULL in either of those segfaults the moment the element exists
// and the pointer crosses the canvas. Both crashes arrived that way, one per
// callback, which is why the rest are filled in too: they cost nothing and the
// next unconditional call site is not going to be a surprise.
static void _skin_post_expose(cairo_t *const cr,
                              const float zoom_scale,
                              dt_masks_form_gui_t *const gui,
                              const int index,
                              const int num_points)
{
  (void)cr; (void)zoom_scale; (void)gui; (void)index; (void)num_points;
}

static int _skin_mouse_moved(dt_iop_module_t *module,
                             const float pzx,
                             const float pzy,
                             const double pressure,
                             const int which,
                             const float zoom_scale,
                             dt_masks_form_t *const form,
                             const dt_imgid_t parentid,
                             dt_masks_form_gui_t *const gui,
                             const int index)
{
  (void)module; (void)pzx; (void)pzy; (void)pressure; (void)which;
  (void)zoom_scale; (void)form; (void)parentid; (void)gui; (void)index;
  return 0;  // nothing hovered: the domain has no edges to grab
}

static int _skin_mouse_scrolled(dt_iop_module_t *module,
                                const float pzx,
                                const float pzy,
                                const gboolean up,
                                const uint32_t state,
                                dt_masks_form_t *const form,
                                const dt_imgid_t parentid,
                                dt_masks_form_gui_t *const gui,
                                const int index)
{
  (void)module; (void)pzx; (void)pzy; (void)up; (void)state;
  (void)form; (void)parentid; (void)gui; (void)index;
  return 0;
}

static int _skin_button_pressed(dt_iop_module_t *module,
                                const float pzx,
                                const float pzy,
                                const double pressure,
                                const int which,
                                const int type,
                                const uint32_t state,
                                dt_masks_form_t *const form,
                                const dt_imgid_t parentid,
                                dt_masks_form_gui_t *const gui,
                                const int index)
{
  (void)module; (void)pzx; (void)pzy; (void)pressure; (void)which; (void)type;
  (void)state; (void)form; (void)parentid; (void)gui; (void)index;
  return 0;
}

static int _skin_button_released(dt_iop_module_t *module,
                                 const float pzx,
                                 const float pzy,
                                 const int which,
                                 const uint32_t state,
                                 dt_masks_form_t *const form,
                                 const dt_imgid_t parentid,
                                 dt_masks_form_gui_t *const gui,
                                 const int index)
{
  (void)module; (void)pzx; (void)pzy; (void)which; (void)state;
  (void)form; (void)parentid; (void)gui; (void)index;
  return 0;
}

const dt_masks_functions_t dt_masks_functions_skin = {
  // the point dt_masks_create() gives it is a group point (it only exists so
  // that the group paths reading points->data find one), so this is what a
  // blob round trip must store. Declaring the raster point's size, as the
  // raster element does, would write and read back a truncated one
  .point_struct_size = sizeof(struct dt_masks_point_group_t),
  .sanitize_config = NULL,
  .setup_mouse_actions = NULL,
  .set_form_name = _skin_set_form_name,
  .set_hint_message = NULL,
  .modify_property = NULL,
  .duplicate_points = NULL,
  .initial_source_pos = NULL,
  .get_distance = NULL,
  .get_points = NULL,
  .get_points_border = NULL,
  .get_mask = NULL,
  .get_mask_roi = _skin_get_mask_roi,
  .get_area = NULL,
  .get_source_area = NULL,
  .mouse_moved = _skin_mouse_moved,
  .mouse_scrolled = _skin_mouse_scrolled,
  .button_pressed = _skin_button_pressed,
  .button_released = _skin_button_released,
  .post_expose = _skin_post_expose
};

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
