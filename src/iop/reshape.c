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

// keypoint-driven portrait reshaping (beauty roadmap P3, fork-only):
// pulls the jawline ring of detected face-contour points toward the
// face center. the warp is a pure geometry pass in linear RGBA -- the
// displacement field is scattered from the ring points on a 1/8 grid
// and sampled bilinearly; pixels outside the feathered polygon gate are
// written back verbatim, so background and hair never move. face
// geometry comes from the Vision bridge (same cache as the exclusion
// mask); images without a detected face pass through unchanged.

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <gtk/gtk.h>
#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "bauhaus/bauhaus.h"
#include "common/imagebuf.h"
#include "common/opencl.h"
#include "control/control.h"
#include "develop/develop.h"
#include "develop/imageop.h"
#include "develop/imageop_gui.h"
#include "dtgtk/expander.h"
#include "dtgtk/paint.h"
#include "gui/accelerators.h"
#include "gui/gtk.h"
#include "iop/iop_api.h"

DT_MODULE_INTROSPECTION(1, dt_iop_reshape_params_t)

#include "common/vision_bridge.h"

typedef struct dt_iop_reshape_params_t
{
  float strength;    // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "jaw slim"
} dt_iop_reshape_params_t;

typedef struct dt_iop_reshape_gui_data_t
{
  GtkWidget *strength;
} dt_iop_reshape_gui_data_t;

typedef struct dt_iop_reshape_data_t
{
  float strength;
} dt_iop_reshape_data_t;

typedef struct dt_iop_reshape_global_data_t
{
  int kernel_reshape_warp;
} dt_iop_reshape_global_data_t;

const char *name()
{
  return _("reshape");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description(self, _("keypoint-driven portrait reshaping"
                                        " (jaw slimming; more zones planned)"),
                                _("distortion"),
                                _("linear, RGB, scene-referred"),
                                _("geom, RGB"),
                                _("special, RGB, scene-referred"));
}

int flags()
{
  // no ALLOW_TILING: the warp consumes the roi overlap margin through
  // the same contract the distort modules follow, but the ring
  // displacement needs the full face context; the roi is small in
  // practice, so keep it simple until measurements say otherwise
  return IOP_FLAGS_INCLUDE_IN_STYLES | IOP_FLAGS_SUPPORTS_BLENDING;
}

int default_group()
{
  return IOP_GROUP_CORRECT | IOP_GROUP_EFFECTS;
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
    *new_params = malloc(sizeof(dt_iop_reshape_params_t));
    memcpy(*new_params, old_params, sizeof(dt_iop_reshape_params_t));
    *new_size = sizeof(dt_iop_reshape_params_t);
    *new_version = 1;
    return 0;
  }
  return 1;
}

void init_pipe(dt_iop_module_t *self, dt_dev_pixelpipe_t *pipe, dt_dev_pixelpipe_iop_t *piece)
{
  piece->data = calloc(1, sizeof(dt_iop_reshape_data_t));
}

void cleanup_pipe(dt_iop_module_t *self, dt_dev_pixelpipe_t *pipe,
                  dt_dev_pixelpipe_iop_t *piece)
{
  free(piece->data);
  piece->data = NULL;
}

void commit_params(dt_iop_module_t *self, dt_iop_params_t *p1, dt_dev_pixelpipe_t *pipe,
                   dt_dev_pixelpipe_iop_t *piece)
{
  dt_iop_reshape_params_t *p = (dt_iop_reshape_params_t *)p1;
  dt_iop_reshape_data_t *d = piece->data;
  d->strength = p->strength;
}

// math core (rust/math-core/math-reshape); the symbol comes from the
// static archive linked into lib_darktable. declared without a header
// -- see the #ifdef HAVE_MATH_CORE block in skinsmooth.c for the same
// pattern
#ifdef HAVE_MATH_CORE
void dt_math_reshape_process(const float *in, float *out, int iw, int ih, int ox, int oy,
                             int width, int height, const float *contour, int n_pts,
                             float cx, float cy, float strength);
#endif

// fetch the face contour (normalized TOP-left points) plus the center
// for this image; NULL points when no face was detected
static int _get_contour(const int32_t imgid, float **pts, int32_t *n, float *cx, float *cy)
{
  return dt_vision_get_face_contour(imgid, pts, n, cx, cy);
}

void process(dt_iop_module_t *self, dt_dev_pixelpipe_iop_t *piece, const void *const ivoid,
             void *const ovoid, const dt_iop_roi_t *const roi_in,
             const dt_iop_roi_t *const roi_out)
{
  if(!dt_iop_have_required_input_format(4, self, piece->colors, ivoid, ovoid, roi_in,
                                        roi_out))
    return;
  dt_iop_reshape_data_t *d = piece->data;
  const float *const in = (const float *const)ivoid;
  float *const out = (float *const)ovoid;

  const int iw = roi_in->width;
  const int ih = roi_in->height;
  const int ox = roi_out->x - roi_in->x;
  const int oy = roi_out->y - roi_in->y;
  const int width = roi_out->width;
  const int height = roi_out->height;

  float *contour = NULL;
  int32_t n_pts = 0;
  float cx = 0.0f, cy = 0.0f;
  const int32_t imgid = piece->pipe->image.id;
  if(_get_contour(imgid, &contour, &n_pts, &cx, &cy) != DT_VISION_OK)
  {
    // no face: identity copy of the roi rectangle
    for(int y = 0; y < height; y++)
      memcpy(out + (size_t)y * width * 4, in + ((size_t)(y + oy) * iw + ox) * 4,
             (size_t)width * 4 * sizeof(float));
    return;
  }

#ifdef HAVE_MATH_CORE
  dt_math_reshape_process(in, out, iw, ih, ox, oy, width, height, contour, n_pts, cx,
                          cy, d->strength / 100.0f);
#else
  // no rust math core in this build: the warp has no C twin, degrade to
  // the identity pass rather than failing the pipeline
  for(int y = 0; y < height; y++)
    memcpy(out + (size_t)y * width * 4, in + ((size_t)(y + oy) * iw + ox) * 4,
           (size_t)width * 4 * sizeof(float));
#endif
  free(contour);
}

#ifdef HAVE_OPENCL
int process_cl(dt_iop_module_t *self, dt_dev_pixelpipe_iop_t *piece, cl_mem dev_in,
               cl_mem dev_out, const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  dt_iop_reshape_data_t *d = piece->data;
  dt_iop_reshape_global_data_t *gd = self->global_data;

  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  const int devid = piece->pipe->devid;
  const int iw = roi_in->width;
  const int ih = roi_in->height;
  const int ox = roi_out->x - roi_in->x;
  const int oy = roi_out->y - roi_in->y;
  const int width = roi_out->width;
  const int height = roi_out->height;

  float *contour = NULL;
  int32_t n_pts = 0;
  float cx = 0.0f, cy = 0.0f;
  const int32_t imgid = piece->pipe->image.id;
  if(_get_contour(imgid, &contour, &n_pts, &cx, &cy) != DT_VISION_OK)
  {
    // no face: identity copy of the roi rectangle
    const size_t src_origin[] = { (size_t)ox, (size_t)oy, 0 };
    const size_t dst_origin[] = { 0, 0, 0 };
    const size_t region[] = { (size_t)width, (size_t)height, 1 };
    dt_opencl_enqueue_copy_image(devid, dev_in, dev_out, src_origin, dst_origin, region);
    return CL_SUCCESS;
  }

  // upload the contour ring (x, y pairs) for the kernel
  cl_mem dev_contour
    = dt_opencl_copy_host_to_device_constant(devid, (size_t)n_pts * 2 * sizeof(float), contour);
  if(dev_contour == NULL)
  {
    free(contour);
    return DT_OPENCL_DEFAULT_ERROR;
  }

  const float strength = d->strength / 100.0f;
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_reshape_warp, width, height,
    CLARG(dev_in), CLARG(dev_out), CLARG(dev_contour), CLARG(n_pts),
    CLARG(iw), CLARG(ih), CLARG(ox), CLARG(oy), CLARG(width), CLARG(height),
    CLARG(strength), CLARG(cx), CLARG(cy));
  if(err != CL_SUCCESS) goto error;

error:
  dt_opencl_release_mem_object(dev_contour);
  free(contour);
  return err;
}
#endif

// -- OpenCL init ----------------------------------------------------------------

#ifdef HAVE_OPENCL
void init_global(dt_iop_module_so_t *self)
{
  const int program = 202; // reshape.cl, from programs.conf (fork slot)
  dt_iop_reshape_global_data_t *gd = malloc(sizeof(dt_iop_reshape_global_data_t));
  self->data = gd;
  gd->kernel_reshape_warp = dt_opencl_create_kernel(program, "reshape_warp");
}

void cleanup_global(dt_iop_module_so_t *self)
{
  dt_iop_reshape_global_data_t *gd = self->data;
  dt_opencl_free_kernel(gd->kernel_reshape_warp);
  free(self->data);
  self->data = NULL;
}
#else
void init_global(dt_iop_module_so_t *self)
{
}

void cleanup_global(dt_iop_module_so_t *self)
{
  free(self->data);
  self->data = NULL;
}
#endif

void gui_update(dt_iop_module_t *self)
{
  dt_iop_reshape_gui_data_t *g = (dt_iop_reshape_gui_data_t *)self->gui_data;
  dt_iop_reshape_params_t *p = (dt_iop_reshape_params_t *)self->params;
  dt_bauhaus_slider_set(g->strength, p->strength);
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_reshape_gui_data_t *g = IOP_GUI_ALLOC(reshape);

  g->strength = dt_bauhaus_slider_from_params(self, N_("strength"));
  dt_bauhaus_slider_set_format(g->strength, "%");
  gtk_widget_set_tooltip_text(g->strength, _("pull the jawline toward the face center; "
                                             "requires a detected face (Vision bridge)"));

  // no advanced section yet -- one slider IS the module (P3 skeleton)
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
