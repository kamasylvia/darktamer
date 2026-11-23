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

// keypoint-driven portrait reshaping (beauty roadmap P3/P4, fork-only):
// two displacement fields compose additively. the jaw field pulls the
// detected face-contour ring toward the face center (P3); the body
// field derives warp operators from the body-pose joints -- translate
// discs for the slim zones, linearized anisotropic scale discs for the
// lengthen/bust zones (P4) -- gated by the subject silhouette so
// background and fabric never move. the warp is pure geometry over
// linear RGBA; zone math lives in the Rust core
// (rust/math-core/crates/math-skinsmooth/src/reshape.rs, shared with
// the OpenCL kernel), this module is plumbing: params, GUI, caches,
// kernel launch. images without usable detections pass through
// unchanged.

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

DT_MODULE_INTROSPECTION(2, dt_iop_reshape_params_t)

#include "common/vision_bridge.h"

// canonical zone order shared with the Rust core (reshape.rs) and the
// C ABI strengths array
#define N_ZONES 9
#define MAX_OPS 48

typedef struct dt_iop_reshape_params_t
{
  // zone strengths 0..100, display order: slim, lengthen, shaping
  float jaw;       // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "jaw slim"
  float shoulders; // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "shoulders slim"
  float arms;      // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "arms slim"
  float waist;     // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "waist slim"
  float thighs;    // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "thighs slim"
  float calves;    // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "calves slim"
  float neck;      // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "neck lengthen"
  float waistline; // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "waistline lengthen"
  float bust;      // $MIN: 0.0 $MAX: 100.0 $DEFAULT: 0.0 $DESCRIPTION: "bust shaping"
} dt_iop_reshape_params_t;

typedef struct dt_iop_reshape_params_v1_t
{
  float strength;
} dt_iop_reshape_params_v1_t;

typedef struct dt_iop_reshape_gui_data_t
{
  GtkWidget *slider[N_ZONES];
} dt_iop_reshape_gui_data_t;

typedef struct dt_iop_reshape_data_t
{
  // committed strengths, canonical zone order (Rust JAW..BUST)
  float strengths[N_ZONES];

  // per-image Vision caches, refreshed when the imgid changes
  int32_t imgid;
  float joints[3 * 14]; // canonical slots, NaN when missing
  float *subj;          // subject silhouette (malloc'd) or NULL
  int32_t smw, smh;
  float *contour; // face contour, normalized (g_free'd) or NULL
  int32_t n_pts;
  float cx, cy;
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
  return dt_iop_set_description(self, _("keypoint-driven portrait reshaping:"
                                        " face and body zones from the Vision"
                                        " detections"),
                                _("distortion"),
                                _("linear, RGB, scene-referred"),
                                _("geom, RGB"),
                                _("special, RGB, scene-referred"));
}

int flags()
{
  // no ALLOW_TILING: the warp consumes the roi overlap margin through
  // the same contract the distort modules follow, but the zone
  // displacement needs full-image geometry; the roi is small in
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
    const dt_iop_reshape_params_v1_t *o = (const dt_iop_reshape_params_v1_t *)old_params;
    dt_iop_reshape_params_t *n = malloc(sizeof(dt_iop_reshape_params_t));
    memset(n, 0, sizeof(dt_iop_reshape_params_t));
    // v1 carried a single "jaw slim" slider; the other zones did not exist
    n->jaw = o->strength;
    *new_params = n;
    *new_size = sizeof(dt_iop_reshape_params_t);
    *new_version = 2;
    return 0;
  }
  return 1;
}

void init_pipe(dt_iop_module_t *self, dt_dev_pixelpipe_t *pipe, dt_dev_pixelpipe_iop_t *piece)
{
  dt_iop_reshape_data_t *d = calloc(1, sizeof(dt_iop_reshape_data_t));
  for(int i = 0; i < 14; i++)
  {
    d->joints[3 * i] = NAN;
    d->joints[3 * i + 1] = NAN;
  }
  piece->data = d;
}

void cleanup_pipe(dt_iop_module_t *self, dt_dev_pixelpipe_t *pipe,
                  dt_dev_pixelpipe_iop_t *piece)
{
  dt_iop_reshape_data_t *d = piece->data;
  free(d->subj);
  g_free(d->contour);
  free(d);
  piece->data = NULL;
}

void commit_params(dt_iop_module_t *self, dt_iop_params_t *p1, dt_dev_pixelpipe_t *pipe,
                   dt_dev_pixelpipe_iop_t *piece)
{
  dt_iop_reshape_params_t *p = (dt_iop_reshape_params_t *)p1;
  dt_iop_reshape_data_t *d = piece->data;
  // params display order -> canonical zone order (reshape.rs JAW..BUST)
  d->strengths[0] = p->jaw / 100.0f;
  d->strengths[1] = p->shoulders / 100.0f;
  d->strengths[2] = p->arms / 100.0f;
  d->strengths[3] = p->waist / 100.0f;
  d->strengths[4] = p->waistline / 100.0f;
  d->strengths[5] = p->thighs / 100.0f;
  d->strengths[6] = p->calves / 100.0f;
  d->strengths[7] = p->neck / 100.0f;
  d->strengths[8] = p->bust / 100.0f;
}

// math core (rust/math-core reshape module); symbols come from the
// static archive linked into lib_darktable. declared here without a
// header -- see skinsmooth.c for the same pattern
#ifdef HAVE_MATH_CORE
int dt_math_reshape_body_ops(const float *joints, const float *strengths,
                             float *ops_out, int cap);
void dt_math_reshape_process(const float *in, float *out, int iw, int ih, int ox, int oy,
                             int width, int height, const float *contour, int n_pts,
                             float cx, float cy, float jaw, const float *ops, int n_ops,
                             const float *subj, int smw, int smh);
#endif

// fetch the per-image Vision caches once; everything degrades to NULL
// / NaN and the warp fields fall back to identity on their own
static void _refresh_cache(dt_iop_module_t *self, dt_dev_pixelpipe_iop_t *piece)
{
  dt_iop_reshape_data_t *d = piece->data;
  const int32_t imgid = piece->pipe->image.id;
  if(d->imgid == imgid) return;

  free(d->subj);
  d->subj = NULL;
  d->smw = d->smh = 0;
  g_free(d->contour);
  d->contour = NULL;
  d->n_pts = 0;
  for(int i = 0; i < 14; i++)
  {
    d->joints[3 * i] = NAN;
    d->joints[3 * i + 1] = NAN;
    d->joints[3 * i + 2] = 0.0f;
  }

  float *j = NULL;
  if(dt_vision_get_body_joints(imgid, &j) == DT_VISION_OK && j)
  {
    memcpy(d->joints, j, sizeof(d->joints));
    free(j);
  }
  dt_vision_get_subject_mask(imgid, &d->subj, &d->smw, &d->smh);
  dt_vision_get_face_contour(imgid, &d->contour, &d->n_pts, &d->cx, &d->cy);
  d->imgid = imgid;
}

static int _any_zone(const dt_iop_reshape_data_t *d)
{
  for(int i = 0; i < N_ZONES; i++)
    if(d->strengths[i] > 0.0f) return 1;
  return 0;
}

static void _identity_copy(float *out, const float *const in, const int iw,
                           const int ox, const int oy, const int width, const int height)
{
  for(int y = 0; y < height; y++)
    memcpy(out + (size_t)y * width * 4, in + ((size_t)(y + oy) * iw + ox) * 4,
           (size_t)width * 4 * sizeof(float));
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

  if(!_any_zone(d))
  {
    _identity_copy(out, in, iw, ox, oy, width, height);
    return;
  }

  _refresh_cache(self, piece);

#ifdef HAVE_MATH_CORE
  float ops[MAX_OPS * 8];
  const int n_ops = dt_math_reshape_body_ops(d->joints, d->strengths, ops, MAX_OPS);
  dt_math_reshape_process(in, out, iw, ih, ox, oy, width, height,
                          d->contour, d->n_pts, d->cx, d->cy, d->strengths[0],
                          ops, n_ops, d->subj, d->smw, d->smh);
#else
  // no rust math core in this build: the warp has no C twin, degrade to
  // the identity pass rather than failing the pipeline
  _identity_copy(out, in, iw, ox, oy, width, height);
#endif
}

#ifdef HAVE_OPENCL
int process_cl(dt_iop_module_t *self, dt_dev_pixelpipe_iop_t *piece, cl_mem dev_in,
               cl_mem dev_out, const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  dt_iop_reshape_data_t *d = piece->data;
  dt_iop_reshape_global_data_t *gd = self->global_data;

  const int devid = piece->pipe->devid;
  const int iw = roi_in->width;
  const int ih = roi_in->height;
  const int ox = roi_out->x - roi_in->x;
  const int oy = roi_out->y - roi_in->y;
  const int width = roi_out->width;
  const int height = roi_out->height;

  if(!_any_zone(d))
  {
    const size_t src_origin[] = { (size_t)ox, (size_t)oy, 0 };
    const size_t dst_origin[] = { 0, 0, 0 };
    const size_t region[] = { (size_t)width, (size_t)height, 1 };
    dt_opencl_enqueue_copy_image(devid, dev_in, dev_out, src_origin, dst_origin, region);
    return CL_SUCCESS;
  }

  _refresh_cache(self, piece);

  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  cl_mem dev_ops = NULL, dev_subj = NULL, dev_contour = NULL;

  float ops[MAX_OPS * 8];
#ifdef HAVE_MATH_CORE
  const int n_ops = dt_math_reshape_body_ops(d->joints, d->strengths, ops, MAX_OPS);
#else
  const int n_ops = 0;
#endif
  if(n_ops > 0)
  {
    dev_ops = dt_opencl_copy_host_to_device_constant(devid, (size_t)n_ops * 8 * sizeof(float),
                                                     ops);
    if(dev_ops == NULL) goto error;
  }

  if(d->subj)
  {
    dev_subj = dt_opencl_copy_host_to_device_constant(devid,
                                                      (size_t)d->smw * d->smh * sizeof(float),
                                                      d->subj);
    if(dev_subj == NULL) goto error;
  }

  if(d->contour && d->n_pts >= 3)
  {
    dev_contour = dt_opencl_copy_host_to_device_constant(
      devid, (size_t)d->n_pts * 2 * sizeof(float), d->contour);
    if(dev_contour == NULL) goto error;
  }

  err = dt_opencl_enqueue_kernel_2d_args(
    devid, gd->kernel_reshape_warp, width, height,
    CLARG(dev_in), CLARG(dev_out), CLARG(dev_ops), CLARG(n_ops),
    CLARG(dev_subj), CLARG(d->smw), CLARG(d->smh),
    CLARG(dev_contour), CLARG(d->n_pts), CLARG(d->cx), CLARG(d->cy),
    CLARG(d->strengths[0]),
    CLARG(iw), CLARG(ih), CLARG(ox), CLARG(oy), CLARG(width), CLARG(height));

error:
  dt_opencl_release_mem_object(dev_ops);
  dt_opencl_release_mem_object(dev_subj);
  dt_opencl_release_mem_object(dev_contour);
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

// -- GUI ------------------------------------------------------------------------

// template bundles for the presets menu; values are per-zone 0..100 in
// params (display) order
static const dt_iop_reshape_params_t _templates[] = {
  // natural slim: light all-round touch-up
  { .jaw = 35, .shoulders = 20, .arms = 20, .waist = 25,
    .thighs = 20, .calves = 15, .neck = 15, .waistline = 15, .bust = 0 },
  // full body slim: every slim zone, medium
  { .jaw = 30, .shoulders = 30, .arms = 30, .waist = 40,
    .thighs = 35, .calves = 30, .neck = 20, .waistline = 20, .bust = 0 },
  // upper body only
  { .jaw = 35, .shoulders = 30, .arms = 30, .waist = 30,
    .thighs = 0, .calves = 0, .neck = 25, .waistline = 20, .bust = 0 },
  // leg sculpt: slim legs, lengthen the waistline
  { .jaw = 0, .shoulders = 0, .arms = 0, .waist = 20,
    .thighs = 35, .calves = 30, .neck = 0, .waistline = 25, .bust = 0 },
};

void gui_update(dt_iop_module_t *self)
{
  dt_iop_reshape_gui_data_t *g = (dt_iop_reshape_gui_data_t *)self->gui_data;
  dt_iop_reshape_params_t *p = (dt_iop_reshape_params_t *)self->params;
  for(int i = 0; i < N_ZONES; i++)
    dt_bauhaus_slider_set(g->slider[i], ((float *)p)[i]);
}

// factory templates (native presets: editable/exportable by the user
// like any module preset). the add_generic macro token-pastes N onto
// its first argument, so the calls must be written out -- an
// intermediate macro would expand _() before the paste
void init_presets(dt_iop_module_so_t *self)
{
  dt_database_start_transaction(darktable.db);
  dt_gui_presets_add_generic(_("natural slim"), self->op, self->version(), &_templates[0],
                             sizeof(dt_iop_reshape_params_t), TRUE, DEVELOP_BLEND_CS_NONE);
  dt_gui_presets_add_generic(_("full body slim"), self->op, self->version(), &_templates[1],
                             sizeof(dt_iop_reshape_params_t), TRUE, DEVELOP_BLEND_CS_NONE);
  dt_gui_presets_add_generic(_("upper body"), self->op, self->version(), &_templates[2],
                             sizeof(dt_iop_reshape_params_t), TRUE, DEVELOP_BLEND_CS_NONE);
  dt_gui_presets_add_generic(_("leg sculpt"), self->op, self->version(), &_templates[3],
                             sizeof(dt_iop_reshape_params_t), TRUE, DEVELOP_BLEND_CS_NONE);
  dt_database_release_transaction(darktable.db);
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_reshape_gui_data_t *g = IOP_GUI_ALLOC(reshape);

  // slim zones
  dt_gui_box_add(self->widget, dt_ui_section_label_new(_("slim")));
  g->slider[0] = dt_bauhaus_slider_from_params(self, "jaw");
  g->slider[1] = dt_bauhaus_slider_from_params(self, "shoulders");
  g->slider[2] = dt_bauhaus_slider_from_params(self, "arms");
  g->slider[3] = dt_bauhaus_slider_from_params(self, "waist");
  g->slider[4] = dt_bauhaus_slider_from_params(self, "thighs");
  g->slider[5] = dt_bauhaus_slider_from_params(self, "calves");

  // lengthen zones
  dt_gui_box_add(self->widget, dt_ui_section_label_new(_("lengthen")));
  g->slider[6] = dt_bauhaus_slider_from_params(self, "neck");
  g->slider[7] = dt_bauhaus_slider_from_params(self, "waistline");

  // shaping
  dt_gui_box_add(self->widget, dt_ui_section_label_new(_("shaping")));
  g->slider[8] = dt_bauhaus_slider_from_params(self, "bust");

  for(int i = 0; i < N_ZONES; i++)
  {
    dt_bauhaus_slider_set_format(g->slider[i], "%");
    gtk_widget_set_tooltip_text(
      g->slider[i], _("zone strength; needs the Vision detections for this image,"
                      " zones without usable landmarks stay at identity"));
  }
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
