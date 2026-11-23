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

// skin-domain segmentation for the beauty pipeline: BiSeNet face
// parsing (19-class CelebAMask-HQ model, MIT, yakhyo/face-parsing)
// through the shared onnxruntime backend. See skinmask.h.

#include "common/ai/skinmask.h"

#include <glib/gi18n.h>

#include "ai/backend.h"
#include "control/control.h"

#define SKINMASK_MODEL_ID "skinmask-bisenet-r18"
#define SKINMASK_MODEL_FILE "model.onnx"
#define SKINMASK_SIZE 512
#define SKIN_CLASS 1 // CelebAMask-HQ class id for skin

struct dt_skinmask_context_t
{
  dt_ai_environment_t *env;
  dt_ai_context_t *session;
};

static struct
{
  dt_skinmask_context_t *ctx;
  gsize tried;
} _state = { NULL, FALSE };

static const float IMG_MEAN[3] = { 123.675f, 116.28f, 103.53f };
static const float IMG_STD[3] = { 58.395f, 57.12f, 57.375f };

gboolean dt_skinmask_available(void)
{
  // cheap filesystem probe: the registry model resolves to
  // <models>/skinmask-bisenet-r18/model.onnx -- mirror the backend's
  // path construction without spinning up the whole environment
  dt_skinmask_context_t *ctx = dt_skinmask_load_once();
  return ctx != NULL;
}

dt_skinmask_context_t *dt_skinmask_load_once(void)
{
  if(g_once_init_enter(&_state.tried))
  {
    dt_skinmask_context_t *ctx = g_try_malloc0(sizeof(dt_skinmask_context_t));
    gboolean ok = FALSE;
    if(ctx)
    {
      ctx->env = dt_ai_env_init(NULL);
      if(ctx->env)
      {
        const dt_ai_provider_t provider = dt_ai_env_get_provider(ctx->env);
        const dt_ai_model_info_t *mi
          = dt_ai_get_model_info_by_id(ctx->env, SKINMASK_MODEL_ID);
        ctx->session
          = dt_ai_load_model(ctx->env, SKINMASK_MODEL_ID, SKINMASK_MODEL_FILE, provider);
        ok = ctx->session != NULL;
        {
          char datadir[PATH_MAX];
          g_build_filename(g_get_user_data_dir(), "darktable", "models", NULL);
          char *dd = g_build_filename(g_get_user_data_dir(), "darktable", "models", NULL);
          snprintf(datadir, sizeof(datadir), "%s", dd);
          g_free(dd);
          const int count = dt_ai_get_model_count(ctx->env);
          dt_print(DT_DEBUG_ALWAYS,
                   "[skinmask-load] env=%p registry=%s models=%d datadir=%s\n",
                   (void *)ctx->env, mi ? "found" : "MISSING", count, datadir);
        }
      }
      else
        dt_print(DT_DEBUG_ALWAYS, "[skinmask-load] env init failed\n");
    }
    _state.ctx = ok ? ctx : NULL;
    if(!ok)
    {
      g_free(ctx);
      _state.ctx = NULL;
    }
    g_once_init_leave(&_state.tried, (gsize)TRUE);
  }
  return _state.ctx;
}

// stretch RGB8 to 512x512, ImageNet-normalize, HWC->CHW
static float *_prepare_input(const uint8_t *rgb, const int width, const int height)
{
  const size_t n = (size_t)3 * SKINMASK_SIZE * SKINMASK_SIZE;
  float *out = g_try_malloc0(n * sizeof(float));
  if(!out) return NULL;

  const float sx = (float)width / SKINMASK_SIZE;
  const float sy = (float)height / SKINMASK_SIZE;
  for(int y = 0; y < SKINMASK_SIZE; y++)
  {
    const float fy0 = (y + 0.5f) * sy - 0.5f;
    const int y0 = (int)MAX(fy0, 0.0f);
    const int y1 = MIN(y0 + 1, height - 1);
    const float ty = MAX(fy0, 0.0f) - y0;
    for(int x = 0; x < SKINMASK_SIZE; x++)
    {
      const float fx0 = (x + 0.5f) * sx - 0.5f;
      const int x0 = (int)MAX(fx0, 0.0f);
      const int x1 = MIN(x0 + 1, width - 1);
      const float tx = MAX(fx0, 0.0f) - x0;
      for(int c = 0; c < 3; c++)
      {
        const float v00 = rgb[(y0 * width + x0) * 3 + c];
        const float v01 = rgb[(y0 * width + x1) * 3 + c];
        const float v10 = rgb[(y1 * width + x0) * 3 + c];
        const float v11 = rgb[(y1 * width + x1) * 3 + c];
        const float val = v00 * (1.0f - tx) * (1.0f - ty) + v01 * tx * (1.0f - ty)
                          + v10 * (1.0f - tx) * ty + v11 * tx * ty;
        out[c * SKINMASK_SIZE * SKINMASK_SIZE + y * SKINMASK_SIZE + x]
          = (val - IMG_MEAN[c]) / IMG_STD[c];
      }
    }
  }
  return out;
}

float *dt_skinmask_compute(dt_skinmask_context_t *ctx,
                           const uint8_t *rgb_data, const int width,
                           const int height, int32_t *mw, int32_t *mh)
{
  if(!ctx || !ctx->session || !rgb_data || width <= 0 || height <= 0)
  {
    dt_print(DT_DEBUG_ALWAYS, "[skinmask-c] early: ctx/session/input invalid\n");
    return NULL;
  }

  float *input = _prepare_input(rgb_data, width, height);
  if(!input)
  {
    dt_print(DT_DEBUG_ALWAYS, "[skinmask-c] prepare failed\n");
    return NULL;
  }

  int64_t in_shape[4] = { 1, 3, SKINMASK_SIZE, SKINMASK_SIZE };
  dt_ai_tensor_t in_tensor
    = { .data = input, .type = DT_AI_FLOAT, .shape = in_shape, .ndim = 4 };

  // the yakhyo export declares three outputs (main logits + two
  // auxiliary heads); bind them all, argmax the first
  const int n_out = dt_ai_get_output_count(ctx->session);
  if(n_out < 1 || n_out > 4)
  {
    dt_print(DT_DEBUG_ALWAYS, "[skinmask-c] n_out=%d out of range\n", n_out);
    g_free(input);
    return NULL;
  }
  float *out_bufs[4] = { 0 };
  int64_t out_shapes[4][8];
  dt_ai_tensor_t out_tensors[4];
  for(int i = 0; i < n_out; i++)
  {
    int nd = dt_ai_get_output_shape(ctx->session, i, out_shapes[i], 8);
    if(nd <= 0) nd = 4;
    // the export leaves all output dims dynamic (-1): allocate against
    // the declared task shape -- 19 classes at the 512x512 parse size
    if(dt_ai_tensor_element_count(out_shapes[i], nd) == 0)
    {
      out_shapes[i][0] = 1;
      out_shapes[i][1] = 19;
      out_shapes[i][2] = SKINMASK_SIZE;
      out_shapes[i][3] = SKINMASK_SIZE;
      if(nd < 4) nd = 4;
    }
    const size_t n_elem = dt_ai_tensor_element_count(out_shapes[i], nd);
    out_bufs[i] = g_try_malloc0(n_elem * sizeof(float));
    dt_print(DT_DEBUG_ALWAYS,
             "[skinmask-bind] out%d nd=%d dims=[%lld %lld %lld %lld] elems=%zu\n",
             i, nd, (long long)out_shapes[i][0], (long long)out_shapes[i][1],
             (long long)out_shapes[i][2], (long long)out_shapes[i][3],
             (size_t)n_elem);
    if(!out_bufs[i])
    {
      for(int j = 0; j < i; j++) g_free(out_bufs[j]);
      g_free(input);
      return NULL;
    }
    out_tensors[i] = (dt_ai_tensor_t){
      .data = out_bufs[i], .type = DT_AI_FLOAT, .shape = out_shapes[i], .ndim = nd};
  }

  const int rc = dt_ai_run(ctx->session, &in_tensor, 1, out_tensors, n_out);
  const int n_in_dbg = dt_ai_get_input_count(ctx->session);
  dt_print(DT_DEBUG_ALWAYS, "[skinmask-run] rc=%d n_in=%d n_out=%d main_class_plane=%d\n",
           rc, n_in_dbg, n_out, SKINMASK_SIZE * SKINMASK_SIZE);
  g_free(input);
  for(int i = 1; i < n_out; i++) g_free(out_bufs[i]);
  float *logits = out_bufs[0];
  if(rc != 0 || !logits)
  {
    g_free(logits);
    return NULL;
  }

  // argmax per pixel over the 19 classes -> class-id map (consumers
  // decide protection per class: skin/nose open, eyes/brows/lips
  // protected, hair/cloth protected)
  float *mask = g_try_malloc((size_t)SKINMASK_SIZE * SKINMASK_SIZE * sizeof(float));
  if(!mask)
  {
    g_free(logits);
    return NULL;
  }
  const int plane = SKINMASK_SIZE * SKINMASK_SIZE;
  for(int p = 0; p < plane; p++)
  {
    int best = 0;
    float best_v = logits[p];
    for(int cls = 1; cls < 19; cls++)
    {
      const float v = logits[cls * plane + p];
      if(v > best_v)
      {
        best_v = v;
        best = cls;
      }
    }
    mask[p] = (float)best;
  }
  g_free(logits);

  if(mw) *mw = SKINMASK_SIZE;
  if(mh) *mh = SKINMASK_SIZE;
  return mask;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
