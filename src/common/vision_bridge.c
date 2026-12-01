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

// the Vision bridge: cache-first per-image analysis. See
// vision_bridge.h for the public surface and vision_osx.mm for the
// native analyzer. Cache layout under cachedir/vision/:
//   <sha1(path|mtime|schema)>.json   semantic dump (versioned schema)
//   <sha1>.mask                      int32 w,h + w*h float subject mask
//
// json schema v1:
//   {"version":1,"width":W,"height":H,
//    "faces":[{"rect":[x,y,w,h],
//      "regions":{"faceContour":[[x,y]..],"leftEye":..,"rightEye":..,
//                 "leftEyebrow":..,"rightEyebrow":..,"nose":..,
//                 "outerLips":..,"innerLips":..,"leftPupil":..,"rightPupil":..}}],
//    "joints":{"leftShoulder":[x,y,confidence]..},
//    "subject_mask":{"w":W,"h":H}}
//
// coordinate convention: the face regions are normalized TOP-left (the
// analyzer flips them at write time); the joints are normalized
// BOTTOM-left (raw Vision values -- consumers flip, see
// dt_vision_get_body_joints); masks are TOP-left rasters

#include "common/vision_bridge.h"

#include <errno.h>
#include <glib/gstdio.h>
#include <json-glib/json-glib.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "common/darktable.h"
#include "common/file_location.h"
#include "common/image.h"
#include "ai/skinmask.h"
#include "common/image_cache.h"
#include "control/conf.h"
#include "imageio/imageio_common.h"

// keep the whole vision cache dir under this many bytes
#define DT_VISION_CACHE_QUOTA (128ull * 1024 * 1024)
// bump when the json/mask schema or semantics change
#define DT_VISION_SCHEMA_VERSION 7

#ifdef __APPLE__
int dt_vision_analyze_native(const uint8_t *rgb8, int width, int height, int rgb_stride,
                             char **json_out, float **subject_mask, int32_t *smw, int32_t *smh);
#endif

// -- cache path helpers -----------------------------------------------------

static gboolean _vision_cache_dir(char *dir, const size_t size)
{
  char cachedir[PATH_MAX] = { 0 };
  dt_loc_get_user_cache_dir(cachedir, sizeof(cachedir));
  snprintf(dir, size, "%s/vision", cachedir);
  return g_mkdir_with_parents(dir, 0700) == 0 || errno == EEXIST;
}

static void _vision_cache_key(const char *path, char *key, const size_t size)
{
  GStatBuf st;
  guint64 mtime = 0;
  if(g_stat(path, &st) == 0) mtime = (guint64)st.st_mtime;
  gchar *uniq = g_strdup_printf("%s|%" G_GUINT64_FORMAT "|%d", path, mtime,
                                DT_VISION_SCHEMA_VERSION);
  gchar *sha = g_compute_checksum_for_string(G_CHECKSUM_SHA1, uniq, -1);
  snprintf(key, size, "%s", sha);
  g_free(uniq);
  g_free(sha);
}

static void _vision_cache_paths(const char *key, char *json_path, char *mask_path,
                                char *skin_path, const size_t size)
{
  char dir[PATH_MAX];
  _vision_cache_dir(dir, sizeof(dir));
  snprintf(json_path, size, "%s/%s.json", dir, key);
  snprintf(mask_path, size, "%s/%s.mask", dir, key);
  snprintf(skin_path, size, "%s/%s.skin", dir, key);
}

// unique temp sibling for cache persists: the darkroom runs its full,
// preview and preview2 pipes on concurrent worker threads, and a bare
// pid collides between them. interleaved writes corrupt the json, and
// the cache-hit path never re-validates, so one corrupt file fails
// vision for that image permanently (until a manual purge)
static gchar *_vision_tmp_path(const char *final_path)
{
  static gint seq = 0;
  return g_strdup_printf("%s.tmp.%d.u%u", final_path, (int)getpid(),
                         (guint)g_atomic_int_add(&seq, 1));
}

// Persist the skin map the BiSeNet pass produced.
//
// Until now the parser ran inside dt_vision_get_exclusion_mask(), after
// dt_vision_analyze() had already returned from its cache, so the result
// lived in memory only: every restart, and every pipe that rebuilt its
// piece data, paid for a full ONNX run again. This writes it where the
// analyzer's own cache looks for it.
//
// Quantized to one byte per pixel, following lightcraft's SegMask
// (crates/develop/src/segmask.rs): 512x288 becomes 147 KB instead of
// 590 KB of floats, which matters because the vision cache is pruned by
// size and this is the largest thing in it. The consumer samples with
// bilinear interpolation, so 1/255 of a level is far below anything the
// mask decides.
static void _vision_write_skin(const char *skin_path, const float *skin,
                               const int w, const int h)
{
  if(!skin || w < 1 || h < 1) return;
  const size_t n = (size_t)w * h;
  uint8_t *q = g_try_malloc(n);
  if(!q) return;
  for(size_t k = 0; k < n; k++)
  {
    const float v = CLAMP(skin[k], 0.0f, 1.0f);
    q[k] = (uint8_t)(v * 255.0f + 0.5f);
  }
  gchar *tmps = _vision_tmp_path(skin_path);
  FILE *f = g_fopen(tmps, "wb");
  if(f)
  {
    const int32_t dims[3] = { w, h, 1 };   // 1 = one byte per pixel
    if(fwrite(dims, sizeof(int32_t), 3, f) == 3 && fwrite(q, 1, n, f) == n)
      g_rename(tmps, skin_path);
    fclose(f);
  }
  g_free(tmps);
  g_free(q);
}

// delete oldest files until the dir is under quota
static int _fentry_cmp(const void *a, const void *b)
{
  const struct { gchar *path; guint64 mtime; } *ea = a, *eb = b;
  return ea->mtime < eb->mtime ? -1 : ea->mtime > eb->mtime ? 1 : 0;
}

static void _vision_cache_prune(void)
{
  char dir[PATH_MAX];
  if(!_vision_cache_dir(dir, sizeof(dir))) return;
  GDir *gdir = g_dir_open(dir, 0, NULL);
  if(!gdir) return;
  typedef struct { gchar *path; guint64 mtime; guint64 size; } fentry_t;
  GList *entries = NULL;
  guint64 total = 0;
  const gchar *name;
  while((name = g_dir_read_name(gdir)))
  {
    gchar *full = g_build_filename(dir, name, NULL);
    GStatBuf st;
    if(g_stat(full, &st) == 0)
    {
      fentry_t *e = g_new(fentry_t, 1);
      e->path = full;
      e->mtime = (guint64)st.st_mtime;
      e->size = (guint64)st.st_size;
      total += e->size;
      entries = g_list_prepend(entries, e);
    }
    else
      g_free(full);
  }
  g_dir_close(gdir);
  if(total > DT_VISION_CACHE_QUOTA)
  {
    entries = g_list_sort(entries, _fentry_cmp);
    for(GList *l = entries; l && total > DT_VISION_CACHE_QUOTA; l = g_list_next(l))
    {
      fentry_t *e = l->data;
      g_unlink(e->path);
      total -= e->size;
    }
  }
  g_list_free_full(entries, g_free);
}

// rotated, long-edge-capped RGB thumbnail (3bpp): shared by the native
// analyzer and the skin parser. caller frees with free().
static uint8_t *_rotated_rgb_thumb(const char *path, const int32_t imgid,
                                   int *out_w, int *out_h)
{
  uint8_t *thumb = NULL;
  int32_t tw = 0, th = 0;
  dt_colorspaces_color_profile_type_t cs = DT_COLORSPACE_SRGB;
  if(dt_imageio_large_thumbnail(path, &thumb, &tw, &th, &cs)) return NULL;
  if(!thumb || tw <= 0 || th <= 0)
  {
    dt_free_align(thumb);
    return NULL;
  }

  // NOTE: the thumbnail buffer is RGBX, 4 bytes per pixel (imageio_jpeg
  // decompresses to JCS_EXT_RGBX)

  // the embedded thumbnail is unrotated; rotate to the displayed
  // orientation (Vision wants upright faces) and cap the long edge --
  // landmark geometry only needs the normalized coords, not 50MP
  dt_image_t *imgc = dt_image_cache_get(imgid, 'r');
  const dt_image_orientation_t ori = imgc->orientation;
  dt_image_cache_read_release(imgc);

  const int swap = ori & ORIENTATION_SWAP_XY;
  const int fw = swap ? th : tw;
  const int fh = swap ? tw : th;
  uint8_t *rotated = (uint8_t *)malloc((size_t)fw * fh * 4);
  if(!rotated)
  {
    dt_free_align(thumb);
    return NULL;
  }
  // flip the 4-byte pixels; the rotation output is packed 4bpp
  dt_imageio_flip_buffers((char *)rotated, (const char *)thumb, 4, tw, th, tw, th,
                          (size_t)tw * 4, ori);
  dt_free_align(thumb);

  // downsample (nearest) to a 2000 long edge and repack to 3bpp RGB
  int vw = fw, vh = fh;
  const int long_edge = 2000;
  if(MAX(fw, fh) > long_edge)
  {
    if(fw >= fh)
    {
      vw = long_edge;
      vh = MAX(1, (int)((int64_t)fh * long_edge / fw));
    }
    else
    {
      vh = long_edge;
      vw = MAX(1, (int)((int64_t)fw * long_edge / fh));
    }
  }
  uint8_t *vin = (uint8_t *)malloc((size_t)vw * vh * 3);
  if(!vin)
  {
    free(rotated);
    return NULL;
  }
  for(int y = 0; y < vh; y++)
    for(int x = 0; x < vw; x++)
    {
      const int sx = (int)((int64_t)x * fw / vw);
      const int sy = (int)((int64_t)y * fh / vh);
      memcpy(vin + ((size_t)y * vw + x) * 3, rotated + ((size_t)sy * fw + sx) * 4, 3);
    }
  free(rotated);
  *out_w = vw;
  *out_h = vh;
  return vin;
}

// -- analyze ------------------------------------------------------------------

int dt_vision_analyze(int32_t imgid, dt_vision_result_t **out)
{
  *out = NULL;
  char path[PATH_MAX] = { 0 };
  dt_image_full_path(imgid, path, sizeof(path), NULL);
  if(!path[0]) return DT_VISION_UNSUPPORTED;

  char key[64];
  _vision_cache_key(path, key, sizeof(key));
  char json_path[PATH_MAX], mask_path[PATH_MAX], skin_path[PATH_MAX];
  _vision_cache_paths(key, json_path, mask_path, skin_path, sizeof(json_path));

  dt_vision_result_t *r = g_new0(dt_vision_result_t, 1);
  float *skinmask = NULL;
  int32_t kmw = 0, kmh = 0;

  // cache hit?
  if(g_file_test(json_path, G_FILE_TEST_EXISTS))
  {
    gchar *json = NULL;
    if(g_file_get_contents(json_path, &json, NULL, NULL))
    {
      r->json = g_steal_pointer(&json);
      GStatBuf st;
      if(g_stat(mask_path, &st) == 0 && st.st_size > 8)
      {
        FILE *f = g_fopen(mask_path, "rb");
        if(f)
        {
          int32_t dims[2] = { 0, 0 };
          if(fread(dims, sizeof(int32_t), 2, f) == 2 && dims[0] > 0 && dims[1] > 0)
          {
            const size_t n = (size_t)dims[0] * dims[1];
            r->subject_mask = (float *)malloc(n * sizeof(float));
            if(r->subject_mask
               && fread(r->subject_mask, sizeof(float), n, f) == n)
            {
              r->subject_w = dims[0];
              r->subject_h = dims[1];
            }
            else if(r->subject_mask)
            {
              free(r->subject_mask);
              r->subject_mask = NULL;
            }
          }
          fclose(f);
        }
      }
      if(g_stat(skin_path, &st) == 0 && st.st_size > 16)
      {
        FILE *f = g_fopen(skin_path, "rb");
        if(f)
        {
          // two formats: the original {w, h, floats} and the quantized
          // {w, h, 1, bytes} this now writes. The third word is the
          // marker, so an old cache file still loads (and is rewritten
          // on the next miss rather than being discarded).
          int32_t dims[3] = { 0, 0, 0 };
          const size_t rd = fread(dims, sizeof(int32_t), 3, f);
          const int fw = dims[0], fh = dims[1];
          if(rd >= 2 && fw > 0 && fh > 0 && (size_t)fw * fh < (size_t)1 << 26)
          {
            const size_t n = (size_t)fw * fh;
            r->skin_mask = g_try_malloc0(n * sizeof(float));
            if(r->skin_mask)
            {
              if(rd == 3 && dims[2] == 1)
              {
                uint8_t *q = g_try_malloc(n);
                if(q && fread(q, 1, n, f) == n)
                {
                  for(size_t k = 0; k < n; k++) r->skin_mask[k] = q[k] / 255.0f;
                  r->skin_w = fw;
                  r->skin_h = fh;
                }
                else
                {
                  g_free(r->skin_mask);
                  r->skin_mask = NULL;
                }
                g_free(q);
              }
              else
              {
                // legacy float format: rewind past the two ints
                rewind(f);
                int32_t old[2];
                if(fread(old, sizeof(int32_t), 2, f) == 2
                   && fread(r->skin_mask, sizeof(float), n, f) == n)
                {
                  r->skin_w = fw;
                  r->skin_h = fh;
                }
                else
                {
                  g_free(r->skin_mask);
                  r->skin_mask = NULL;
                }
              }
            }
          }
          fclose(f);
        }
      }
      *out = r;
      return DT_VISION_OK;
    }
    g_free(r->json);
    memset(r, 0, sizeof(*r));
  }

// cache miss: run the native analyzer on the embedded thumbnail
#ifdef __APPLE__
  int vw = 0, vh = 0;
  uint8_t *vin = _rotated_rgb_thumb(path, imgid, &vw, &vh);
  if(!vin) goto unsupported;
  const int in_stride = vw * 3;

  // per-face BiSeNet class maps are computed lazily in
  // dt_vision_get_exclusion_mask (the face rects live there)

  char *json = NULL;
  float *smask = NULL;
  int32_t smw = 0, smh = 0;
  if(dt_vision_analyze_native(vin, vw, vh, in_stride, &json, &smask, &smw, &smh))
  {
    g_free(skinmask);
    free(vin);
    free(json);
    goto unsupported;
  }
  free(vin);

  // persist (the dir already exists: _vision_cache_paths created it)
  {
    gchar *tmpj = _vision_tmp_path(json_path);
    FILE *f = g_fopen(tmpj, "wb");
    if(f)
    {
      fwrite(json, 1, strlen(json), f);
      fclose(f);
      g_rename(tmpj, json_path);
    }
    g_free(tmpj);
    if(smask && smw > 0 && smh > 0)
    {
      gchar *tmpm = _vision_tmp_path(mask_path);
      FILE *fm = g_fopen(tmpm, "wb");
      if(fm)
      {
        const int32_t dims[2] = { smw, smh };
        fwrite(dims, sizeof(int32_t), 2, fm);
        fwrite(smask, sizeof(float), (size_t)smw * smh, fm);
        fclose(fm);
        g_rename(tmpm, mask_path);
      }
      g_free(tmpm);
      // ownership stays with the caller's result: freeing here would
      // leave r->subject_mask dangling and crash the first pipe run
      // that consumes the freshly analyzed image
    }
    if(skinmask)
    {
      gchar *tmps = _vision_tmp_path(skin_path);
      FILE *fs = g_fopen(tmps, "wb");
      if(fs)
      {
        const int32_t dims[2] = { kmw, kmh };
        fwrite(dims, sizeof(int32_t), 2, fs);
        fwrite(skinmask, sizeof(float), (size_t)kmw * kmh, fs);
        fclose(fs);
        g_rename(tmps, skin_path);
      }
      g_free(tmps);
    }
    _vision_cache_prune();
  }

  r->json = json;
  r->subject_mask = smask;
  r->subject_w = smw;
  r->subject_h = smh;
  r->skin_mask = skinmask;
  r->skin_w = kmw;
  r->skin_h = kmh;
  *out = r;
  return DT_VISION_OK;

unsupported:
  g_free(skinmask);
  free(vin);
  g_free(r);
  return DT_VISION_UNSUPPORTED;
#else
  g_free(r);
  return DT_VISION_UNSUPPORTED;
#endif
}

void dt_vision_result_free(dt_vision_result_t *r)
{
  if(!r) return;
  g_free(r->json);
  free(r->subject_mask);
  g_free(r->skin_mask);
  g_free(r);
}

// -- face contour for reshaping ------------------------------------------------

int dt_vision_get_face_contour(int32_t imgid, float **pts, int32_t *n,
                               float *cx, float *cy)
{
  *pts = NULL;
  *n = 0;
  *cx = 0.0f;
  *cy = 0.0f;
  dt_vision_result_t *r = NULL;
  if(dt_vision_analyze(imgid, &r) != DT_VISION_OK || !r || !r->json)
  {
    dt_vision_result_free(r);
    return DT_VISION_UNSUPPORTED;
  }

  JsonParser *parser = json_parser_new();
  GError *err = NULL;
  if(!json_parser_load_from_data(parser, r->json, -1, &err))
  {
    g_clear_error(&err);
    g_object_unref(parser);
    dt_vision_result_free(r);
    return DT_VISION_ERROR;
  }
  JsonNode *root = json_parser_get_root(parser);
  JsonObject *obj = json_node_get_object(root);
  if(!json_object_has_member(obj, "faces"))
  {
    g_object_unref(parser);
    dt_vision_result_free(r);
    return DT_VISION_UNSUPPORTED;
  }
  JsonArray *faces = json_object_get_array_member(obj, "faces");
  if(json_array_get_length(faces) < 1)
  {
    g_object_unref(parser);
    dt_vision_result_free(r);
    return DT_VISION_UNSUPPORTED;
  }
  JsonObject *faceo = json_array_get_object_element(faces, 0);
  if(!json_object_has_member(faceo, "regions"))
  {
    g_object_unref(parser);
    dt_vision_result_free(r);
    return DT_VISION_UNSUPPORTED;
  }
  JsonObject *regs = json_object_get_object_member(faceo, "regions");
  if(!json_object_has_member(regs, "faceContour"))
  {
    g_object_unref(parser);
    dt_vision_result_free(r);
    return DT_VISION_UNSUPPORTED;
  }
  JsonArray *contour = json_object_get_array_member(regs, "faceContour");
  const guint cnt = json_array_get_length(contour);
  if(cnt < 3)
  {
    g_object_unref(parser);
    dt_vision_result_free(r);
    return DT_VISION_UNSUPPORTED;
  }

  float *out_pts = g_try_malloc((size_t)cnt * 2 * sizeof(float));
  if(!out_pts)
  {
    g_object_unref(parser);
    dt_vision_result_free(r);
    return DT_VISION_ERROR;
  }
  double sx = 0.0, sy = 0.0;
  for(guint i = 0; i < cnt; i++)
  {
    JsonArray *p = json_array_get_array_element(contour, i);
    const double x = json_array_get_double_element(p, 0);
    const double y = json_array_get_double_element(p, 1);
    out_pts[2 * i] = (float)x;
    out_pts[2 * i + 1] = (float)y;
    sx += x;
    sy += y;
  }
  *pts = out_pts;
  *n = (int32_t)cnt;
  *cx = (float)(sx / cnt);
  *cy = (float)(sy / cnt);
  g_object_unref(parser);
  dt_vision_result_free(r);
  return DT_VISION_OK;
}

// canonical slot order for dt_vision_get_body_joints(); the names match
// the VNHumanBodyPoseObservation joint keys written by vision_osx.mm
static const char *joint_names[DT_VISION_N_JOINTS] = {
  "neck", "root",
  "leftShoulder", "rightShoulder",
  "leftHip", "rightHip",
  "leftKnee", "rightKnee",
  "leftAnkle", "rightAnkle",
  "leftElbow", "rightElbow",
  "leftWrist", "rightWrist"
};

int dt_vision_get_body_joints(int32_t imgid, float **joints)
{
  *joints = NULL;
  dt_vision_result_t *r = NULL;
  if(dt_vision_analyze(imgid, &r) != DT_VISION_OK || !r || !r->json)
  {
    dt_vision_result_free(r);
    return DT_VISION_UNSUPPORTED;
  }

  JsonParser *parser = json_parser_new();
  GError *err = NULL;
  if(!json_parser_load_from_data(parser, r->json, -1, &err))
  {
    g_clear_error(&err);
    g_object_unref(parser);
    dt_vision_result_free(r);
    return DT_VISION_ERROR;
  }
  JsonObject *obj = json_node_get_object(json_parser_get_root(parser));
  if(!json_object_has_member(obj, "joints"))
  {
    g_object_unref(parser);
    dt_vision_result_free(r);
    return DT_VISION_UNSUPPORTED;
  }
  JsonObject *jo = json_object_get_object_member(obj, "joints");

  // fixed-slot triplets (x, y, confidence); x/y flipped to TOP-left --
  // the json stores the raw Vision bottom-left values here, unlike the
  // face regions which the analyzer flips at write time
  float *out = malloc((size_t)DT_VISION_N_JOINTS * 3 * sizeof(float));
  if(!out)
  {
    g_object_unref(parser);
    dt_vision_result_free(r);
    return DT_VISION_ERROR;
  }
  for(int s = 0; s < DT_VISION_N_JOINTS; s++)
  {
    out[3 * s] = NAN;
    out[3 * s + 1] = NAN;
    out[3 * s + 2] = 0.0f;
    if(json_object_has_member(jo, joint_names[s]))
    {
      JsonArray *p = json_object_get_array_member(jo, joint_names[s]);
      if(json_array_get_length(p) >= 2)
      {
        out[3 * s] = (float)json_array_get_double_element(p, 0);
        out[3 * s + 1] = 1.0f - (float)json_array_get_double_element(p, 1);
        out[3 * s + 2] = json_array_get_length(p) >= 3
                           ? (float)json_array_get_double_element(p, 2)
                           : 0.0f;
      }
    }
  }
  g_object_unref(parser);
  dt_vision_result_free(r);
  *joints = out;
  return DT_VISION_OK;
}

int dt_vision_get_subject_mask(int32_t imgid, float **mask, int32_t *mw, int32_t *mh)
{
  *mask = NULL;
  *mw = 0;
  *mh = 0;
  dt_vision_result_t *r = NULL;
  if(dt_vision_analyze(imgid, &r) != DT_VISION_OK || !r || !r->subject_mask)
  {
    dt_vision_result_free(r);
    return DT_VISION_UNSUPPORTED;
  }
  const size_t n = (size_t)r->subject_w * r->subject_h;
  float *out = malloc(n * sizeof(float));
  if(!out)
  {
    dt_vision_result_free(r);
    return DT_VISION_ERROR;
  }
  memcpy(out, r->subject_mask, n * sizeof(float));
  const int32_t w = r->subject_w, h = r->subject_h;
  dt_vision_result_free(r);
  *mask = out;
  *mw = w;
  *mh = h;
  return DT_VISION_OK;
}

// -- exclusion mask ------------------------------------------------------------

// soft disc splat: 1 inside 0.75r, cosine falloff to r, max-blended
static void _splat_disc(float *mask, const int mw, const int mh, const float cx,
                       const float cy, const float r_px)
{
  const int x0 = MAX(0, (int)floorf((cx - r_px)));
  const int x1 = MIN(mw - 1, (int)ceilf((cx + r_px)));
  const int y0 = MAX(0, (int)floorf((cy - r_px)));
  const int y1 = MIN(mh - 1, (int)ceilf((cy + r_px)));
  for(int y = y0; y <= y1; y++)
    for(int x = x0; x <= x1; x++)
    {
      const float dx = x - cx, dy = y - cy;
      const float d = sqrtf(dx * dx + dy * dy);
      float v = 0.0f;
      if(d <= 0.75f * r_px)
        v = 1.0f;
      else if(d < r_px)
        v = 0.5f * (1.0f + cosf((float)M_PI * (d - 0.75f * r_px) / (0.25f * r_px)));
      if(v > mask[(size_t)y * mw + x]) mask[(size_t)y * mw + x] = v;
    }
}

// normalized (bottom-left) coords -> mask px (y flipped back to top-left)
static void _region_to_mask(JsonArray *arr, const int mw, const int mh, float *mask,
                           const float r_px)
{
  const guint n = json_array_get_length(arr);
  if(n < 1) return;
  // discs along the polyline and along the closing segment: eye/lip
  // contours are closed, brows are open -- the closing disc on a brow
  // lands on the brow itself, harmless for protection
  for(guint i = 0; i <= n; i++)
  {
    JsonArray *p = json_array_get_array_element(arr, i % n);
    JsonArray *q = json_array_get_array_element(arr, (i + 1) % n);
    if(!p || !q) break;
    const double px = json_array_get_double_element(p, 0);
    const double py = json_array_get_double_element(p, 1);
    const double qx = json_array_get_double_element(q, 0);
    const double qy = json_array_get_double_element(q, 1);
    const int steps = 1 + (int)sqrtf((float)((qx - px) * (qx - px) + (qy - py) * (qy - py)))
                            / 0.004f;
    for(int s = 0; s <= steps; s++)
    {
      const float t = (float)s / steps;
      const float cx = (px + (qx - px) * t) * mw;
      // stored y is TOP-left normalized: raster rows directly
      const float cy = (float)(py + (qy - py) * t) * mh;
      _splat_disc(mask, mw, mh, cx, cy, r_px);
    }
  }
}

// Raster width for the exclusion maps, grown so the face stays resolvable.
//
// The landmark discs and their halos are sized from the FACE diagonal, but
// the raster runs at a fixed 512 columns whatever the framing. On a
// full-body shot the face lands on a 52x47 patch and a 0.30*face_diag eye
// halo alone is a third of the face's width, so protect saturated the
// whole face box (measured 0.91 mean) and both repair sliders and the
// smoothing slider had nothing left to act on. Scaling the raster with the
// face keeps the geometry proportionate; the cap keeps a close-up from
// asking for a gigabyte of mask.
static int _excl_width_for(JsonNode *root, const int img_w)
{
  int w = DT_VISION_EXCL_WIDTH;
  if(img_w <= 0) return w;
  JsonArray *faces
      = json_object_get_array_member(json_node_get_object(root), "faces");
  if(!faces) return w;
  // the largest face decides: a group shot should not shrink the mask for
  // the one subject being retouched
  float best = 0.0f;
  const guint nf = json_array_get_length(faces);
  for(guint f = 0; f < nf; f++)
  {
    JsonObject *fo = json_array_get_object_element(faces, f);
    if(!fo) continue;
    JsonArray *rect = json_object_get_array_member(fo, "rect");
    if(!rect || json_array_get_length(rect) < 4) continue;
    // rect is normalized with a BOTTOM-left origin; only its size matters
    const float rw = json_array_get_double_element(rect, 2);
    const float rh = json_array_get_double_element(rect, 3);
    const float diag = sqrtf(rw * rw + rh * rh);
    if(diag > best) best = diag;
  }
  if(best <= 0.0f) return w;
  // the width that puts the face diagonal at DT_VISION_EXCL_MIN_FACE_PX
  const float want = DT_VISION_EXCL_MIN_FACE_PX / best;
  w = (int)(want + 0.5f);
  // round up to a multiple of 64: keeps the row stride friendly and makes
  // the value stable against landmark jitter between analyses
  w = ((w + 63) / 64) * 64;
  return CLAMPS(w, DT_VISION_EXCL_WIDTH, DT_VISION_EXCL_WIDTH_MAX);
}

// even-odd scanline fill of a closed polygon (normalized, top-left)
// into the mask
static void _fill_polygon(JsonArray *arr, const int mw, const int mh, float *mask)
{
  const guint n = json_array_get_length(arr);
  if(n < 3) return;
  float *xs = malloc(n * sizeof(float));
  float *ys = malloc(n * sizeof(float));
  if(!xs || !ys)
  {
    free(xs);
    free(ys);
    return;
  }
  float y0 = 1e9f, y1 = -1e9f;
  for(guint i = 0; i < n; i++)
  {
    JsonArray *p = json_array_get_array_element(arr, i);
    if(!p) continue;
    xs[i] = json_array_get_double_element(p, 0) * mw;
    ys[i] = json_array_get_double_element(p, 1) * mh;
    y0 = MIN(y0, ys[i]);
    y1 = MAX(y1, ys[i]);
  }
  const int iy0 = MAX(0, (int)floorf(y0));
  const int iy1 = MIN(mh - 1, (int)ceilf(y1));
  for(int y = iy0; y <= iy1; y++)
  {
    const float cy = y + 0.5f;
    float xint[64];
    int nx = 0;
    for(guint i = 0; i < n && nx < 64; i++)
    {
      const float ay = ys[i], by = ys[(i + 1) % n];
      if((ay <= cy && by > cy) || (by <= cy && ay > cy))
      {
        const float ax = xs[i], bx = xs[(i + 1) % n];
        xint[nx++] = ax + (cy - ay) * (bx - ax) / (by - ay);
      }
    }
    for(int i = 1; i < nx; i++)
    {
      const float v = xint[i];
      int j = i - 1;
      while(j >= 0 && xint[j] > v) { xint[j + 1] = xint[j]; j--; }
      xint[j + 1] = v;
    }
    for(int i = 0; i + 1 < nx; i += 2)
    {
      const int xa = MAX(0, (int)ceilf(xint[i]));
      const int xb = MIN(mw - 1, (int)floorf(xint[i + 1]));
      for(int x = xa; x <= xb; x++) mask[(size_t)y * mw + x] = 1.0f;
    }
  }
  free(xs);
  free(ys);
}

static void _region_stats(JsonArray *arr, const int mw, const int mh, float *cx,
                          float *cy, float *diag_px, float *height,
                          float *short_px)
{
  const guint n = json_array_get_length(arr);
  float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f, sx = 0.0f, sy = 0.0f;
  guint m = 0;
  for(guint i = 0; i < n; i++)
  {
    JsonArray *p = json_array_get_array_element(arr, i);
    if(!p) continue;
    const float x = json_array_get_double_element(p, 0);
    const float y = json_array_get_double_element(p, 1);
    x0 = MIN(x0, x); x1 = MAX(x1, x);
    y0 = MIN(y0, y); y1 = MAX(y1, y);
    sx += x; sy += y; m++;
  }
  if(!m) { *diag_px = 0.0f; *height = 0.0f; *cx = 0.0f; *cy = 0.0f; *short_px = 0.0f; return; }
  *cx = (sx / m) * mw;
  *cy = (sy / m) * mh;          // raster rows (top-left origin)
  const float bbox_w = (x1 - x0) * mw;
  const float bbox_h = (y1 - y0) * mh;
  *diag_px = sqrtf(bbox_w * bbox_w + bbox_h * bbox_h);
  *height = y1 - y0;
  *short_px = MIN(bbox_w, bbox_h);
}

// splat one landmark region. radius adapts to the region's own size
// (0.55x bbox diagonal) -- a global constant cannot fit both a tight
// face crop and a wide environmental portrait. Eyes additionally get a
// big centroid disc and a second disc shifted toward the brow: the
// upper LASH band sits ABOVE the eye contour, outside a contour-hugging
// disc, and that is exactly what user testing flagged as unprotected.
static void _splat_region(JsonArray *arr, const int mw, const int mh, float *mask,
                          const gboolean is_eye, const float face_diag)
{
  float cx, cy, diag, hh, shortp;
  _region_stats(arr, mw, mh, &cx, &cy, &diag, &hh, &shortp);
  // radius from the SHORT side of the landmark's box, not its diagonal.
  // an eyebrow is 58 px wide but 25 px tall, so 0.55*diag gave it a 35 px
  // disc for a 12 px-thick line: the six landmark regions then summed to
  // 58% of the face box before any overlap, and protect saturated the face
  // (measured excl 0.91 mean inside it, sliders dead). the short side is
  // the line's own thickness, which is what the disc has to cover.
  const float r = MAX(3.0f, 0.80f * MAX(shortp, 0.25f * diag));
  _region_to_mask(arr, mw, mh, mask, r);
  if(is_eye && diag > 0.0f)
  {
    // lash band: ABOVE the contour toward the brow in image space, i.e.
    // SMALLER raster rows (cy is already in flipped row space)
    // protective halo. The eye contour itself only covers lids and the
    // eyeball; three rounds of user testing still called the eye area
    // under-protected, and the reason is that the halo was sized from
    // the EYE, not from the FACE. An eye contour is ~0.03 of the frame
    // diagonal, so a 1.05x halo covered barely a lash line, while the
    // under-eye boost band below reaches 0.038 of the FRAME height --
    // the protection ended roughly where the boost began, and small
    // faces lost the overlap entirely.
    //
    // Size it from the face contour so it scales with the subject rather
    // than the frame. The coefficient is bounded by ANATOMY, not taste:
    // two discs of 0.30*face_diag cover 118% of a normal face box, so at
    // that size the protection has no face left to act on -- measured on a
    // full-body portrait: excl 0.91 mean inside the face box, both repair
    // sliders and the smoothing slider effectively off. 0.16 puts the two
    // discs at ~34% of the face (overlap included), which still holds the
    // lid, the lashes and the inner corner the earlier round was about,
    // while leaving the cheeks, the forehead and the chin free.
    //
    // The eye-relative term keeps a large eye from getting a
    // proportionally small halo; the floor keeps a tiny one from
    // collapsing to nothing.
    //
    // The eye term used to be 1.45*diag, which on an ordinary eye (diag 35
    // raster px) is a 51 px disc -- wider than the eye box itself and wide
    // enough to cover the whole cheek apple, the one region a portrait
    // retouch is for. It dominated the face-relative term through MAX, so
    // tuning that term had no effect at all. 0.85 reaches the socket rim
    // plus the lashes and stops there.
    {
      const float halo = MAX(MAX(0.85f * diag, 0.16f * face_diag), 0.012f * (float)mw);
      _splat_disc(mask, mw, mh, cx, cy, halo);
      // brow / lash band above the eye, same scale
      _splat_disc(mask, mw, mh, cx, cy - 0.55f * hh * mh, 0.85f * halo);
    }
  }
}
// D17 resident raster dump: DT_DUMP_MASKS=<dir> writes the protection,
// boost and repair-domain rasters as PGM for diagnosis. kept permanently:
// every repair round reuses it. best-effort: a failed write never fails
// the pipe
static void _dump_pgm(const char *dir, const int32_t imgid, const char *tag,
                      const float *raster, const int w, const int h)
{
  if(!dir || !raster || w < 1 || h < 1) return;
  char fn[PATH_MAX];
  snprintf(fn, sizeof(fn), "%s/vision_%d_%s.pgm", dir, imgid, tag);
  FILE *f = g_fopen(fn, "wb");
  if(!f) return;
  fprintf(f, "P5\n%d %d\n255\n", w, h);
  for(int k = 0; k < w * h; k++)
  {
    const float v = CLAMP(raster[k], 0.0f, 1.0f);
    fputc((int)(v * 255.0f + 0.5f), f);
  }
  fclose(f);
}


int dt_vision_get_exclusion_mask(int32_t imgid, float **mask, int32_t *mw, int32_t *mh,
                                 float **boost, int32_t *bw, int32_t *bh,
                                 float **hard)
{
  *mask = NULL;
  *mw = 0;
  *mh = 0;
  if(hard) *hard = NULL;
  if(boost) *boost = NULL;
  if(bw) *bw = 0;
  if(bh) *bh = 0;
  char path[PATH_MAX] = { 0 };
  dt_image_full_path(imgid, path, sizeof(path), NULL);
  dt_vision_result_t *r = NULL;
  if(dt_vision_analyze(imgid, &r) != DT_VISION_OK || !r || !r->json) 
  {
    dt_vision_result_free(r);
    return DT_VISION_UNSUPPORTED;
  }

  JsonParser *parser = json_parser_new();
  GError *err = NULL;
  if(!json_parser_load_from_data(parser, r->json, -1, &err))
  {
    g_clear_error(&err);
    g_object_unref(parser);
    dt_vision_result_free(r);
    return DT_VISION_ERROR;
  }
  JsonNode *root = json_parser_get_root(parser);
  const int img_w = json_object_get_int_member(json_node_get_object(root), "width");
  const int img_h = json_object_get_int_member(json_node_get_object(root), "height");
  const int emw = _excl_width_for(root, img_w);
  const int emh = img_w > 0 ? MAX(8, (int)((int64_t)emw * img_h / img_w)) : 288;

  float *m = (float *)calloc((size_t)emw * emh, sizeof(float));
  float *face = (float *)calloc((size_t)emw * emh, sizeof(float));
  float *face_core = (float *)calloc((size_t)emw * emh, sizeof(float));
  float *boostm = (float *)calloc((size_t)emw * emh, sizeof(float));
  // snapshot of the landmark/semantic protection, taken before the face
  // oval is folded in, so the boost band can tell "a real feature protects
  // this pixel" from "the oval protects everything outside the face"
  float *lmk_prot = (float *)calloc((size_t)emw * emh, sizeof(float));
  // the slider-independent half of the protection: outside the face oval
  // plus the strand ring, filled in when the oval is folded in
  float *hprot = hard ? (float *)calloc((size_t)emw * emh, sizeof(float)) : NULL;
  gboolean have_boost_src = FALSE;
  if(!m || !face || !face_core || !boostm || !lmk_prot || (hard && !hprot))
  {
    free(m);
    free(face);
    free(face_core);
    free(boostm);
    free(lmk_prot);
    free(hprot);
    g_object_unref(parser);
    dt_vision_result_free(r);
    return DT_VISION_ERROR;
  }

  // smoothing domain decisions, from three rounds of user testing:
  // 1. nothing outside the PERSON is ever touched (the hand-outline
  //    bleed onto the background) -- the subject silhouette is a hard
  //    protection below;
  // 2. hair, fur trim, fabric weave and dots are NOT a legal domain --
  //    and no LOCAL statistic can tell them from skin on real photos
  //    (measured: cheek high-band energy 0.0202 vs brown hair 0.0190 --
  //    the histograms fully overlap), so the default domain is the FACE
  //    oval (faceContour filled, rim dilated so jaw/hairline boundary
  //    strands land in the protection band instead of the fuzz zone);
  // 3. eyes, brows and lips are always protected discs.
  // Face-domain-first also matches how portrait retouching is actually
  // used; a drawn blending mask can still be layered on top by the user
  // for anything else.
  JsonArray *faces = json_object_get_array_member(json_node_get_object(root), "faces");
  gboolean have_face = FALSE;
  if(faces)
  {
    // eyes and brows, plus the lips as a rim-only guard (see below). the NOSE
    // is left to the smoothing: its disc was eating the nose sides and the
    // cheek apple. the eyes keep theirs because the lash line and the socket
    // rim read as structure the guided band would otherwise smear; the brows
    // keep theirs for the same reason, the hairs there are hard edges that
    // halo when smoothed.
    static const gchar *regions[] = { "leftEye", "rightEye", "leftEyebrow",
                                      "rightEyebrow" };
    const guint nf = json_array_get_length(faces);
    for(guint f = 0; f < nf; f++)
    {
      JsonObject *faceo = json_array_get_object_element(faces, f);
      JsonObject *regs = json_object_get_object_member(faceo, "regions");
      if(!regs) continue;
      JsonArray *contour = json_object_get_array_member(regs, "faceContour");
      // face diagonal, also used to size the eye halo: 0 without a
      // contour, in which case the halo falls back to its eye-relative
      // size
      float fdiag_eye = 0.0f;
      if(contour && json_array_get_length(contour) >= 3)
      {
        _fill_polygon(contour, emw, emh, face);
        // Vision's faceContour has only 17 points and does not trace a closed
        // face: on the test portrait the rasterised fill covered 4.96% of the
        // raster where the face box alone is 6.5%, leaving a 40 px slot down
        // the centre. Everything in that slot -- the nose and the skin below
        // it -- read as "outside the face" and was protected by the geometric
        // half at any slider setting. Horizontal closing at 0.06 and 0.12 of
        // the face diagonal did not change the filled count at all, so the
        // gap is a property of the contour rather than a narrow notch.
        //
        // Fill the box as an ellipse as well and take the union. The contour
        // still decides the outline where it is correct; the ellipse only
        // guarantees that the interior has no holes, and it deliberately does
        // not reach past the contour's own bounding box, so the cheeks are not
        // enlarged.
        {
          float fcx, fcy, fdiag, fhh, fshort;
          _region_stats(contour, emw, emh, &fcx, &fcy, &fdiag, &fhh, &fshort);
          float bx0 = 1e9f, bx1 = -1e9f, by0 = 1e9f, by1 = -1e9f;
          const guint cn = json_array_get_length(contour);
          for(guint i = 0; i < cn; i++)
          {
            JsonArray *p = json_array_get_array_element(contour, i);
            if(!p) continue;
            const float px = json_array_get_double_element(p, 0) * emw;
            const float py = json_array_get_double_element(p, 1) * emh;
            bx0 = MIN(bx0, px); bx1 = MAX(bx1, px);
            by0 = MIN(by0, py); by1 = MAX(by1, py);
          }
          if(bx1 > bx0 && by1 > by0)
          {
            const float rx = 0.5f * (bx1 - bx0);
            const float ry = 0.5f * (by1 - by0);
            const float mx = 0.5f * (bx0 + bx1);
            const float my = 0.5f * (by0 + by1);
            const int ex0 = MAX(0, (int)bx0), ex1 = MIN(emw - 1, (int)bx1);
            const int ey0 = MAX(0, (int)by0), ey1 = MIN(emh - 1, (int)by1);
            for(int y = ey0; y <= ey1; y++)
              for(int x = ex0; x <= ex1; x++)
              {
                const float u = (x + 0.5f - mx) / MAX(1.0f, rx);
                const float v = (y + 0.5f - my) / MAX(1.0f, ry);
                if(u * u + v * v <= 1.0f && face[(size_t)y * emw + x] < 1.0f)
                  face[(size_t)y * emw + x] = 1.0f;
              }
          }
        }
        // keep the pre-dilation fill: the rim ring below protects only
        // the band around the oval, not the oval itself
        memcpy(face_core, face, (size_t)emw * emh * sizeof(float));
        if(g_getenv("DT_RINGDBG"))
        {
          size_t nfilled = 0;
          for(size_t kk = 0; kk < (size_t)emw * emh; kk++) if(face_core[kk] > 0.5f) nfilled++;
          dt_print(DT_DEBUG_ALWAYS, "[ringdbg] face_core covers %zu px = %.2f%% of %dx%d, contour pts=%d\n",
                   nfilled, 100.0 * (double)nfilled / (double)((size_t)emw * emh), emw, emh,
                   (int)json_array_get_length(contour));
        }
        float fcx, fcy, fdiag, fhh, fshort;
        _region_stats(contour, emw, emh, &fcx, &fcy, &fdiag, &fhh, &fshort);
        fdiag_eye = fdiag;
        const float dil = MAX(3.0f, 0.10f * fdiag);
        const guint n = json_array_get_length(contour);
        for(guint i = 0; i < n; i++)
        {
          JsonArray *p = json_array_get_array_element(contour, i);
          if(!p) continue;
          const float px = json_array_get_double_element(p, 0) * emw;
          const float py = json_array_get_double_element(p, 1) * emh;
          _splat_disc(face, emw, emh, px, py, dil);
        }
        have_face = TRUE;
      }
      for(guint ri = 0; ri < G_N_ELEMENTS(regions); ri++)
      {
        JsonArray *pts = json_object_get_array_member(regs, regions[ri]);
        if(pts)
        {
          _splat_region(pts, emw, emh, m,
                        strcmp(regions[ri], "leftEye") == 0
                          || strcmp(regions[ri], "rightEye") == 0,
                        fdiag_eye);
          // the eyes and brows belong to the slider-independent half too:
          // they are anatomy, not a preference, and with protect defaulting
          // to 0 an instance would otherwise smooth straight across them
          if(hprot)
            _splat_region(pts, emw, emh, hprot,
                          strcmp(regions[ri], "leftEye") == 0
                            || strcmp(regions[ri], "rightEye") == 0,
                          fdiag_eye);
        }
      }
      // aegyo-sal (卧蚕): the muscle ridge directly under the lower lid. It
      // reads as texture and the module smooths it flat, which makes the eye
      // look smaller -- reported with a markup of the band. Protected as a
      // bar under each eye, from the lid down about a third of the eye box,
      // and no wider than the eye itself so the cheek apple stays free.
      //
      // lips: only the RIM. smoothing the lips themselves is wanted, but the
      // band just above the upper lip and just below the lower lip is skin
      // that defines the mouth shape, and it was being flattened into the
      // surrounding cheek.
      {
        static const gchar *eye_regions[] = { "leftEye", "rightEye" };
        for(guint ei = 0; ei < G_N_ELEMENTS(eye_regions); ei++)
        {
          JsonArray *e = json_object_get_array_member(regs, eye_regions[ei]);
          if(!e || json_array_get_length(e) < 3) continue;
          float ex0 = 1e9f, ex1 = -1e9f, ey1 = -1e9f, ey0 = 1e9f;
          const guint en = json_array_get_length(e);
          for(guint i = 0; i < en; i++)
          {
            JsonArray *q = json_array_get_array_element(e, i);
            if(!q) continue;
            const float qx = json_array_get_double_element(q, 0);
            const float qy = json_array_get_double_element(q, 1);
            ex0 = MIN(ex0, qx); ex1 = MAX(ex1, qx);
            ey0 = MIN(ey0, qy); ey1 = MAX(ey1, qy);
          }
          if(ex1 <= ex0 || ey1 <= ey0) continue;
          const float eye_h = ey1 - ey0;
          // the ridge sits just below the lid; height is a third of the eye
          // box and the width is the eye box itself
          const int bx0 = MAX(0, (int)(ex0 * emw));
          const int bx1 = MIN(emw - 1, (int)(ex1 * emw));
          const int by0 = MAX(0, (int)((ey1 + 0.15f * eye_h) * emh));
          const int by1 = MIN(emh - 1, (int)((ey1 + 0.85f * eye_h) * emh));
          for(int y = by0; y <= by1; y++)
            for(int x = bx0; x <= bx1; x++)
            {
              // Taper on BOTH axes. Tapering only in x left a flat plateau
              // across the middle half of the band (`min(t,1-t)*4` saturates
              // at 1 from 0.25 to 0.75) with hard vertical sides, and the
              // band spans the whole eye box vertically with no falloff at
              // all -- together that read as a drawn rectangle in the
              // protection map, reported as an artifact. A cosine lobe
              // instead gives a soft ellipse with no straight edge.
              const float tx = (x - bx0 + 0.5f) / (float)MAX(1, bx1 - bx0 + 1);
              const float ty = (y - by0 + 0.5f) / (float)MAX(1, by1 - by0 + 1);
              const float ux = 2.0f * tx - 1.0f;
              const float uy = 2.0f * ty - 1.0f;
              const float rad = sqrtf(ux * ux + uy * uy);
              const float a = rad >= 1.0f ? 0.0f
                                         : 0.5f * (1.0f + cosf((float)M_PI * rad));
              const float v = 0.75f * a;
              if(v > m[(size_t)y * emw + x]) m[(size_t)y * emw + x] = v;
              // also into the slider-independent half: the aegyo-sal ridge
              // and the lip rim must stay protected even with "face feature
              // protect" at 0, which is now the module default. leaving them
              // in the slider half meant a fresh instance had protect 0 and
              // flattened both -- the report that came with the markup.
              if(hprot && v > hprot[(size_t)y * emw + x])
                hprot[(size_t)y * emw + x] = v;
            }
        }
        // lip rim: a band hugging the outside of the outer lip contour
        JsonArray *lips = json_object_get_array_member(regs, "outerLips");
        if(lips && json_array_get_length(lips) >= 3)
        {
          float lx0 = 1e9f, lx1 = -1e9f, ly0 = 1e9f, ly1 = -1e9f;
          const guint ln = json_array_get_length(lips);
          for(guint i = 0; i < ln; i++)
          {
            JsonArray *q = json_array_get_array_element(lips, i);
            if(!q) continue;
            const float qx = json_array_get_double_element(q, 0);
            const float qy = json_array_get_double_element(q, 1);
            lx0 = MIN(lx0, qx); lx1 = MAX(lx1, qx);
            ly0 = MIN(ly0, qy); ly1 = MAX(ly1, qy);
          }
          if(lx1 > lx0 && ly1 > ly0)
          {
            const float lip_h = ly1 - ly0;
            const float rim = MAX(2.0f, 0.45f * lip_h);   // raster px
            _region_to_mask(lips, emw, emh, m, rim);
            if(hprot) _region_to_mask(lips, emw, emh, hprot, rim);
            // the guard above and below the contour is 1.5 of the lip's own
            // HEIGHT, not a share of the frame. The first version used 0.075
            // of the frame, which on a close-up is 68 raster px: it reached
            // from under the nose to past the chin and protected the whole
            // centre of the face (measured 83% of the nose area protected).
            // 0.75 of the lip height was then too tight and left the skin
            // above the upper lip bare, so the band is set to 1.5 lip heights
            // -- 40 raster px here, which covers the philtrum and the chin
            // crease without touching the nose.
            // `lip_h` is already normalized, so `reach` stays normalized too:
            // dividing by emh here shrank the band to 4.9e-5 of the frame,
            // i.e. zero rows, which is why the skin above the upper lip came
            // back unprotected after the first correction.
            //
            // Asymmetric on purpose: upwards the philtrum is about one lip
            // height before the nose base, so 0.9 stops there (1.5 reached
            // 43% into the nose area), while below the lower lip the chin
            // crease needs the full 1.5.
            const float up_reach = 0.9f * lip_h;
            const float dn_reach = 1.5f * lip_h;
            const int bx0 = MAX(0, (int)(lx0 * emw));
            const int bx1 = MIN(emw - 1, (int)(lx1 * emw));
            const int by0 = MAX(0, (int)((ly0 - up_reach) * emh));
            const int by1 = MIN(emh - 1, (int)((ly1 + dn_reach) * emh));
            for(int y = by0; y <= by1; y++)
              for(int x = bx0; x <= bx1; x++)
              {
                // same soft ellipse as the aegyo-sal band above: the x-only
                // linear taper plateaued across the middle and left the
                // guard's sides straight, which read as a box around the
                // mouth in the protection map
                const float tx = (x - bx0 + 0.5f) / (float)MAX(1, bx1 - bx0 + 1);
                const float ty = (y - by0 + 0.5f) / (float)MAX(1, by1 - by0 + 1);
                const float ux = 2.0f * tx - 1.0f;
                const float uy = 2.0f * ty - 1.0f;
                const float rad = sqrtf(ux * ux + uy * uy);
                const float a = rad >= 1.0f ? 0.0f
                                           : 0.5f * (1.0f + cosf((float)M_PI * rad));
                const float v = 0.75f * a;
                if(v > m[(size_t)y * emw + x]) m[(size_t)y * emw + x] = v;
                if(hprot && v > hprot[(size_t)y * emw + x])
                  hprot[(size_t)y * emw + x] = v;
              }
          }
        }
      }
      // under-eye / nasolabial BOOST bands (Ali's mask2, inverted): the
      // attenuation runs STRONGER there, not weaker -- infraorbital and
      // nasolabial skin is exactly where the detail preserve threshold
      // leaves visible texture users call "tired eyes"
      {
        static const gchar *boost_regions[] = { "leftEye", "rightEye" };
        for(guint bi = 0; bi < G_N_ELEMENTS(boost_regions); bi++)
        {
          JsonArray *eregs = json_object_get_array_member(regs, boost_regions[bi]);
          if(!eregs || json_array_get_length(eregs) < 3) continue;
          float ex0 = 1e9f, ex1 = -1e9f, ey1 = -1e9f;
          const guint epn = json_array_get_length(eregs);
          for(guint i = 0; i < epn; i++)
          {
            JsonArray *q = json_array_get_array_element(eregs, i);
            if(!q) continue;
            const float qx = json_array_get_double_element(q, 0);
            const float qy = json_array_get_double_element(q, 1);
            ex0 = MIN(ex0, qx); ex1 = MAX(ex1, qx);
            ey1 = MAX(ey1, qy);
          }
          if(ex1 <= ex0) continue;
          // the band runs from just under the eye contour down across the
          // cheek apple. its depth used to be 0.038 of the FRAME height,
          // which on a full-body portrait is 76 frame pixels against a
          // 130-pixel-tall face -- the band collapsed to a single raster row
          // and the cheek apple, the one area the boost exists for, stayed
          // fully protected. Size it from the face instead: 0.30 of the face
          // diagonal reaches from the lower lid to the mouth corner.
          const float band_d
              = (fdiag_eye > 0.0f) ? 0.30f * fdiag_eye : 0.038f * (float)emh;
          const int bx0 = MAX(0, (int)((ex0 - 0.02f) * emw));
          const int bx1 = MIN(emw - 1, (int)((ex1 + 0.02f) * emw));
          const int by0 = MAX(0, (int)(ey1 * emh));
          const int by1 = MIN(emh - 1, (int)(ey1 * emh + band_d));
          for(int y = by0; y <= by1; y++)
            for(int x = bx0; x <= bx1; x++)
              boostm[(size_t)y * emw + x] = 0.7f;
        }
        // nasolabial: nose bottom point to each mouth corner, thin discs
        JsonArray *nose = json_object_get_array_member(regs, "nose");
        JsonArray *lips = json_object_get_array_member(regs, "outerLips");
        if(nose && lips && json_array_get_length(nose) > 0
           && json_array_get_length(lips) > 1)
        {
          float nx = 1e9f, ny = -1e9f;
          const guint nn = json_array_get_length(nose);
          for(guint i = 0; i < nn; i++)
          {
            JsonArray *q = json_array_get_array_element(nose, i);
            if(!q) continue;
            const float qy = json_array_get_double_element(q, 1);
            if(qy > ny)
            {
              ny = qy;
              nx = json_array_get_double_element(q, 0);
            }
          }
          float cx0 = 1e9f, cx1 = -1e9f, cy0 = 0.0f;
          const guint ln = json_array_get_length(lips);
          for(guint i = 0; i < ln; i++)
          {
            JsonArray *q = json_array_get_array_element(lips, i);
            if(!q) continue;
            const float qx = json_array_get_double_element(q, 0);
            if(qx < cx0) { cx0 = qx; cy0 = json_array_get_double_element(q, 1); }
            if(qx > cx1) { cx1 = qx; cy0 = json_array_get_double_element(q, 1); }
          }
          const float fr = MAX(3.0f, 0.012f * emh);
          if(nx < 1e8f && cx1 > cx0)
          {
            const float corners[2] = { cx0, cx1 };
            for(int side = 0; side < 2; side++)
            {
              const int steps = 8;
              for(int st = 0; st <= steps; st++)
              {
                const float tt = (float)st / steps;
                _splat_disc(boostm, emw, emh,
                            nx + (corners[side] - nx) * tt,
                            ny + (cy0 - ny) * tt, fr);
              }
            }
          }
        }
      }
      // bangs band: protect the fringe strip between the contour top and
      // the brow line when its measured raw-gradient energy says fringe
      // is actually there (a bare forehead must keep smoothing). The band
      // is stored normalized in TOP-left raster convention
      if(json_object_has_member(faceo, "bangs_energy")
         && json_object_get_double_member(faceo, "bangs_energy") > 0.010
         && json_object_has_member(faceo, "bangs_band"))
      {
        JsonArray *band = json_object_get_array_member(faceo, "bangs_band");
        if(band && json_array_get_length(band) == 4)
        {
          const int bx0 = MAX(0, (int)(json_array_get_double_element(band, 0) * emw));
          const int by0 = MAX(0, (int)(json_array_get_double_element(band, 1) * emh));
          const int bx1 = MIN(emw - 1, (int)(json_array_get_double_element(band, 2) * emw));
          const int by1 = MIN(emh - 1, (int)(json_array_get_double_element(band, 3) * emh));
          // the band is intersected with the face oval: its rectangle
          // spans the full contour width, and without the intersection
          // it covered the temples/upper cheeks on fringed portraits --
          // measured: the whole oval ended up protected
          for(int y = by0; y <= by1; y++)
            for(int x = bx0; x <= bx1; x++)
              if(face_core[(size_t)y * emw + x] > 0.5f)
                m[(size_t)y * emw + x] = 1.0f;
        }
      }
    }
  }
  // snapshot the landmark protection before the face oval is folded in:
  // beyond this point m[k] is 1.0 almost everywhere outside the face, which
  // would clear the whole boost band
  memcpy(lmk_prot, m, (size_t)emw * emh * sizeof(float));
  have_boost_src = TRUE;
  if(have_face)
  {
    // The smoothing domain is the FACE, not the person. An earlier round
    // opened it to "skin everywhere on the person" on the strength of one
    // report ("skin everywhere on the person is fair game"); later user
    // testing pointed at the hand's palm lines being smoothed and asked
    // for them to be left alone. Two constraints now agree: the palm has
    // no face in it, and retouching a portrait acts on the face. So the
    // area outside the face oval is protected, with the strand ring
    // (hairline stubble, jaw flyaways) protected a little harder on top.
    const size_t npx = (size_t)emw * emh;
    for(size_t k = 0; k < npx; k++)
    {
      const float ring = face[k] - face_core[k];
      const float outside = 1.0f - CLAMPF(face[k], 0.0f, 1.0f);
      const float prot = MAX(ring, outside);
      if(g_getenv("DT_RINGDBG") && (k % 4097) == 0)
      {
        const int px = (int)(k % (size_t)emw), py = (int)(k / (size_t)emw);
        dt_print(DT_DEBUG_ALWAYS, "[ringdbg] (%d,%d) face=%.3f core=%.3f ring=%.3f out=%.3f\n",
                 px, py, face[k], face_core[k], ring, outside);
      }
      if(prot > m[k]) m[k] = prot;
      // the same value, kept apart: this half of the protection is
      // geometric (outside the face, plus the hairline/jaw strand ring) and
      // must apply whatever the protect slider says. max(), not assign: the
      // aegyo-sal ridge and the lip rim already wrote into this raster and
      // an assignment here would erase them.
      if(hprot && prot > hprot[k]) hprot[k] = prot;
    }
  }
  // protection outranks the boost band, but only the protection that
  // means something. This ran BEFORE the face oval above, so the oval's
  // protect then landed on top of the boost and zeroed it in the same
  // pass -- the cheek apple, which is where the boost exists, ended up
  // fully protected (measured excl 1.00 the whole way down from the lower
  // lid to the mouth corner). Now the boost survives inside the face and
  // is only cleared where a landmark, the strand ring or a semantic
  // non-skin class genuinely protects: those are the values that reach
  // 0.5 before the oval is applied, so re-test against a snapshot of the
  // landmark protection rather than against the finished map.
  if(have_boost_src)
  {
    for(size_t k = 0; k < (size_t)emw * emh; k++)
      if(lmk_prot[k] > 0.5f) boostm[k] = 0.0f;
  }
  if(r->subject_mask && r->subject_w > 1 && r->subject_h > 1)
  {
    // outside the person = protected outright. The Vision mask has soft
    // edges; remap to erode a little so the person's own rim does not
    // become a half-protected smear band
    const int sw = r->subject_w, sh = r->subject_h;
    for(int y = 0; y < emh; y++)
      for(int x = 0; x < emw; x++)
      {
        const float nx = (x + 0.5f) / emw;
        const float ny = (y + 0.5f) / emh;
        const float fx = nx * (sw - 1);
        const float fy = ny * (sh - 1);
        const int x0 = (int)fx, y0 = (int)fy;
        const int x1 = MIN(sw - 1, x0 + 1), y1 = MIN(sh - 1, y0 + 1);
        const float tx = fx - x0, ty = fy - y0;
        const float a = r->subject_mask[(size_t)y0 * sw + x0];
        const float b = r->subject_mask[(size_t)y0 * sw + x1];
        const float c = r->subject_mask[(size_t)y1 * sw + x0];
        const float d = r->subject_mask[(size_t)y1 * sw + x1];
        const float s = a + (b - a) * tx + (c - a) * ty + (a - b - c + d) * tx * ty;
        const float p = CLAMP((0.5f - s) / 0.38f, 0.0f, 1.0f);
        if(p > m[(size_t)y * emw + x]) m[(size_t)y * emw + x] = p;
      }
  }
  // set only when the parser actually runs below, so the result is
  // persisted once instead of being rewritten on every cache hit
  gboolean parsed_now = FALSE;
  if(!r->skin_mask && dt_skinmask_available())
  {
    // per-face ROI class maps (BiSeNet is a CelebAMask-HQ close-up
    // model; full frames are out of distribution): crop each face rect
    // with a margin, parse at 512x512, and write the class ids into one
    // full-frame map. classes >= 3 that are not skin (eyes, brows,
    // lips, hair, glasses, cloth) become protection; skin/nose stay
    // open and the map only RAISES protection, never opens it
    int tw = 0, th = 0;
    uint8_t *vin = _rotated_rgb_thumb(path, imgid, &tw, &th);
    if(vin)
    {
      dt_skinmask_context_t *sctx = dt_skinmask_load_once();
      parsed_now = sctx != NULL;
      JsonArray *faces_arr = json_object_get_array_member(
          json_node_get_object(json_parser_get_root(parser)), "faces");
      const guint nfaces = faces_arr ? json_array_get_length(faces_arr) : 0;
      for(guint f = 0; sctx && f < nfaces; f++)
      {
        JsonObject *faceo = json_array_get_object_element(faces_arr, f);
        JsonArray *rect = json_object_get_array_member(faceo, "rect");
        if(!rect || json_array_get_length(rect) < 4) continue;
        // rect is bottom-left normalized [x, y, w, h] -- convert to
        // top-left pixel bounds with a 25% margin (hairline/jaw context)
        const float rx = json_array_get_double_element(rect, 0) * tw;
        const float ry_bl = json_array_get_double_element(rect, 1) * th;
        const float rw = json_array_get_double_element(rect, 2) * tw;
        const float rh = json_array_get_double_element(rect, 3) * th;
        const float mrg = 0.25f * rw;
        int cx0 = MAX(0, (int)(rx - mrg));
        int cy1 = MIN(th - 1, (int)(th - ry_bl + mrg));
        int cx1 = MIN(tw - 1, (int)(rx + rw + mrg));
        int cy0 = MAX(0, (int)(th - ry_bl - rh - mrg));
        const int cw = cx1 - cx0 + 1, ch = cy1 - cy0 + 1;
        if(cw < 32 || ch < 32) continue;

        uint8_t *crop = g_try_malloc((size_t)cw * ch * 3);
        if(!crop) continue;
        for(int y = 0; y < ch; y++)
          for(int x = 0; x < cw; x++)
            for(int c = 0; c < 3; c++)
              crop[(y * cw + x) * 3 + c]
                = vin[((size_t)(cy0 + y) * tw + (cx0 + x)) * 3 + c];

        int32_t cmw = 0, cmh = 0;
        float *cmap = dt_skinmask_compute(sctx, crop, cw, ch, &cmw, &cmh);
        g_free(crop);
        if(!cmap) continue;

        if(!r->skin_mask)
        {
          r->skin_mask = g_try_malloc0((size_t)tw * th * sizeof(float));
          r->skin_w = tw;
          r->skin_h = th;
        }
        if(r->skin_mask)
        {
          const float scale_x = (float)cmw / cw;
          const float scale_y = (float)cmh / ch;
          for(int y = 0; y < ch; y++)
            for(int x = 0; x < cw; x++)
            {
              const int gx = cx0 + x, gy = cy0 + y;
              if(gx < 0 || gx >= tw || gy < 0 || gy >= th) continue;
              const int px = MIN(cmw - 1, (int)(x * scale_x));
              const int py = MIN(cmh - 1, (int)(y * scale_y));
              const float cls = cmap[py * cmw + px];
              // CelebAMask-HQ ids: 0 background, 1 skin, 2/3 brows, 4/5 eyes,
              // 6 glasses, 7/8 ears, 9/10 earrings, 11 nose, 12 mouth,
              // 13 upper lip, 14 lower lip, 15 neck, 16 necklace,
              // 17 cloth, 18 hair.
              //
              // the comment here used to read "class 1 skin, 2 nose, 16 neck"
              // -- 2 is a BROW, not the nose. that mislabel is why the nose
              // and both lips came back protected: their real ids (11, 13, 14)
              // fell through to the "not skin" branch and were written into
              // the mask at full strength, so the smoothing never reached the
              // nose or the mouth area at all.
              //
              // skin, nose, mouth interior and neck are legal to smooth. brows
              // and eyes stay protected, which is what the user asked for
              // ("protect the eyes and the brows, nothing else").
              //
              // earrings and ear ids (7-10) are NOT protected: on a close-up
              // the parser puts id 10 (right earring) across the NOSE BRIDGE
              // -- measured: 229 of 588 samples in the nose box came back as
              // class 10 against 353 skin. they are tiny objects that only
              // exist at the frame edge, so protecting them costs nothing
              // there and cost the whole nose here.
              if(cls == 1.0f || (cls >= 7.0f && cls <= 15.0f)) continue;
              r->skin_mask[(size_t)gy * tw + gx] = 1.0f;
            }
        }
        g_free(cmap);
      }
      free(vin);
    }
  }
  if(r->skin_mask && r->skin_w > 1 && r->skin_h > 1)
  {
    // skin domain (BiSeNet class 1, semantic): everything outside the
    // skin class -- hair, cloth, fur, background -- is protected
    // outright. this is the answer the chroma gates measurably cannot
    // give (skin and velvet saturation overlap on real photos) and it
    // retires most of the geometric approximations above to a safety
    // net for images the parser fails on
    const int sw = r->skin_w, sh = r->skin_h;
    for(int y = 0; y < emh; y++)
      for(int x = 0; x < emw; x++)
      {
        const float fx = ((x + 0.5f) / emw) * (sw - 1);
        const float fy = ((y + 0.5f) / emh) * (sh - 1);
        const int x0 = (int)fx, y0 = (int)fy;
        const int x1 = MIN(sw - 1, x0 + 1), y1 = MIN(sh - 1, y0 + 1);
        const float tx = fx - x0, ty = fy - y0;
        const float a = r->skin_mask[(size_t)y0 * sw + x0];
        const float b = r->skin_mask[(size_t)y0 * sw + x1];
        const float c = r->skin_mask[(size_t)y1 * sw + x0];
        const float d = r->skin_mask[(size_t)y1 * sw + x1];
        const float s = a + (b - a) * tx + (c - a) * ty + (a - b - c + d) * tx * ty;
        if(s > m[(size_t)y * emw + x]) m[(size_t)y * emw + x] = s;
      }
  }
  free(face);
  free(face_core);
  free(lmk_prot);
  // the analyzer's own cache never sees this map (it was produced after
  // dt_vision_analyze returned), so write it here or the parser reruns
  // on every restart
  if(parsed_now && r->skin_mask && r->skin_w > 1 && r->skin_h > 1)
  {
    char _key[64], _j[PATH_MAX], _mk[PATH_MAX], _sk[PATH_MAX];
    _vision_cache_key(path, _key, sizeof(_key));
    _vision_cache_paths(_key, _j, _mk, _sk, sizeof(_j));
    _vision_write_skin(_sk, r->skin_mask, r->skin_w, r->skin_h);
  }
  if(boost) *boost = boostm;
  else free(boostm);
  if(bw) *bw = emw;
  if(bh) *bh = emh;
  g_object_unref(parser);

  {
    const int vx = (int)(0.60f * emw), vy = (int)(0.67f * emh);
    const int fx = (int)(0.28f * emw), fy = (int)(0.33f * emh);
    dt_print(DT_DEBUG_ALWAYS,
             "[mdump] velvet m=%.3f face m=%.3f | skinmask=%p\n",
             m[(size_t)vy * emw + vx], m[(size_t)fy * emw + fx],
             (void *)(r->skin_mask ? (void *)r->skin_mask : NULL));
    if(r->skin_mask)
    {
      const int sx = (int)(0.60f * (r->skin_w - 1));
      const int sy = (int)(0.67f * (r->skin_h - 1));
      dt_print(DT_DEBUG_ALWAYS,
               "[mdump] skin(velvet)=%.3f skin(face)=%.3f\n",
               r->skin_mask[(size_t)sy * r->skin_w + sx],
               r->skin_mask[(int)(0.33f * (r->skin_h - 1)) * r->skin_w
                            + (int)(0.28f * (r->skin_w - 1))]);
    }
  }
  dt_vision_result_free(r);

  // D17: resident raster export for repair diagnosis (see _dump_pgm)
  {
    const char *dumpdir = g_getenv("DT_DUMP_MASKS");
    if(dumpdir && *dumpdir)
    {
      g_mkdir_with_parents(dumpdir, 0755);
      _dump_pgm(dumpdir, imgid, "excl", m, emw, emh);
      if(hprot) _dump_pgm(dumpdir, imgid, "hard", hprot, emw, emh);
      _dump_pgm(dumpdir, imgid, "boost", boostm, emw, emh);
      float *dm = NULL, *rf = NULL, *cd = NULL;
      int32_t dw = 0, dh = 0, rw = 0, rh = 0, cw = 0, ch = 0;
      if(dt_vision_get_repair_domain(imgid, &dm, &dw, &dh, &rf, &rw, &rh, &cd, &cw, &ch)
         == DT_VISION_OK)
      {
        if(dm) _dump_pgm(dumpdir, imgid, "domain", dm, dw, dh);
        if(rf) _dump_pgm(dumpdir, imgid, "rdomain", rf, rw, rh);
        if(cd) _dump_pgm(dumpdir, imgid, "compact", cd, cw, ch);
        free(dm);
        free(rf);
        free(cd);
      }
    }
  }

  *mask = m;
  *mw = emw;
  *mh = emh;
  if(hard) *hard = hprot;
  return DT_VISION_OK;
}

int dt_vision_get_repair_domain(int32_t imgid, float **mask, int32_t *mw, int32_t *mh,
                                float **refmask, int32_t *refmw, int32_t *refmh,
                                float **compact, int32_t *cw, int32_t *ch)
{
  *mask = NULL;
  *mw = 0;
  *mh = 0;
  *refmask = NULL;
  *refmw = 0;
  *refmh = 0;
  *compact = NULL;
  *cw = 0;
  *ch = 0;
  dt_vision_result_t *r = NULL;
  if(dt_vision_analyze(imgid, &r) != DT_VISION_OK || !r || !r->json)
  {
    dt_vision_result_free(r);
    return DT_VISION_UNSUPPORTED;
  }
  JsonParser *parser = json_parser_new();
  GError *err = NULL;
  if(!json_parser_load_from_data(parser, r->json, -1, &err))
  {
    g_clear_error(&err);
    g_object_unref(parser);
    dt_vision_result_free(r);
    return DT_VISION_ERROR;
  }
  JsonNode *root = json_parser_get_root(parser);
  const int jw = json_object_get_int_member(json_node_get_object(root), "width");
  const int jh = json_object_get_int_member(json_node_get_object(root), "height");
  const int emw = _excl_width_for(root, jw);
  const int emh = jw > 0 ? MAX(8, (int)((int64_t)emw * jh / jw)) : 288;
  // thumb<->frame mapping: the analyzer runs on the embedded thumbnail,
  // whose aspect can differ from the raw (measured: 16:9 thumb vs 3:2
  // raw -- the camera's crop mode). then the thumbnail is a CENTERED
  // crop and thumb-normalized coords need an affine fix before use in
  // frame space; matched aspects collapse to identity. the exclusion
  // raster ignores this (pre-existing, out of scope: smoothing must
  // stay bit-identical), so the domain maps independently instead of
  // carving with the exclusion raster
  float asx = 1.0f, aox = 0.0f, asy = 1.0f, aoy = 0.0f;
  {
    dt_image_t *imgc = dt_image_cache_get(imgid, 'r');
    int fw = 0, fh = 0;
    if(imgc)
    {
      const dt_image_orientation_t ori = imgc->orientation;
      fw = (ori & ORIENTATION_SWAP_XY) ? imgc->height : imgc->width;
      fh = (ori & ORIENTATION_SWAP_XY) ? imgc->width : imgc->height;
      dt_image_cache_read_release(imgc);
    }
    if(fw > 0 && fh > 0 && jw > 0 && jh > 0)
    {
      const float ta = (float)jw / jh, fa = (float)fw / fh;
      if(fabsf(ta - fa) > 0.01f * fa)
      {
        if(ta < fa)
        {
          asx = ta / fa;
          aox = (1.0f - asx) * 0.5f;
        }
        else
        {
          asy = fa / ta;
          aoy = (1.0f - asy) * 0.5f;
        }
      }
    }
  }
  float *e = (float *)calloc((size_t)emw * emh, sizeof(float));
  float *prot = (float *)calloc((size_t)emw * emh, sizeof(float));
  float *sk = (float *)calloc((size_t)emw * emh, sizeof(float));
  float *er = (float *)calloc((size_t)emw * emh, sizeof(float));
  float *cd = (float *)calloc((size_t)emw * emh, sizeof(float));
  if(!e || !prot || !sk || !er || !cd)
  {
    free(e);
    free(prot);
    free(sk);
    free(er);
    free(cd);
    g_object_unref(parser);
    dt_vision_result_free(r);
    return DT_VISION_ERROR;
  }
  float fdiag_em = 0.0f;
  static const gchar *feat_regions[] = { "leftEye",    "rightEye",  "leftEyebrow",
                                         "rightEyebrow", "outerLips", "innerLips" };
  JsonArray *faces = json_object_get_array_member(json_node_get_object(root), "faces");
  if(faces)
  {
    const guint nf = json_array_get_length(faces);
    for(guint f = 0; f < nf; f++)
    {
      JsonObject *faceo = json_array_get_object_element(faces, f);
      JsonObject *regs = faceo ? json_object_get_object_member(faceo, "regions") : NULL;
      JsonArray *contour = regs ? json_object_get_array_member(regs, "faceContour") : NULL;
      if(!contour || json_array_get_length(contour) < 3) continue;
      float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f, ax = 0.0f, ay = 0.0f;
      guint m = 0;
      const guint n = json_array_get_length(contour);
      for(guint i = 0; i < n; i++)
      {
        JsonArray *p = json_array_get_array_element(contour, i);
        if(!p) continue;
        const float px = json_array_get_double_element(p, 0);
        const float py = json_array_get_double_element(p, 1);
        x0 = MIN(x0, px); x1 = MAX(x1, px);
        y0 = MIN(y0, py); y1 = MAX(y1, py);
        ax += px; ay += py; m++;
      }
      if(!m) continue;
      // bbox corners converted to frame space (the mapping is linear,
      // so converting corners converts the box)
      const float fx0 = aox + asx * x0, fx1 = aox + asx * x1;
      const float fy0 = aoy + asy * y0, fy1 = aoy + asy * y1;
      const float cx = (aox + asx * (ax / m)) * emw, cy = (aoy + asy * (ay / m)) * emh;
      const float diag = sqrtf((fx1 - fx0) * emw * (fx1 - fx0) * emw
                               + (fy1 - fy0) * emh * (fy1 - fy0) * emh);
      if(!(diag > 0.0f)) continue;
      fdiag_em = MAX(fdiag_em, diag);
      const float rx = (fx1 - fx0) * emw * 0.5f + 0.15f * diag;
      const float ry = (fy1 - fy0) * emh * 0.5f + 0.15f * diag;
      const int bx0 = MAX(0, (int)floorf(cx - rx)), bx1 = MIN(emw - 1, (int)ceilf(cx + rx));
      const int by0 = MAX(0, (int)floorf(cy - ry)), by1 = MIN(emh - 1, (int)ceilf(cy + ry));
      for(int y = by0; y <= by1; y++)
        for(int x = bx0; x <= bx1; x++)
        {
          const float dx = (x + 0.5f - cx) / rx, dy = (y + 0.5f - cy) / ry;
          const float rr = sqrtf(dx * dx + dy * dy);
          const float v = rr <= 0.92f ? 1.0f : rr >= 1.0f ? 0.0f
                            : 0.5f * (1.0f + cosf((float)M_PI * (rr - 0.92f) / 0.08f));
          float *dst = &e[(size_t)y * emw + x];
          if(v > *dst) *dst = v;
        }
      // feature discs in CONVERTED frame coords (the naive 47 px shift
      // plants the right-eye halo on the mole): tight contour discs only,
      // same sizes as the exclusion raster, BiSeNet-independent backstop
      // for shadowed lids BiSeNet calls skin. deliberately WITHOUT the
      // exclusion raster's eye halo: the halo vetoed a real cheek mole
      // 309 px from the eye centroid on the calibration portrait
      for(guint ri = 0; ri < G_N_ELEMENTS(feat_regions); ri++)
      {
        JsonArray *pts = json_object_get_array_member(regs, feat_regions[ri]);
        const guint pn = pts ? json_array_get_length(pts) : 0;
        if(!pn) continue;
        float dx0 = 1e9f, dy0 = 1e9f, dx1 = -1e9f, dy1 = -1e9f;
        for(guint i = 0; i < pn; i++)
        {
          JsonArray *p = json_array_get_array_element(pts, i);
          if(!p) continue;
          const float px = aox + asx * (float)json_array_get_double_element(p, 0);
          const float py = aoy + asy * (float)json_array_get_double_element(p, 1);
          dx0 = MIN(dx0, px); dx1 = MAX(dx1, px);
          dy0 = MIN(dy0, py); dy1 = MAX(dy1, py);
        }
        const float bdg = sqrtf((dx1 - dx0) * emw * (dx1 - dx0) * emw
                                + (dy1 - dy0) * emh * (dy1 - dy0) * emh);
        const float r0 = MAX(3.0f, 0.55f * bdg);
        for(guint i = 0; i <= pn; i++)
        {
          JsonArray *p = json_array_get_array_element(pts, i % pn);
          JsonArray *q = json_array_get_array_element(pts, (i + 1) % pn);
          if(!p || !q) break;
          const double px = aox + asx * json_array_get_double_element(p, 0);
          const double py = aoy + asy * json_array_get_double_element(p, 1);
          const double qx = aox + asx * json_array_get_double_element(q, 0);
          const double qy = aoy + asy * json_array_get_double_element(q, 1);
          const int steps = 1 + (int)sqrtf((float)((qx - px) * (qx - px) + (qy - py) * (qy - py)))
                                / 0.004f;
          for(int s = 0; s <= steps; s++)
          {
            const float t = (float)s / steps;
            _splat_disc(prot, emw, emh, (float)(px + (qx - px) * t) * emw,
                        (float)(py + (qy - py) * t) * emh, r0);
          }
        }
      }
    }
  }
  g_object_unref(parser);
  // landmark margin for repair protection. The discs hug the contours and
  // makeup does not: an eyeliner tail or a lash tip lies just outside the
  // eye outline, reads as a dark compact deviation, and was repaired as a
  // lesion (measured: speckles along the lash line with spot at 100).
  // Widen the REPAIR protection (cd) by 1.5% of the face diagonal, about
  // 20 px on a 61 MP portrait. It must not touch `prot`, the smoothing
  // protection: widening that by the same amount reached over the nose
  // from both eyes and left the nose bridge unsmoothed (measured: the
  // nose is what user testing pointed at). `prot` keeps its contour-hugging
  // discs, `cd` gets the margin because a lesion is repaired, not smoothed.
  {
    const int mk = fdiag_em > 0.0f ? MAX(1, (int)lroundf(0.015f * fdiag_em)) : 0;
    if(mk > 0)
    {
      float *tmpd = (float *)g_try_malloc((size_t)emw * emh * sizeof(float));
      if(tmpd)
      {
        for(int y = 0; y < emh; y++)
          for(int x = 0; x < emw; x++)
          {
            const int a = MAX(0, x - mk), b = MIN(emw - 1, x + mk);
            float v = 0.0f;
            for(int xx = a; xx <= b; xx++) v = MAX(v, cd[(size_t)y * emw + xx]);
            tmpd[(size_t)y * emw + x] = v;
          }
        for(int x = 0; x < emw; x++)
          for(int y = 0; y < emh; y++)
          {
            const int a = MAX(0, y - mk), b = MIN(emh - 1, y + mk);
            float v = 0.0f;
            for(int yy = a; yy <= b; yy++) v = MAX(v, tmpd[(size_t)yy * emw + x]);
            cd[(size_t)y * emw + x] = v;
          }
        g_free(tmpd);
      }
    }
  }
  for(size_t k = 0; k < (size_t)emw * emh; k++)
    e[k] *= CLAMP(1.0f - prot[k], 0.0f, 1.0f);
  // strict ring twin (no dilation): the gate may be generous, the
  // reference must be pure skin -- dilated hair in the ring would drag
  // the mole's own target dark
  memcpy(er, e, (size_t)emw * emh * sizeof(float));
  memcpy(cd, prot, (size_t)emw * emh * sizeof(float));
  // prot reused below as the dilation temp (dead from here on)
  if(r->skin_mask && r->skin_w > 1 && r->skin_h > 1)
  {
    // semantic carve with the corrected mapping (frame-normalized cell
    // -> thumb-normalized sample). file zeros outside the parser ROI
    // do the right thing automatically (factor 1: the oval decides)
    const int sw = r->skin_w, sh = r->skin_h;
    for(int y = 0; y < emh; y++)
      for(int x = 0; x < emw; x++)
      {
        const float tnx = (((x + 0.5f) / emw) - aox) / asx;
        const float tny = (((y + 0.5f) / emh) - aoy) / asy;
        if(tnx < 0.0f || tnx > 1.0f || tny < 0.0f || tny > 1.0f) continue;
        const float fx = tnx * (sw - 1), fy = tny * (sh - 1);
        const int x0 = (int)fx, y0 = (int)fy;
        const int x1 = MIN(sw - 1, x0 + 1), y1 = MIN(sh - 1, y0 + 1);
        const float tx = fx - x0, ty = fy - y0;
        const float a = r->skin_mask[(size_t)y0 * sw + x0];
        const float b = r->skin_mask[(size_t)y0 * sw + x1];
        const float c = r->skin_mask[(size_t)y1 * sw + x0];
        const float d = r->skin_mask[(size_t)y1 * sw + x1];
        const float s = a + (b - a) * tx + (c - a) * ty + (a - b - c + d) * tx * ty;
        sk[(size_t)y * emw + x] = CLAMP(1.0f - s, 0.0f, 1.0f);
      }
    // compact repair protection (D20a): the tight landmark discs (already
    // in cd) plus the semantic non-skin MINUS small enclosed holes. a
    // pigment lesion BiSeNet calls non-skin is a small non-skin island
    // fully inside the oval, while hair/eyes/lips are big masses or
    // touch the raster border -- so components with at most (0.06 face)^2
    // cells that sit fully inside the carved oval keep the bare discs
    // (D20b mechanism guarding the semantic layer). without the parser
    // cd stays the bare discs
    if(fdiag_em > 0.0f)
    {
      const size_t npx = (size_t)emw * emh;
      const int cap = (int)CLAMP(0.06f * fdiag_em * 0.06f * fdiag_em, 9.0f, 256.0f);
      int *seen = (int *)calloc(npx, sizeof(int));
      int *rec = (int *)malloc(npx * sizeof(int));
      if(seen && rec)
      {
        int gen = 1;
        for(size_t s = 0; s < npx; s++)
        {
          if(seen[s] || !(sk[s] < 0.5f)) continue;
          int recn = 0;
          rec[recn++] = (int)s;
          seen[s] = gen;
          int open = 0, inside = 1;
          int x0 = emw, x1 = 0, y0 = emh, y1 = 0;
          for(int i = 0; i < recn; i++)
          {
            const int k = rec[i];
            const int x = k % emw, y = k / emw;
            if(x < x0) x0 = x;
            if(x > x1) x1 = x;
            if(y < y0) y0 = y;
            if(y > y1) y1 = y;
            if(x == 0 || y == 0 || x == emw - 1 || y == emh - 1) open = 1;
            if(!(e[k] > 0.5f)) inside = 0;
            if(x > 0 && !seen[k - 1] && sk[k - 1] < 0.5f) { seen[k - 1] = gen; rec[recn++] = k - 1; }
            if(x < emw - 1 && !seen[k + 1] && sk[k + 1] < 0.5f) { seen[k + 1] = gen; rec[recn++] = k + 1; }
            if(y > 0 && !seen[k - emw] && sk[k - emw] < 0.5f) { seen[k - emw] = gen; rec[recn++] = k - emw; }
            if(y < emh - 1 && !seen[k + emw] && sk[k + emw] < 0.5f) { seen[k + emw] = gen; rec[recn++] = k + emw; }
          }
          // a lesion is a blob: it fills most of its bounding box and is
          // not elongated. an eyeliner tail or a lash tip that the parser
          // detaches from the eye passes the size test and is surrounded
          // by skin like a lesion is, and was repaired as one -- measured:
          // speckles along the lash line with spot at 100
          const int bw = x1 - x0 + 1, bh = y1 - y0 + 1;
          const float fill = (float)recn / (float)(bw * bh);
          const float aspect = (float)MAX(bw, bh) / (float)MAX(1, MIN(bw, bh));
          // a lesion must sit WELL inside the skin, not on its border. a
          // wisp of hair crossing the cheek is skin-adjacent: the parser
          // labels the gap between strands as skin at 512 px, so the blob
          // passes the size, fill and aspect tests, but its neighbourhood
          // touches the outside. repairing there smears the strand into the
          // cheek (reported as "blemish makes loose hair look unnatural").
          // require a ring of `edge_guard` cells around the bounding box to
          // be inside as well.
          gboolean border = FALSE;
          if(!open && inside)
          {
            const int g = 3;
            const int gx0 = MAX(0, x0 - g), gx1 = MIN(emw - 1, x1 + g);
            const int gy0 = MAX(0, y0 - g), gy1 = MIN(emh - 1, y1 + g);
            for(int gy = gy0; gy <= gy1 && !border; gy++)
              for(int gx = gx0; gx <= gx1; gx++)
              {
                if(gx >= x0 && gx <= x1 && gy >= y0 && gy <= y1) continue;
                if(!(e[(size_t)gy * emw + gx] > 0.5f)) { border = TRUE; break; }
              }
          }
          if(!(recn <= cap && !open && inside && !border && fill >= 0.40f
               && aspect <= 3.0f))
            for(int i = 0; i < recn; i++)
            {
              const int k = rec[i];
              const float v = 1.0f - sk[k];
              if(v > cd[k]) cd[k] = v;
            }
          gen++;
        }
      }
      free(seen);
      free(rec);
    }

    // dilate the legal zone by 12 cells (~150 px): BiSeNet oversegments
    // the ear into the adjacent cheek (covering the mole) and the
    // thumb<->frame crop centering carries its own few-cell slop; the
    // ring twin stays strict and the pitch-black vetoes still catch
    // genuinely missed strands downstream
    for(int y = 0; y < emh; y++)
      for(int x = 0; x < emw; x++)
      {
        float m = 0.0f;
        for(int dy = -12; dy <= 12; dy++)
        {
          const int yy = y + dy;
          if(yy < 0 || yy >= emh) continue;
          for(int dx = -12; dx <= 12; dx++)
          {
            const int xx = x + dx;
            if(xx < 0 || xx >= emw) continue;
            const float v = sk[(size_t)yy * emw + xx];
            if(v > m) m = v;
          }
        }
        prot[(size_t)y * emw + x] = m;
      }
    for(size_t k = 0; k < (size_t)emw * emh; k++)
      e[k] *= prot[k];
    // erode the ring twin by 3 cells (~37 px): the reference must be
    // pure skin, so boundary slop (mapping, bilinear, oversegmentation)
    // cuts AGAINST inclusion here -- opposite of the gate. a mole
    // without enough deep-skin around it skips repair (valid-ratio
    // floor) instead of pulling toward a garbage target
    for(int y = 0; y < emh; y++)
      for(int x = 0; x < emw; x++)
      {
        float m = 1.0f;
        for(int dy = -3; dy <= 3; dy++)
        {
          const int yy = y + dy;
          if(yy < 0 || yy >= emh) continue;
          for(int dx = -3; dx <= 3; dx++)
          {
            const int xx = x + dx;
            if(xx < 0 || xx >= emw) continue;
            const float v = sk[(size_t)yy * emw + xx];
            if(v < m) m = v;
          }
        }
        prot[(size_t)y * emw + x] = m;
      }
    for(size_t k = 0; k < (size_t)emw * emh; k++)
      er[k] *= prot[k];
  }
  free(sk);
  free(prot);
  dt_vision_result_free(r);
  *mask = e;
  *mw = emw;
  *mh = emh;
  *refmask = er;
  *refmw = emw;
  *refmh = emh;
  *compact = cd;
  *cw = emw;
  *ch = emh;
  return DT_VISION_OK;
}
