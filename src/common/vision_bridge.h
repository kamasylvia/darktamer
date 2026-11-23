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

#pragma once

#include <stdint.h>

// the Vision bridge: one-shot per-image analysis through Apple's Vision
// framework, cached on disk and consumed as plain float masks / JSON by
// iops and tools. The native analyzer lives in vision_osx.mm; on other
// platforms (or without a usable input file) everything degrades to
// "unsupported" and callers fall back to their non-Vision behavior.

// mask rasterization resolution for exclusion masks: soft blobs do not
// need more, and 512 keeps the OpenCL upload ~1.5MB
//
// coordinate convention: exclusion masks are raster TOP-left; the json
// landmark coords are normalized TOP-left too (see vision_bridge.c)
#define DT_VISION_EXCL_WIDTH 512

typedef enum dt_vision_status_t
{
  DT_VISION_OK = 0,
  DT_VISION_UNSUPPORTED = 1,   // no native analyzer / no input file / old macOS
  DT_VISION_ERROR = 2
} dt_vision_status_t;

typedef struct dt_vision_result_t
{
  char *json;              // semantic dump, versioned schema (see vision_bridge.c)
  float *subject_mask;     // foreground instance mask, 0..1, row-major, or NULL
  int32_t subject_w, subject_h;
  float *skin_mask;        // BiSeNet skin-domain mask, 0/1, row-major, or NULL
  int32_t skin_w, skin_h;
} dt_vision_result_t;

// analyze one image (cache-first). Returns DT_VISION_OK and fills *out
// on success; *out is freed with dt_vision_result_free().
int dt_vision_analyze(int32_t imgid, dt_vision_result_t **out);

/** face contour for reshape-style warping: normalized TOP-left points
    (x, y interleaved, count in *n) of the largest detected face, plus
    the contour centroid. NULL points when no face was found. Caller
    frees with g_free(). */
int dt_vision_get_face_contour(int32_t imgid, float **pts, int32_t *n,
                               float *cx, float *cy);

// rasterize the face-feature exclusion mask (eyes, brows, lips -- soft
// discs along the landmark segments) at DT_VISION_EXCL_WIDTH resolution.
// Returns DT_VISION_OK, mask is malloc'd (w*h floats, row-major,
// normalized-image coords) and must be free()d; 1 = protect. When Vision
// is unavailable or the image has no faces, returns DT_VISION_UNSUPPORTED
// and *mask is NULL.
int dt_vision_get_exclusion_mask(int32_t imgid, float **mask, int32_t *mw, int32_t *mh,
                                 float **boost, int32_t *bw, int32_t *bh);

void dt_vision_result_free(dt_vision_result_t *r);
