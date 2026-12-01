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
// that is the FLOOR, not the width: a full-body frame puts the face in a
// tenth of the frame, which lands it on a 52x47 raster where the eye,
// brow, lip and nose contours are themselves a dozen pixels across. every
// landmark disc then covers a large share of a face that small, protect
// reaches ~0.91 inside the face box, and both repair sliders and the
// smoothing slider lose almost everything they were pointed at (measured:
// excl 99.9% of the frame on a 1333x2000 portrait). the raster is grown
// until the face diagonal reaches DT_VISION_EXCL_MIN_FACE_PX, capped by
// DT_VISION_EXCL_WIDTH_MAX so the upload stays bounded.
#define DT_VISION_EXCL_WIDTH 512
#define DT_VISION_EXCL_WIDTH_MAX 2048
// a face should occupy at least this many raster pixels on its diagonal
// for landmark protection to be proportionate rather than absolute
#define DT_VISION_EXCL_MIN_FACE_PX 220.0f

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

/** canonical body-pose joint slots for the reshape zones; the accessor
    fills exactly these slots (index = the C ABI order shared with the
    rust core), NaN when the joint was not detected. */
typedef enum dt_vision_joint_slot_t
{
  DT_JOINT_NECK = 0,
  DT_JOINT_ROOT,         // pelvis
  DT_JOINT_LEFT_SHOULDER,
  DT_JOINT_RIGHT_SHOULDER,
  DT_JOINT_LEFT_HIP,
  DT_JOINT_RIGHT_HIP,
  DT_JOINT_LEFT_KNEE,
  DT_JOINT_RIGHT_KNEE,
  DT_JOINT_LEFT_ANKLE,
  DT_JOINT_RIGHT_ANKLE,
  DT_JOINT_LEFT_ELBOW,
  DT_JOINT_RIGHT_ELBOW,
  DT_JOINT_LEFT_WRIST,
  DT_JOINT_RIGHT_WRIST,
  DT_VISION_N_JOINTS     // 14
} dt_vision_joint_slot_t;

/** body-pose joints for reshape-style warping: malloc'd array of
    DT_VISION_N_JOINTS triplets (x, y, confidence), x/y normalized
    TOP-left (the json stores bottom-left, flipped here), NaN x/y when
    the joint is missing (confidence then carries the raw value or 0).
    Caller frees with free(). */
int dt_vision_get_body_joints(int32_t imgid, float **joints);

/** foreground subject mask (person silhouette, 0..1) at the analysis
    resolution: malloc'd row-major TOP-left raster, gate for the body
    reshape zones. Returns DT_VISION_UNSUPPORTED (mask NULL) when the
    analysis produced no mask. Caller frees with free(). */
int dt_vision_get_subject_mask(int32_t imgid, float **mask, int32_t *mw, int32_t *mh);

// rasterize the face-feature exclusion mask (eyes, brows, lips -- soft
// discs along the landmark segments) at DT_VISION_EXCL_WIDTH resolution.
// Returns DT_VISION_OK, mask is malloc'd (w*h floats, row-major,
// normalized-image coords) and must be free()d; 1 = protect. When Vision
// is unavailable or the image has no faces, returns DT_VISION_UNSUPPORTED
// and *mask is NULL.
//
// `hard` is the part of that mask which must never depend on a slider:
// everything outside the face oval plus the strand ring. `mask` is the
// full protection (hard + the landmark discs the "face feature protect"
// slider scales). Splitting them keeps a user who turns protect down to 0
// from also smoothing walls, hair and fabric -- which is exactly what
// happened while they shared one raster (measured: 38.5% of the pixels
// outside the face box changed at protect 0).
int dt_vision_get_exclusion_mask(int32_t imgid, float **mask, int32_t *mw, int32_t *mh,
                                 float **boost, int32_t *bw, int32_t *bh,
                                 float **hard);
// rasterize the repair domain for skinsmooth's blemish/spot sliders at
// DT_VISION_EXCL_WIDTH resolution: 1 = semantic skin (repair allowed),
// 0 = hair, cloth, background, eyes, lips, brows, glasses. the face
// oval (faceContour bbox as an ellipse, radii grown by 0.15 face
// diagonals, cosine rim) minus the BiSeNet non-skin classes (sampled
// with the thumbnail<->frame crop fix -- see the .c) and the
// eye/lip/brow discs -- so inside the ROI the domain is the parser's
// legal classes, outside it (or without the parser) the bare oval
// (plus discs). three rasters: `mask` (gate: legal zone dilated 12 cells
// so BiSeNet's oversegmented ear doesn't swallow adjacent moles),
// `refmask` (strict twin, eroded 3 cells -- hair must never enter the
// repair target) and `compact` (repair-time protection: the tight
// landmark discs plus the hole-filled BiSeNet non-skin, WITHOUT the
// exclusion raster's eye halo -- the halo is what vetoed a real cheek
// mole 309 px from the eye centroid on the calibration portrait).
// same coords/convention as the exclusion mask above, caller frees all
// with free(). no face -> OK with all-zero masks (repair disabled,
// deliberately). Vision unavailable -> DT_VISION_UNSUPPORTED and all NULL
// (callers fall back).
int dt_vision_get_repair_domain(int32_t imgid, float **mask, int32_t *mw, int32_t *mh,
                                float **refmask, int32_t *refmw, int32_t *refmh,
                                float **compact, int32_t *cw, int32_t *ch);


void dt_vision_result_free(dt_vision_result_t *r);
