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

/* C ABI of yiyin's framing core (crates/framing-ffi in the yiyin workspace,
 * built from crates/framing-core). Keep in sync with that crate's lib.rs:
 * #[repr(C)] structs are passed by pointer, strings are NUL-terminated UTF-8
 * owned by the caller, pixels are sRGB-encoded RGB8. */

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FRAMING_FFI_MAX_ROWS 3

typedef struct
{
  const char *text;     /* literal row text, already expanded; NULL or "" skips the row */
  double size_percent;  /* font size as a share of the first-pass canvas width */
} framing_ffi_row_t;

typedef struct
{
  int32_t full_width, full_height;     /* upright picture dims at scale 1 */
  double main_image_width_rate;        /* picture width as a share of the canvas width */
  double mini_top_bottom_margin;
  int32_t aspect_w, aspect_h;          /* canvas aspect; only used when both are positive */
  int32_t landscape_output;
  double corner_radius;                /* percent of picture height; 0 = square */
  double shadow;                       /* percent of picture height; 0 = none */
  double text_bottom_offset;           /* share of the canvas height */
  double blur_amount;                  /* core bg_blur */
  int32_t backdrop;                    /* 0 solid, 1 blurred picture */
  int32_t adaptive_backdrop;           /* nonzero: brightness-tiered dim overlay */
  float solid_color[3];                /* linear RGB 0..1 */
  int32_t text_rows;                   /* 0..FRAMING_FFI_MAX_ROWS */
  const char *text_font;               /* darktable font description or PostScript name */
  double text_opacity;                 /* percent 0..100 */
  framing_ffi_row_t rows[FRAMING_FFI_MAX_ROWS];
} framing_ffi_params_t;

typedef struct
{
  int32_t canvas_width, canvas_height; /* full canvas at scale 1 */
  int32_t main_left, main_top;         /* picture origin on the canvas at scale 1 */
} framing_ffi_layout_t;

typedef struct
{
  int32_t width, height;               /* region size in pixels */
  int32_t main_left, main_top;         /* picture origin on the scaled canvas */
  int32_t picture_width, picture_height; /* scaled picture dims */
  uint8_t *rgb;                        /* sRGB RGB8 composite, width*height*3 */
  uint8_t *coverage;                   /* picture coverage 0..255, width*height */
} framing_ffi_image_t;

/* returns 0 on success; a nonzero return leaves a message in framing_ffi_last_error() */
int32_t framing_ffi_layout(const framing_ffi_params_t *params, framing_ffi_layout_t *out);

/* renders one region of the scaled canvas; `image_rgb` is the picture window
 * (image_width x image_height at `scale`, origin image_left/image_top in the
 * scaled picture) and region_* is in scaled canvas pixels */
int32_t framing_ffi_render(const framing_ffi_params_t *params,
                           const uint8_t *image_rgb,
                           int32_t image_width, int32_t image_height,
                           int32_t image_left, int32_t image_top,
                           double scale,
                           int32_t region_left, int32_t region_top,
                           int32_t region_width, int32_t region_height,
                           framing_ffi_image_t *out);

/* frees the buffers of a framing_ffi_render result */
void framing_ffi_image_free(framing_ffi_image_t *image);

/* scans the system fonts and builds the font book; call once at startup */
int32_t framing_ffi_warmup(void);

/* last failure message of the calling thread, "" when there is none */
const char *framing_ffi_last_error(void);

#ifdef __cplusplus
}
#endif
