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

#include <glib.h>
#include <stdint.h>

/** skin-domain segmentation for the beauty pipeline (fork).

    BiSeNet face parsing (19-class CelebAMask-HQ segmentation, MIT,
    yakhyo/face-parsing) run through the shared onnxruntime backend.
    The skin class becomes a soft domain mask for skinsmooth: pixels
    outside the skin class (hair, cloth, background) are protected
    outright -- the semantic answer that chroma gates measurably cannot
    give (skin and velvet saturation overlap on real photos).

    model id in the registry: "skinmask-bisenet-r18"
    expected on disk: <model dir>/skinmask-bisenet-r18/model.onnx
    source: github.com/yakhyo/face-parsing releases/weights/resnet18.onnx
    input 512x512 (stretched), ImageNet-normalized float; output
    [1,19,512,512] logits, argmaxed per pixel. */

typedef struct dt_skinmask_context_t dt_skinmask_context_t;

/** load-once context: resolves the registry entry, loads the ONNX
    session. Returns NULL when the model is not on disk (callers must
    fall back to the non-semantic path) or when the AI backend fails to
    initialize. Thread-safe; the context is process-lifetime. */
dt_skinmask_context_t *dt_skinmask_load_once(void);

/** run the parser on an RGB8 image (HWC, 3 bytes/px, display
    orientation). The input is stretched to the parse size -- callers
    must crop to a face ROI first: this is a CelebAMask-HQ close-up
    model, full frames are out of distribution (measured: 97% cloth on
    an environmental portrait). Returns a g_free()-able float CLASS map
    of the fixed parse size 512x512 (values = CelebAMask-HQ class ids:
    0 background, 1 skin, 2 nose, 3 eye-glasses, 4/5 eyes, 6/7 brows,
    8/9 ears, 10 mouth, 11/12 lips, 13 hair, 14 hat, 16 neck,
    18 cloth). NULL on inference failure. */
float *dt_skinmask_compute(dt_skinmask_context_t *ctx,
                           const uint8_t *rgb_data, const int width,
                           const int height, int32_t *mw, int32_t *mh);

/** model file present on disk? cheap check used to skip thumbnail
    acquisition when the parser is unavailable anyway. */
gboolean dt_skinmask_available(void);

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
