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

// CIRAW decode backend (fork, macOS only, opt-in).
//
// Apple's CoreImage RAW decoder, exposed through CIRAWFilter. Its value is
// the Neural Engine demosaic: demosaic and denoise are fused in one pass,
// which no traditional pipeline in this tree can match, and it decodes the
// Sony A7R5 (contrary to an earlier note in this repository).
//
// It is OPT-IN per image (DT_IMAGE_CIRAW) for two reasons: it is
// Apple-only, and it hands back an already-demosaiced RGB image, so the
// pipeline takes a different route (filters = 0, no demosaic module).
// Whether that route looks better than rawspeed's on a given file is a
// judgement the user makes per image, in the demosaic module; the conf
// key `plugins/imageio/ciraw` only seeds the bit for new imports.
//
// Interface mirrors dt_imageio_open_rawspeed(): same arguments, same
// return codes, same fields filled on img. Anything less and the modules
// downstream would behave differently depending on which decoder ran.

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

// the system headers CoreImage pulls in need the BSD types that
// darktable's _XOPEN_SOURCE hides (same fix as presenter_quartz.m)
#define _DARWIN_C_SOURCE

#import <Foundation/Foundation.h>
#import <CoreImage/CoreImage.h>

#include "common/darktable.h"
#include "common/image.h"
#include "common/mipmap_cache.h"
#include "imageio/imageio_common.h"
#include "imageio/imageio_ciraw.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

// The pipeline expects a scene-linear float buffer with 4 channels when
// filters == 0 (see the other RGB loaders: filters = 0u means "already
// demosaiced"). CIRAW gives us an RGBA float image in the working space it
// was told to use; we only need to copy it out in dt's layout.
dt_imageio_retval_t dt_imageio_open_ciraw(dt_image_t *img,
                                          const char *filename,
                                          dt_mipmap_buffer_t *buf)
{
  if(!img || !filename) return DT_IMAGEIO_LOAD_FAILED;
  // per-image opt-in; anything without the bit falls through to rawspeed
  if(!(img->flags & DT_IMAGE_CIRAW)) return DT_IMAGEIO_UNSUPPORTED_FORMAT;

  @autoreleasepool
  {
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:filename]];
    if(!url) return DT_IMAGEIO_LOAD_FAILED;

    CIFilter *rawFilter = [CIRAWFilter filterWithImageURL:url options:@{}];
    CIRAWFilter *filter = (CIRAWFilter *)rawFilter;
    if(!filter) { return DT_IMAGEIO_UNSUPPORTED_FORMAT; }

    // CIRAWFilter has no output colour space property: the conversion is
    // chosen at render time, below, where the CIContext is told to work in
    // extended linear sRGB so the pipeline receives scene-linear data
    // without a second transfer curve applied.
    // Orientation: CIRAWFilter already applies the file's EXIF rotation to
    // outputImage, so the pixels come back upright. Tell darktable that, so
    // it does not rotate a second time.
    //
    // Leaving the filter at its default matters for more than geometry:
    // forcing kCGImagePropertyOrientationUp before reading outputImage
    // changed the decoded VALUES as well, crushing green and blue (G 135 ->
    // 95, B 123 -> 76 on the same file against rawspeed). The extent and the
    // data are produced by the same pipeline step, so this loader lets CIRAW
    // do the rotation and only reports the result.
    CIImage *out = filter.outputImage;
    if(!out) { return DT_IMAGEIO_UNSUPPORTED_FORMAT; }

    const size_t w = (size_t)CGRectGetWidth(out.extent);
    const size_t h = (size_t)CGRectGetHeight(out.extent);
    if(w < 8 || h < 8) return DT_IMAGEIO_UNSUPPORTED_FORMAT;

    // Render straight into the mipmap buffer dt already allocated.
    // the buffer is sized from img->width/height, so those and the buffer
    // descriptor have to be set BEFORE the allocation -- the png loader
    // does the same, and getting the order wrong hands CIContext a buffer
    // it cannot fill
    img->width = (int32_t)w;
    img->height = (int32_t)h;
    img->buf_dsc.channels = 4;
    img->buf_dsc.datatype = TYPE_FLOAT;

    const size_t bpp = 4 * sizeof(float);
    float *mipbuf = (float *)dt_mipmap_cache_alloc(buf, img);
    if(!mipbuf)
    {
      return DT_IMAGEIO_CACHE_FULL;
    }

    // Working space must be the linear sRGB we render into, NOT kCFNull:
    // with a null working space CoreImage skips its colour conversion and
    // the raw primaries come through unconverted -- measured as a green
    // cast against the rawspeed render of the same file.
    CGColorSpaceRef lin = CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearSRGB);
    CIContext *ctx = [CIContext contextWithOptions:@{
      kCIContextWorkingColorSpace : (__bridge id)lin
    }];
    if(!ctx) return DT_IMAGEIO_LOAD_FAILED;

    // bounds and format: 32-bit float, RGBA
    [ctx render:out
       toBitmap:mipbuf
       rowBytes:w * bpp
         bounds:CGRectMake(0, 0, w, h)
         format:kCIFormatRGBAf
     colorSpace:lin];
    CGColorSpaceRelease(lin);

    img->orientation = ORIENTATION_NONE;   // CIRAW already rotated the pixels
    dt_print(DT_DEBUG_IMAGEIO, "[ciraw] %s -> %zux%zu\n", filename, w, h);

    // A black result is a decoder failure, not a photograph. CIRAW
    // returns an empty image for some files, and writing that into the
    // mipmap cache made the image permanently black: the cache is what
    // the darkroom reads, so no amount of discarding history or
    // unchecking the decoder brought it back (two cached thumbnails on
    // the calibration machine measured mean 5.0 and 7.9 against 100+ for
    // real frames). Refuse it here so the caller falls back to rawspeed.
    {
      const size_t np = w * h;
      float mn = 1e9f, mx = -1e9f;
      for(size_t i = 0; i < np; i++)
      {
        const float v = mipbuf[4 * i];
        mn = MIN(mn, v);
        mx = MAX(mx, v);
      }
      if(!(mx - mn > 1e-4f))
      {
        dt_print(DT_DEBUG_ALWAYS,
                 "[ciraw] %s decoded to a flat frame (min %.6f max %.6f), "
                 "falling back to rawspeed\n", filename, mn, mx);
        return DT_IMAGEIO_UNSUPPORTED_FORMAT;
      }
    }

    // already demosaiced: the demosaic module skips itself when filters is 0
    img->buf_dsc.filters = 0u;
    // ... and the buffer is RGB, not raw: leaving the stale IOP_CS_RAW
    // from the image cache makes the pipe request a RAW->RGB conversion
    // whose OpenCL path silently yields zeros (black image)
    img->buf_dsc.cst = IOP_CS_RGB;
    img->flags &= ~DT_IMAGE_RAW;
    img->flags &= ~DT_IMAGE_S_RAW;
    // HDR, not LDR: the buffer is 32-bit float scene-linear (the render above
    // targets extended linear sRGB). LDR makes colorin treat the data as
    // display sRGB and apply a gamma it does not have, which measured as a
    // strong orange-red cast on skin against rawspeed (centre R/G 2.28 vs
    // 1.61). HDR routes colorin to its linear branch instead.
    img->flags |= DT_IMAGE_HDR;

    // CIRAW applies the camera matrix internally: there is no Bayer CFA to
    // describe and no camera matrix to store, so mark the matrix invalid,
    // as every loader without one does (image.c:2662). An identity matrix
    // here is not "neutral", it is a matrix colorin applies as a real
    // transform, and a file saved with one renders black (an image decoded
    // through CIRAW once kept 1.0 on the diagonal in library.db and stayed
    // black through every later open, whatever the decoder setting).
    dt_mark_colormatrix_invalid(&img->d65_color_matrix[0]);
    // colorspace stays NONE: DT_IMAGE_COLORSPACE_* has no linear variant, and
    // the SRGB value would select colorin's gamma branch. The HDR flag above
    // is what picks the linear one (colorin.c: dt_image_is_hdr ->
    // DT_COLORSPACE_LIN_REC709).
    return DT_IMAGEIO_OK;
  }
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
