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
// It is OPT-IN (conf `plugins/imageio/ciraw`, default off) for two reasons:
// it is Apple-only, and it hands back an already-demosaiced RGB image, so
// the pipeline takes a different route (filters = 0, no demosaic module).
// Whether that route looks better than rawspeed's on a given file is a
// judgement the user makes per camera, not something to enable globally.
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
#include "control/conf.h"
#include "imageio/imageio_common.h"
#include "imageio/imageio_ciraw.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

gboolean dt_imageio_ciraw_enabled(void)
{
  return dt_conf_get_bool("plugins/imageio/ciraw");
}

// The pipeline expects a scene-linear float buffer with 4 channels when
// filters == 0 (see the other RGB loaders: filters = 0u means "already
// demosaiced"). CIRAW gives us an RGBA float image in the working space it
// was told to use; we only need to copy it out in dt's layout.
dt_imageio_retval_t dt_imageio_open_ciraw(dt_image_t *img,
                                          const char *filename,
                                          dt_mipmap_buffer_t *buf)
{
  dt_print(DT_DEBUG_ALWAYS, "[ciraw] open %s\n", filename);
  if(!dt_imageio_ciraw_enabled()) { dt_print(DT_DEBUG_ALWAYS, "[ciraw] disabled by conf\n"); return DT_IMAGEIO_UNSUPPORTED_FORMAT; }
  if(!img || !filename) return DT_IMAGEIO_LOAD_FAILED;

  @autoreleasepool
  {
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:filename]];
    if(!url) return DT_IMAGEIO_LOAD_FAILED;

    CIFilter *rawFilter = [CIRAWFilter filterWithImageURL:url options:@{}];
    CIRAWFilter *filter = (CIRAWFilter *)rawFilter;
    if(!filter) { dt_print(DT_DEBUG_ALWAYS, "[ciraw] no filter\n"); return DT_IMAGEIO_UNSUPPORTED_FORMAT; }

    // CIRAWFilter has no output colour space property: the conversion is
    // chosen at render time, below, where the CIContext is told to work in
    // extended linear sRGB so the pipeline receives scene-linear data
    // without a second transfer curve applied.
    CIImage *out = filter.outputImage;
    if(!out) { dt_print(DT_DEBUG_ALWAYS, "[ciraw] no outputImage\n"); return DT_IMAGEIO_UNSUPPORTED_FORMAT; }

    const size_t w = (size_t)CGRectGetWidth(out.extent);
    const size_t h = (size_t)CGRectGetHeight(out.extent);
    dt_print(DT_DEBUG_ALWAYS, "[ciraw] decoded %zux%zu\n", w, h);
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
      dt_print(DT_DEBUG_ALWAYS, "[ciraw] mipmap alloc failed\n");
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

    // Orientation: let CIRAW apply it and tell darktable the result is
    // upright. The filter's outputImage extent already reflects the
    // orientation it was given, so also setting img->orientation would
    // flip the image a second time -- measured: the render came out
    // landscape when the file is portrait.
    {
      id orient = filter.properties[(id)kCGImagePropertyOrientation];
      if(orient) filter.orientation = (CGImagePropertyOrientation)[orient intValue];
      img->orientation = ORIENTATION_NONE;
    }

    // already demosaiced: the demosaic module skips itself when filters is 0
    img->buf_dsc.filters = 0u;
    img->flags &= ~DT_IMAGE_RAW;
    img->flags |= DT_IMAGE_LDR;

    // CIRAW applies the camera matrix internally, so there is no Bayer CFA
    // to describe. Leave the colour matrix identity: colourin will use the
    // embedded profile, exactly as it does for other RGB loaders.
    for(int i = 0; i < 4; i++)
      for(int j = 0; j < 4; j++)
        img->d65_color_matrix[4 * i + j] = (i == j) ? 1.0f : 0.0f;

    dt_print(DT_DEBUG_ALWAYS, "[ciraw] OK\n");
    return DT_IMAGEIO_OK;
  }
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
