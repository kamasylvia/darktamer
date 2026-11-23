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

// the Vision bridge native analyzer: face landmarks, body pose and the
// foreground subject mask from an in-memory RGB8 buffer. All coordinates
// stored NORMALIZED (0..1) with origin at the BOTTOM-left (Vision's own
// convention); consumers flip y when rasterizing. JSON is written with
// json-glib so the schema stays machine-checkable.

// Vision.h drags in netinet/ip.h, whose u_int needs Darwin extensions
// under -std=c++17 (the C flags define _DARWIN_C_SOURCE, the ObjC++
// flags do not)
#define _DARWIN_C_SOURCE 1
#import <sys/types.h>
#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#import <CoreVideo/CVPixelBuffer.h>
#include <json-glib/json-glib.h>

extern "C" {

// analyze an RGB8 buffer. Returns 0 on success and fills json_out
// (malloc'd utf8) plus an optional subject mask (float 0..1, malloc'd,
// Vision's analysis resolution). Missing macOS features leave their
// parts empty rather than failing the whole analysis.
int dt_vision_analyze_native(const uint8_t *rgb8, int width, int height, int rgb_stride,
                             char **json_out, float **subject_mask, int32_t *smw, int32_t *smh)
{
  if(!rgb8 || width <= 0 || height <= 0 || !json_out) return 1;
  *json_out = NULL;
  if(subject_mask) *subject_mask = NULL;
  if(smw) *smw = 0;
  if(smh) *smh = 0;
  if(@available(macOS 10.13, *))
  {
    // repack RGB8 -> RGBA and wrap in a CGImage
    uint8_t *rgba = (uint8_t *)malloc((size_t)width * height * 4);
    if(!rgba) return 1;
    for(int y = 0; y < height; y++)
      for(int x = 0; x < width; x++)
      {
        const uint8_t *s = rgb8 + (size_t)y * rgb_stride + x * 3;
        uint8_t *d = rgba + ((size_t)y * width + x) * 4;
        d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = 255;
      }
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGDataProviderRef prov
      = CGDataProviderCreateWithData(NULL, rgba, (size_t)width * height * 4, NULL);
    CGImageRef cgimg = CGImageCreate(width, height, 8, 32, width * 4, cs,
                                     kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Host,
                                     prov, NULL, false, kCGRenderingIntentDefault);
    CGColorSpaceRelease(cs);
    CGDataProviderRelease(prov);
    if(!cgimg)
    {
      free(rgba);
      return 1;
    }

    JsonBuilder *builder = json_builder_new();
    json_builder_begin_object(builder);
    json_builder_set_member_name(builder, "version");
    json_builder_add_int_value(builder, 1);
    json_builder_set_member_name(builder, "width");
    json_builder_add_int_value(builder, width);
    json_builder_set_member_name(builder, "height");
    json_builder_add_int_value(builder, height);

    @try
    {
      NSError *err = nil;
      VNImageRequestHandler *handler
        = [[VNImageRequestHandler alloc] initWithCGImage:cgimg options:@{}];

      NSMutableArray<VNRequest *> *requests = [NSMutableArray array];

      VNGenerateForegroundInstanceMaskRequest *maskreq = nil;
      if(@available(macOS 14.0, *))
      {
        maskreq = [[VNGenerateForegroundInstanceMaskRequest alloc] init];
        [requests addObject:maskreq];
      }
      VNDetectHumanBodyPoseRequest *posereq = nil;
      if(@available(macOS 11.0, *))
      {
        posereq = [[VNDetectHumanBodyPoseRequest alloc] init];
        [requests addObject:posereq];
      }
      VNDetectFaceRectanglesRequest *facereq = [[VNDetectFaceRectanglesRequest alloc] init];
      [requests addObject:facereq];

      [handler performRequests:requests error:&err];

      // face landmarks need the rectangle observations as input
      NSArray<VNFaceObservation *> *faces = facereq.results ?: @[];
      if(faces.count > 0)
      {
        VNDetectFaceLandmarksRequest *lmreq = [[VNDetectFaceLandmarksRequest alloc] init];
        lmreq.inputFaceObservations = faces;
        [handler performRequests:@[ lmreq ] error:&err];
        NSArray<VNFaceObservation *> *lfaces = lmreq.results ?: @[];

        json_builder_set_member_name(builder, "faces");
        json_builder_begin_array(builder);
        for(VNFaceObservation *fo in lfaces)
        {
          json_builder_begin_object(builder);
          // normalized rect, origin bottom-left (Vision convention)
          json_builder_set_member_name(builder, "rect");
          json_builder_begin_array(builder);
          json_builder_add_double_value(builder, fo.boundingBox.origin.x);
          json_builder_add_double_value(builder, fo.boundingBox.origin.y);
          json_builder_add_double_value(builder, fo.boundingBox.size.width);
          json_builder_add_double_value(builder, fo.boundingBox.size.height);
          json_builder_end_array(builder);

          VNFaceLandmarks2D *lm = fo.landmarks;
          if(lm)
          {
            json_builder_set_member_name(builder, "regions");
            json_builder_begin_object(builder);
            NSDictionary<NSString *, VNFaceLandmarkRegion2D *> *regions = @{
              @"faceContour": lm.faceContour,
              @"leftEye": lm.leftEye,
              @"rightEye": lm.rightEye,
              @"leftEyebrow": lm.leftEyebrow,
              @"rightEyebrow": lm.rightEyebrow,
              @"nose": lm.nose,
              @"outerLips": lm.outerLips,
              @"innerLips": lm.innerLips,
              @"leftPupil": lm.leftPupil,
              @"rightPupil": lm.rightPupil
            };
            CGSize imgSize = CGSizeMake(width, height);
            for(NSString *name in regions)
            {
              VNFaceLandmarkRegion2D *reg = regions[name];
              if(!reg || reg.pointCount == 0) continue;
              const CGPoint *pts = [reg pointsInImageOfSize:imgSize];
              if(!pts) continue;
              json_builder_set_member_name(builder, name.UTF8String);
              json_builder_begin_array(builder);
              // pointsInImageOfSize yields image-space points with
              // BOTTOM-left origin; the bridge stores TOP-left normalized
              // (raster convention), so y is flipped exactly once, here
              for(NSInteger i = 0; i < reg.pointCount; i++)
              {
                json_builder_begin_array(builder);
                json_builder_add_double_value(builder, pts[i].x / width);
                json_builder_add_double_value(builder, 1.0 - pts[i].y / height);
                json_builder_end_array(builder);
              }
              json_builder_end_array(builder);
            }
            json_builder_end_object(builder);

            // bangs band: the strip between the faceContour top and the
            // brow line, plus its raw-luminance gradient energy. The
            // rasterizer protects the band only when the energy says
            // there IS fringe there (a bare forehead must keep
            // smoothing). Raw gradient cannot separate defocused fringe
            // from skin robustly, so this stays a heuristic band.
            VNFaceLandmarkRegion2D *contour = lm.faceContour;
            VNFaceLandmarkRegion2D *browL = lm.leftEyebrow;
            VNFaceLandmarkRegion2D *browR = lm.rightEyebrow;
            if(contour && contour.pointCount > 0 && ((browL && browL.pointCount) || (browR && browR.pointCount)))
            {
              // all y below are BOTTOM-origin image pixels (Vision's
              // own convention); the fringe band spans from the brow
              // TOP edge (MAX bottom-origin y) up to the contour's
              // topmost point (the hairline) -- using the brow bottom
              // edge pushed the band below the brows and covered the
              // whole face oval on fringed portraits
              const CGPoint *cpt = [contour pointsInImageOfSize:imgSize];
              float hairY = -1e9f, x0 = 1e9f, x1 = -1e9f;
              for(NSInteger i = 0; i < contour.pointCount; i++)
              {
                hairY = MAX(hairY, cpt[i].y);
                x0 = MIN(x0, cpt[i].x);
                x1 = MAX(x1, cpt[i].x);
              }
              float browY = -1e9f;
              for(NSInteger pass = 0; pass < 2; pass++)
              {
                VNFaceLandmarkRegion2D *brow = pass == 0 ? browL : browR;
                if(!brow || brow.pointCount == 0) continue;
                const CGPoint *bpt = [brow pointsInImageOfSize:imgSize];
                for(NSInteger i = 0; i < brow.pointCount; i++)
                  browY = MAX(browY, bpt[i].y);
              }
              if(hairY > 0 && browY < 1e8f && hairY > browY)
              {
                // convert to TOP-left fractions for the stored band and
                // the energy rows: bottom-origin browY is the band's low
                // edge, hairY its high edge, so they swap when flipped
                const float ylo = MAX(0.0f, 1.0f - MIN(1.0f, (hairY + 0.02 * height) / height));
                const float yhi = MIN(1.0f, 1.0f - MAX(0.0f, (browY - 0.02 * height) / height));
                json_builder_set_member_name(builder, "bangs_band");
                json_builder_begin_array(builder);
                json_builder_add_double_value(builder, MAX(0, x0 - 0.02 * width) / width);
                json_builder_add_double_value(builder, ylo);
                json_builder_add_double_value(builder, MIN(width, x1 + 0.02 * width) / width);
                json_builder_add_double_value(builder, yhi);
                json_builder_end_array(builder);

                // energy: mean |grad| of raw luminance in the band
                double acc = 0.0;
                long cnt = 0;
                const int bx0 = MAX(1, (int)MAX(0, x0 - 0.02 * width));
                const int bx1 = MIN(width - 2, (int)MIN(width, x1 + 0.02 * width));
                const int by0 = MAX(1, (int)MIN(height - 2, ylo * height));
                const int by1 = MIN(height - 2, (int)(yhi * height));
                for(int y = by0; y <= by1; y += 2)
                  for(int x = bx0; x <= bx1; x += 2)
                  {
                    const uint8_t *r0 = rgba + ((size_t)y * width + x) * 4;
                    const uint8_t *r1 = r0 + 4;
                    const uint8_t *r2 = r0 + (size_t)width * 4;
                    const float l0 = (0.22f * r0[0] + 0.61f * r0[1] + 0.17f * r0[2]) / 255.0f;
                    const float l1 = (0.22f * r1[0] + 0.61f * r1[1] + 0.17f * r1[2]) / 255.0f;
                    const float l2 = (0.22f * r2[0] + 0.61f * r2[1] + 0.17f * r2[2]) / 255.0f;
                    acc += fabsf(l1 - l0) + fabsf(l2 - l0);
                    cnt++;
                  }
                if(cnt > 0)
                {
                  json_builder_set_member_name(builder, "bangs_energy");
                  json_builder_add_double_value(builder, acc / cnt);
                }
              }
            }
          }
          json_builder_end_object(builder);
        }
        json_builder_end_array(builder);
      }

      // body pose: take the highest-confidence observation; joints come
      // back as a group dictionary of recognized points
      if(posereq)
      {
        VNHumanBodyPoseObservation *best = nil;
        for(VNHumanBodyPoseObservation *o in posereq.results)
          if(!best || o.confidence > best.confidence) best = o;
        if(best)
        {
          NSError *perr = nil;
          NSDictionary<VNHumanBodyPoseObservationJointsGroupName, VNRecognizedPoint *> *joints
            = [best recognizedPointsForGroupKey:VNHumanBodyPoseObservationJointsGroupNameAll
                                          error:&perr];
          if(joints)
          {
            json_builder_set_member_name(builder, "joints");
            json_builder_begin_object(builder);
            for(NSString *name in joints)
            {
              VNRecognizedPoint *j = joints[name];
              CGPoint p = j.location; // normalized, bottom-left origin
              json_builder_set_member_name(builder, name.UTF8String);
              json_builder_begin_array(builder);
              json_builder_add_double_value(builder, p.x);
              json_builder_add_double_value(builder, p.y);
              json_builder_add_double_value(builder, j.confidence);
              json_builder_end_array(builder);
            }
            json_builder_end_object(builder);
          }
        }
      }

      // subject mask: low-res OneComponent32Float mask in the analysis
      // resolution -- exactly what consumers want, no resampling needed
      if(maskreq && maskreq.results.count > 0)
      {
        VNInstanceMaskObservation *obs = maskreq.results.firstObject;
        CVPixelBufferRef pbuf = [obs generateMaskForInstances:obs.allInstances
                                                        error:&err];
        if(pbuf)
        {
          CVPixelBufferLockBaseAddress(pbuf, kCVPixelBufferLock_ReadOnly);
          const int mw = (int)CVPixelBufferGetWidth(pbuf);
          const int mh = (int)CVPixelBufferGetHeight(pbuf);
          const float *base = (const float *)CVPixelBufferGetBaseAddress(pbuf);
          const size_t stride = CVPixelBufferGetBytesPerRow(pbuf) / sizeof(float);
          float *sm = (float *)malloc((size_t)mw * mh * sizeof(float));
          if(sm)
            for(int y = 0; y < mh; y++)
              memcpy(sm + (size_t)y * mw, base + (size_t)y * stride, mw * sizeof(float));
          CVPixelBufferUnlockBaseAddress(pbuf, kCVPixelBufferLock_ReadOnly);
          CVBufferRelease(pbuf);
          if(sm)
          {
            if(subject_mask) *subject_mask = sm;
            else free(sm);
            if(smw) *smw = mw;
            if(smh) *smh = mh;
            json_builder_set_member_name(builder, "subject_mask");
            json_builder_begin_object(builder);
            json_builder_set_member_name(builder, "w");
            json_builder_add_int_value(builder, mw);
            json_builder_set_member_name(builder, "h");
            json_builder_add_int_value(builder, mh);
            json_builder_end_object(builder);
          }
        }
      }

      json_builder_end_object(builder);
      JsonGenerator *gen = json_generator_new();
      JsonNode *root = json_builder_get_root(builder);
      json_generator_set_root(gen, root);
      gchar *str = json_generator_to_data(gen, NULL);
      *json_out = strdup(str ? str : "{}");
      g_free(str);
      json_node_free(root);
      g_object_unref(gen);
      g_object_unref(builder);

      CGImageRelease(cgimg);
      free(rgba);
      return 0;
    }
    @catch(NSException *exc)
    {
      g_object_unref(builder);
      CGImageRelease(cgimg);
      free(rgba);
      return 1;
    }
  }
  return 1;
}
}
