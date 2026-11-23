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

// keypoint-driven portrait reshaping (beauty roadmap P3/P4): two
// displacement fields compose additively -- the jawline ring pulled
// toward the face center (gated by the feathered contour polygon) and
// body warp operators from the pose joints (translate discs for slim
// zones, linearized anisotropic scale discs for lengthen/bust, gated
// by the subject silhouette). all geometry arrives in normalized
// TOP-left coords and is scaled to pixels here, matching the CPU/rust
// field exactly; sampling is manual bilinear for CPU/CL parity.

// body operator, packed 8 floats by the rust core:
// [cx, cy, r, dx, dy, kx, ky, kind]; coords normalized TOP-left,
// r/dx/dy fractions of the image diagonal, kind 0 = subject-gated

float2 body_displacement(const float px, const float py,
                         constant const float *ops, const int n_ops,
                         const float diag,
                         global const float *subj, const int smw, const int smh,
                         const float iw, const float ih)
{
    float2 acc = (float2)(0.0f);
    for(int i = 0; i < n_ops; i++)
    {
        const float cx = ops[8 * i + 0];
        const float cy = ops[8 * i + 1];
        const float r = max(ops[8 * i + 2] * diag, 1.0f);
        const float2 d = (float2)(px - cx * iw, py - cy * ih);
        const float dist = length(d);
        if(dist > r) continue;
        const float t = dist / r;
        const float w = (1.0f - t * t) * (1.0f - t * t);
        float mgate = 1.0f;
        if(smw > 1 && smh > 1)
        {
            // bilinear subject-mask sample at the normalized position
            const float fx = clamp(px / iw, 0.0f, 1.0f) * (smw - 1);
            const float fy = clamp(py / ih, 0.0f, 1.0f) * (smh - 1);
            const int x0 = (int)fx;
            const int y0 = (int)fy;
            const int x1 = min(smw - 1, x0 + 1);
            const int y1 = min(smh - 1, y0 + 1);
            const float tx = fx - x0;
            const float ty = fy - y0;
            const float a = subj[y0 * smw + x0];
            const float b = subj[y0 * smw + x1];
            const float c = subj[y1 * smw + x0];
            const float e = subj[y1 * smw + x1];
            mgate = (a * (1.0f - tx) + b * tx) * (1.0f - ty)
                  + (c * (1.0f - tx) + e * tx) * ty;
        }
        if(mgate <= 1e-3f) continue;
        // translate disc: content moves by (dx, dy) * diag; scale disc:
        // backward map of magnification m around c is p - (m-1)(p-c)
        acc += w * mgate
             * (float2)(ops[8 * i + 3] * diag + (ops[8 * i + 5] - 1.0f) * d.x,
                        ops[8 * i + 4] * diag + (ops[8 * i + 6] - 1.0f) * d.y);
    }
    return acc;
}

float2 ring_displacement(const float px, const float py,
                         constant const float *contour, const int n_pts,
                         const float cx, const float cy, const float jaw,
                         const float iw, const float ih, float *gate)
{
    *gate = 0.0f;
    if(jaw <= 0.0f || n_pts < 3) return (float2)(0.0f);

    // ring points below the face center, pulled toward it
    float2 acc = (float2)(0.0f);
    float wsum = 0.0f;
    for(int i = 0; i < n_pts; i++)
    {
        const float rx = contour[2 * i] * iw;
        const float ry = contour[2 * i + 1] * ih;
        if(ry <= cy * ih) continue;
        const float2 d = (float2)(cx * iw - rx, cy * ih - ry);
        const float dist = length(d) + 1e-6f;
        const float mag = jaw * 0.03f * dist;
        const float rr = length((float2)(rx - cx * iw, ry - cy * ih)) + 1e-4f;
        const float t = clamp(length((float2)(px - rx, py - ry)) / rr, 0.0f, 1.0f);
        const float w = (1.0f - t * t) * (1.0f - t * t);
        acc += w * d / dist * mag;
        wsum += w;
    }
    if(wsum > 1e-6f) acc /= wsum;

    // feathered polygon gate over the full contour
    int inside = 0;
    int j = n_pts - 1;
    float best = 1e9f;
    const float feather = max(jaw * 0.03f * length((float2)(iw, ih)) * 0.5f, 2.0f);
    for(int i = 0; i < n_pts; i++)
    {
        const float ax = contour[2 * i] * iw;
        const float ay = contour[2 * i + 1] * ih;
        const float bx = contour[2 * j] * iw;
        const float by = contour[2 * j + 1] * ih;
        if(((ay > py) != (by > py))
           && (px < (bx - ax) * (py - ay) / (by - ay + 1e-9f) + ax))
            inside = !inside;
        const float2 e = (float2)(bx - ax, by - ay);
        const float len2 = dot(e, e);
        float t = len2 > 1e-9f ? dot((float2)(px, py) - (float2)(ax, ay), e) / len2 : 0.0f;
        t = clamp(t, 0.0f, 1.0f);
        best = min(best, length((float2)(px, py) - ((float2)(ax, ay) + t * e)));
        j = i;
    }
    const float poly = inside
        ? 1.0f
        : max(1.0f - clamp(best / feather, 0.0f, 1.0f), 0.0f);
    *gate = poly;
    return acc;
}

float4 bilinear_read(read_only image2d_t in, const float fx, const float fy,
                     const int iw, const int ih)
{
    const int x0 = (int)clamp(floor(fx), 0.0f, (float)(iw - 1));
    const int y0 = (int)clamp(floor(fy), 0.0f, (float)(ih - 1));
    const int x1 = min(iw - 1, x0 + 1);
    const int y1 = min(ih - 1, y0 + 1);
    const float tx = clamp(fx - x0, 0.0f, 1.0f);
    const float ty = clamp(fy - y0, 0.0f, 1.0f);
    const float4 p00 = read_imagef(in, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE,
                                   (int2)(x0, y0));
    const float4 p01 = read_imagef(in, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE,
                                   (int2)(x1, y0));
    const float4 p10 = read_imagef(in, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE,
                                   (int2)(x0, y1));
    const float4 p11 = read_imagef(in, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE,
                                   (int2)(x1, y1));
    return p00 * (1.0f - tx) * (1.0f - ty) + p01 * tx * (1.0f - ty)
         + p10 * (1.0f - tx) * ty + p11 * tx * ty;
}

__kernel void reshape_warp(read_only image2d_t in, write_only image2d_t out,
                           constant const float *ops, const int n_ops,
                           global const float *subj, const int smw, const int smh,
                           constant const float *contour, const int n_pts,
                           const float cx, const float cy, const float jaw,
                           const int iw, const int ih,
                           const int ox, const int oy,
                           const int width, const int height)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if(x >= width || y >= height) return;

    const float px = (float)x + ox;
    const float py = (float)y + oy;
    const float diag = length((float2)(iw, ih));

    float jgate = 0.0f;
    const float2 jdisp = ring_displacement(px, py, contour, n_pts, cx, cy, jaw,
                                           (float)iw, (float)ih, &jgate);
    const float2 bdisp = body_displacement(px, py, ops, n_ops, diag,
                                           subj, smw, smh,
                                           (float)iw, (float)ih);
    const float gate = clamp(max(jgate, length(bdisp) > 0.0f ? 1.0f : 0.0f), 0.0f, 1.0f);

    float4 result;
    if(gate <= 0.0f)
    {
        result = read_imagef(in, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE,
                             (int2)(px, py));
    }
    else
    {
        const float2 disp = jdisp * jgate + bdisp;
        result = bilinear_read(in, px - disp.x, py - disp.y, iw, ih);
    }
    write_imagef(out, (int2)(x, y), result);
}
