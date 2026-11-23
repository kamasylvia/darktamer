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

// keypoint-driven portrait reshaping: pulls the jawline ring of
// face-contour points toward the face center. inverse mapping -- every
// output pixel samples the input at (p - disp(p)); pixels outside the
// feathered polygon gate are written back verbatim. per-pixel gate,
// no grid approximation -- exact but O(n_edges) per pixel.

float2 kernel_displacement(const float px, const float py,
                           constant const float2 *ring, const int ring_n,
                           const float2 center, const float strength,
                           const float scale_x, const float scale_y)
{
    float2 acc = (float2)(0.0f);
    float wsum = 0.0f;
    for(int i = 0; i < ring_n; i++)
    {
        const float2 rpos = ring[i];
        if(rpos.y <= center.y) continue;
        const float2 d = center.xy - rpos;
        const float dist = length(d) + 1e-6f;
        const float mag = strength * 0.03f * dist;
        const float2 dir = d / dist;
        const float rr = length((float2)((rpos.x - center.x) * scale_x,
                                          (rpos.y - center.y) * scale_y)) + 1e-4f;
        const float t = clamp(length((float2)((px - rpos.x) * scale_x,
                                               (py - rpos.y) * scale_y)) / rr, 0.0f, 1.0f);
        const float wgt = (1.0f - t * t) * (1.0f - t * t);
        acc += wgt * dir * mag;
        wsum += wgt;
    }
    if(wsum > 1e-6f) acc /= wsum;
    return acc;
}

float kernel_point_in_poly(const float px, const float py,
                           constant const float2 *poly, const int n)
{
    int inside = 0;
    int j = n - 1;
    for(int i = 0; i < n; i++)
    {
        if(((poly[i].y > py) != (poly[j].y > py))
           && (px < (poly[j].x - poly[i].x) * (py - poly[i].y)
                        / (poly[j].y - poly[i].y + 1e-9f) + poly[i].x))
            inside = !inside;
        j = i;
    }
    return inside ? 1.0f : 0.0f;
}

float kernel_dist_to_poly(const float px, const float py,
                          constant const float2 *poly, const int n)
{
    float best = 1e9f;
    int j = n - 1;
    for(int i = 0; i < n; i++)
    {
        const float2 a = poly[i];
        const float2 b = poly[j];
        const float2 e = b - a;
        const float len2 = dot(e, e);
        float t = len2 > 1e-9f ? dot((float2)(px, py) - a, e) / len2 : 0.0f;
        t = clamp(t, 0.0f, 1.0f);
        const float2 q = a + t * e;
        const float d = length((float2)(px, py) - q);
        best = min(best, d);
        j = i;
    }
    return best;
}

__kernel void reshape_warp(read_only image2d_t in, write_only image2d_t out,
                           constant const float2 *contour, constant const int *n_pts_ptr,
                           constant const float2 *center_ptr,
                           const int iw, const int ih,
                           const int ox, const int oy,
                           const int width, const int height,
                           const float strength)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if(x >= width || y >= height) return;
    const int n_pts = *n_pts_ptr;
    const float2 center = *center_ptr;

    const float sx = (float)x + ox;
    const float sy = (float)y + oy;
    const float px = sx;
    const float py = sy;

    const float scale_x = (float)iw;
    const float scale_y = (float)ih;

    const float2 disp = kernel_displacement(px, py, contour, n_pts, center, strength,
                                             scale_x, scale_y);
    const float inside = kernel_point_in_poly(px, py, contour, n_pts);
    const float dist_out = kernel_dist_to_poly(px, py, contour, n_pts);
    const float feather = max(strength * 0.03f * length((float2)(iw, ih)) * 0.5f, 2.0f);
    const float gate = inside > 0.5f
        ? 1.0f
        : max(1.0f - clamp(dist_out / feather, 0.0f, 1.0f), 0.0f);

    float4 result;
    if(gate <= 0.0f)
    {
        result = read_imagef(in, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE,
                             (int2)(sx, sy));
    }
    else
    {
        const float fx = px - disp.x * gate;
        const float fy = py - disp.y * gate;
        int2 src = (int2)((int)clamp(floor(fx), 0.0f, (float)(iw - 1)),
                          (int)clamp(floor(fy), 0.0f, (float)(ih - 1)));
        result = read_imagef(in, CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE, src);
    }
    write_imagef(out, (int2)(x, y), result);
}
