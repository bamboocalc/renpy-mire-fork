# Copyright 2004-2026 Tom Rothamel <pytom@bishoujo.us>
#
# Permission is hereby granted, free of charge, to any person
# obtaining a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
# LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
# WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

from __future__ import print_function

from libc.stdlib cimport malloc, realloc, free
from libc.math cimport hypot, fabs, fabsf, isfinite

from renpy.gl2.gl2polygon cimport Polygon, Point2
from renpy.gl2.gl2mesh cimport Mesh, AttributeLayout
from renpy.gl2.gl2mesh import SOLID_LAYOUT, TEXTURE_LAYOUT

cdef struct TriBox:
    float minx
    float miny
    float minz
    float maxx
    float maxy
    float maxz
    float cx
    float cy
    float cz

cdef struct BVHBuildItem:
    int node_idx
    int start
    int end
    int depth

cdef inline bint _ray_box_hit(
        const BVHNode *node,
        double ox, double oy, double oz,
        double dx, double dy, double dz,
        double inv_dx, double inv_dy, double inv_dz,
        double ray_tmin, double ray_tmax,
        double *out_t) noexcept:

    cdef double tmin = ray_tmin, tmax = ray_tmax, t1, t2, tmp

    if fabs(dx) < 1e-12:
        if ox < node.minx - 1e-5 or ox > node.maxx + 1e-5:
            return False
    else:
        t1 = (node.minx - 1e-5 - ox) * inv_dx
        t2 = (node.maxx + 1e-5 - ox) * inv_dx
        if t1 > t2:
            tmp = t1; t1 = t2; t2 = tmp
        if t1 > tmin: tmin = t1
        if t2 < tmax: tmax = t2
        if tmin > tmax:
            return False

    if fabs(dy) < 1e-12:
        if oy < node.miny - 1e-5 or oy > node.maxy + 1e-5:
            return False
    else:
        t1 = (node.miny - 1e-5 - oy) * inv_dy
        t2 = (node.maxy + 1e-5 - oy) * inv_dy
        if t1 > t2:
            tmp = t1; t1 = t2; t2 = tmp
        if t1 > tmin: tmin = t1
        if t2 < tmax: tmax = t2
        if tmin > tmax:
            return False

    if fabs(dz) < 1e-12:
        if oz < node.minz - 1e-5 or oz > node.maxz + 1e-5:
            return False
    else:
        t1 = (node.minz - 1e-5 - oz) * inv_dz
        t2 = (node.maxz + 1e-5 - oz) * inv_dz
        if t1 > t2:
            tmp = t1; t1 = t2; t2 = tmp
        if t1 > tmin: tmin = t1
        if t2 < tmax: tmax = t2
        if tmin > tmax:
            return False

    out_t[0] = tmin
    return True

cdef inline bint _ray_triangle_hit(
        Point3 *pts, int num_points, unsigned int *tris, int tri_idx,
        Matrix transform, int cull_mode,
        double ox, double oy, double oz, double dx, double dy, double dz,
        double best_z, double *out_z, double *out_t) noexcept:

    cdef unsigned int i0 = tris[tri_idx * 3]
    cdef unsigned int i1 = tris[tri_idx * 3 + 1]
    cdef unsigned int i2 = tris[tri_idx * 3 + 2]
    cdef double v0x, v0y, v0z, e1x, e1y, e1z, e2x, e2y, e2z
    cdef double pvecx, pvecy, pvecz, tvecx, tvecy, tvecz, qvecx, qvecy, qvecz
    cdef double det, inv_det, u, v, t, hx, hy, hz, z_ndc, cross_h
    cdef float px, py, pz, pw
    cdef float ax0, ay0, az0, aw0, ax1, ay1, az1, aw1, ax2, ay2, az2, aw2

    if i0 >= <unsigned int> num_points or i1 >= <unsigned int> num_points or i2 >= <unsigned int> num_points:
        return False

    v0x = pts[i0].x
    v0y = pts[i0].y
    v0z = pts[i0].z
    e1x = pts[i1].x - v0x
    e1y = pts[i1].y - v0y
    e1z = pts[i1].z - v0z
    e2x = pts[i2].x - v0x
    e2y = pts[i2].y - v0y
    e2z = pts[i2].z - v0z

    pvecx = dy * e2z - dz * e2y
    pvecy = dz * e2x - dx * e2z
    pvecz = dx * e2y - dy * e2x
    det = e1x * pvecx + e1y * pvecy + e1z * pvecz
    if fabs(det) < 1e-12:
        return False

    inv_det = 1.0 / det
    tvecx = ox - v0x
    tvecy = oy - v0y
    tvecz = oz - v0z
    u = (tvecx * pvecx + tvecy * pvecy + tvecz * pvecz) * inv_det
    if u < -1e-6 or u > 1.0 + 1e-6:
        return False

    qvecx = tvecy * e1z - tvecz * e1y
    qvecy = tvecz * e1x - tvecx * e1z
    qvecz = tvecx * e1y - tvecy * e1x
    v = (dx * qvecx + dy * qvecy + dz * qvecz) * inv_det
    if v < -1e-6 or u + v > 1.0 + 1e-6:
        return False

    t = (e2x * qvecx + e2y * qvecy + e2z * qvecz) * inv_det
    hx = ox + t * dx
    hy = oy + t * dy
    hz = oz + t * dz

    transform.transform4(&px, &py, &pz, &pw, <float> hx, <float> hy, <float> hz, 1.0)
    if pw <= 1e-6:
        return False

    z_ndc = pz / pw
    if z_ndc < -1.0 or z_ndc > 1.0 or z_ndc >= best_z:
        return False

    if cull_mode != 0:
        transform.transform4(&ax0, &ay0, &az0, &aw0, pts[i0].x, pts[i0].y, pts[i0].z, 1.0)
        transform.transform4(&ax1, &ay1, &az1, &aw1, pts[i1].x, pts[i1].y, pts[i1].z, 1.0)
        transform.transform4(&ax2, &ay2, &az2, &aw2, pts[i2].x, pts[i2].y, pts[i2].z, 1.0)
        cross_h = (
            <double> ax0 * (<double> ay1 * aw2 - <double> aw1 * ay2)
            - <double> ay0 * (<double> ax1 * aw2 - <double> aw1 * ax2)
            + <double> aw0 * (<double> ax1 * ay2 - <double> ay1 * ax2)
        )
        if cull_mode == 1 and cross_h <= 0.0:
            return False
        if cull_mode == 2 and cross_h >= 0.0:
            return False

    out_z[0] = z_ndc
    out_t[0] = t
    return True

cdef class Mesh3(Mesh):

    def __init__(Mesh3 self, AttributeLayout layout, int points, int triangles):
        """
        `layout`
            An object that contains information about how non-geometry attributes
            are laid out.

        `points`
            The number of points for which space should be allocated.

        `triangles`
            The number of triangles for which space should be allocated.

        If `points` or `triangles` are 0, no allocation takes place. The creator
        of the Mesh is responsible for setting point, point_data, attribute, and
        triangle, and for freeing the data when done.
        """

        self.points = 0
        self.point_size = 3

        self.layout = layout

        self.allocated_points = points

        if points:
            self.point = <Point3 *> malloc(points * sizeof(Point3))
            self.point_data = <float *> self.point

            self.attribute = <float *> malloc(points * layout.stride * sizeof(float))

        self.allocated_triangles = triangles

        if triangles:
            self.triangles = 0
            self.triangle = <unsigned int *> malloc(triangles * 3 * sizeof(unsigned int))


    def __dealloc__(Mesh3 self):
        if self.allocated_points:
            free(self.point)
            free(self.attribute)

        if self.allocated_triangles:
            free(self.triangle)

        if self.bvh_nodes != NULL:
            free(self.bvh_nodes)
            self.bvh_nodes = NULL

        if self.bvh_tris != NULL:
            free(self.bvh_tris)
            self.bvh_tris = NULL

    def __repr__(Mesh3 self):

        cdef int i
        cdef int j

        rv = "<Mesh3 {!r}".format(self.layout.offset)

        for i in range(self.points):
            rv += "\n    {}: {: >8.3f} {:> 8.3f} {:> 8.3f} | ".format(chr(i + 65), self.point[i].x, self.point[i].y, self.point[i].z)
            for j in range(self.layout.stride):
                rv += "{:> 8.3f} ".format(self.attribute[i * self.layout.stride + j])

        rv += "\n    "

        for i in range(self.triangles):
            rv += "{}-{}-{} ".format(
                chr(self.triangle[i * 3 + 0] + 65),
                chr(self.triangle[i * 3 + 1] + 65),
                chr(self.triangle[i * 3 + 2] + 65),
                )

        rv += ">"

        return rv

    @staticmethod
    def rectangle(
            double pl, double pb, double pr, double pt
            ):

        cdef Mesh3 rv = Mesh3(SOLID_LAYOUT, 4, 2)

        rv.points = 4

        rv.point[0].x = pl
        rv.point[0].y = pb
        rv.point[0].z = 0

        rv.point[1].x = pr
        rv.point[1].y = pb
        rv.point[1].z = 0

        rv.point[2].x = pr
        rv.point[2].y = pt
        rv.point[2].z = 0

        rv.point[3].x = pl
        rv.point[3].y = pt
        rv.point[3].z = 0

        rv.triangles = 2

        rv.triangle[0] = 0
        rv.triangle[1] = 1
        rv.triangle[2] = 2

        rv.triangle[3] = 0
        rv.triangle[4] = 2
        rv.triangle[5] = 3

        rv.point_version = 1
        rv.triangle_version = 1

        return rv

    @staticmethod
    def texture_rectangle(
        double pl, double pb, double pr, double pt,
        double tl, double tb, double tr, double tt
        ):

        cdef Mesh3 rv = Mesh3(TEXTURE_LAYOUT, 4, 2)

        rv.points = 4

        rv.point[0].x = pl
        rv.point[0].y = pb
        rv.point[0].z = 0

        rv.point[1].x = pr
        rv.point[1].y = pb
        rv.point[1].z = 0

        rv.point[2].x = pr
        rv.point[2].y = pt
        rv.point[2].z = 0

        rv.point[3].x = pl
        rv.point[3].y = pt
        rv.point[3].z = 0

        rv.attribute[0] = tl
        rv.attribute[1] = tb

        rv.attribute[2] = tr
        rv.attribute[3] = tb

        rv.attribute[4] = tr
        rv.attribute[5] = tt

        rv.attribute[6] = tl
        rv.attribute[7] = tt

        rv.triangles = 2

        rv.triangle[0] = 0
        rv.triangle[1] = 1
        rv.triangle[2] = 2

        rv.triangle[3] = 0
        rv.triangle[4] = 2
        rv.triangle[5] = 3

        rv.point_version = 1
        rv.triangle_version = 1
        rv.attribute_version = 1

        return rv

    cpdef Mesh3 crop(Mesh3 self, Polygon p):
        """
        Crops this mesh against Polygon `p`, and returns a new Mesh3.
        """

        cdef Mesh3 rv = crop_mesh(self, p)

        if rv is not self:
            rv.point_version = 1
            rv.triangle_version = 1
            rv.attribute_version = 1

        return rv

    def _attribute_digest(Mesh3 self):
        """Compare imported vertex attributes without expanding them into Python floats."""
        import hashlib
        cdef Py_ssize_t size = <Py_ssize_t> self.points * self.layout.stride * sizeof(float)
        if not size:
            return None
        if self.attribute == NULL or self.points > self.allocated_points or size < 0:
            raise ValueError("Invalid mesh attributes.")
        return hashlib.sha256((<char *> self.attribute)[:size]).digest()

    def get_points(Mesh3 self):
        """
        Returns the points that make up this mesh as tuples.
        """

        cdef int i

        rv = [ ]

        for i in range(self.points):
            rv.append((self.point[i].x, self.point[i].y, self.point[i].z, 1.0))

        return rv

    cpdef bint is_visible(Mesh3 self, Matrix transform):
        """Conservatively tests imported bounds against the six homogeneous clip planes."""

        if self.bounds is None:
            return True

        cdef float x, y, z, w, margin
        cdef float x0, y0, z0, x1, y1, z1
        cdef int i, outside, common = 63
        x0, y0, z0, x1, y1, z1 = self.bounds

        for i in range(8):
            transform.transform4(&x, &y, &z, &w,
                x1 if i & 1 else x0, y1 if i & 2 else y0, z1 if i & 4 else z0, 1.0)
            if not (isfinite(x) and isfinite(y) and isfinite(z) and isfinite(w)):
                return True

            margin = 0.00001 * (fabsf(w) + 1.0)
            outside = 0
            if x < -w - margin: outside |= 1
            if x > w + margin: outside |= 2
            if y < -w - margin: outside |= 4
            if y > w + margin: outside |= 8
            if z < -w - margin: outside |= 16
            if z > w + margin: outside |= 32
            common &= outside
            if not common:
                return True

        return False

    cdef bint _ensure_bvh(Mesh3 self) noexcept:
        cdef int i, k, valid = 0, max_nodes, node_count, sp = 0
        cdef int ni, start, end, depth, count, axis, mid, left_i, right_i, left_node, right_node
        cdef unsigned int i0, i1, i2, tmp_tri
        cdef float x0, y0, z0, x1, y1, z1, x2, y2, z2
        cdef float minx, miny, minz, maxx, maxy, maxz
        cdef float bminx, bminy, bminz, bmaxx, bmaxy, bmaxz
        cdef float cminx, cminy, cminz, cmaxx, cmaxy, cmaxz
        cdef float ex, ey, ez, extent, split, val
        cdef Point3 *pts = self.point
        cdef unsigned int *tris = self.triangle
        cdef TriBox *boxes = NULL
        cdef TriBox *tb
        cdef unsigned int *bvh_tris = NULL
        cdef BVHNode *nodes = NULL
        cdef BVHNode *shrunk
        cdef BVHBuildItem stack[64]
        cdef BVHBuildItem item

        if self.triangles < 32 or self.point_version == 0 or self.triangle_version == 0:
            return False

        if (self.bvh_nodes != NULL
                and self.bvh_point_version == self.point_version
                and self.bvh_triangle_version == self.triangle_version):
            return True

        if self.bvh_nodes != NULL:
            free(self.bvh_nodes)
            self.bvh_nodes = NULL
        if self.bvh_tris != NULL:
            free(self.bvh_tris)
            self.bvh_tris = NULL
        self.bvh_node_count = 0

        boxes = <TriBox *> malloc(self.triangles * sizeof(TriBox))
        bvh_tris = <unsigned int *> malloc(self.triangles * sizeof(unsigned int))
        if boxes == NULL or bvh_tris == NULL:
            free(boxes)
            free(bvh_tris)
            return False

        for i in range(self.triangles):
            i0 = tris[i * 3]
            i1 = tris[i * 3 + 1]
            i2 = tris[i * 3 + 2]
            if i0 >= <unsigned int> self.points or i1 >= <unsigned int> self.points or i2 >= <unsigned int> self.points:
                continue
            x0 = pts[i0].x; y0 = pts[i0].y; z0 = pts[i0].z
            x1 = pts[i1].x; y1 = pts[i1].y; z1 = pts[i1].z
            x2 = pts[i2].x; y2 = pts[i2].y; z2 = pts[i2].z
            if not (isfinite(x0) and isfinite(y0) and isfinite(z0)
                    and isfinite(x1) and isfinite(y1) and isfinite(z1)
                    and isfinite(x2) and isfinite(y2) and isfinite(z2)):
                continue
            minx = x0 if x0 < x1 else x1
            if x2 < minx: minx = x2
            miny = y0 if y0 < y1 else y1
            if y2 < miny: miny = y2
            minz = z0 if z0 < z1 else z1
            if z2 < minz: minz = z2
            maxx = x0 if x0 > x1 else x1
            if x2 > maxx: maxx = x2
            maxy = y0 if y0 > y1 else y1
            if y2 > maxy: maxy = y2
            maxz = z0 if z0 > z1 else z1
            if z2 > maxz: maxz = z2
            boxes[i].minx = minx; boxes[i].miny = miny; boxes[i].minz = minz
            boxes[i].maxx = maxx; boxes[i].maxy = maxy; boxes[i].maxz = maxz
            boxes[i].cx = 0.5 * (minx + maxx)
            boxes[i].cy = 0.5 * (miny + maxy)
            boxes[i].cz = 0.5 * (minz + maxz)
            bvh_tris[valid] = i
            valid += 1

        if valid == 0:
            free(boxes)
            free(bvh_tris)
            return False

        max_nodes = 2 * valid
        nodes = <BVHNode *> malloc(max_nodes * sizeof(BVHNode))
        if nodes == NULL:
            free(boxes)
            free(bvh_tris)
            return False

        node_count = 1
        stack[0].node_idx = 0
        stack[0].start = 0
        stack[0].end = valid
        stack[0].depth = 0
        sp = 1

        while sp > 0:
            sp -= 1
            item = stack[sp]
            ni = item.node_idx
            start = item.start
            end = item.end
            depth = item.depth
            count = end - start

            tb = &boxes[bvh_tris[start]]
            bminx = tb.minx; bminy = tb.miny; bminz = tb.minz
            bmaxx = tb.maxx; bmaxy = tb.maxy; bmaxz = tb.maxz
            cminx = cmaxx = tb.cx
            cminy = cmaxy = tb.cy
            cminz = cmaxz = tb.cz

            for k in range(start + 1, end):
                tb = &boxes[bvh_tris[k]]
                if tb.minx < bminx: bminx = tb.minx
                if tb.miny < bminy: bminy = tb.miny
                if tb.minz < bminz: bminz = tb.minz
                if tb.maxx > bmaxx: bmaxx = tb.maxx
                if tb.maxy > bmaxy: bmaxy = tb.maxy
                if tb.maxz > bmaxz: bmaxz = tb.maxz
                if tb.cx < cminx: cminx = tb.cx
                if tb.cx > cmaxx: cmaxx = tb.cx
                if tb.cy < cminy: cminy = tb.cy
                if tb.cy > cmaxy: cmaxy = tb.cy
                if tb.cz < cminz: cminz = tb.cz
                if tb.cz > cmaxz: cmaxz = tb.cz

            nodes[ni].minx = bminx; nodes[ni].miny = bminy; nodes[ni].minz = bminz
            nodes[ni].maxx = bmaxx; nodes[ni].maxy = bmaxy; nodes[ni].maxz = bmaxz

            if count <= 8 or depth >= 60 or node_count + 2 > max_nodes:
                nodes[ni].left = start
                nodes[ni].right = 0
                nodes[ni].count = count
                continue

            ex = cmaxx - cminx
            ey = cmaxy - cminy
            ez = cmaxz - cminz
            axis = 0
            extent = ex
            if ey > extent:
                axis = 1
                extent = ey
            if ez > extent:
                axis = 2
                extent = ez

            # Fall back to equal-count halving past depth 32 so tree depth stays strictly below stack[64].
            if depth >= 32 or extent <= 1e-12:
                mid = start + (count >> 1)
            else:
                if axis == 0:
                    split = 0.5 * (cminx + cmaxx)
                elif axis == 1:
                    split = 0.5 * (cminy + cmaxy)
                else:
                    split = 0.5 * (cminz + cmaxz)

                left_i = start
                right_i = end - 1
                while left_i <= right_i:
                    if axis == 0:
                        val = boxes[bvh_tris[left_i]].cx
                    elif axis == 1:
                        val = boxes[bvh_tris[left_i]].cy
                    else:
                        val = boxes[bvh_tris[left_i]].cz
                    if val < split:
                        left_i += 1
                    else:
                        tmp_tri = bvh_tris[left_i]
                        bvh_tris[left_i] = bvh_tris[right_i]
                        bvh_tris[right_i] = tmp_tri
                        right_i -= 1
                mid = left_i
                if mid <= start or mid >= end:
                    mid = start + (count >> 1)

            left_node = node_count
            right_node = node_count + 1
            node_count += 2
            nodes[ni].left = left_node
            nodes[ni].right = right_node
            nodes[ni].count = 0

            stack[sp].node_idx = right_node
            stack[sp].start = mid
            stack[sp].end = end
            stack[sp].depth = depth + 1
            sp += 1
            stack[sp].node_idx = left_node
            stack[sp].start = start
            stack[sp].end = mid
            stack[sp].depth = depth + 1
            sp += 1

        free(boxes)
        shrunk = <BVHNode *> realloc(nodes, node_count * sizeof(BVHNode))
        if shrunk != NULL:
            nodes = shrunk

        self.bvh_nodes = nodes
        self.bvh_tris = bvh_tris
        self.bvh_node_count = node_count
        self.bvh_point_version = self.point_version
        self.bvh_triangle_version = self.triangle_version
        return True

    cpdef object ray_hit(Mesh3 self, Matrix transform, double sx, double sy, object cull_face=None,
            double max_z=2.0, bint any_hit=False):
        """Returns a hit before max_z in clip depth [-1, 1], nearest unless any_hit is requested."""

        if self.triangles <= 0 or self.points <= 0 or max_z <= -1.0:
            return None

        cdef int i, k, sp, ni, pos_w = 0, cull_mode = 0
        cdef float px, py, pz, pw, nx, ny, nz, nw, fx, fy, fz, fw
        cdef double bx0, by0, bz0, bx1, by1, bz1
        cdef double minx = 0.0, maxx = 0.0, miny = 0.0, maxy = 0.0, vx, vy
        cdef double ox, oy, oz, dx, dy, dz, inv_dx = 0.0, inv_dy = 0.0, inv_dz = 0.0
        cdef double ray_tmin, ray_tmax, w_n, w_f, denom, root_t, tl, tr
        cdef double hit_z = 0.0, hit_t = 0.0, best_z = max_z, minz = 2.0
        cdef bint hit = False, monotonic_t, hit_l, hit_r
        cdef Point3 *pts = self.point
        cdef unsigned int *tris = self.triangle
        cdef BVHNode *node
        cdef BVHNode root_box
        cdef int bvh_stack[64]
        cdef double t_stack[64]
        cdef Matrix inv

        if cull_face == "ccw":
            cull_mode = 1
        elif cull_face == "cw":
            cull_mode = 2

        if self.bounds is not None:
            bx0, by0, bz0, bx1, by1, bz1 = self.bounds
            for i in range(8):
                transform.transform4(&px, &py, &pz, &pw,
                    <float> (bx1 if i & 1 else bx0),
                    <float> (by1 if i & 2 else by0),
                    <float> (bz1 if i & 4 else bz0),
                    1.0)
                if pw > 1e-6:
                    vx = px / pw
                    vy = py / pw
                    minz = min(minz, <double> pz / pw)
                    if pos_w == 0:
                        minx = maxx = vx
                        miny = maxy = vy
                    else:
                        if vx < minx: minx = vx
                        if vx > maxx: maxx = vx
                        if vy < miny: miny = vy
                        if vy > maxy: maxy = vy
                    pos_w += 1
            if pos_w == 0:
                return None
            if pos_w == 8 and (sx < minx - 1.0 or sx > maxx + 1.0 or sy < miny - 1.0 or sy > maxy + 1.0
                    or minz > max_z + 1e-5):
                return None

        inv = transform.inverse()
        # z_ndc=0 stays finite even for infinite-far perspective cameras.
        inv.transform4(&nx, &ny, &nz, &nw, <float> sx, <float> sy, -1.0, 1.0)
        inv.transform4(&fx, &fy, &fz, &fw, <float> sx, <float> sy, 0.0, 1.0)
        if fabs(nw) < 1e-12 or fabs(fw) < 1e-12:
            return None

        ox = nx / nw
        oy = ny / nw
        oz = nz / nw
        dx = fx / fw - ox
        dy = fy / fw - oy
        dz = fz / fw - oz
        if dx * dx + dy * dy + dz * dz < 1e-24:
            return None

        if fabs(dx) >= 1e-12:
            inv_dx = 1.0 / dx
        if fabs(dy) >= 1e-12:
            inv_dy = 1.0 / dy
        if fabs(dz) >= 1e-12:
            inv_dz = 1.0 / dz

        # When both near and mid clip weights are positive, z_ndc increases strictly with ray t >= 0.
        monotonic_t = (nw > 0.0 and fw > 0.0)
        ray_tmin = -1e-4 if monotonic_t else -1e30
        ray_tmax = 1e30
        if monotonic_t and max_z < 1.0:
            w_n = 1.0 / nw
            w_f = 1.0 / fw
            denom = (1.0 + max_z) * w_n - max_z * w_f
            if denom > 1e-12:
                ray_tmax = ((1.0 + max_z) * w_n) / denom + 1e-4

        if self.bounds is not None:
            root_box.minx = <float> bx0; root_box.miny = <float> by0; root_box.minz = <float> bz0
            root_box.maxx = <float> bx1; root_box.maxy = <float> by1; root_box.maxz = <float> bz1
            if not _ray_box_hit(&root_box, ox, oy, oz, dx, dy, dz, inv_dx, inv_dy, inv_dz, ray_tmin, ray_tmax, &root_t):
                return None

        if self._ensure_bvh():
            if not _ray_box_hit(&self.bvh_nodes[0], ox, oy, oz, dx, dy, dz, inv_dx, inv_dy, inv_dz, ray_tmin, ray_tmax, &root_t):
                return None
            bvh_stack[0] = 0
            t_stack[0] = root_t
            sp = 1
            while sp > 0:
                sp -= 1
                if t_stack[sp] > ray_tmax:
                    continue
                node = &self.bvh_nodes[bvh_stack[sp]]
                if node.count > 0:
                    for k in range(node.left, node.left + node.count):
                        if _ray_triangle_hit(pts, self.points, tris, <int> self.bvh_tris[k], transform, cull_mode,
                                ox, oy, oz, dx, dy, dz, best_z, &hit_z, &hit_t):
                            if any_hit:
                                return hit_z
                            best_z = hit_z
                            if monotonic_t and hit_t + 1e-4 < ray_tmax:
                                ray_tmax = hit_t + 1e-4
                            hit = True
                else:
                    hit_l = _ray_box_hit(&self.bvh_nodes[node.left], ox, oy, oz, dx, dy, dz,
                        inv_dx, inv_dy, inv_dz, ray_tmin, ray_tmax, &tl)
                    hit_r = _ray_box_hit(&self.bvh_nodes[node.right], ox, oy, oz, dx, dy, dz,
                        inv_dx, inv_dy, inv_dz, ray_tmin, ray_tmax, &tr)
                    if hit_l and hit_r:
                        if tl <= tr:
                            bvh_stack[sp] = node.right; t_stack[sp] = tr; sp += 1
                            bvh_stack[sp] = node.left; t_stack[sp] = tl; sp += 1
                        else:
                            bvh_stack[sp] = node.left; t_stack[sp] = tl; sp += 1
                            bvh_stack[sp] = node.right; t_stack[sp] = tr; sp += 1
                    elif hit_l:
                        bvh_stack[sp] = node.left; t_stack[sp] = tl; sp += 1
                    elif hit_r:
                        bvh_stack[sp] = node.right; t_stack[sp] = tr; sp += 1
        else:
            for i in range(self.triangles):
                if _ray_triangle_hit(pts, self.points, tris, i, transform, cull_mode,
                        ox, oy, oz, dx, dy, dz, best_z, &hit_z, &hit_t):
                    if any_hit:
                        return hit_z
                    best_z = hit_z
                    hit = True

        if hit:
            return best_z

        return None

    def get_point0(Mesh3 self):
        """
        Returns the coordinates of one point.
        """

        if self.points == 0:
            return (0.0, 0.0, 0.0, 1.0)
        else:
            return (self.point[0].x, self.point[0].y, self.point[0].z, 1.0)

###############################################################################
# Mesh cropping.

DEF SPLIT_CACHE_LEN = 4

# Stores the information learned about a point when cropping it.
cdef struct CropPoint:
    bint inside
    int replacement

# This is used to indicate that splitting the line between p0 and
# p1 has created point np.
cdef struct CropSplit:
    int p0idx
    int p1idx
    int npidx

# This stores information about the crop operation.
cdef struct CropInfo:

    float x0
    float y0

    float x1
    float y1

    # The number of splits.
    int splits

    # The last four line segment splits.
    CropSplit split[SPLIT_CACHE_LEN]

    # The information learned about the points when cropping them. This
    # is actually created to be
    CropPoint point[0]


cdef void copy_point(Mesh3 old, int op, Mesh3 new, int np):
    """
    Copies the point at index `op` in ci.old to index `np` in ci.new.
    """

    cdef int i
    cdef int stride = old.layout.stride

    new.point[np] = old.point[op]

    for i in range(stride):
        new.attribute[np * stride + i] = old.attribute[op * stride + i]


cdef void intersectLines(
    double x1, double y1,
    double x2, double y2,
    double x3, double y3,
    double x4, double y4,
    float *px, float *py,
    ):
    """
    Given a line that goes through (x1, y1) to (x2, y2), and a second line
    that goes through (x3, y3) and (x4, y4), find the point where the two
    lines intersect.
    """

    cdef double denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)

    px[0] = <float> ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py[0] = <float> ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom


cdef int split_line(Mesh3 old, Mesh3 new, CropInfo *ci, int p0idx, int p1idx):

    cdef int i

    for i in range(SPLIT_CACHE_LEN):
        if (ci.split[i].p0idx == p0idx) and (ci.split[i].p1idx == p1idx):
            return ci.split[i].npidx
        elif (ci.split[i].p0idx == p1idx) and (ci.split[i].p1idx == p0idx):
            return ci.split[i].npidx

    cdef Point3 p0 # old point 0
    cdef Point3 p1 # old point 1
    cdef Point3 np # new point.

    p0 = old.point[p0idx]
    p1 = old.point[p1idx]

    # Find the location of the new point.
    intersectLines(p0.x, p0.y, p1.x, p1.y, ci.x0, ci.y0, ci.x1, ci.y1, &np.x, &np.y)

    # The distance between p0 and p1.
    cdef float p1dist2d = hypot(p1.x - p0.x, p1.y - p0.y)
    cdef float npdist2d = hypot(np.x - p0.x, np.y - p0.y)

    # The z coordinate is interpolated.
    np.z = p0.z + (npdist2d / p1dist2d) * (p1.z - p0.z)

    # Use the distance with z to interpolate attributes.
    cdef float p1dist3d = hypot(p1dist2d, p1.z - p0.z)
    cdef float npdist3d = hypot(npdist2d, np.z - p0.z)
    cdef float d = npdist3d / p1dist3d

    # Allocate a new point.
    cdef int npidx = new.points
    new.point[npidx] = np
    new.points += 1

    # Interpolate the attributes.
    cdef int stride = old.layout.stride
    cdef float a
    cdef float b

    for i in range(stride):
        a = old.attribute[p0idx * stride + i]
        b = old.attribute[p1idx * stride + i]
        new.attribute[npidx * stride + i] = a + d * (b - a)

    ci.split[ci.splits % SPLIT_CACHE_LEN].p0idx = p0idx
    ci.split[ci.splits % SPLIT_CACHE_LEN].p1idx = p1idx
    ci.split[ci.splits % SPLIT_CACHE_LEN].npidx = npidx
    ci.splits += 1

    return npidx


cdef void triangle1(Mesh3 old, Mesh3 new, CropInfo *ci, int p0, int p1, int p2):
    """
    Processes a triangle where only one point is inside the line.
    """

    cdef int a = split_line(old, new, ci, p0, p1)
    cdef int b = split_line(old, new, ci, p0, p2)

    cdef int t = new.triangles

    new.triangle[t * 3 + 0] = ci.point[p0].replacement
    new.triangle[t * 3 + 1] = a
    new.triangle[t * 3 + 2] = b

    new.triangles += 1


cdef void triangle2(Mesh3 old, Mesh3 new, CropInfo *ci, int p0, int p1, int p2):
    """
    Processes a triangle where two points are inside the line.
    """

    cdef int a = split_line(old, new, ci, p1, p2)
    cdef int b = split_line(old, new, ci, p0, p2)

    cdef int t = new.triangles

    new.triangle[t * 3 + 0] = ci.point[p0].replacement
    new.triangle[t * 3 + 1] = ci.point[p1].replacement
    new.triangle[t * 3 + 2] = a

    t += 1

    new.triangle[t * 3 + 0] = ci.point[p0].replacement
    new.triangle[t * 3 + 1] = a
    new.triangle[t * 3 + 2] = b

    new.triangles += 2


cdef void triangle3(Mesh3 old, Mesh3 new, CropInfo *ci, int p0, int p1, int p2):
    """
    Processes a triangle that's entirely inside the line.
    """

    cdef int t = new.triangles

    new.triangle[t * 3 + 0] = ci.point[p0].replacement
    new.triangle[t * 3 + 1] = ci.point[p1].replacement
    new.triangle[t * 3 + 2] = ci.point[p2].replacement

    new.triangles += 1


cdef Mesh3 split_mesh(Mesh3 old, float x0, float y0, float x1, float y1):

    cdef int i
    cdef int op, np

    cdef CropInfo *ci = <CropInfo *> malloc(sizeof(CropInfo) + old.points * sizeof(CropPoint))

    ci.x0 = x0
    ci.y0 = y0
    ci.x1 = x1
    ci.y1 = y1

    # Step 1: Determine what points are inside and outside the line.

    cdef bint all_inside
    cdef bint all_outside

    # The vector corresponding to the line.
    cdef float lx = x1 - x0
    cdef float ly = y1 - y0

    # The vector corresponding to the point.
    cdef float px
    cdef float py

    all_outside = True
    all_inside = True

    for i in range(old.points):
        px = old.point[i].x - x0
        py = old.point[i].y - y0

        if (lx * py - ly * px) > -0.000001:
            all_outside = False
            ci.point[i].inside = True
        else:
            all_inside = False
            ci.point[i].inside = False

    # Step 1a: Short circuit if all points are inside or out, otherwise
    # allocate a new object.

    if all_outside:
        free(ci)
        return Mesh3(old.layout, 0, 0)

    if all_inside:
        free(ci)
        return old

    cdef Mesh3 new = Mesh3(old.layout, old.points + old.triangles * 2, old.triangles * 2)

    # Step 2: Copy points that are inside.

    for i in range(old.points):
        if ci.point[i].inside:
            copy_point(old, i, new, new.points)
            ci.point[i].replacement = new.points
            new.points += 1
        else:
            ci.point[i].replacement = -1

    ci.splits = 0

    for i in range(SPLIT_CACHE_LEN):
        ci.split[i].p0idx = -1
        ci.split[i].p1idx = -1

    # Step 3: Triangles.

    # Indexes of the three points that make up a triangle.
    cdef int p0
    cdef int p1
    cdef int p2

    # Are the points inside the triangle?
    cdef bint p0in
    cdef bint p1in
    cdef bint p2in

    for i in range(old.triangles):
        p0 = old.triangle[3 * i + 0]
        p1 = old.triangle[3 * i + 1]
        p2 = old.triangle[3 * i + 2]

        p0in = ci.point[p0].inside
        p1in = ci.point[p1].inside
        p2in = ci.point[p2].inside

        if p0in and p1in and p2in:
            triangle3(old, new, ci, p0, p1, p2)

        elif (not p0in) and (not p1in) and (not p2in):
            continue

        elif p0in and (not p1in) and (not p2in):
            triangle1(old, new, ci, p0, p1, p2)
        elif (not p0in) and p1in and (not p2in):
            triangle1(old, new, ci, p1, p2, p0)
        elif (not p0in) and (not p1in) and p2in:
            triangle1(old, new, ci, p2, p0, p1)

        elif p0in and p1in and (not p2in):
            triangle2(old, new, ci, p0, p1, p2 )
        elif (not p0in) and p1in and p2in:
            triangle2(old, new, ci, p1, p2, p0)
        elif p0in and (not p1in) and p2in:
            triangle2(old, new, ci, p2, p0, p1)

    free(ci)
    return new

cdef Mesh3 crop_mesh(Mesh3 m, Polygon p):
    """
    Returns a new Mesh that only the portion of `d` that is entirely
    contained in `p`.
    """

    cdef int i
    cdef int j

    rv = m

    p.ensure_winding()

    if p.points < 3:
        return Mesh3(m.layout, 0, 0)

    j = p.points - 1

    for i in range(p.points):
        rv = split_mesh(rv, p.point[j].x, p.point[j].y, p.point[i].x, p.point[i].y)
        j = i

    return rv
