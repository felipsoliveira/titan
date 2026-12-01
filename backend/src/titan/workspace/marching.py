"""Marching cubes, vectorised, with interpolated vertices.

Written rather than imported because scikit-image is not in this environment and
adding it for one function is a dependency for a page of arithmetic. Writing it
also buys two things the stock implementation does not give:

**Vertices land on the isosurface, not on the grid.** Each crossing edge is
solved linearly for where the field equals the level, so the mesh follows the
surface between samples. That is what lets a 0.4 Å grid look like a much finer
one.

**Normals come from the field, not from the triangles.** The caller supplies the
gradient and it is sampled trilinearly at each vertex. Facet normals are what
make a marching-cubes surface look like the cubes it came from; the field's own
gradient is the true surface normal and shades smoothly at any spacing.

The tables are the standard Bourke/Lorensen ones. `EDGE_TABLE[c]` is a bitmask of
which of the twelve cube edges the surface crosses for corner-sign combination
`c`, and `TRI_TABLE[c]` lists the triangles as edge indices, terminated by -1.
"""

from __future__ import annotations

import numpy as np

#: Corner offsets, in the order the tables assume.
CORNERS = np.array([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
], dtype=np.int64)

#: The two corners each of the twelve edges joins.
EDGE_CORNERS = np.array([
    [0, 1], [1, 2], [2, 3], [3, 0],
    [4, 5], [5, 6], [6, 7], [7, 4],
    [0, 4], [1, 5], [2, 6], [3, 7],
], dtype=np.int64)

EDGE_TABLE = np.array([
    0x000, 0x109, 0x203, 0x30a, 0x406, 0x50f, 0x605, 0x70c,
    0x80c, 0x905, 0xa0f, 0xb06, 0xc0a, 0xd03, 0xe09, 0xf00,
    0x190, 0x099, 0x393, 0x29a, 0x596, 0x49f, 0x795, 0x69c,
    0x99c, 0x895, 0xb9f, 0xa96, 0xd9a, 0xc93, 0xf99, 0xe90,
    0x230, 0x339, 0x033, 0x13a, 0x636, 0x73f, 0x435, 0x53c,
    0xa3c, 0xb35, 0x83f, 0x936, 0xe3a, 0xf33, 0xc39, 0xd30,
    0x3a0, 0x2a9, 0x1a3, 0x0aa, 0x7a6, 0x6af, 0x5a5, 0x4ac,
    0xbac, 0xaa5, 0x9af, 0x8a6, 0xfaa, 0xea3, 0xda9, 0xca0,
    0x460, 0x569, 0x663, 0x76a, 0x066, 0x16f, 0x265, 0x36c,
    0xc6c, 0xd65, 0xe6f, 0xf66, 0x86a, 0x963, 0xa69, 0xb60,
    0x5f0, 0x4f9, 0x7f3, 0x6fa, 0x1f6, 0x0ff, 0x3f5, 0x2fc,
    0xdfc, 0xcf5, 0xfff, 0xef6, 0x9fa, 0x8f3, 0xbf9, 0xaf0,
    0x650, 0x759, 0x453, 0x55a, 0x256, 0x35f, 0x055, 0x15c,
    0xe5c, 0xf55, 0xc5f, 0xd56, 0xa5a, 0xb53, 0x859, 0x950,
    0x7c0, 0x6c9, 0x5c3, 0x4ca, 0x3c6, 0x2cf, 0x1c5, 0x0cc,
    0xfcc, 0xec5, 0xdcf, 0xcc6, 0xbca, 0xac3, 0x9c9, 0x8c0,
    0x8c0, 0x9c9, 0xac3, 0xbca, 0xcc6, 0xdcf, 0xec5, 0xfcc,
    0x0cc, 0x1c5, 0x2cf, 0x3c6, 0x4ca, 0x5c3, 0x6c9, 0x7c0,
    0x950, 0x859, 0xb53, 0xa5a, 0xd56, 0xc5f, 0xf55, 0xe5c,
    0x15c, 0x055, 0x35f, 0x256, 0x55a, 0x453, 0x759, 0x650,
    0xaf0, 0xbf9, 0x8f3, 0x9fa, 0xef6, 0xfff, 0xcf5, 0xdfc,
    0x2fc, 0x3f5, 0x0ff, 0x1f6, 0x6fa, 0x7f3, 0x4f9, 0x5f0,
    0xb60, 0xa69, 0x963, 0x86a, 0xf66, 0xe6f, 0xd65, 0xc6c,
    0x36c, 0x265, 0x16f, 0x066, 0x76a, 0x663, 0x569, 0x460,
    0xca0, 0xda9, 0xea3, 0xfaa, 0x8a6, 0x9af, 0xaa5, 0xbac,
    0x4ac, 0x5a5, 0x6af, 0x7a6, 0x0aa, 0x1a3, 0x2a9, 0x3a0,
    0xd30, 0xc39, 0xf33, 0xe3a, 0x936, 0x83f, 0xb35, 0xa3c,
    0x53c, 0x435, 0x73f, 0x636, 0x13a, 0x033, 0x339, 0x230,
    0xe90, 0xf99, 0xc93, 0xd9a, 0xa96, 0xb9f, 0x895, 0x99c,
    0x69c, 0x795, 0x49f, 0x596, 0x29a, 0x393, 0x099, 0x190,
    0xf00, 0xe09, 0xd03, 0xc0a, 0xb06, 0xa0f, 0x905, 0x80c,
    0x70c, 0x605, 0x50f, 0x406, 0x30a, 0x203, 0x109, 0x000,
], dtype=np.int64)


def _triangle_table() -> np.ndarray:
    """The 256×16 triangle table, built from its compact text form.

    Held as text and parsed once rather than as a literal array: the literal is
    four thousand numbers, and a transcription error in it produces holes in the
    mesh that are very hard to trace back to a single wrong digit.
    """
    rows = _TRI_TEXT.split(";")
    table = np.full((256, 16), -1, dtype=np.int64)
    for index, row in enumerate(rows):
        values = [int(value) for value in row.split(",") if value.strip() != ""]
        table[index, : len(values)] = values
    return table


_TRI_TEXT = (
    ";0,8,3;0,1,9;1,8,3,9,8,1;1,2,10;0,8,3,1,2,10;9,2,10,0,2,9;2,8,3,2,10,8,10,9,8;"
    "3,11,2;0,11,2,8,11,0;1,9,0,2,3,11;1,11,2,1,9,11,9,8,11;3,10,1,11,10,3;"
    "0,10,1,0,8,10,8,11,10;3,9,0,3,11,9,11,10,9;9,8,10,10,8,11;4,7,8;4,3,0,7,3,4;"
    "0,1,9,8,4,7;4,1,9,4,7,1,7,3,1;1,2,10,8,4,7;3,4,7,3,0,4,1,2,10;"
    "9,2,10,9,0,2,8,4,7;2,10,9,2,9,7,2,7,3,7,9,4;8,4,7,3,11,2;11,4,7,11,2,4,2,0,4;"
    "9,0,1,8,4,7,2,3,11;4,7,11,9,4,11,9,11,2,9,2,1;3,10,1,3,11,10,7,8,4;"
    "1,11,10,1,4,11,1,0,4,7,11,4;4,7,8,9,0,11,9,11,10,11,0,3;4,7,11,4,11,9,9,11,10;"
    "9,5,4;9,5,4,0,8,3;0,5,4,1,5,0;8,5,4,8,3,5,3,1,5;1,2,10,9,5,4;3,0,8,1,2,10,4,9,5;"
    "5,2,10,5,4,2,4,0,2;2,10,5,3,2,5,3,5,4,3,4,8;9,5,4,2,3,11;0,11,2,0,8,11,4,9,5;"
    "0,5,4,0,1,5,2,3,11;2,1,5,2,5,8,2,8,11,4,8,5;10,3,11,10,1,3,9,5,4;"
    "4,9,5,0,8,1,8,10,1,8,11,10;5,4,0,5,0,11,5,11,10,11,0,3;5,4,8,5,8,10,10,8,11;"
    "9,7,8,5,7,9;9,3,0,9,5,3,5,7,3;0,7,8,0,1,7,1,5,7;1,5,3,3,5,7;9,7,8,9,5,7,10,1,2;"
    "10,1,2,9,5,0,5,3,0,5,7,3;8,0,2,8,2,5,8,5,7,10,5,2;2,10,5,2,5,3,3,5,7;"
    "7,9,5,7,8,9,3,11,2;9,5,7,9,7,2,9,2,0,2,7,11;2,3,11,0,1,8,1,7,8,1,5,7;"
    "11,2,1,11,1,7,7,1,5;9,5,8,8,5,7,10,1,3,10,3,11;5,7,0,5,0,9,7,11,0,1,0,10,11,10,0;"
    "11,10,0,11,0,3,10,5,0,8,0,7,5,7,0;11,10,5,7,11,5;10,6,5;0,8,3,5,10,6;9,0,1,5,10,6;"
    "1,8,3,1,9,8,5,10,6;1,6,5,2,6,1;1,6,5,1,2,6,3,0,8;9,6,5,9,0,6,0,2,6;"
    "5,9,8,5,8,2,5,2,6,3,2,8;2,3,11,10,6,5;11,0,8,11,2,0,10,6,5;0,1,9,2,3,11,5,10,6;"
    "5,10,6,1,9,2,9,11,2,9,8,11;6,3,11,6,5,3,5,1,3;0,8,11,0,11,5,0,5,1,5,11,6;"
    "3,11,6,0,3,6,0,6,5,0,5,9;6,5,9,6,9,11,11,9,8;5,10,6,4,7,8;4,3,0,4,7,3,6,5,10;"
    "1,9,0,5,10,6,8,4,7;10,6,5,1,9,7,1,7,3,7,9,4;6,1,2,6,5,1,4,7,8;"
    "1,2,5,5,2,6,3,0,4,3,4,7;8,4,7,9,0,5,0,6,5,0,2,6;7,3,9,7,9,4,3,2,9,5,9,6,2,6,9;"
    "3,11,2,7,8,4,10,6,5;5,10,6,4,7,2,4,2,0,2,7,11;0,1,9,4,7,8,2,3,11,5,10,6;"
    "9,2,1,9,11,2,9,4,11,7,11,4,5,10,6;8,4,7,3,11,5,3,5,1,5,11,6;"
    "5,1,11,5,11,6,1,0,11,7,11,4,0,4,11;0,5,9,0,6,5,0,3,6,11,6,3,8,4,7;"
    "6,5,9,6,9,11,4,7,9,7,11,9;10,4,9,6,4,10;4,10,6,4,9,10,0,8,3;10,0,1,10,6,0,6,4,0;"
    "8,3,1,8,1,6,8,6,4,6,1,10;1,4,9,1,2,4,2,6,4;3,0,8,1,2,9,2,4,9,2,6,4;0,2,4,4,2,6;"
    "8,3,2,8,2,4,4,2,6;10,4,9,10,6,4,11,2,3;0,8,2,2,8,11,4,9,10,4,10,6;"
    "3,11,2,0,1,6,0,6,4,6,1,10;6,4,1,6,1,10,4,8,1,2,1,11,8,11,1;"
    "9,6,4,9,3,6,9,1,3,11,6,3;8,11,1,8,1,0,11,6,1,9,1,4,6,4,1;3,11,6,3,6,0,0,6,4;"
    "6,4,8,11,6,8;7,10,6,7,8,10,8,9,10;0,7,3,0,10,7,0,9,10,6,7,10;"
    "10,6,7,1,10,7,1,7,8,1,8,0;10,6,7,10,7,1,1,7,3;1,2,6,1,6,8,1,8,9,8,6,7;"
    "2,6,9,2,9,1,6,7,9,0,9,3,7,3,9;7,8,0,7,0,6,6,0,2;7,3,2,6,7,2;"
    "2,3,11,10,6,8,10,8,9,8,6,7;2,0,7,2,7,11,0,9,7,6,7,10,9,10,7;"
    "1,8,0,1,7,8,1,10,7,6,7,10,2,3,11;11,2,1,11,1,7,10,6,1,6,7,1;"
    "8,9,6,8,6,7,9,1,6,11,6,3,1,3,6;0,9,1,11,6,7;7,8,0,7,0,6,3,11,0,11,6,0;7,11,6;"
    "7,6,11;3,0,8,11,7,6;0,1,9,11,7,6;8,1,9,8,3,1,11,7,6;10,1,2,6,11,7;"
    "1,2,10,3,0,8,6,11,7;2,9,0,2,10,9,6,11,7;6,11,7,2,10,3,10,8,3,10,9,8;7,2,3,6,2,7;"
    "7,0,8,7,6,0,6,2,0;2,7,6,2,3,7,0,1,9;1,6,2,1,8,6,1,9,8,8,7,6;10,7,6,10,1,7,1,3,7;"
    "10,7,6,1,7,10,1,8,7,1,0,8;0,3,7,0,7,10,0,10,9,6,10,7;7,6,10,7,10,8,8,10,9;"
    "6,8,4,11,8,6;3,6,11,3,0,6,0,4,6;8,6,11,8,4,6,9,0,1;9,4,6,9,6,3,9,3,1,11,3,6;"
    "6,8,4,6,11,8,2,10,1;1,2,10,3,0,11,0,6,11,0,4,6;4,11,8,4,6,11,0,2,9,2,10,9;"
    "10,9,3,10,3,2,9,4,3,11,3,6,4,6,3;8,2,3,8,4,2,4,6,2;0,4,2,4,6,2;"
    "1,9,0,2,3,4,2,4,6,4,3,8;1,9,4,1,4,2,2,4,6;8,1,3,8,6,1,8,4,6,6,10,1;"
    "10,1,0,10,0,6,6,0,4;4,6,3,4,3,8,6,10,3,0,3,9,10,9,3;10,9,4,6,10,4;4,9,5,7,6,11;"
    "0,8,3,4,9,5,11,7,6;5,0,1,5,4,0,7,6,11;11,7,6,8,3,4,3,5,4,3,1,5;9,5,4,10,1,2,7,6,11;"
    "6,11,7,1,2,10,0,8,3,4,9,5;7,6,11,5,4,10,4,2,10,4,0,2;"
    "3,4,8,3,5,4,3,2,5,10,5,2,11,7,6;7,2,3,7,6,2,5,4,9;9,5,4,0,8,6,0,6,2,6,8,7;"
    "3,6,2,3,7,6,1,5,0,5,4,0;6,2,8,6,8,7,2,1,8,4,8,5,1,5,8;9,5,4,10,1,6,1,7,6,1,3,7;"
    "1,6,10,1,7,6,1,0,7,8,7,0,9,5,4;4,0,10,4,10,5,0,3,10,6,10,7,3,7,10;"
    "7,6,10,7,10,8,5,4,10,4,8,10;6,9,5,6,11,9,11,8,9;3,6,11,0,6,3,0,5,6,0,9,5;"
    "0,11,8,0,5,11,0,1,5,5,6,11;6,11,3,6,3,5,5,3,1;1,2,10,9,5,11,9,11,8,11,5,6;"
    "0,11,3,0,6,11,0,9,6,5,6,9,1,2,10;11,8,5,11,5,6,8,0,5,10,5,2,0,2,5;"
    "6,11,3,6,3,5,2,10,3,10,5,3;5,8,9,5,2,8,5,6,2,3,8,2;9,5,6,9,6,0,0,6,2;"
    "1,5,8,1,8,0,5,6,8,3,8,2,6,2,8;1,5,6,2,1,6;1,3,6,1,6,10,3,8,6,5,6,9,8,9,6;"
    "10,1,0,10,0,6,9,5,0,5,6,0;0,3,8,5,6,10;10,5,6;11,5,10,7,5,11;11,5,10,11,7,5,8,3,0;"
    "5,11,7,5,10,11,1,9,0;10,7,5,10,11,7,9,8,1,8,3,1;11,1,2,11,7,1,7,5,1;"
    "0,8,3,1,2,7,1,7,5,7,2,11;9,7,5,9,2,7,9,0,2,2,11,7;"
    "7,5,2,7,2,11,5,9,2,3,2,8,9,8,2;2,5,10,2,3,5,3,7,5;8,2,0,8,5,2,8,7,5,10,2,5;"
    "9,0,1,5,10,3,5,3,7,3,10,2;9,8,2,9,2,1,8,7,2,10,2,5,7,5,2;1,3,5,3,7,5;"
    "0,8,7,0,7,1,1,7,5;9,0,3,9,3,5,5,3,7;9,8,7,5,9,7;5,8,4,5,10,8,10,11,8;"
    "5,0,4,5,11,0,5,10,11,11,3,0;0,1,9,8,4,10,8,10,11,10,4,5;"
    "10,11,4,10,4,5,11,3,4,9,4,1,3,1,4;2,5,1,2,8,5,2,11,8,4,5,8;"
    "0,4,11,0,11,3,4,5,11,2,11,1,5,1,11;0,2,5,0,5,9,2,11,5,4,5,8,11,8,5;"
    "9,4,5,2,11,3;2,5,10,3,5,2,3,4,5,3,8,4;5,10,2,5,2,4,4,2,0;"
    "3,10,2,3,5,10,3,8,5,4,5,8,0,1,9;5,10,2,5,2,4,1,9,2,9,4,2;8,4,5,8,5,3,3,5,1;"
    "0,4,5,1,0,5;8,4,5,8,5,3,9,0,5,0,3,5;9,4,5;4,11,7,4,9,11,9,10,11;"
    "0,8,3,4,9,7,9,11,7,9,10,11;1,10,11,1,11,4,1,4,0,7,4,11;"
    "3,1,4,3,4,8,1,10,4,7,4,11,10,11,4;4,11,7,9,11,4,9,2,11,9,1,2;"
    "9,7,4,9,11,7,9,1,11,2,11,1,0,8,3;11,7,4,11,4,2,2,4,0;11,7,4,11,4,2,8,3,4,3,2,4;"
    "2,9,10,2,7,9,2,3,7,7,4,9;9,10,7,9,7,4,10,2,7,8,7,0,2,0,7;"
    "3,7,10,3,10,2,7,4,10,1,10,0,4,0,10;1,10,2,8,7,4;4,9,1,4,1,7,7,1,3;"
    "4,9,1,4,1,7,0,8,1,8,7,1;4,0,3,7,4,3;4,8,7;9,10,8,10,11,8;3,0,9,3,9,11,11,9,10;"
    "0,1,10,0,10,8,8,10,11;3,1,10,11,3,10;1,2,11,1,11,9,9,11,8;"
    "3,0,9,3,9,11,1,2,9,2,11,9;0,2,11,8,0,11;3,2,11;2,3,8,2,8,10,10,8,9;9,10,2,0,9,2;"
    "2,3,8,2,8,10,0,1,8,1,10,8;1,10,2;1,3,8,9,1,8;0,9,1;0,3,8;"
)

TRI_TABLE = _triangle_table()


def marching_cubes(
    field: np.ndarray,
    level: float,
    spacing: float,
    origin: np.ndarray,
    gradient: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
):
    """Extract the `level` isosurface of `field`.

    Returns `(vertices, faces, normals)`. Vertices are in world coordinates.
    Normals come from `gradient` when it is supplied — sampled at the vertex
    rather than at the nearest grid point, which is what makes the shading
    smooth — and from the triangles otherwise.

    Vectorised over cubes. A Python loop over the cells of a 300³ grid is
    twenty-seven million iterations and minutes of wall clock; this is a few
    array operations and runs in under a second.
    """
    nx, ny, nz = field.shape
    if nx < 2 or ny < 2 or nz < 2:
        return (
            np.zeros((0, 3), np.float32),
            np.zeros((0, 3), np.int64),
            np.zeros((0, 3), np.float32),
        )

    # The eight corner values of every cube, as eight arrays.
    corner_values = [
        field[
            offset[0]: nx - 1 + offset[0],
            offset[1]: ny - 1 + offset[1],
            offset[2]: nz - 1 + offset[2],
        ]
        for offset in CORNERS
    ]

    # `inside` is the *below* side, so the surface encloses the low-field
    # region. Which side is "in" is the caller's convention; this one matches
    # a distance field where the interior is nearer than the level.
    case_index = np.zeros(corner_values[0].shape, dtype=np.int64)
    for corner in range(8):
        case_index |= (corner_values[corner] < level).astype(np.int64) << corner

    active = np.flatnonzero((case_index != 0) & (case_index != 255))
    if active.size == 0:
        return (
            np.zeros((0, 3), np.float32),
            np.zeros((0, 3), np.int64),
            np.zeros((0, 3), np.float32),
        )

    flat_case = case_index.reshape(-1)[active]
    cube_shape = case_index.shape
    ci, cj, ck = np.unravel_index(active, cube_shape)
    base = np.stack([ci, cj, ck], axis=1).astype(np.float64)

    flat_corner_values = np.stack(
        [values.reshape(-1)[active] for values in corner_values], axis=1
    )

    # One vertex per crossing edge per cube, addressed by (cube, edge). Built
    # for every edge of every active cube and then indexed by the triangle
    # table — cheaper than testing each edge, and it vectorises.
    edge_a = EDGE_CORNERS[:, 0]
    edge_b = EDGE_CORNERS[:, 1]
    value_a = flat_corner_values[:, edge_a]
    value_b = flat_corner_values[:, edge_b]

    denominator = value_b - value_a
    # A flat edge cannot be interpolated; the midpoint is the only defensible
    # answer and the case is measure-zero in a real distance field.
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(np.abs(denominator) < 1e-12, 0.5, (level - value_a) / denominator)
    t = np.clip(t, 0.0, 1.0)[:, :, None]

    corner_a = CORNERS[edge_a].astype(np.float64)[None, :, :]
    corner_b = CORNERS[edge_b].astype(np.float64)[None, :, :]
    # Grid coordinates of every edge vertex: base cube corner plus the
    # interpolated position along the edge.
    edge_vertices = base[:, None, :] + corner_a + t * (corner_b - corner_a)

    triangles = TRI_TABLE[flat_case]
    valid = triangles[:, 0::3] >= 0
    cube_rows, triangle_slots = np.nonzero(valid)

    e0 = triangles[cube_rows, triangle_slots * 3]
    e1 = triangles[cube_rows, triangle_slots * 3 + 1]
    e2 = triangles[cube_rows, triangle_slots * 3 + 2]

    v0 = edge_vertices[cube_rows, e0]
    v1 = edge_vertices[cube_rows, e1]
    v2 = edge_vertices[cube_rows, e2]

    vertices_grid = np.concatenate([v0, v1, v2], axis=0)
    count = len(v0)
    faces = np.stack([
        np.arange(count),
        np.arange(count) + count,
        np.arange(count) + 2 * count,
    ], axis=1)

    # Weld: a marching-cubes mesh shares most vertices between triangles, and
    # keeping them separate triples the buffer and destroys smooth shading
    # because every triangle then has its own copy of each corner.
    quantised = np.round(vertices_grid * 4096).astype(np.int64)
    _, unique_index, inverse = np.unique(
        quantised, axis=0, return_index=True, return_inverse=True
    )
    vertices_grid = vertices_grid[unique_index]
    faces = inverse[faces.reshape(-1)].reshape(-1, 3)

    if gradient is not None:
        normals = _sample_gradient(gradient, vertices_grid)
    else:
        normals = _face_normals(vertices_grid, faces)

    vertices = (vertices_grid * spacing + origin).astype(np.float32)
    return vertices, faces.astype(np.int64), normals.astype(np.float32)


def _sample_gradient(gradient, points):
    """Trilinear sample of the field's gradient at fractional grid positions."""
    gx, gy, gz = gradient
    shape = np.array(gx.shape) - 1

    base = np.floor(points).astype(np.int64)
    base = np.clip(base, 0, shape - 1)
    frac = np.clip(points - base, 0.0, 1.0)

    def trilinear(volume):
        i, j, k = base[:, 0], base[:, 1], base[:, 2]
        fx, fy, fz = frac[:, 0], frac[:, 1], frac[:, 2]
        c000 = volume[i, j, k]
        c100 = volume[i + 1, j, k]
        c010 = volume[i, j + 1, k]
        c001 = volume[i, j, k + 1]
        c110 = volume[i + 1, j + 1, k]
        c101 = volume[i + 1, j, k + 1]
        c011 = volume[i, j + 1, k + 1]
        c111 = volume[i + 1, j + 1, k + 1]
        c00 = c000 * (1 - fx) + c100 * fx
        c01 = c001 * (1 - fx) + c101 * fx
        c10 = c010 * (1 - fx) + c110 * fx
        c11 = c011 * (1 - fx) + c111 * fx
        c0 = c00 * (1 - fy) + c10 * fy
        c1 = c01 * (1 - fy) + c11 * fy
        return c0 * (1 - fz) + c1 * fz

    normals = np.stack([trilinear(gx), trilinear(gy), trilinear(gz)], axis=1)
    # The field increases outward, so the gradient points out of the surface.
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(lengths, 1e-8)


def _face_normals(vertices, faces):
    normals = np.zeros_like(vertices)
    a = vertices[faces[:, 0]]
    b = vertices[faces[:, 1]]
    c = vertices[faces[:, 2]]
    face = np.cross(b - a, c - a)
    for column in range(3):
        np.add.at(normals, faces[:, column], face)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(lengths, 1e-8)


def taubin_smooth(vertices, faces, passes: int = 4, lam: float = 0.5, mu: float = -0.53):
    """Smooth a mesh without shrinking it.

    A plain Laplacian pass pulls every vertex toward its neighbours' centroid,
    which smooths and also *contracts* — run it enough times and a protein
    surface becomes a ball. Taubin alternates a positive step with a slightly
    larger negative one, and the two cancel at low frequencies while continuing
    to remove the high ones. It is what keeps the surface in the same place as
    the isosurface it came from.
    """
    if len(vertices) == 0 or passes <= 0:
        return vertices

    # Neighbour sums, as a sparse accumulation over the edges.
    edges = np.concatenate([
        faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]],
        faces[:, [1, 0]], faces[:, [2, 1]], faces[:, [0, 2]],
    ], axis=0)
    counts = np.bincount(edges[:, 0], minlength=len(vertices)).astype(np.float64)
    counts = np.maximum(counts, 1)[:, None]

    current = vertices.astype(np.float64)
    for _ in range(passes):
        for factor in (lam, mu):
            neighbours = np.zeros_like(current)
            np.add.at(neighbours, edges[:, 0], current[edges[:, 1]])
            current = current + factor * (neighbours / counts - current)
    return current.astype(np.float32)


def relaxed_vertex_normals(vertices, faces, reference, passes: int = 2):
    """Vertex normals of the mesh that is actually drawn: area-weighted, oriented like `reference`, then relaxed.

    The field's own gradient is what the mesh was cut from, and it carries the grid's signature: neighbouring vertices
    disagree by several degrees, which the lighting shows as a speckle. Normals computed from the final geometry agree with
    it by construction, and a couple of passes of averaging over the one-ring take out what is left of the triangulation.
    `reference` only decides which of the two directions is "out": the mesh is consistently wound, so one vote is enough.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    face = np.cross(b - a, c - a)
    normals = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(normals, faces[:, k], face)
    if (normals * np.asarray(reference, dtype=np.float64)).sum() < 0:
        normals = -normals
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]],
                            faces[:, [1, 0]], faces[:, [2, 1]], faces[:, [0, 2]]], axis=0)
    for _ in range(max(passes, 0)):
        around = np.zeros_like(normals)
        np.add.at(around, edges[:, 0], normals[edges[:, 1]])
        normals = normals + around / np.maximum(np.bincount(edges[:, 0], minlength=len(normals)), 1)[:, None]
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return normals.astype(np.float32)
