"""The solvent-excluded surface, as a real mesh.

**What this computes, and why it is not the obvious thing.** A Gaussian blob
contoured at some level — the first thing anyone writes, and what a screen-space
depth surface amounts to — is a smoothed envelope. It has no reentrant
geometry, so it has no grooves, no clefts and no pocket mouths, and it looks
like a potato. That is the whole difference between it and the surface PyMOL and
ChimeraX draw.

The real solvent-excluded surface is defined by rolling a probe sphere over the
van der Waals spheres and taking the boundary of the region the probe cannot
enter. It has three kinds of patch — convex where the probe touches one atom,
toroidal where it touches two, concave where it touches three — and the last two
are the *reentrant* parts. They are what a surface needs to look like a surface.

**How it is computed here.** By the Euclidean distance transform, which is the
EDTSurf construction and is exact up to the grid:

  1. mark every grid cell inside the solvent-accessible volume, that is within
     `radius + probe` of an atom centre;
  2. the cells *outside* that volume, and connected to the edge of the box, are
     exactly the positions a probe centre can occupy — the connectivity test is
     what keeps a buried cavity from being treated as solvent;
  3. take the Euclidean distance from every cell to the nearest such probe
     centre;
  4. the SES is the isosurface of that distance at `probe`.

Step 3 is the part that produces the reentrant patches for free: near a crevice
between two atoms the nearest probe centre is off to one side, and the resulting
isosurface curves *into* the crevice exactly as a rolled probe would.

**Where this goes beyond the default elsewhere.** ChimeraX's default grid is
0.5 Å; this defaults to 0.4 and interpolates vertices along the crossing edges
rather than snapping them to the grid, so the effective resolution is finer
again. The distance field is blurred a little (`FIELD_SMOOTHING`) before it is
cut, because it is exact only at voxel centres and its contour carries the
grid's signature, and the mesh gets a few Taubin passes, which remove what is
left without shrinking the surface the way a plain Laplacian would. Normals are
those of the mesh that is drawn (area-weighted, oriented out of the molecule
and relaxed over the one-ring), not the field's raw gradient, which is what made
the lighting speckle.

**What it costs, stated rather than discovered.** A mesh is memory proportional
to the surface area, and this says so before it builds one: `estimate` reports
the grid and the likely vertex count, and `build_surface` refuses a request that
would exceed the budget rather than freezing. A surface of a binding site is
cheap; a surface of a solvated box is not a thing anyone wants.
"""

from __future__ import annotations

import time
from typing import Literal, Sequence

from pydantic import BaseModel, Field

from titan.workspace.geometry import Buffer, pack

SurfaceKind = Literal["ses", "sas", "vdw"]

#: The conventional water probe.
PROBE_RADIUS = 1.4

#: Grid spacing bounds, ångström.
#:
#: 0.4 is finer than the 0.5 ChimeraX defaults to, and is where the vertex
#: count starts to grow faster than the visible detail. Below 0.25 the mesh
#: doubles for a difference nobody can see at any sane zoom.
MIN_SPACING = 0.25
MAX_SPACING = 1.0
DEFAULT_SPACING = 0.4

#: Ambient occlusion. Rays per vertex over the cosine-weighted hemisphere, and how far a ray looks. Seven ångström is the
#: scale at which a cleft reads as a cleft: a side chain's length, not the width of the whole protein.
OCCLUSION_RAYS = 16
OCCLUSION_REACH = 7.0
#: Never pure black: a vertex that dark is a hole in the picture, not a shadow in it.
MIN_OCCLUSION_BYTE = 56
#: Past this many vertices the number of rays is cut, so a whole-complex surface does not trade minutes for shading.
OCCLUSION_FULL_QUALITY_VERTICES = 400_000

#: The distance field is exact only at voxel centres, so its iso-contour carries the grid's signature (a faint lattice of bumps
#: that the lighting turns into texture). Blurring the field by this many voxels before the surface is cut removes it; at 0.6 the
#: surface moves by well under a tenth of an ångström on average.
FIELD_SMOOTHING = 0.6

#: Ceilings. Both are refusals with a number rather than a freeze.
MAX_SURFACE_ATOMS = 60_000
MAX_GRID_CELLS = 220_000_000
MAX_VERTICES = 4_000_000


class SurfaceMesh(BaseModel):
    """A triangle mesh, plus what it is and what it cost."""

    kind: SurfaceKind = "ses"
    #: What the isosurface actually is, in words a reader can check against a
    #: figure from another program.
    method: str = ""
    vertex_count: int = 0
    triangle_count: int = 0

    position: Buffer | None = None    # f32, 3 per vertex
    normal: Buffer | None = None      # f32, 3 per vertex, unit, pointing out of the molecule
    color: Buffer | None = None       # u8, 3 per vertex
    #: The scene atom nearest each vertex, so the surface can be coloured by
    #: anything an atom can be coloured by, and clicking it can select.
    atom_index: Buffer | None = None  # u32
    index: Buffer | None = None       # u32, 3 per triangle
    #: How much of the sky each vertex sees, 255 fully open down to `MIN_OCCLUSION_BYTE` at the bottom of a deep cleft.
    #: Baked here, from the voxel grid the surface was cut from, so that the viewer needs no extra pass to shade crevices.
    ao: Buffer | None = None          # u8

    spacing: float = 0.0
    probe_radius: float = 0.0
    atoms_included: int = 0
    grid_cells: int = 0
    smoothing_passes: int = 0
    #: Set when no mesh was produced, saying why. Never an empty surface.
    unavailable: str = ""
    elapsed_seconds: float = 0.0
    notes: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.vertex_count > 0 and not self.unavailable

    def byte_size(self) -> int:
        return sum(
            buffer.byte_length
            for buffer in (
                self.position, self.normal, self.color, self.atom_index, self.index, self.ao
            )
            if buffer is not None
        )


class SurfaceEstimate(BaseModel):
    """What a surface would cost, before committing to building it."""

    atoms: int = 0
    spacing: float = 0.0
    grid_cells: int = 0
    estimated_vertices: int = 0
    estimated_megabytes: float = 0.0
    feasible: bool = True
    reason: str = ""


def estimate(
    xs: Sequence[float], ys: Sequence[float], zs: Sequence[float],
    radii: Sequence[float], *, probe: float = PROBE_RADIUS,
    spacing: float = DEFAULT_SPACING,
) -> SurfaceEstimate:
    """Report the cost without paying it.

    So the interface can say "this will be 180 MB, pick a selection" instead of
    starting a computation the user then has to wait out or kill.
    """
    count = len(xs)
    result = SurfaceEstimate(atoms=count, spacing=spacing)
    if count == 0:
        result.feasible = False
        result.reason = "no atoms were given"
        return result
    if count > MAX_SURFACE_ATOMS:
        result.feasible = False
        result.reason = (
            f"{count:,} atoms is past the {MAX_SURFACE_ATOMS:,} a surface can be "
            "built for. Select a component, a chain or a site."
        )
        return result

    margin = max(radii) + probe + 2.0
    extent = [
        (max(xs) - min(xs)) + 2 * margin,
        (max(ys) - min(ys)) + 2 * margin,
        (max(zs) - min(zs)) + 2 * margin,
    ]
    cells = 1
    for span in extent:
        cells *= int(span / spacing) + 2
    result.grid_cells = cells

    # Vertices scale with the surface *area*, which is close to linear in the
    # atom count for a folded protein.
    #
    # The coefficient is calibrated, not assumed: a 16,095-atom protein at
    # 0.5 Å came out at 355,850 vertices, which is 0.0044 vertices per Å² per
    # atom-area — about six times fewer than the naive "one vertex per grid
    # cell of area" guess, because most atoms are buried and contribute no
    # surface at all. The naive figure refused grids that build in seconds.
    area = count * 35.0
    vertices = int(area / (spacing * spacing) * 0.16)
    result.estimated_vertices = vertices
    # position 12 + normal 12 + colour 3 + atom 4 bytes, plus ~2 triangles per
    # vertex at 12 bytes of index.
    result.estimated_megabytes = round(vertices * (12 + 12 + 3 + 4 + 24) / 1048576, 2)

    if cells > MAX_GRID_CELLS:
        result.feasible = False
        result.reason = (
            f"the grid would be {cells:,} cells at {spacing:g} Å. Use a coarser "
            "spacing or a smaller selection."
        )
    elif vertices > MAX_VERTICES:
        result.feasible = False
        result.reason = (
            f"the mesh would be about {vertices:,} vertices "
            f"({result.estimated_megabytes:g} MB). Use a coarser spacing or a "
            "smaller selection."
        )
    return result


def build_surface(
    xs: Sequence[float],
    ys: Sequence[float],
    zs: Sequence[float],
    radii: Sequence[float],
    colors: Sequence[int],
    atom_indices: Sequence[int],
    *,
    kind: SurfaceKind = "ses",
    probe: float = PROBE_RADIUS,
    spacing: float = DEFAULT_SPACING,
    smoothing: int = 3,
    field_smoothing: float = FIELD_SMOOTHING,
    cancel=None,
) -> SurfaceMesh:
    """Build the surface. See the module docstring for the construction."""
    started = time.monotonic()
    count = len(xs)
    spacing = max(MIN_SPACING, min(MAX_SPACING, spacing))
    mesh = SurfaceMesh(kind=kind, probe_radius=probe, spacing=round(spacing, 3))

    preflight = estimate(xs, ys, zs, radii, probe=probe, spacing=spacing)
    if not preflight.feasible:
        mesh.unavailable = preflight.reason
        return mesh

    try:
        import numpy as np
        from scipy import ndimage
    except ImportError:
        mesh.unavailable = (
            "NumPy and SciPy are needed to build a surface and are not "
            "available here. Every other view is unaffected."
        )
        return mesh

    from titan.workspace.marching import marching_cubes, relaxed_vertex_normals, taubin_smooth

    px = np.asarray(xs, dtype=np.float64)
    py = np.asarray(ys, dtype=np.float64)
    pz = np.asarray(zs, dtype=np.float64)
    radius = np.asarray(radii, dtype=np.float64)

    # `vdw` is the atoms at their own radii; the other two grow them by a probe.
    grown = radius if kind == "vdw" else radius + probe

    margin = float(grown.max()) + 2.0
    low = np.array([px.min(), py.min(), pz.min()]) - margin
    high = np.array([px.max(), py.max(), pz.max()]) + margin
    dims = np.maximum(np.ceil((high - low) / spacing).astype(int) + 1, 3)
    mesh.grid_cells = int(dims.prod())

    inside = np.zeros(tuple(int(value) for value in dims), dtype=bool)
    inverse = 1.0 / spacing

    # Step 1: the solvent-accessible volume, stamped atom by atom into its own
    # window. Evaluating every atom over the whole grid is atoms × cells; this
    # is linear in the atom count, which is what makes a 20,000-atom chain a
    # second rather than an hour.
    for i in range(count):
        if cancel is not None and (i & 0x3FF) == 0:
            cancel.raise_if_cancelled()
        r = float(grown[i])
        centre = np.array([px[i], py[i], pz[i]])
        lo = np.maximum(((centre - r - low) * inverse).astype(int), 0)
        hi = np.minimum(((centre + r - low) * inverse).astype(int) + 2, dims)
        if np.any(hi <= lo):
            continue
        gx = np.arange(lo[0], hi[0]) * spacing + low[0] - centre[0]
        gy = np.arange(lo[1], hi[1]) * spacing + low[1] - centre[1]
        gz = np.arange(lo[2], hi[2]) * spacing + low[2] - centre[2]
        squared = (
            gx[:, None, None] ** 2 + gy[None, :, None] ** 2 + gz[None, None, :] ** 2
        )
        inside[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= squared <= r * r

    if cancel is not None:
        cancel.raise_if_cancelled()

    if kind in ("sas", "vdw"):
        # Both of these *are* the union of spheres; no probe is rolled and there
        # is nothing reentrant to construct. The distance transform of the
        # outside gives a signed field to contour at zero.
        outside = ~inside
        distance = ndimage.distance_transform_edt(outside, sampling=spacing)
        interior = ndimage.distance_transform_edt(inside, sampling=spacing)
        field = distance - interior
        level = 0.0
    else:
        # Step 2: where a probe centre can actually be. Not simply "outside the
        # accessible volume" — a cavity fully enclosed by protein is outside it
        # too, and treating that as solvent puts a surface around a bubble that
        # no water can reach. Only the component connected to the edge of the
        # box counts.
        free = ~inside
        labels, _ = ndimage.label(free)
        boundary_labels = set(np.unique(labels[0, :, :]).tolist())
        boundary_labels |= set(np.unique(labels[-1, :, :]).tolist())
        boundary_labels |= set(np.unique(labels[:, 0, :]).tolist())
        boundary_labels |= set(np.unique(labels[:, -1, :]).tolist())
        boundary_labels |= set(np.unique(labels[:, :, 0]).tolist())
        boundary_labels |= set(np.unique(labels[:, :, -1]).tolist())
        boundary_labels.discard(0)

        reachable = np.isin(labels, list(boundary_labels))
        if not reachable.any():
            mesh.unavailable = (
                "no solvent-accessible region touches the edge of the box, so "
                "no probe can be placed. The margin around the selection is "
                "too small."
            )
            return mesh

        if cancel is not None:
            cancel.raise_if_cancelled()

        # Step 3 and 4: distance to the nearest reachable probe centre. The SES
        # is where that equals the probe radius, and the reentrant patches fall
        # out of it without being constructed.
        field = ndimage.distance_transform_edt(~reachable, sampling=spacing)
        level = probe

    if cancel is not None:
        cancel.raise_if_cancelled()

    if field_smoothing and field_smoothing > 0:
        field = ndimage.gaussian_filter(field, field_smoothing)
    gradient = np.gradient(field, spacing)
    vertices, faces, normals = marching_cubes(
        field.astype(np.float64), level, spacing, low, gradient=gradient,
    )

    if len(vertices) == 0:
        mesh.unavailable = "no closed surface exists for this selection"
        return mesh
    if len(vertices) > MAX_VERTICES:
        mesh.unavailable = (
            f"the surface came out at {len(vertices):,} vertices, past the "
            f"{MAX_VERTICES:,} this can transfer and draw. Use a coarser spacing."
        )
        return mesh

    if smoothing > 0:
        vertices = taubin_smooth(vertices, faces, passes=smoothing)
        mesh.smoothing_passes = smoothing

    # Each vertex takes the nearest atom, so the surface can be coloured by
    # element, chain or role without being rebuilt, and a click can select.
    # Ambient occlusion from the same grid. The molecule is what the field says is inside the contour.
    solid = (field > level) if kind == "ses" else (field < level)
    # Out of the molecule, as the contract says. The gradient of the SES field points *into* the molecule (the field falls
    # toward the atoms' probe-free side), and the viewer's two-sided shading hid it. Decided from the grid, vertex by vertex.
    normals = _outward(vertices, normals, solid, low, spacing)
    normals = relaxed_vertex_normals(vertices, faces, normals)
    occlusion = _vertex_occlusion(vertices, normals, solid, low, spacing)

    nearest = _nearest_atom(np.stack([px, py, pz], axis=1), vertices, grown, spacing)
    palette = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    vertex_colors = palette[nearest]
    vertex_atoms = np.asarray(atom_indices, dtype=np.uint32)[nearest]

    mesh.vertex_count = int(len(vertices))
    mesh.triangle_count = int(len(faces))
    mesh.atoms_included = count
    mesh.position = pack(vertices.reshape(-1).tolist(), "f32", components=3)
    mesh.normal = pack(normals.reshape(-1).tolist(), "f32", components=3)
    mesh.color = pack(vertex_colors.reshape(-1).tolist(), "u8", components=3)
    mesh.atom_index = pack(vertex_atoms.tolist(), "u32")
    mesh.ao = pack(occlusion.tolist(), "u8")
    mesh.index = pack(faces.astype("uint32").reshape(-1).tolist(), "u32", components=3)

    mesh.method = {
        "ses": (
            f"solvent-excluded surface: a {probe:g} Å probe rolled over the van "
            f"der Waals spheres, by Euclidean distance transform on a "
            f"{spacing:g} Å grid, with the contact, toroidal and reentrant "
            "patches all present"
        ),
        "sas": (
            f"solvent-accessible surface: the van der Waals radii widened by "
            f"{probe:g} Å, on a {spacing:g} Å grid. This traces the probe's "
            "*centre*, so it sits a probe radius outside the molecule"
        ),
        "vdw": f"van der Waals surface on a {spacing:g} Å grid",
    }[kind]
    mesh.notes = [
        "ambient occlusion is baked per vertex: rays leave each vertex through the hemisphere above it and darken it by "
        f"how soon they meet the molecule, within {OCCLUSION_REACH:g} Å",
        f"grid {int(dims[0])}×{int(dims[1])}×{int(dims[2])} at {spacing:g} Å",
        "normals belong to the mesh that is drawn: area-weighted, pointing out of the "
        "molecule, and relaxed over each vertex's neighbours, so the lighting follows "
        "the geometry instead of the grid",
    ]
    if kind == "ses":
        mesh.notes.append(
            "cavities not connected to bulk solvent are excluded: a probe cannot "
            "reach them, so no surface is drawn around them"
        )
    if smoothing:
        mesh.notes.append(
            f"{smoothing} Taubin passes, which remove the grid signature without "
            "shrinking the surface the way a plain Laplacian would"
        )

    mesh.elapsed_seconds = round(time.monotonic() - started, 3)
    return mesh


def _outward(vertices, normals, solid, low, spacing):
    """Flip every normal that points into the molecule, judged by what the grid holds just outside the vertex."""
    import numpy as np

    vertices = np.asarray(vertices, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    dims = np.array(solid.shape)

    def blocked(points):
        cell = np.floor((points - low) / spacing + 0.5).astype(np.int64)
        inside = np.all((cell >= 0) & (cell < dims), axis=-1)
        cell = np.clip(cell, 0, dims - 1)
        return solid[cell[..., 0], cell[..., 1], cell[..., 2]] & inside

    ahead = blocked(vertices + normals * (1.6 * spacing))
    behind = blocked(vertices - normals * (1.6 * spacing))
    flip = ahead & ~behind                       # solid in front and open behind: the normal points into the molecule
    # Where the grid cannot tell (both or neither side), the majority of the mesh decides, which is right for a closed shell.
    undecided = ahead == behind
    majority_in = flip.sum() > (~flip & ~undecided).sum()
    flip = np.where(undecided, majority_in, flip)
    return np.where(flip[:, None], -normals, normals).astype(np.float32)


def _vertex_occlusion(vertices, normals, solid, low, spacing, *, rays=OCCLUSION_RAYS, reach=OCCLUSION_REACH):
    """How much of the sky each vertex sees, as a byte per vertex (255 open, `MIN_OCCLUSION_BYTE` at the bottom of a cleft).

    Rays over the cosine-weighted hemisphere of the outward normal march through the voxel grid in steps smaller than a
    cell. A ray that meets the molecule at distance d (as a fraction `t` of `reach`) contributes `1 - t`: the nearer the
    wall, the more of that direction is hidden. Deterministic: the directions are a fixed Fibonacci spiral, so the same
    molecule gives the same bytes on every run.
    """
    import numpy as np

    count = len(vertices)
    if count == 0:
        return np.zeros(0, dtype=np.uint8)
    if count > OCCLUSION_FULL_QUALITY_VERTICES:
        rays = max(6, rays // 2)

    vertices = np.asarray(vertices, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 1e-12)
    dims = np.array(solid.shape)
    inverse = 1.0 / spacing

    def blocked(points):
        cell = np.floor((points - low) * inverse + 0.5).astype(np.int64)
        inside = np.all((cell >= 0) & (cell < dims), axis=-1)
        cell = np.clip(cell, 0, dims - 1)
        return solid[cell[..., 0], cell[..., 1], cell[..., 2]] & inside

    # The normal must point out of the molecule. The sign of a field gradient depends on which way the field grows, so it
    # is checked against the grid rather than assumed.
    probe_out = vertices + normals * (1.6 * spacing)
    normals = np.where(blocked(probe_out)[:, None], -normals, normals)

    golden = np.pi * (3.0 - np.sqrt(5.0))
    index = np.arange(rays)
    u = (index + 0.5) / rays
    radial = np.sqrt(u)
    local = np.stack([radial * np.cos(golden * index), radial * np.sin(golden * index), np.sqrt(1.0 - u)], axis=1)  # (R, 3)

    start = 1.2 * spacing                      # clear of the vertex's own cell
    step = 0.75 * spacing
    distances = np.arange(start, reach, step)  # (K,)
    fraction = (distances - start) / max(reach - start, 1e-9)

    result = np.empty(count, dtype=np.uint8)
    chunk = 6000
    for lo in range(0, count, chunk):
        hi = min(lo + chunk, count)
        n = normals[lo:hi]
        helper = np.where(np.abs(n[:, :1]) > 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
        tangent = np.cross(n, helper)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
        bitangent = np.cross(n, tangent)
        # (V, R, 3): each ray's world direction
        direction = (local[None, :, 0:1] * tangent[:, None, :] + local[None, :, 1:2] * bitangent[:, None, :]
                     + local[None, :, 2:3] * n[:, None, :])
        points = vertices[lo:hi, None, None, :] + direction[:, :, None, :] * distances[None, None, :, None]  # (V, R, K, 3)
        hit = blocked(points)                                                                              # (V, R, K)
        first = np.argmax(hit, axis=2)
        any_hit = hit.any(axis=2)
        weight = np.where(any_hit, 1.0 - fraction[first], 0.0)                                              # (V, R)
        sky = 1.0 - weight.mean(axis=1)
        result[lo:hi] = np.clip(np.round(sky * 255.0), MIN_OCCLUSION_BYTE, 255).astype(np.uint8)
    return result


def _nearest_atom(positions, vertices, radii, spacing):
    """Which atom each vertex belongs to.

    A KD-tree, from SciPy — which is already a dependency of this module for the
    distance transform, so it costs nothing to reach for.

    The first version was a uniform grid with a Python loop over the vertices.
    It was correct and it was 70 of the 76 seconds a whole-protein surface took:
    355,850 vertices × a nested scan of 27 buckets each, in interpreted code.
    The tree does the same query in C and the surface went from 76 s to 6.
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(positions)
    _, nearest = tree.query(vertices, k=1, workers=-1)
    return nearest
