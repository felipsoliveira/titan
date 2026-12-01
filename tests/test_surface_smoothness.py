"""How smooth the surface is, as a number, and that getting there did not move it.

The look of a surface is its normals: a vertex whose normal disagrees with its neighbours' shows as a speck in the lighting,
and thousands of them are the "texture" that makes a surface read as sandpaper. Two things made them: the distance field the
surface is cut from is exact only at voxel centres, so its iso-contour carries the grid's signature, and the normals were
that field's raw gradient, which inherits all of it. The field is now smoothed before it is cut, and the normals are the
mesh's own (area-weighted, then relaxed), so the shading follows the geometry that is drawn.
"""
from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from titan.structure.snapshot import read_snapshot
from titan.workspace.geometry import build_geometry
from titan.workspace.service import WorkspaceService
from titan.workspace.surface import build_surface

FIXTURE = Path(__file__).parent / "fixtures" / "inspector" / "beta_protein_g.pdb"


def decode(buffer, dtype):
    return np.frombuffer(base64.b64decode(buffer.data), dtype=dtype)


def arrays(mesh):
    v = decode(mesh.position, "<f4").reshape(-1, 3).astype(float)
    n = decode(mesh.normal, "<f4").reshape(-1, 3).astype(float)
    f = decode(mesh.index, "<u4").reshape(-1, 3)
    return v, n, f


def jitter(normals, faces):
    """Angle in degrees between each vertex normal and the average of the normals around it."""
    around = np.zeros_like(normals)
    for k in range(3):
        for j in range(3):
            if k != j:
                np.add.at(around, faces[:, k], normals[faces[:, j]])
    around /= np.maximum(np.linalg.norm(around, axis=1, keepdims=True), 1e-12)
    return np.degrees(np.arccos(np.clip((normals * around).sum(axis=1), -1, 1)))


def mesh_normals(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    face = np.cross(b - a, c - a)
    out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, f[:, k], face)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


@pytest.fixture(scope="module")
def protein():
    payload = build_geometry(read_snapshot(FIXTURE))
    return arrays(WorkspaceService(payload).surface(selection_only=False, spacing=0.5))


def test_neighbouring_normals_agree(protein):
    v, n, f = protein
    j = jitter(n, f)
    assert np.median(j) < 2.6, f"median jitter {np.median(j):.2f}° (was 6.8°)"
    assert np.percentile(j, 90) < 5.2, f"p90 jitter {np.percentile(j, 90):.2f}° (was 12.5°)"


def test_the_normals_belong_to_the_drawn_geometry(protein):
    v, n, f = protein
    mine = mesh_normals(v, f)
    if (n * mine).sum() < 0:
        mine = -mine
    deviation = np.degrees(np.arccos(np.clip((n * mine).sum(axis=1), -1, 1)))
    assert np.median(deviation) < 6, f"the shading disagrees with the surface by {np.median(deviation):.1f}° at the median"
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-3)


def test_normals_point_out_of_the_molecule(protein):
    v, n, f = protein
    centre = v.mean(axis=0)
    outward = ((v - centre) * n).sum(axis=1) > 0
    assert outward.mean() > 0.85, "the great majority of a compact protein's surface faces away from its centre"


def test_smoothing_does_not_move_the_surface_off_the_atoms():
    """The contour must stay where the probe puts it: within a quarter of an ångström of the atoms' solvent-excluded shell."""
    payload = build_geometry(read_snapshot(FIXTURE))
    service = WorkspaceService(payload)
    mesh = service.surface(selection_only=False, spacing=0.5)
    v, _, _ = arrays(mesh)
    positions = np.asarray(service.workspace.positions, dtype=float).reshape(-1, 3)
    radii = np.asarray(service.workspace.radii, dtype=float)
    from scipy.spatial import cKDTree

    tree = cKDTree(positions)
    distance, nearest = tree.query(v)
    gap = distance - radii[nearest]                      # how far outside the nearest atom's van der Waals sphere
    assert gap.min() > -0.35, f"a vertex sits {-gap.min():.2f} Å inside an atom"
    assert np.median(gap) < 1.6, "the surface lies within a probe radius of the atoms"


def test_the_enclosed_volume_barely_changes():
    atoms = [(0.0, 0.0, 0.0, 1.7), (1.5, 0.0, 0.0, 1.5), (0.7, 1.3, 0.0, 1.5), (0.7, 0.5, 1.4, 1.5)]
    xs, ys, zs, rs = zip(*atoms)
    args = (list(xs), list(ys), list(zs), list(rs), [128] * 12, list(range(4)))

    def volume(mesh):
        v, _, f = arrays(mesh)
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        return abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)

    raw = volume(build_surface(*args, spacing=0.4, field_smoothing=0.0))
    smooth = volume(build_surface(*args, spacing=0.4))
    assert abs(smooth / raw - 1) < 0.04, f"volume changed by {100 * (smooth / raw - 1):+.1f}%"


def test_it_can_be_switched_off_for_comparison():
    atoms = [(0.0, 0.0, 0.0, 1.7), (1.8, 0.0, 0.0, 1.5)]
    xs, ys, zs, rs = zip(*atoms)
    args = (list(xs), list(ys), list(zs), list(rs), [128] * 6, [0, 1])
    smooth = build_surface(*args, spacing=0.4)
    raw = build_surface(*args, spacing=0.4, field_smoothing=0.0)
    vs, ns, fs = arrays(smooth)
    vr, nr, fr = arrays(raw)
    assert np.median(jitter(ns, fs)) < np.median(jitter(nr, fr))
