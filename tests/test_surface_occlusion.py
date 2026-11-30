"""Ambient occlusion baked into the surface mesh.

A surface lit only by directions reads as one flat shape: a deep cleft is shaded like a bump of the same orientation. What
ChimeraX, Mol* and PyMOL do about it is darken what the rest of the molecule hides from the sky. Here that is computed once,
in the backend, from the same voxel grid the surface was cut from: rays leave each vertex through the hemisphere above it
and the vertex is darkened by how soon (and how many of) they hit the molecule. A 0..255 byte per vertex, 255 = open sky.
"""
from __future__ import annotations

import base64
import math

import numpy as np
import pytest

pytest.importorskip("scipy")

from titan.workspace.surface import build_surface


def decode(buffer):
    dtype = {"u8": np.uint8, "f32": "<f4", "u32": "<u4"}[buffer.dtype]
    return np.frombuffer(base64.b64decode(buffer.data), dtype=dtype)


def build(points, radius=1.7, **kwargs):
    xs, ys, zs = zip(*points)
    n = len(points)
    return build_surface(list(xs), list(ys), list(zs), [radius] * n, [128] * (3 * n), list(range(n)),
                         spacing=0.4, smoothing=2, **kwargs)


def fibonacci_hemisphere(n, radius, lower=True):
    golden = math.pi * (3 - math.sqrt(5))
    out = []
    for i in range(n):
        z = (i + 0.5) / n                       # 0..1
        r = math.sqrt(1 - z * z)
        a = golden * i
        out.append((radius * r * math.cos(a), radius * r * math.sin(a), -radius * z if lower else radius * z))
    return out


@pytest.fixture(scope="module")
def sphere():
    return build([(0.0, 0.0, 0.0)])


@pytest.fixture(scope="module")
def cup():
    """A bowl of atoms, open at the top: its inside is a pocket, its outside is a convex shell."""
    return build(fibonacci_hemisphere(90, 5.5))


def test_every_vertex_has_one_occlusion_byte(sphere):
    ao = sphere.ao
    assert ao is not None and ao.dtype == "u8" and ao.components == 1
    assert ao.length == sphere.vertex_count == len(decode(ao))


def test_a_lone_convex_surface_sees_the_whole_sky(sphere):
    ao = decode(sphere.ao) / 255
    assert ao.mean() > 0.98 and ao.min() > 0.85, "nothing hides one atom from the sky"


def test_the_inside_of_a_cup_is_darker_than_its_outside(cup):
    ao = decode(cup.ao) / 255
    v = decode(cup.position).reshape(-1, 3)
    radial = np.linalg.norm(v, axis=1)
    inside = ao[(radial < 4.6) & (v[:, 2] < -0.5)]
    outside = ao[radial > 6.6]
    assert len(inside) > 100 and len(outside) > 100
    assert inside.mean() < outside.mean() - 0.15, (inside.mean(), outside.mean())
    assert inside.mean() < 0.85


def test_it_depends_on_the_molecule_not_on_the_run(cup):
    again = build(fibonacci_hemisphere(90, 5.5))
    assert (decode(cup.ao) == decode(again.ao)).all()


def test_values_stay_in_a_usable_range(cup):
    ao = decode(cup.ao)
    assert ao.min() >= 40, "a vertex is never pure black: that is a hole, not a shadow"
    assert ao.max() == 255 or ao.max() > 240


def test_the_other_surface_kinds_get_it_too():
    for kind in ("sas", "vdw"):
        mesh = build(fibonacci_hemisphere(60, 5.0), kind=kind)
        assert mesh.ao is not None and mesh.ao.length == mesh.vertex_count


def test_the_byte_count_includes_it(sphere):
    assert sphere.byte_size() >= sphere.ao.byte_length + sphere.position.byte_length
