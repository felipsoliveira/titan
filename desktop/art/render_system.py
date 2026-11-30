"""Renders the start-screen art: Saturn with its rings (or a marbled Jupiter) and a hazy Titan, as transparent PNGs.

    blender -b -P desktop/art/render_system.py -- <out_dir> [saturn|jupiter|titan|all] [quick]

`all` is Saturn + Titan: Titan really is Saturn's moon.

Why renders and not CSS/SVG: the figure is a 3D body lit from one side, and the
paint-pour look of the atmosphere (domain-warped noise through a colour ramp) is
not something a stylesheet draws well. The app ships two small WebP files and
moves only the moon, so it stays cheap at runtime (see MoonSystem.tsx).

Geometry contract with the interface (keep in sync with MoonSystem.tsx):
  * the planet image covers the whole square stage, 100 units = ORTHO_SCALE BU;
  * the camera looks at the planet from ELEVATION degrees above its equator and
    is rolled by ROLL degrees, so the moon's orbit ellipse (flatten = sin(el),
    tilt = ROLL) is the equatorial plane seen from here;
  * the sun is fixed in *camera* space (upper left, toward the viewer), so the
    planet, the Titan sprite and the CSS shading all agree on where light is.
"""

import math
import sys

import bpy
from mathutils import Vector

ELEVATION = 15.66          # asin(0.27): orbit flatten used by the interface
ROLL = 17.0                # degrees; the orbit's major axis rises to the right
ORTHO_SCALE = 6.25         # BU across the stage (100 interface units)
PLANET_RADIUS = 1.55       # BU: 24.8 interface units (Jupiter)
SATURN_RADIUS = 1.02       # BU: smaller, so the rings (2.2 radii) stay inside Titan's orbit (0.44 of the width = 2.75 BU)
RING_INNER, RING_OUTER = 1.28, 2.2    # in Saturn radii
MOON_RADIUS = 0.266        # BU: 8.5 interface units across

SUN_CAMERA_SPACE = Vector((-5.0, 5.0, 6.0))   # x right, y up, z toward the viewer


def srgb(hex_):
    h = hex_.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [(v / 12.92) if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
    return (*lin, 1.0)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def configure(scene, px, samples):
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = scene.render.resolution_y = px
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    cycles = scene.cycles
    cycles.samples = samples
    cycles.use_denoising = True
    cycles.denoiser = "OPENIMAGEDENOISE"
    cycles.max_bounces = 6
    cycles.volume_bounces = 3
    cycles.volume_step_rate = 0.5
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type != "CPU"]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type != "CPU"
                cycles.device = "GPU"
                break
        except Exception:
            continue
    for look in ("Khronos PBR Neutral", "Standard"):
        try:
            scene.view_settings.view_transform = look
            break
        except TypeError:
            continue


def world(scene):
    w = bpy.data.worlds.new("w")
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.05, 0.065, 0.12, 1.0)   # deep blue fill on the night side
    bg.inputs["Strength"].default_value = 1.8
    scene.world = w


def camera(scene, scale, elevation, roll):
    cam = bpy.data.cameras.new("cam")
    cam.type = "ORTHO"
    cam.ortho_scale = scale
    cam.clip_start, cam.clip_end = 0.1, 100
    obj = bpy.data.objects.new("cam", cam)
    scene.collection.objects.link(obj)
    el = math.radians(elevation)
    dist = 20
    obj.location = (0, -dist * math.cos(el), dist * math.sin(el))
    # look at the origin; roll about the view axis
    direction = Vector((0, 0, 0)) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    obj.rotation_euler.rotate_axis("Z", math.radians(roll))   # local Z is the view axis
    scene.camera = obj
    bpy.context.view_layer.update()
    return obj


def sun(scene, cam, energy=5.0):
    light = bpy.data.lights.new("sun", "SUN")
    light.energy = energy
    light.angle = math.radians(1.6)
    obj = bpy.data.objects.new("sun", light)
    scene.collection.objects.link(obj)
    obj.location = cam.matrix_world @ SUN_CAMERA_SPACE
    track = obj.constraints.new("TRACK_TO")
    empty = bpy.data.objects.new("origin", None)
    scene.collection.objects.link(empty)
    track.target = empty
    track.track_axis, track.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
    return obj


def rim_light(scene, cam, energy=1.6):
    """A cool light from behind-right, so the night side keeps a silhouette on a dark sky."""
    light = bpy.data.lights.new("rim", "SUN")
    light.energy = energy
    light.color = (0.55, 0.72, 1.0)
    light.angle = math.radians(8)
    obj = bpy.data.objects.new("rim", light)
    scene.collection.objects.link(obj)
    obj.location = cam.matrix_world @ Vector((6.0, -1.0, -5.0))
    track = obj.constraints.new("TRACK_TO")
    target = next(o for o in scene.objects if o.name == "origin")
    track.target = target
    track.track_axis, track.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
    return obj


def sphere(scene, name, radius, segments=96):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=segments // 2, radius=1.0)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj.scale = (radius, radius, radius)     # object coordinates stay a unit sphere
    return obj


# ---- tiny node-expression helpers ------------------------------------------------

class Nodes:
    def __init__(self, mat):
        mat.use_nodes = True
        self.tree = mat.node_tree
        self.tree.nodes.clear()
        self.n, self.l = self.tree.nodes, self.tree.links

    def put(self, socket, value):
        if isinstance(value, (int, float)):
            socket.default_value = value
        elif isinstance(value, tuple):
            socket.default_value = value
        else:
            self.l.new(value, socket)

    def math(self, op, a, b=None, clamp=False):
        node = self.n.new("ShaderNodeMath")
        node.operation, node.use_clamp = op, clamp
        self.put(node.inputs[0], a)
        if b is not None:
            self.put(node.inputs[1], b)
        return node.outputs[0]

    def noise(self, vector, scale, detail=2.0, rough=0.5, distortion=0.0):
        node = self.n.new("ShaderNodeTexNoise")
        self.put(node.inputs["Vector"], vector)
        node.inputs["Scale"].default_value = scale
        node.inputs["Detail"].default_value = detail
        node.inputs["Roughness"].default_value = rough
        node.inputs["Distortion"].default_value = distortion
        return node.outputs["Fac"]

    def remap(self, value, a0, a1, b0, b1, smooth=False, clamp=True):
        node = self.n.new("ShaderNodeMapRange")
        node.clamp = clamp
        node.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
        self.put(node.inputs["Value"], value)
        for name, v in (("From Min", a0), ("From Max", a1), ("To Min", b0), ("To Max", b1)):
            node.inputs[name].default_value = v
        return node.outputs["Result"]

    def ramp(self, value, stops):
        node = self.n.new("ShaderNodeValToRGB")
        elements = node.color_ramp.elements
        while len(elements) < len(stops):
            elements.new(0.5)
        for el, (pos, hex_) in zip(elements, stops):
            el.position, el.color = pos, srgb(hex_)
        self.put(node.inputs["Fac"], value)
        return node.outputs["Color"]

    def mix(self, fac, a, b):
        node = self.n.new("ShaderNodeMix")
        node.data_type, node.blend_type = "RGBA", "MIX"
        node.clamp_factor = True
        self.put(node.inputs[0], fac)
        self.put(node.inputs[6], a)
        self.put(node.inputs[7], b)
        return node.outputs[2]

    def coords(self):
        node = self.n.new("ShaderNodeTexCoord")
        return node.outputs["Object"]

    def separate(self, vec):
        node = self.n.new("ShaderNodeSeparateXYZ")
        self.put(node.inputs[0], vec)
        return node.outputs["X"], node.outputs["Y"], node.outputs["Z"]

    def combine(self, x, y, z):
        node = self.n.new("ShaderNodeCombineXYZ")
        self.put(node.inputs["X"], x)
        self.put(node.inputs["Y"], y)
        self.put(node.inputs["Z"], z)
        return node.outputs[0]

    def vscale(self, vec, sx, sy, sz):
        node = self.n.new("ShaderNodeMapping")
        self.put(node.inputs["Vector"], vec)
        node.inputs["Scale"].default_value = (sx, sy, sz)
        return node.outputs[0]

    def output(self, surface=None, volume=None):
        out = self.n.new("ShaderNodeOutputMaterial")
        if surface is not None:
            self.l.new(surface, out.inputs["Surface"])
        if volume is not None:
            self.l.new(volume, out.inputs["Volume"])


# ---- Jupiter ---------------------------------------------------------------------

# Paint-pour palette: creams and ochres, rust and brick, a bruise of lilac and a
# breath of blue-grey, so neighbouring bands blend like wet colour, not stripes.
JUPITER = [
    (0.00, "#6f4a52"), (0.07, "#9a5b4a"), (0.15, "#d9a47a"), (0.23, "#f4e6cf"), (0.31, "#c98a5e"),
    (0.40, "#8f3f2c"), (0.47, "#e7c9a6"), (0.54, "#f7efe0"), (0.61, "#b5a39d"), (0.68, "#d28f62"),
    (0.76, "#a24a32"), (0.84, "#efd9bd"), (0.92, "#c9a58e"), (1.00, "#7d5560"),
]


def jupiter_material():
    mat = bpy.data.materials.new("jupiter")
    g = Nodes(mat)
    p = g.coords()
    x, y, z = g.separate(p)

    # Latitude drives the bands. Noise sampled with the longitude squashed and the
    # latitude stretched makes streaks that run along the bands; the distortion
    # input folds them into eddies, the way poured paint curls where it meets.
    streak = g.vscale(p, 1.1, 1.1, 5.0)
    eddies = g.noise(streak, 1.5, detail=5.0, rough=0.58, distortion=2.6)
    fine = g.noise(g.vscale(p, 3.0, 3.0, 16.0), 2.2, detail=3.0, rough=0.5, distortion=0.4)
    v = g.math("ADD", g.math("MULTIPLY", z, 3.3),
               g.math("ADD", g.math("MULTIPLY", g.math("SUBTRACT", eddies, 0.5), 2.9),
                      g.math("MULTIPLY", g.math("SUBTRACT", fine, 0.5), 0.5)))
    base = g.ramp(g.remap(v, -3.8, 3.8, 0.0, 1.0), JUPITER)

    # A slow wash of lilac / teal-grey across it all: colour that does not follow the bands.
    wash = g.noise(g.vscale(p, 0.9, 0.9, 1.6), 1.1, detail=2.0, rough=0.6, distortion=0.8)
    tint = g.ramp(wash, [(0.0, "#7f8fa6"), (0.5, "#ffffff"), (1.0, "#c9879a")])
    base = g.mix(0.35, base, g.mix(0.5, base, tint))

    # The great red spot: a brick oval with a pale rim, in longitude/latitude.
    lon = g.math("ARCTAN2", x, g.math("MULTIPLY", y, -1.0))
    dlon = g.math("DIVIDE", g.math("SUBTRACT", lon, 0.55), 0.50)
    dlat = g.math("DIVIDE", g.math("ADD", z, 0.30), 0.14)
    dist = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", dlon, dlon), g.math("MULTIPLY", dlat, dlat)))
    rim = g.remap(dist, 1.45, 0.95, 0.0, 1.0, smooth=True)
    core = g.remap(dist, 1.0, 0.45, 0.0, 1.0, smooth=True)
    swirl = g.noise(g.vscale(p, 5.0, 5.0, 12.0), 2.0, detail=3.0, rough=0.5, distortion=1.2)
    spot = g.ramp(swirl, [(0.0, "#7a1d14"), (0.55, "#b83a26"), (1.0, "#e0684a")])
    pale = g.ramp(0.5, [(0.0, "#f0c9ae"), (1.0, "#f0c9ae")])
    base = g.mix(g.math("MULTIPLY", rim, 0.9), base, pale)
    base = g.mix(g.math("MULTIPLY", core, 0.92), base, spot)

    bsdf = g.n.new("ShaderNodeBsdfPrincipled")
    g.l.new(base, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.62
    # a thin veil of atmosphere at the limb
    fres = g.n.new("ShaderNodeLayerWeight")
    fres.inputs["Blend"].default_value = 0.18
    glow = g.math("MULTIPLY", g.math("POWER", fres.outputs["Fresnel"], 2.0), 0.35)
    g.l.new(g.mix(glow, (0, 0, 0, 1), g.ramp(0.5, [(0.0, "#bcd0f0"), (1.0, "#bcd0f0")])), bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 1.0
    g.output(surface=bsdf.outputs["BSDF"])
    return mat


# ---- Saturn ----------------------------------------------------------------------

# Pale gold and cream, calmer than Jupiter: the bands are soft, the weather faint, the poles cooler.
SATURN = [
    (0.00, "#8a8a8c"), (0.08, "#b3a182"), (0.17, "#d6bd86"), (0.27, "#ecd9a8"), (0.36, "#c9ad74"),
    (0.45, "#e6cf98"), (0.54, "#f3e4bb"), (0.63, "#cfb27c"), (0.72, "#e9d3a0"), (0.82, "#c2a672"),
    (0.91, "#b09a78"), (1.00, "#7e8590"),
]


def saturn_material():
    mat = bpy.data.materials.new("saturn")
    g = Nodes(mat)
    p = g.coords()
    x, y, z = g.separate(p)
    streak = g.vscale(p, 1.0, 1.0, 6.0)
    eddies = g.noise(streak, 1.4, detail=4.0, rough=0.55, distortion=0.9)
    fine = g.noise(g.vscale(p, 3.0, 3.0, 18.0), 2.0, detail=3.0, rough=0.5, distortion=0.2)
    v = g.math("ADD", g.math("MULTIPLY", z, 3.4),
               g.math("ADD", g.math("MULTIPLY", g.math("SUBTRACT", eddies, 0.5), 0.9),
                      g.math("MULTIPLY", g.math("SUBTRACT", fine, 0.5), 0.3)))
    base = g.ramp(g.remap(v, -3.6, 3.6, 0.0, 1.0), SATURN)
    bsdf = g.n.new("ShaderNodeBsdfPrincipled")
    g.l.new(base, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.7
    fres = g.n.new("ShaderNodeLayerWeight")
    fres.inputs["Blend"].default_value = 0.2
    glow = g.math("MULTIPLY", g.math("POWER", fres.outputs["Fresnel"], 2.0), 0.3)
    g.l.new(g.mix(glow, (0, 0, 0, 1), g.ramp(0.5, [(0.0, "#d8e0f0"), (1.0, "#d8e0f0")])), bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 1.0
    g.output(surface=bsdf.outputs["BSDF"])
    return mat


# Across the rings, 0 = inner edge, 1 = outer edge: (position, colour, opacity)
RING_PROFILE = [
    (0.00, "#6e6254", 0.00), (0.04, "#6e6254", 0.18), (0.14, "#8f8068", 0.32),      # C ring: faint
    (0.17, "#c3ae86", 0.82), (0.30, "#e4d1a4", 0.96), (0.46, "#cdb88c", 0.90),        # B ring: bright
    (0.49, "#8a7a62", 0.20), (0.56, "#8a7a62", 0.02), (0.60, "#bba886", 0.55),        # Cassini division
    (0.68, "#dac79c", 0.80), (0.82, "#cbb88e", 0.70), (0.855, "#7f7260", 0.10),       # A ring, Encke gap
    (0.88, "#cbb88e", 0.62), (0.97, "#b4a37c", 0.30), (1.00, "#b4a37c", 0.00),
]


def rings_material():
    """The ring disc is a unit circle in object space; the shader cuts the annulus and paints it by radius."""
    mat = bpy.data.materials.new("rings")
    g = Nodes(mat)
    p = g.coords()
    r = g.n.new("ShaderNodeVectorMath")
    r.operation = "LENGTH"
    g.put(r.inputs[0], p)
    across = g.remap(r.outputs["Value"], RING_INNER / RING_OUTER, 1.0, 0.0, 1.0)
    rings_in = g.math("GREATER_THAN", r.outputs["Value"], RING_INNER / RING_OUTER - 0.002)
    # fine ringlets: a high-frequency wave plus noise along the radius
    ringlets = g.math("ADD", g.math("MULTIPLY", g.math("SINE", g.math("MULTIPLY", across, 310.0)), 0.5),
                      g.math("MULTIPLY", g.noise(g.combine(across, 0.0, 0.0), 90.0, detail=2.0, rough=0.5), 1.0))
    wobble = g.math("ADD", 0.86, g.math("MULTIPLY", g.math("SUBTRACT", ringlets, 0.5), 0.2), clamp=True)
    colour = g.ramp(across, [(pos, hexc) for pos, hexc, _ in RING_PROFILE])
    opacity = g.ramp(across, [(pos, "#" + format(int(round(a * 255)) * 0x010101, "06x")) for pos, _, a in RING_PROFILE])
    sep = g.n.new("ShaderNodeSeparateColor")
    g.l.new(opacity, sep.inputs[0])
    alpha = g.math("MULTIPLY", g.math("MULTIPLY", sep.outputs["Red"], rings_in), wobble)
    bsdf = g.n.new("ShaderNodeBsdfPrincipled")
    g.l.new(colour, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.85
    g.l.new(alpha, bsdf.inputs["Alpha"])
    g.output(surface=bsdf.outputs["BSDF"])
    mat.blend_method = "BLEND" if hasattr(mat, "blend_method") else mat.blend_method
    return mat


# ---- Titan -----------------------------------------------------------------------

def titan_body_material():
    mat = bpy.data.materials.new("titan-body")
    g = Nodes(mat)
    p = g.coords()
    x, y, z = g.separate(p)
    # Broad dark and bright provinces (think Xanadu and the dune seas), stretched along the equator.
    big = g.noise(g.vscale(p, 1.0, 1.0, 1.7), 2.1, detail=5.0, rough=0.55, distortion=0.9)
    fine = g.noise(p, 7.0, detail=3.0, rough=0.5, distortion=0.3)
    equator = g.math("SUBTRACT", 1.0, g.math("MULTIPLY", g.math("ABSOLUTE", z), 1.6), clamp=True)
    field = g.math("ADD", g.math("MULTIPLY", big, 1.15), g.math("ADD", g.math("MULTIPLY", g.math("SUBTRACT", fine, 0.5), 0.25),
                   g.math("MULTIPLY", g.math("SUBTRACT", equator, 0.5), -0.25)))
    base = g.ramp(g.remap(field, 0.25, 0.95, 0.0, 1.0),
                  [(0.0, "#6b3410"), (0.3, "#a8561b"), (0.55, "#d98a33"), (0.8, "#f2b45a"), (1.0, "#f9dba0")])
    bsdf = g.n.new("ShaderNodeBsdfPrincipled")
    g.l.new(base, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.8
    g.output(surface=bsdf.outputs["BSDF"])
    return mat


def titan_haze_material():
    """A cloud: scattering orange volume, dense near the body and fraying outward."""
    mat = bpy.data.materials.new("titan-haze")
    g = Nodes(mat)
    p = g.coords()
    r = g.n.new("ShaderNodeVectorMath")
    r.operation = "LENGTH"
    g.put(r.inputs[0], p)
    falloff = g.remap(r.outputs["Value"], 0.42, 1.0, 1.0, 0.0, smooth=True)
    cloud = g.noise(p, 2.4, detail=6.0, rough=0.6, distortion=1.1)
    wisps = g.math("MULTIPLY", g.remap(cloud, 0.25, 0.7, 0.25, 1.7), falloff)
    vol = g.n.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = srgb("#f09a38")
    vol.inputs["Anisotropy"].default_value = 0.45
    g.put(vol.inputs["Density"], g.math("MULTIPLY", wisps, 1.7))
    g.put(vol.inputs["Emission Strength"], g.math("MULTIPLY", wisps, 1.4))
    vol.inputs["Emission Color"].default_value = srgb("#f2a040")
    g.output(volume=vol.outputs["Volume"])
    return mat


# ---- scenes ----------------------------------------------------------------------

def build_planet(out, quick):
    scene = reset()
    configure(scene, 700 if quick else 1500, 48 if quick else 160)
    world(scene)
    cam = camera(scene, ORTHO_SCALE, ELEVATION, ROLL)
    sun(scene, cam, energy=5.5)
    rim_light(scene, cam, 2.2)
    planet = sphere(scene, "jupiter", PLANET_RADIUS, 128)
    planet.data.materials.append(jupiter_material())
    planet.rotation_euler = (0, 0, math.radians(-8))    # nudge the spot toward the lit side
    scene.render.filepath = out
    bpy.ops.render.render(write_still=True)


def build_saturn(out, quick):
    """Saturn and its rings, in the plane Titan's orbit lies in (the interface draws the orbit from ELEVATION/ROLL)."""
    import bmesh
    scene = reset()
    configure(scene, 700 if quick else 1500, 64 if quick else 200)
    world(scene)
    # Blender's camera roll turns the picture the other way from the interface's CSS rotate(-17deg): the sign is
    # flipped so the rings lie along the orbit ellipse the interface draws (checked on the pixels, see the README).
    cam = camera(scene, ORTHO_SCALE, ELEVATION, -ROLL)
    sun(scene, cam, energy=5.5)
    rim_light(scene, cam, 2.0)
    planet = sphere(scene, "saturn", SATURN_RADIUS, 128)
    planet.data.materials.append(saturn_material())
    mesh = bpy.data.meshes.new("rings")
    ring = bpy.data.objects.new("rings", mesh)
    scene.collection.objects.link(ring)
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, cap_tris=True, segments=256, radius=1.0)
    bm.to_mesh(mesh)
    bm.free()
    ring.scale = (SATURN_RADIUS * RING_OUTER,) * 3                # the equatorial plane, z = 0
    ring.data.materials.append(rings_material())
    scene.render.filepath = out
    bpy.ops.render.render(write_still=True)


TITAN_FRAMES = 48          # one full turn; the interface plays them as a sprite sheet
TITAN_COLUMNS = 8
TITAN_TILT = 22            # degrees: Titan's axis, so the poles show


def build_titan_spin(out_dir, quick):
    """Renders TITAN_FRAMES stills of one full rotation and lays them out as a sheet.

    Body and haze both turn exactly 360 degrees over the loop, on slightly different
    axes, so the last frame flows into the first with no seam.
    """
    import os
    scene = reset()
    px = 128 if quick else 256
    configure(scene, px, 24 if quick else 160)
    scene.cycles.seed = 7                                 # same noise pattern on every frame
    scene.cycles.use_animated_seed = False
    world(scene)
    cam = camera(scene, MOON_RADIUS * 2 * 2.6, 0.0, 0.0)  # the sprite shows 2.6 moon diameters
    sun(scene, cam, energy=5.0)
    rim_light(scene, cam, 1.4)
    body = sphere(scene, "titan", MOON_RADIUS, 64)
    body.data.materials.append(titan_body_material())
    haze = sphere(scene, "haze", MOON_RADIUS * 2.2, 48)
    haze.data.materials.append(titan_haze_material())
    for obj in (body, haze):
        obj.rotation_mode = "ZYX"                         # spin about the tilted axis, not the world's
    frames = os.path.join(out_dir, "titan_frames")
    os.makedirs(frames, exist_ok=True)
    for i in range(TITAN_FRAMES):
        turn = 2 * math.pi * i / TITAN_FRAMES
        body.rotation_euler = (math.radians(TITAN_TILT), 0.0, turn)
        haze.rotation_euler = (math.radians(-TITAN_TILT * 0.6), math.radians(8), -turn)
        scene.render.filepath = os.path.join(frames, f"f{i:02d}.png")
        bpy.ops.render.render(write_still=True)
    from PIL import Image  # Blender's bundled Python may lack PIL; the caller assembles the sheet then
    rows = TITAN_FRAMES // TITAN_COLUMNS
    sheet = Image.new("RGBA", (px * TITAN_COLUMNS, px * rows))
    for i in range(TITAN_FRAMES):
        sheet.paste(Image.open(os.path.join(frames, f"f{i:02d}.png")).convert("RGBA"), ((i % TITAN_COLUMNS) * px, (i // TITAN_COLUMNS) * px))
    sheet.save(os.path.join(out_dir, "titan_sheet.png"))


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out_dir = argv[0] if argv else "."
    target = argv[1] if len(argv) > 1 else "all"
    quick = "quick" in argv
    if target in ("saturn", "all"):
        build_saturn(f"{out_dir}/saturn.png", quick)
    if target == "jupiter":
        build_planet(f"{out_dir}/jupiter.png", quick)
    if target in ("titan", "all"):
        build_titan_spin(out_dir, quick)


main()
