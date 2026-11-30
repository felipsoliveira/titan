# Start-screen art

`render_system.py` renders the planet (`saturn.png`, with its rings) and a full turn of Titan (`titan_sheet.png`, 48 frames in 8 columns).
Titan really is Saturn's moon. `jupiter` is still there as a target.

    blender -b -P desktop/art/render_system.py -- /ABSOLUTE/out/dir all

Then, into `desktop/public/art/`:

* `saturn.webp`: `python3 desktop/art/bake_planet.py /ABSOLUTE/out/dir/saturn.png desktop/public/art/saturn.webp`
  (resizes to 1200 px and bakes a soft shadow under it: blur the alpha, ~30% opacity, 40 px down;
  a CSS `drop-shadow` filter on the image cost about 7% CPU in WebKitGTK, the baked one costs nothing).
* `titan-spin.webp`: resize each frame to 200 px (sheet 1600x1200), WebP q82.

The rings lie in the plane of the orbit the interface draws (`ELEVATION`/`ROLL` here, `FLATTEN`/`TILT` in
`MoonSystem.tsx`), and stay inside the orbit (outer ring 2.2 planet radii < the orbit's 0.44 of the width). The
camera roll for Saturn has the opposite sign to the constant: Blender turns the picture the other way from CSS
`rotate(-17deg)`. tests/test_start_art.py checks this on the shipped pixels.
