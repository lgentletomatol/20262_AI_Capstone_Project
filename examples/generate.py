"""Generate a 40 x 25 x 6 mm plate and a reference with its central hole filled."""
from pathlib import Path
from build123d import Box, Cylinder, export_step

out = Path(__file__).resolve().parent
plate = Box(40, 25, 6)
export_step(plate - Cylinder(3, 10), out / "input.step")
export_step(plate, out / "reference.step")
