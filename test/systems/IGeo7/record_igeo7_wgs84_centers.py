"""Record IGEO7 cell centres as the Python reference stack publishes them.

DGGRID 8.44 through dggrid4py with `dggs_vert0_lon = 11.20`, followed by the
authalic-to-geodetic latitude conversion of xdggs-dggrid4py (pygeodesy): that
is `IGEO7Info.cell_ids2geographic` with its defaults. Rows of the output are
`z7string,lon,lat` in degrees on WGS84, and the level of a row is the number of
digits after the two base characters.

    DGGRID_PATH=.../bin/dggrid python record_igeo7_wgs84_centers.py [ARCHIVE.zarr]

Run from an environment that has dggrid4py and xdggs-dggrid4py. The cell ids of
levels 1 to 3 are read from the `dggrid_true_res{r}_centers.txt` vectors next to
the output; their coordinates are not used. The optional archive is a published
IGEO7 range store, of which eight range starts are added as a deep-level sample.
"""
import sys
from pathlib import Path

import numpy as np

from xdggs_dggrid4py.dependences.grids import GridsConfig, IGEO7Info

VECTORS = Path(__file__).parent / "vectors"
OUTPUT = VECTORS / "igeo7_wgs84_centers.txt"

# One pentagon and one hexagon per listed base cell, off the exhaustive levels.
LEVEL4 = ["000000", "030000", "070000", "110000",
          "001234", "023456", "041653", "063210", "081111", "103065"]


def z7_from_string(s):
    value = int(s[:2]) << 60
    digits = [int(ch) for ch in s[2:]]
    digits += [7] * (20 - len(digits))
    for i, d in enumerate(digits):
        value |= d << (57 - 3 * i)
    return value


def z7_to_string(z, level):
    digits = "".join(str((z >> (57 - 3 * i)) & 7) for i in range(level))
    return f"{z >> 60:02d}{digits}"


def centres(strings):
    level = len(strings[0]) - 2
    ids = np.array([z7_from_string(s) for s in strings], dtype=np.uint64)
    info = IGEO7Info(level=level,
                     _dggrid_meta_config=GridsConfig["igeo7"]["meta_config"])
    lon, lat = info.cell_ids2geographic(ids)
    return list(zip(strings, lon, lat))


def main(archive=None):
    rows = centres([f"{b:02d}" for b in range(12)])
    for level in (1, 2, 3):
        lines = (VECTORS / f"dggrid_true_res{level}_centers.txt").read_text().split()
        rows += centres([line.split(",")[0] for line in lines])
    rows += centres(LEVEL4)
    if archive is not None:
        import zarr
        group = zarr.open_group(archive, mode="r")
        ranges = np.asarray(group["cell_id_ranges"][:]).astype(np.uint64)
        level = int(group.attrs["dggs"]["refinement_level"])
        picks = ranges[np.linspace(0, len(ranges) - 1, 8).astype(int), 0]
        rows += centres([z7_to_string(int(z), level) for z in picks])
    with open(OUTPUT, "w") as f:
        for s, lon, lat in rows:
            f.write(f"{s},{lon:.15f},{lat:.15f}\n")
    print(OUTPUT, len(rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
