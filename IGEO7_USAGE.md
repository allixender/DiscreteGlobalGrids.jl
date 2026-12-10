# Using IGEO7 with DiscreteGlobalGrids.jl

For a coding agent that has to put IGEO7 grids, Zarr stores and regridding into
a downstream workflow. Every snippet below was run on branch
`igeo7-store-interop` (commit `e20761be` or later). Read `AGENTS.md` first for
environments and tests.

## What IGEO7 means here

- `IGeo7System()` is the IGEO7 grid: aperture-7 hexagons (12 pentagons),
  icosahedron vertex 0 at 11.20°E, WGS84, and **the authalic→geodetic latitude
  conversion built in**. Cell geometry, `cellat` and regridding all work in
  geodetic lon/lat degrees. Never wrap it in `AuthalicSystem`; that throws,
  because the conversion would be applied twice.
- Cell ids are Z7 (`Z7Cell`, packed `UInt64`: 4-bit base cell 0–11, then 3-bit
  base-7 digits, tail padded with 7). They match z7py / xdggs-dggrid4py.
- `ISEA7HSystem()` is the same tessellation at the standard ISEA placement on the
  authalic sphere. It is **not** what an `igeo7` store means. Use it only to read
  old stores this package wrote before it stamped grid parameters (the reader's
  warning says how).

## Setup

```julia
using Pkg; Pkg.instantiate()        # in the env you work in, see AGENTS.md
import DiscreteGlobalGrids as DGG
import DimensionalData as DD
using Zarr                          # required for dggread / dggwrite
using DiscreteGlobalGrids: IGeo7System, Z7Cell
```

## Cells

```julia
sys  = IGeo7System()
grid = DGG.levelgrid(sys, 7)             # one resolution level
DGG.levelfor(sys, 1_000)                 # level with cells about 1 km across -> 9

cell = DGG.cellat(grid, 26.72, 58.38)    # lon, lat in degrees (geodetic) -> Z7Cell("000102245")
DGG.IGeo7.z7_string(cell)                # "000102245"
Z7Cell("000102245") == cell              # true
parent(sys, cell)                        # Z7Cell("00010224")
DGG.children(sys, cell)                  # 7 children (pentagon chains have fewer)
DGG.ancestor(sys, cell, 4)               # jump directly to a coarser level (O(1) bit ops)
DGG.descendants(sys, cell, 9)            # canonically sorted children at target level
DGG.neighbors(grid, cell)                # 6 (5 at a pentagon, clipped without padding)
DGG.neighbors(grid, cell, 2)             # disc of rings 1..2 (ring(grid, cell, k) for shell k; use init = eltype(grid)[] if concatenating)
DGG.rawid(cell)                          # packed UInt64; cast back via Z7Cell(raw)
DGG.IGeo7.z7_to_mono(DGG.rawid(cell))    # base-7 monotonic slot index (inverse: mono_to_z7)

import GeometryOps as GO
GO.GeographicFromUnitSphere()(DGG.cell_centroid(grid, cell))   # (26.746, 58.342)
GO.transform(GO.GeographicFromUnitSphere(), DGG.cell_polygon(grid, cell))
```

`cell_centroid` and `cell_polygon` return unit-sphere points, so convert them with
`GO.GeographicFromUnitSphere()` as above. Areas are in steradians. Note the
**`UInt64` signedness trap**: base cells `8`–`11` set bit 63 (`> typemax(Int64)`), so
if Parquet/SQL readers hand back `Int64`, recover raw bits via
`reinterpret(UInt64, ids)` rather than integer casting.

## A region as a target

```julia
using Extents                            # any GeoInterface geometry works too
cells     = DGG.query(grid, DGG.Intersects(Extents.Extent(X = (26.0, 27.5), Y = (58.0, 58.8))))
target    = DGG.CellVector(sys, 7, cells)         # query returns sorted, unique IDs (155 cells)
cells_dim = DGG.Cells(DGG.CellLookup(target))     # canonical DimArray/DimStack spatial axis
```

`query` already returns sorted, unique `Vector{Z7Cell}` IDs; only external ID lists
need sorting and deduplication before building `CellVector`. Always wrap `CellVector`
in `DGG.Cells(DGG.CellLookup(target))` when constructing custom axes for `dggwrite` —
passing a bare `DGG.Cells(target)` creates a `Sampled` lookup that `dggwrite` refuses
with `DGGSFormatError: noncanonical_cell_axis`.

## Regridding a raster onto IGEO7

The raster needs X/Y lookups with interval sampling (cell edges), in lon/lat
degrees:

```julia
step = 0.05
lon = 25.5+step/2:step:28.5;  lat = 57.5+step/2:step:59.5
ax(D, c) = D(DD.Sampled(collect(c); span = DD.Regular(step),
    sampling = DD.Intervals(DD.Center()), order = DD.ForwardOrdered()))
raster = DD.DimArray([10 + x + y for x in lon, y in lat],
    (ax(DD.X, lon), ax(DD.Y, lat)); name = :elevation)

A = DGG.regrid(raster; to = target, method = DGG.Conservative())   # 155-element DimArray, Cells dim

plan = DGG.plan_regrid(raster; to = target, method = DGG.Conservative())
A2 = DGG.regrid(raster, plan)            # reuse the weights for more fields
```

- `Conservative()` weights by overlap area. `NearestCell()` samples the source
  cell under each target centroid. `BarycentricPoint()` interpolates. Only
  `Conservative()` preserves integrals.
- Non-spatial dimensions are kept: a `(X, Y, Ti)` cube becomes `(Cells, Ti)`.
- **`regrid` drops the array name.** Name the result before writing it, or the
  store layer is called `layer`: `A = DD.rebuild(A; name = :elevation)`.
- **GDAL 3 axis order & high-resolution projected rasters:** `IGeo7System()` strictly
  takes `(lon, lat)` WGS84 degrees, whereas GDAL 3 defaults `EPSG:4326` to
  `(lat, lon)` unless traditional axis order is forced
  (`ArchGDAL.maybesetaxisorder!(sr, :trad)`). For fine projected national rasters
  (e.g. 10 m COGs at level 14), converting sorted descendant centroids to the
  raster CRS once and reading tile-aligned windows is far faster than
  polygon-projected `Conservative()`, and upward aggregation across equal-area IGEO7
  levels preserves area-weighted means.
- Missing-data policies, lazy execution and weight caching: see
  `lib/GlobalRegridding/README.md`.

## Writing a Zarr store

```julia
A = DD.rebuild(A; name = :elevation)
DGG.dggwrite("tartu.zarr", A)                              # one layer
DGG.dggwrite("stack.zarr", DD.DimStack((elevation = A, slope = S)))   # several layers, one cell axis
DGG.dggwrite("for_python.zarr", A; target = :xdggs)       # dense ids, opens in xdggs.decode
```

The defaults: `encoding = :auto` writes a ranges coordinate when the cells
allow it, otherwise dense ids. `merge = :mono` merges runs on the Z7 structural
line, the rule z7py uses. Float layers get fill value NaN. The store holds
`cell_id_ranges` (or `cell_ids`), the layers, and `cell_chunk_manifest`.

What an `igeo7` store declares in its `dggs` attribute (zarr-conventions/dggs),
written by `dggwrite` and checked by `dggread`:

| Key | Value | Meaning |
| --- | --- | --- |
| `name` | `"igeo7"` | grid, Z7 ids |
| `refinement_level` | level | one level per store |
| `dggs_vert0_lon` / `_lat` / `_azimuth`, `rotation_pattern` | 11.2 / 58.28252559 / 0.0, `alternating_cw_odd_ccw_even` | IGEO7 placement |
| `ellipsoid` | WGS84 (`semi_major_axis`, `inverse_flattening`) | reference body |
| `compression` | `"ranges"` or `"none"` | layout |
| `ranges_count` | `"structural"` or `"existence"`, see below | how `[start, stop]` rows count |

The xdggs coordinate attributes are written too (`grid_name`, `level`,
`igeo7_dggs_vert0_lon`, `igeo7_wgs84_geodetic_conversion = true`).

### Multi-resolution umbrella stores & streaming writes

Each Zarr group holds one refinement level, so multi-resolution projects place
per-level groups under one umbrella root (`domain.zarr/res07/`, ..., `res14/`, where
e.g. each `res07` parent equals one `7^7 = 823,543`-slot chunk at `res14`), and keep
model outputs in a separate Zarr store copying `cell_id_ranges` so covariates stay
read-only. If writing chunk-by-chunk via `Zarr.jl` v0.10 + `DGG.StoreSnapshot` /
`encode!` because the full level exceeds RAM, keep four traps in mind:

- `length(manifest)` is total cell count (`N`), whereas `length(manifest.firstids)`
  (or `DGG.nchunks(manifest)`) is chunk count (`n_chunks`).
- `cell_id_ranges` and `cell_chunk_manifest` have `(R, 2)` C-order shape in Zarr/Python
  attrs (`ArrayEntry.shape`), so create/write them as `(2, R)` (`permutedims(...)`) in
  Julia `Zarr.jl`.
- `Zarr.BloscCompressor(cname="zstd", clevel=3, shuffle=1)` expects integer `shuffle=1`
  (not `Bool`), and array chunk dimensions sit on `arr.metadata.chunks`.
- Updating group metadata via `Zarr.writeattrs` requires `Zarr.ZarrFormat(2)`
  (not `Zarr.ZarrFormat{2}()`).

## Ranges: structural vs existence

Z7 intervals count two ways: the cells that exist (`10·7^L+2` per level) or
the structural slots on the monotonic line (`12·7^L`, one per digit string,
including the slots under each pentagon's deleted digit, the phantoms). Rows
that never span a phantom count the same both ways. The three layouts:

| Write with | Rows | Data length | Declares |
| --- | --- | --- | --- |
| default (`merge = :mono`) | split at every phantom (37 for all of level 3) | cells | `structural` |
| `merge = :rank` | runs of consecutive cells, bridging phantoms (1 for a whole level) | cells | `existence` |
| `merge = :rank, ranges_count = :structural` | as `:rank` | slots, NaN at each phantom inside a row | `structural` |

The third is the classic Z7 monotonic layout of the Python IGEO7 tools and the
gridlook demo stores; for a whole level it is one row. A phantom slot holds the
layer's fill value (next section), so every layer needs one: float layers have
NaN, integer layers need `fill_value`. It writes no `cell_chunk_manifest`,
because its chunks are runs of slots, not cells. `ranges_count = :existence` with
`:mono` declares the same rows by their cells.

`dggread` reads all three. A structural store with phantoms reads as its cells,
with each layer viewed lazily past the phantom slots. `ranges_count` is read
from the `dggs` object or the group's top level (where the Python tools put it),
and the two must agree. A store that declares `"existence"` but is as long as
the structural count, or whose length is neither count, is refused.

## Class layers, masks and no-data

The no-data value of a layer is the Zarr `fill_value` in its `.zarray`, the
field xarray, zarr-python and GDAL read.

| Layer | Element type | Fill |
| --- | --- | --- |
| continuous | `Float16/32/64` | NaN (default) |
| classes (land use, soil type) | `UInt8`, `UInt16` for long legends | `fill_value`, e.g. 0 or 255 |
| mask | `Bool`, or `UInt8` 0/1 when it needs a no-data state | none for `Bool`, 255 for `UInt8` |

```julia
lc = DD.DimArray(classes, (cells_dim,); name = :landcover,
    metadata = Dict("flag_values" => UInt8.(1:12),
                    "flag_meanings" => "forest grassland cropland ..."))
DGG.dggwrite("lc.zarr", lc; fill_value = 0)               # or fill_value = (landcover = 0,)
soil = DD.DimArray(Union{Missing,UInt8}[...], (cells_dim,); name = :soil)
DGG.dggwrite("soil.zarr", soil; fill_value = 255)         # missing -> 255 on disk
DGG.dggwrite("both.zarr", DD.DimStack((landcover = lc, soil = soil));
    encoding = :ranges, merge = :rank, ranges_count = :structural,
    fill_value = Dict("landcover" => 0, "soil" => 255))   # phantoms hold the fill too
```

- `fill_value` is one value for every layer or a `Dict`/`NamedTuple` by name;
  without it a layer's `_FillValue` metadata is used, then NaN for floats.
- `missing` is written as the fill. A layer holding `missing` without a fill,
  a fill the type cannot hold (300 for `UInt8`) and NaN for an integer layer
  are refused.
- On read, a fill that is not NaN becomes `missing` (`Union{Missing,UInt8}`),
  and the fill sits in the layer metadata as `_FillValue`, so a read stack
  writes back with the same fills.
- The legend goes in CF `flag_values` / `flag_meanings`, written as array
  attributes; xarray shows them, and masks the fill (promoting to float).
- Bit-packing masks is not worth it: the compressor closes most of the gap.

## Reading a store

```julia
st = DGG.dggread("tartu.zarr")              # lazy DimStack, Cells axis
a  = st[:elevation]
a1 = DGG.dggread("tartu.zarr", :elevation)  # one DimArray
DD.lookup(a, DGG.Cells)                     # the Z7 cells, from the ranges/ids
DD.metadata(st)["description"]              # StoreDescription (grid, level, encoding, ranges_count, ...)
DD.metadata(st)["parameter_notes"]          # non-empty = the store's placement/ellipsoid differ from IGEO7
```

- Local paths, `Zarr.ZGroup`, public `gs://` (over HTTPS) and `s3://` (with
  `using AWSS3`) all work.
- Stores written by `z7py` / `xdggs-dggrid4py` read directly, dense or ranges.
- Metadata comes from `DimensionalData` (`DD.metadata`, not `DGG.metadata`); use
  `DGG.dggread(path; validate = :strict)` to self-check newly written or modified stores.
- **Python interop (`z7_xarray_paper.z7_zarr.open_dataset(path, decode=True)`):**
  `ds.attrs["dggs"]` holds DGGS Convention v1 keys (`name`, `refinement_level`,
  `dggs_vert0_lon`), while `ds["cell_ids"].attrs` holds `xdggs` keys (`grid_name`,
  `level`, `igeo7_dggs_vert0_lon`). Note `cell_chunk_manifest` also appears as an
  extra variable in `ds.data_vars`.
- Data stay lazy; the axis is pure arithmetic over the ranges array.

## Limits and errors to expect

- A cell whose value equals the fill reads as no data. Pick a fill no class
  uses.
- A reader that ignores `ranges_count` and always counts structurally (gridlook
  does) misreads an existence store whose rows span phantoms (`merge = :rank`
  alone). Write the structural layout for such readers.
- One refinement level per store. Mixed-level axes are not read or written.
- `AuthalicSystem(ISEA7HSystem())` cannot be written (`:unknown_grid_name`):
  no store name means that frame.
- `DGGSFormatError` names a `check` symbol and the store; match on `e.check`.

## HEALPix, briefly

`healpix` stores follow the convention's reference body: no ellipsoid, or a
sphere, reads as `HEALPixSystem()`; a declared ellipsoid reads as
`AuthalicSystem(HEALPixSystem(), t)` (healpix-geo / xdggs semantics), and
`dggwrite` of an authalic HEALPix grid declares its ellipsoid.

Indexing schemes: `nested` is the grid's own. `zuniq` at one level reads and
writes as a dense coordinate, `dggwrite(path, A; indexing_scheme = :zuniq)`.
The ids map to nested at the store boundary (`Encodings.SchemeIds`), so axes
and lookups stay nested. A zuniq store with `level = null` (healpix-geo, xdggs)
reads at the depth of its first id, and an axis mixing depths is refused
(`:zuniq_level_disagreement`).

`ring` (0-based, healpy order) reads and writes too, for spherical-harmonic
work: `dggwrite(path, A; indexing_scheme = :ring)` on a whole level gives an
implicit store whose index is the ring id, a partial axis a dense one. Reading
a ring store gives the usual nested `Cells` axis, and the layers are lazy views
through the ring permutation. `nuniq` is refused.

## Tests

- One file: `julia --project=test test/io/ranges_count.jl` (from the repo root).
- IO suite: everything under `test/io/`, included from `test/io/runtests.jl`.
  Relevant files: `ranges_count.jl`, `healpix_ellipsoid.jl`, `write.jl`,
  `stores.jl`, `encodings.jl`.
- Full suite: `julia --project=. -e 'using Pkg; Pkg.test()'`, about 18 min.
  It currently has 32 known failures, all `@allocated == 0` checks in
  `test/systems/H3/runtests.jl` and `test/systems/crosssystem/mapneighbors.jl`.
  They pass when those files run alone, and were already failing before the
  IGEO7 store work. Any other failure is new.
- `test/io/xdggs_python.jl` runs the real Python xdggs through CondaPkg. In a
  long-lived REPL it can fail inside CondaPkg (manifest without `Dates`); under
  `Pkg.test()` it passes. The test reorders `test/CondaPkg.toml`; revert that.

## Where the code is

| What | File |
| --- | --- |
| Z7 ids, structural line (`z7_to_mono`, phantoms) | `src/systems/IGeo7/z7.jl` |
| IGEO7 system, placement | `src/systems/IGeo7/system.jl`, `IGeo7.jl` |
| Id arithmetic per grid, ranges, `checkrangescount` | `src/io/encodings.jl` |
| Store conventions, grid parameters, ellipsoid → frame | `src/io/conventions.jl` |
| `StoreDescription` | `src/io/description.jl` |
| Chunked lazy axis | `src/io/chunked_lookup.jl` |
| `dggread` / `dggwrite` | `ext/DiscreteGlobalGridsZarrExt/read.jl`, `write.jl` |
| Regridding | `lib/GlobalRegridding/` |
