# The cross-language check: a store written with `target = :xdggs` opens in the
# real xdggs, through `xdggs.decode`, and its cell centres agree with this
# package's. The interpreter is the one CondaPkg resolves for the packages
# added below, or whatever `DGG_XDGGS_PYTHON` names when set. Everything the
# store must contain for xdggs is also asserted byte-for-byte in `write.jl`, so
# the skip when Zarr.jl is unavailable loses only the Python run.

module DGGSIOXdggsPythonTests

using Test
import DiscreteGlobalGrids as DGG
using DiscreteGlobalGrids: HEALPixSystem, IGeo7System, CellVector, CellLookup, Cells,
    LevelIndex, levelgrid, ncells, cellindex, cell_centroid, cellat, rawid
import DimensionalData as DD
using CondaPkg: CondaPkg, PkgSpec

const ZARR_LOADED = try
    @eval using Zarr
    true
catch
    false
end

# The same packages `test/CondaPkg.toml` declares, added to whatever project is
# active, the way Zarr.jl's suite does it: under `Pkg.test` on Julia 1.11 the
# test project is copied to a temporary directory, where that file is never
# found. Under `--project=test` the add is a no-op against the file.
const CONDA_PACKAGES = [
    PkgSpec("xdggs"; version="0.6.*"),
    PkgSpec("xarray"),
    PkgSpec("zarr"; version=">=3")]

# An explicit interpreter wins, so a local xdggs checkout or a pip venv can be
# put under the same test without touching the conda environment.
function python()
    override = get(ENV, "DGG_XDGGS_PYTHON", "")
    isempty(override) || return override
    CondaPkg.add(CONDA_PACKAGES)
    return CondaPkg.which("python")
end

if !ZARR_LOADED
    @info "Zarr.jl is unavailable: the xdggs decode check is skipped."
else

    const PYTHON = python()

    const SCRIPT = joinpath(@__DIR__, "xdggs_decode.py")

    # `key=value` lines into a dictionary; the script's own `error=` line is
    # what a failing run reports through.
    function decode_with_xdggs(path)
        out = IOBuffer()
        err = IOBuffer()
        ok = success(pipeline(`$PYTHON $SCRIPT $path`; stdout=out, stderr=err))
        facts = Dict{String,String}()
        for line in eachline(IOBuffer(take!(out)))
            k, v = split(line, "="; limit=2)
            facts[k] = v
        end
        ok || error("xdggs could not open $path:\n" * get(facts, "error", "") *
                    "\n" * String(take!(err)))
        return facts
    end

    lonlat(p) = (atand(p[2], p[1]), asind(p[3]))

    @testset "xdggs opens a target = :xdggs store" begin
        sys = HEALPixSystem()
        grid = levelgrid(sys, 3)
        cells = [cellindex(grid, i) for i in 1:ncells(grid)]
        tas = DD.DimArray(Float32.(1:length(cells)),
            (Cells(CellLookup(CellVector(sys, 3, cells))),); name=:tas)
        path = DGG.dggwrite(joinpath(mktempdir(), "healpix.zarr"), tas;
            target=:xdggs, chunks=256)

        facts = decode_with_xdggs(path)
        @test facts["grid_name"] == "healpix"
        @test facts["level"] == "3"
        @test facts["indexing_scheme"] == "nested"
        @test facts["ncells"] == string(ncells(grid))
        @test facts["first_id"] == "0"
        @test occursin("tas", facts["data_vars"])

        lon, lat = lonlat(Tuple(cell_centroid(grid, LevelIndex(3, 0))))
        @test parse(Float64, facts["first_lon"]) ≈ lon atol = 1e-9
        @test parse(Float64, facts["first_lat"]) ≈ lat atol = 1e-9
    end

    @testset "xdggs opens a zuniq store on WGS84 where this package puts it" begin
        # zuniq needs `level = null` on the coordinate, and the ellipsoid puts
        # the centres at geodetic latitude in both readers.
        sys = DGG.AuthalicSystem(HEALPixSystem())
        grid = levelgrid(sys, 5)
        cells = [cellindex(grid, i) for i in 100:7:3000]
        v = DD.DimArray(Float32.(1:length(cells)),
            (Cells(CellLookup(CellVector(sys, 5, cells))),); name=:v)
        path = DGG.dggwrite(joinpath(mktempdir(), "zuniq.zarr"), v;
            target=:xdggs, indexing_scheme=:zuniq)

        facts = decode_with_xdggs(path)
        @test facts["indexing_scheme"] == "zuniq"
        @test facts["level"] == "None"
        @test facts["ncells"] == string(length(cells))
        @test facts["first_id"] == string(DGG.Encodings.toscheme(grid, :zuniq,
            rawid(first(cells))))
        for (which, c) in (("first", first(cells)), ("last", last(cells)))
            lon, lat = lonlat(Tuple(cell_centroid(grid, c)))
            @test mod(parse(Float64, facts["$(which)_lon"]) - lon + 180, 360) - 180 ≈ 0 atol = 1e-9
            @test parse(Float64, facts["$(which)_lat"]) ≈ lat atol = 1e-9
        end
    end

    @testset "xdggs opens a ring store with the data in ring order" begin
        sys = HEALPixSystem()
        grid = levelgrid(sys, 4)
        cells = [cellindex(grid, i) for i in 6:3:2001]
        v = DD.DimArray(Float32.(1:length(cells)),
            (Cells(CellLookup(CellVector(sys, 4, cells))),); name=:v)
        path = DGG.dggwrite(joinpath(mktempdir(), "ring.zarr"), v;
            target=:xdggs, indexing_scheme=:ring)

        facts = decode_with_xdggs(path)
        @test facts["indexing_scheme"] == "ring"
        @test facts["level"] == "4"
        @test facts["ncells"] == string(length(cells))
        ring(c) = DGG.Encodings.toscheme(grid, :ring, rawid(c))
        bynring = sort(cells; by=ring)
        @test facts["first_id"] == string(ring(first(bynring)))
        @test facts["last_id"] == string(ring(last(bynring)))
        for (which, c) in (("first", first(bynring)), ("last", last(bynring)))
            lon, lat = lonlat(Tuple(cell_centroid(grid, c)))
            @test mod(parse(Float64, facts["$(which)_lon"]) - lon + 180, 360) - 180 ≈ 0 atol = 1e-9
            @test parse(Float64, facts["$(which)_lat"]) ≈ lat atol = 1e-9
        end
    end

    # The IGEO7 reader is the xdggs-dggrid4py plugin, which runs DGGRID and is
    # not in the conda environment above. This arm therefore runs only under an
    # interpreter named by `DGG_XDGGS_PYTHON` that can import it, with
    # `DGGRID_PATH` set as the plugin requires.
    const HAS_IGEO7_PLUGIN = success(pipeline(
        `$PYTHON -c "import xdggs_dggrid4py.index"`; stdout=devnull, stderr=devnull))

    @testset "xdggs-dggrid4py puts an IGEO7 store where this package does" begin
        if !HAS_IGEO7_PLUGIN
            @info "xdggs-dggrid4py is not importable: the IGEO7 decode check is skipped."
            @test_skip HAS_IGEO7_PLUGIN
        else
            # A regional axis at a level where the two placements of the Z7
            # hierarchy are several cells apart, so agreement here is agreement
            # about vertex 0 and about the latitude, not only about the ids.
            sys = IGeo7System()
            grid = levelgrid(sys, 8)
            cells = sort!(unique!([cellat(grid, lon, lat)
                                   for lon in 26.3:0.02:26.6 for lat in 58.0:0.02:58.25]))
            v = DD.DimArray(Float32.(1:length(cells)),
                (Cells(CellLookup(CellVector(sys, 8, cells))),); name=:v)
            path = DGG.dggwrite(joinpath(mktempdir(), "igeo7.zarr"), v; target=:xdggs)

            facts = decode_with_xdggs(path)
            @test facts["grid_name"] == "igeo7"
            @test facts["level"] == "8"
            @test facts["ncells"] == string(length(cells))
            @test facts["first_id"] == string(reinterpret(Int64, rawid(first(cells))))
            for (which, c) in (("first", first(cells)), ("last", last(cells)))
                lon, lat = lonlat(Tuple(cell_centroid(grid, c)))
                @test parse(Float64, facts["$(which)_lon"]) ≈ lon atol = 1e-8
                @test parse(Float64, facts["$(which)_lat"]) ≈ lat atol = 1e-8
            end
        end
    end

    @testset "the default encoding is what xdggs cannot open" begin
        # The guard the target exists for: `:auto` chooses ranges for this
        # axis, and xdggs's own convention finds no `cell_ids` there.
        sys = HEALPixSystem()
        grid = levelgrid(sys, 2)
        cells = [cellindex(grid, i) for i in 1:ncells(grid)]
        tas = DD.DimArray(Float32.(1:length(cells)),
            (Cells(CellLookup(CellVector(sys, 2, cells))),); name=:tas)
        path = DGG.dggwrite(joinpath(mktempdir(), "ranges.zarr"), tas; chunks=64)
        @test_throws ErrorException decode_with_xdggs(path)
    end

end # PYTHON && ZARR_LOADED

end # module
