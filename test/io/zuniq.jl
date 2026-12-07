# HEALPix `zuniq` at one level: the nested id with its depth packed in,
# `((ipix << 1) | 1) << 2(29 - depth)` (healpix-geo, xdggs). The mapping sits at
# the store boundary, so the axis is nested and only the coordinate is zuniq.

module DGGSIOZuniqTests

using Test
import DiscreteGlobalGrids as DGG
using DiscreteGlobalGrids: HEALPixSystem, IGeo7System, AuthalicSystem, LevelIndex,
    DGGSFormatError, CellVector, CellLookup, Cells, levelgrid, cellindex, cell_centroid, rawid
using DiscreteGlobalGrids.Encodings: hasidscheme, fromscheme, toscheme, zuniq_level,
    SchemeIds
import DimensionalData as DD

const HPX = HEALPixSystem()

function thrown(f)
    try
        f()
        return nothing
    catch e
        return e
    end
end

check(e) = e isa DGGSFormatError ? e.check : e

@testset "zuniq" begin

    @testset "the id map agrees with healpix-geo" begin
        # healpix_geo 0.4.1: `healpix_geo.nested.to_zuniq(ids, depth)`
        snapshot = (
            (0, [0, 5, 11], [288230376151711744, 3170534137668829184, 6629298651489370112]),
            (3, [0, 1, 100, 767], [4503599627370496, 13510798882111488,
                905223525101469696, 6913025428013711360]),
            (29, [0, 12 * 4^29 - 1], [1, 6917529027641081855]))
        for (d, ids, zs) in snapshot
            g = levelgrid(HPX, d)
            @test [toscheme(g, :zuniq, k) for k in ids] == zs
            @test [fromscheme(g, :zuniq, z) for z in zs] == ids
            @test all(==(d), zuniq_level.(zs))
            # healpix-geo writes uint64; the bits are the id
            @test [fromscheme(g, :zuniq, UInt64(z)) for z in zs] == ids
        end
        g = levelgrid(HPX, 4)
        zs = [toscheme(g, :zuniq, k) for k in 0:DGG.ncells(g)-1]
        @test issorted(zs; lt=<=)        # monotone, so a sorted axis stays sorted
        @test all(fromscheme(g, :zuniq, z) == k - 1 for (k, z) in enumerate(zs))
    end

    @testset "what is no zuniq id, or one of another level" begin
        for x in (0, -1, 2, 8, 3 << 61, 25 << 58)
            @test zuniq_level(x) === nothing
        end
        g = levelgrid(HPX, 3)
        @test check(thrown(() -> fromscheme(g, :zuniq, 8))) === :invalid_zuniq_id
        z4 = toscheme(levelgrid(HPX, 4), :zuniq, 50)
        @test check(thrown(() -> fromscheme(g, :zuniq, z4))) === :zuniq_level_disagreement
    end

    @testset "which grids map which schemes" begin
        @test hasidscheme(levelgrid(HPX, 3), :zuniq)
        @test hasidscheme(levelgrid(AuthalicSystem(HPX), 3), :zuniq)
        @test hasidscheme(levelgrid(HPX, 3), :ring)       # see ring.jl
        @test !hasidscheme(levelgrid(HPX, 3), :nuniq)
        @test !hasidscheme(levelgrid(HPX, 3), :nested)
        @test !hasidscheme(levelgrid(IGeo7System(), 3), :zuniq)
        g = levelgrid(IGeo7System(), 3)
        @test check(thrown(() -> SchemeIds([1], g, :zuniq))) === :unsupported_indexing_scheme
    end

    @testset "the lazy view reads slices through the map" begin
        g = levelgrid(HPX, 3)
        stored = UInt64[toscheme(g, :zuniq, k) for k in 10:30]
        v = SchemeIds(stored, g, :zuniq)
        @test eltype(v) === Int64 && length(v) == 21
        @test v[1] == 10 && v[3:5] == [12, 13, 14] && collect(v) == collect(10:30)
    end

    ZARR_LOADED = try
        @eval using Zarr
        true
    catch
        false
    end

    if !ZARR_LOADED
        @info "Zarr.jl is unavailable: the zuniq store round trips are skipped."
    else
        function cube(sys, L, ids)
            cells = [LevelIndex(L, k) for k in ids]
            DD.DimStack((v=Float32.(1:length(cells)),),
                (Cells(CellLookup(CellVector(sys, L, cells))),)), cells
        end

        # A store as healpix-geo / xdggs leave it: flat attrs on the coordinate,
        # `level = null`, uint64 ids, no `dggs` object and no manifest.
        function foreign(zs; level=nothing, ellipsoid="WGS84")
            path = joinpath(mktempdir(), "foreign.zarr")
            g = zgroup(path)
            attrs = Dict{String,Any}("_ARRAY_DIMENSIONS" => ["cell_ids"],
                "grid_name" => "healpix", "indexing_scheme" => "zuniq", "level" => level)
            ellipsoid === nothing || (attrs["ellipsoid"] = ellipsoid)
            a = zcreate(UInt64, g, "cell_ids", length(zs); chunks=(4,), attrs=attrs)
            a[:] = zs
            v = zcreate(Float64, g, "v", length(zs); chunks=(4,),
                attrs=Dict("_ARRAY_DIMENSIONS" => ["cell_ids"]))
            v[:] = 1:length(zs)
            Zarr.consolidate_metadata(g)
            return path
        end

        @testset "written zuniq, read back as nested cells" begin
            st, cells = cube(HPX, 3, 4:3:200)
            path = joinpath(mktempdir(), "z.zarr")
            DGG.dggwrite(path, st; indexing_scheme=:zuniq)
            z = Zarr.zopen(path)
            g = levelgrid(HPX, 3)
            @test z.attrs["dggs"]["indexing_scheme"] == "zuniq"
            @test z.attrs["dggs"]["refinement_level"] == 3
            @test z.attrs["dggs"]["compression"] == "none"
            @test z["cell_ids"].attrs["indexing_scheme"] == "zuniq"
            @test haskey(z["cell_ids"].attrs, "level") && z["cell_ids"].attrs["level"] === nothing
            @test z["cell_ids"][:] == [toscheme(g, :zuniq, rawid(c)) for c in cells]
            # the manifest sidecar holds the coordinate's own values
            rows = z["cell_chunk_manifest"][:, :]
            @test rows[1, 1] == toscheme(g, :zuniq, rawid(first(cells)))
            @test rows[2, end] == toscheme(g, :zuniq, rawid(last(cells)))
            for validate in (:strict, :scan, :lazy)
                back = DGG.dggread(path; validate)
                @test collect(DD.lookup(back, Cells)) == cells
                @test Array(back[:v]) == Float32.(1:length(cells))
                @test DD.metadata(back)["description"].idscheme === :zuniq
            end
            back = DGG.dggread(path)
            @test back[Cells(DD.At(cells[7]))][:v] == 7
        end

        @testset "an authalic HEALPix grid in zuniq for xdggs" begin
            A = AuthalicSystem(HPX)
            st, cells = cube(A, 5, 100:7:3000)
            path = joinpath(mktempdir(), "a.zarr")
            DGG.dggwrite(path, st; indexing_scheme=:zuniq, target=:xdggs)
            z = Zarr.zopen(path)
            @test z["cell_ids"].attrs["ellipsoid"]["semimajor_axis"] == 6378137.0
            back = DGG.dggread(path)
            lk = DD.lookup(back, Cells)
            @test collect(lk) == cells
            @test DGG.system(lk.axis.grid) isa AuthalicSystem
            @test cell_centroid(lk.axis.grid, cells[3]) ==
                  cell_centroid(levelgrid(A, 5), cells[3])
        end

        @testset "a healpix-geo store with no level reads at its ids' depth" begin
            g = levelgrid(HPX, 3)
            zs = UInt64[toscheme(g, :zuniq, k) for k in 10:20]
            for validate in (:strict, :scan, :lazy)
                back = DGG.dggread(foreign(zs); validate)
                lk = DD.lookup(back, Cells)
                @test collect(lk) == [LevelIndex(3, k) for k in 10:20]
                @test DGG.system(lk.axis.grid) isa AuthalicSystem   # it declared WGS84
                @test Array(back[:v]) == collect(1.0:11.0)
            end
            @test DGG.system(DD.lookup(DGG.dggread(foreign(zs; ellipsoid=nothing)),
                Cells).axis.grid) === HPX
        end

        @testset "what a zuniq store cannot be" begin
            g = levelgrid(HPX, 3)
            zs = UInt64[toscheme(g, :zuniq, k) for k in 10:20]
            mixed = copy(zs)
            mixed[7] = toscheme(levelgrid(HPX, 4), :zuniq, 50)
            e = thrown(() -> collect(DD.lookup(DGG.dggread(foreign(mixed)), Cells)))
            @test check(e) === :zuniq_level_disagreement
            junk = copy(zs)
            junk[1] = 8
            @test check(thrown(() -> DGG.dggread(foreign(junk)))) === :invalid_zuniq_id
            # a declared level the ids do not have
            e = thrown(() -> collect(DD.lookup(DGG.dggread(foreign(zs; level=4)), Cells)))
            @test check(e) === :zuniq_level_disagreement

            st, _ = cube(HPX, 3, 1:40)
            out() = joinpath(mktempdir(), "x.zarr")
            for encoding in (:ranges, :implicit)
                @test thrown(() -> DGG.dggwrite(out(), st; indexing_scheme=:zuniq,
                    encoding)) isa ArgumentError
            end
            for scheme in (:nuniq, :xyz)
                @test check(thrown(() -> DGG.dggwrite(out(), st;
                    indexing_scheme=scheme))) === :unsupported_indexing_scheme
            end
            gi = levelgrid(IGeo7System(), 2)
            ci = [cellindex(gi, k) for k in 1:20]
            sti = DD.DimStack((v=Float32.(1:20),),
                (Cells(CellLookup(CellVector(IGeo7System(), 2, ci))),))
            @test check(thrown(() -> DGG.dggwrite(out(), sti;
                indexing_scheme=:zuniq))) === :unsupported_indexing_scheme
            # the grid's own scheme, named, is the default
            p = out()
            DGG.dggwrite(p, st; indexing_scheme=:nested)
            @test Zarr.zopen(p).attrs["dggs"]["indexing_scheme"] == "nested"
        end
    end
end

end # module DGGSIOZuniqTests
