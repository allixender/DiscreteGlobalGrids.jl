# HEALPix `ring` ids in a store: 0-based (healpy, healpix-geo, xdggs), in ring
# order. The axis stays the grid's ascending nested axis; what a ring store
# changes is where each cell's data sit, so layers are read through a lazy
# permutation and written reordered. A whole level is healpy's own layout, an
# implicit store whose index is the ring id, which is what a spherical-harmonic
# transform takes.

module DGGSIORingTests

using Test
import DiscreteGlobalGrids as DGG
using DiscreteGlobalGrids: HEALPixSystem, AuthalicSystem, LevelIndex, HEALPixRingIndex,
    DGGSFormatError, CellVector, CellLookup, Cells, levelgrid, ncells, cell_centroid
using DiscreteGlobalGrids.Encodings: hasidscheme, fromscheme, toscheme, preservesorder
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

cube(sys, L, ks, vals; dims=()) =
    DD.DimArray(vals, (Cells(CellLookup(CellVector(sys, L, [LevelIndex(L, k) for k in ks]))),
        dims...); name=:m)

@testset "ring" begin

    @testset "the id map agrees with healpix-geo" begin
        # healpix_geo 0.4.1: `healpix_geo.nested.to_ring(ids, depth)`, 0-based
        snapshot = ((0, [0, 5, 11], [0, 5, 11]),
            (2, [0, 1, 100, 191], [74, 58, 113, 118]),
            (4, [5, 1234, 3071], [1257, 1121, 1624]))
        for (d, ids, rs) in snapshot
            g = levelgrid(HPX, d)
            @test [toscheme(g, :ring, k) for k in ids] == rs
            @test [fromscheme(g, :ring, r) for r in rs] == ids
            @test [fromscheme(g, :ring, UInt64(r)) for r in rs] == ids
        end
        # one less than the system's own 1-based ring index
        g = levelgrid(HPX, 3)
        for p in (0, 17, 767)
            @test toscheme(g, :ring, p) + 1 ==
                  DGG.reindex(HEALPixRingIndex, HPX, LevelIndex(3, p)).index
        end
        @test sort([toscheme(g, :ring, p) for p in 0:ncells(g)-1]) == collect(0:ncells(g)-1)
        @test hasidscheme(g, :ring) && !preservesorder(g, :ring) && preservesorder(g, :zuniq)
        @test !preservesorder(levelgrid(AuthalicSystem(HPX), 3), :ring)
        @test check(thrown(() -> fromscheme(g, :ring, ncells(g)))) === :invalid_cell_id
        @test check(thrown(() -> fromscheme(g, :ring, -1))) === :invalid_cell_id
    end

    ZARR_LOADED = try
        @eval using Zarr
        true
    catch
        false
    end

    if !ZARR_LOADED
        @info "Zarr.jl is unavailable: the ring store round trips are skipped."
    else
        out() = joinpath(mktempdir(), "ring.zarr")

        @testset "a whole level is implicit, in ring order" begin
            L = 3
            g = levelgrid(HPX, L)
            N = ncells(g)
            A = cube(HPX, L, 0:N-1, 10.0 .* (0:N-1))     # value = 10 * nested id
            path = out()
            DGG.dggwrite(path, A; indexing_scheme=:ring)
            z = Zarr.zopen(path)
            @test !haskey(z.arrays, "cell_ids")
            @test !haskey(z.attrs["dggs"], "coordinate")
            @test z.attrs["dggs"]["indexing_scheme"] == "ring"
            @test z.attrs["dggs"]["refinement_level"] == L
            # store index j is ring id j - 1: healpy's map layout
            @test z["m"][:] == [10.0 * fromscheme(g, :ring, j) for j in 0:N-1]
            back = DGG.dggread(path)
            @test collect(DD.lookup(back, Cells)) == collect(DD.lookup(A, Cells))
            @test Array(back[:m]) == Array(A)
            @test back[:m][Cells(DD.At(LevelIndex(L, 77)))] == 770.0
            @test DD.metadata(back)["description"].idscheme === :ring
        end

        @testset "a partial axis is dense, ids ascending in ring order" begin
            L = 4
            g = levelgrid(HPX, L)
            ks = collect(5:3:2000)
            data = [10.0 * k + t for k in ks, t in 1:3]
            A = cube(HPX, L, ks, data; dims=(DD.Ti(1:3),))
            path = out()
            DGG.dggwrite(path, A; indexing_scheme=:ring, chunks=100)
            z = Zarr.zopen(path)
            ids = z["cell_ids"][:]
            @test sort(ids) == ids
            @test sort(ids) == sort([toscheme(g, :ring, k) for k in ks])
            @test all(z["m"][j, t] == 10 * fromscheme(g, :ring, ids[j]) + t
                      for j in eachindex(ids), t in 1:3)
            rows = z["cell_chunk_manifest"][:, :]
            @test rows[:, 1] == [ids[1], ids[100]]
            @test rows[2, end] == ids[end]
            for validate in (:strict, :scan, :lazy)
                back = DGG.dggread(path; validate)
                @test collect(DD.lookup(back, Cells)) == collect(DD.lookup(A, Cells))
                @test Array(back[:m]) == data
            end
            back = DGG.dggread(path)
            @test back[:m][Cells(DD.At(LevelIndex(L, 101))), DD.Ti(DD.At(2))] == 1012.0
            # a lazy ring store rewritten: ring again, then nested
            again = out()
            DGG.dggwrite(again, back; indexing_scheme=:ring)
            @test Zarr.zopen(again)["cell_ids"][:] == ids
            nested = out()
            DGG.dggwrite(nested, DGG.dggread(again))
            @test Zarr.zopen(nested).attrs["dggs"]["indexing_scheme"] == "nested"
            @test Array(DGG.dggread(nested)[:m]) == data
        end

        @testset "an authalic HEALPix grid in ring order for xdggs" begin
            A0 = AuthalicSystem(HPX)
            A = cube(A0, 4, 5:3:2000, Float32.(1:666))
            path = out()
            DGG.dggwrite(path, A; indexing_scheme=:ring, target=:xdggs)
            z = Zarr.zopen(path)
            @test z["cell_ids"].attrs["indexing_scheme"] == "ring"
            @test z["cell_ids"].attrs["level"] == 4
            back = DGG.dggread(path)
            lk = DD.lookup(back, Cells)
            @test DGG.system(lk.axis.grid) isa AuthalicSystem
            @test Array(back[:m]) == Float32.(1:666)
        end

        # A store as healpy / healpix-geo leave it: flat attrs, no manifest.
        function foreign(ids, vals; level=2)
            path = out()
            g = zgroup(path)
            a = zcreate(UInt64, g, "cell_ids", length(ids); chunks=(16,),
                attrs=Dict{String,Any}("_ARRAY_DIMENSIONS" => ["cell_ids"],
                    "grid_name" => "healpix", "indexing_scheme" => "ring", "level" => level))
            a[:] = ids
            v = zcreate(Float64, g, "v", length(ids); chunks=(16,),
                attrs=Dict("_ARRAY_DIMENSIONS" => ["cell_ids"]))
            v[:] = vals
            Zarr.consolidate_metadata(g)
            return path
        end

        @testset "a foreign ring store, unsorted ids included" begin
            g = levelgrid(HPX, 2)
            rs = UInt64[100, 3, 57, 191, 0, 64]
            back = DGG.dggread(foreign(rs, Float64.(rs)))
            lk = DD.lookup(back, Cells)
            nested = sort([fromscheme(g, :ring, r) for r in rs])
            @test collect(lk) == [LevelIndex(2, p) for p in nested]
            @test Array(back[:v]) == Float64[toscheme(g, :ring, p) for p in nested]
        end

        @testset "what a ring store cannot be" begin
            dup = UInt64[3, 7, 3]
            @test check(thrown(() -> DGG.dggread(foreign(dup, [1.0, 2, 3])))) ===
                  :duplicate_cell_id
            @test check(thrown(() -> DGG.dggread(foreign(UInt64[3, 192], [1.0, 2])))) ===
                  :invalid_cell_id
            # an implicit ring axis is the whole level
            path = out()
            g = zgroup(path; attrs=Dict{String,Any}(
                "zarr_conventions" => Any[deepcopy(DGG.ZARR_DGGS_DECLARATION)],
                "dggs" => Dict{String,Any}("name" => "healpix", "refinement_level" => 2,
                    "indexing_scheme" => "ring", "spatial_dimension" => "cell_ids")))
            v = zcreate(Float64, g, "v", 100; chunks=(50,),
                attrs=Dict("_ARRAY_DIMENSIONS" => ["cell_ids"]))
            v[:] = 1:100
            @test check(thrown(() -> DGG.dggread(path))) === :invalid_axis_length

            A = cube(HPX, 3, 1:40, Float32.(1:40))
            @test thrown(() -> DGG.dggwrite(out(), A; indexing_scheme=:ring,
                encoding=:ranges)) isa ArgumentError
            @test check(thrown(() -> DGG.dggwrite(out(), A; indexing_scheme=:ring,
                encoding=:implicit))) === :not_write_eligible
        end
    end
end

end # module DGGSIORingTests
