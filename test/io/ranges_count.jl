# How a ranges store counts its intervals: on the cells that exist, or on the
# base-7 structural line of Z7 ids that keeps a slot for every digit string. The
# two agree except across a pentagon's deleted branch, and this suite pins both
# the agreement and the difference.

module DGGSIORangesCountTests

using Test
import DiscreteGlobalGrids as DGG
using DiscreteGlobalGrids: IGeo7System, HEALPixSystem, Z7Cell,
    CellVector, CellLookup, Cells, DGGSFormatError, levelgrid, descendants, rawid,
    dggread
using DiscreteGlobalGrids.Encodings: structural_count_between, idcount_between,
    idselect, idslot, checkrangescount, idranges, cellaxis, RangesEncoding,
    RANGES_COUNTS
import DimensionalData as DD

const I = DGG.IGeo7
const SYS = IGeo7System()

function thrown(f)
    try
        f()
        return nothing
    catch e
        return e
    end
end

@testset "ranges count" begin

    @testset "structural vs existence count" begin
        for L in (1, 3, 5)
            g = levelgrid(SYS, L)
            lo = idselect(g, 0)
            hi = idselect(g, DGG.ncells(g) - 1)
            # the whole level: every digit string vs the cells that exist
            @test structural_count_between(g, lo, hi) == I.z7_num_slots(L) == 12 * 7^L
            @test idcount_between(g, lo, hi) == 10 * 7^L + 2
            # one row per interval, against the slot difference
            for (a, b) in ((0, 41), (17, 300), (5, DGG.ncells(g) - 1))
                b < DGG.ncells(g) || continue
                x, y = idselect(g, a), idselect(g, b)
                @test structural_count_between(g, x, y) ==
                      Int(I.z7_to_mono(y) - I.z7_to_mono(x)) + 1
            end
            @test structural_count_between(g, hi, lo) == 0
            @test structural_count_between(g, lo, typemax(UInt64)) == 12 * 7^L
        end
        # the walk is the slot line on every level-L string, phantoms included
        g = levelgrid(SYS, 2)
        for m in 0:Int(I.z7_num_slots(2))-1
            z = I.mono_to_z7(m, 2)
            @test structural_count_between(g, idselect(g, 0), z) == m + 1
        end
        phantom = I.mono_to_z7(2, 1)                        # base 0, deleted digit 2
        @test I.z7_is_phantom(phantom)
        @test structural_count_between(levelgrid(SYS, 1), phantom, phantom) == 1
        @test idcount_between(levelgrid(SYS, 1), phantom, phantom) == 0
        # off the pentagon chains both count the same
        g = levelgrid(SYS, 4)
        cells = sort!(collect(descendants(SYS, Z7Cell("0812"), 4)))
        x, y = rawid(first(cells)), rawid(last(cells))
        @test structural_count_between(g, x, y) == idcount_between(g, x, y) == 7^2
        # every Z7 system and HEALPix answer the same arithmetic
        @test structural_count_between(levelgrid(DGG.ISEA7HSystem(), 4), x, y) == 49
        hg = levelgrid(HEALPixSystem(), 2)
        @test structural_count_between(hg, 3, 40) == idcount_between(hg, 3, 40) == 38
    end

    @testset "checkrangescount" begin
        g = levelgrid(SYS, 3)
        every = [DGG.cellindex(g, k) for k in 1:DGG.ncells(g)]
        whole = idranges(g, every; merge=:rank)
        @test size(whole, 1) == 1
        starts, stops = whole[:, 1], whole[:, 2]
        total = idcount_between(g, starts[1], stops[1])
        @test total == 3432
        # existence: the plain length check
        @test checkrangescount(g, starts, stops, total, 3432, :existence) === nothing
        @test checkrangescount(g, starts, stops, total, 3432, nothing) === nothing
        e = thrown(() -> checkrangescount(g, starts, stops, total, 3000, :existence))
        @test e isa DGGSFormatError && e.check === :count_mismatch
        # structural with phantom slots inside: an axis of cells alone cannot
        # skip them (dggread can, through a data view; see below), said so
        e = thrown(() -> checkrangescount(g, starts, stops, total, 4116, :structural))
        @test e isa DGGSFormatError && e.check === :structural_phantom_slots
        @test e.observed == 3432
        # undeclared, and the length is the structural count: the same cause
        e = thrown(() -> checkrangescount(g, starts, stops, total, 4116, nothing))
        @test e isa DGGSFormatError && e.check === :structural_phantom_slots
        # undeclared, and neither count: a plain mismatch
        e = thrown(() -> checkrangescount(g, starts, stops, total, 4000, nothing))
        @test e isa DGGSFormatError && e.check === :count_mismatch
        # :mono and :step rows never cross a phantom, so structural reads them
        for merge in (:mono, :step)
            r = idranges(g, every; merge)
            @test checkrangescount(g, r[:, 1], r[:, 2], 3432, 3432, :structural) === nothing
            @test sum(structural_count_between(g, r[i, 1], r[i, 2])
                      for i in axes(r, 1)) == 3432
            @test length(cellaxis(RangesEncoding(), g, r; declared_length=3432,
                ranges_count=:structural)) == 3432
        end
        @test_throws ArgumentError checkrangescount(g, starts, stops, total, 3432, :slots)
        # the axis constructor runs the same check
        e = thrown(() -> cellaxis(RangesEncoding(), g, whole; declared_length=4116,
            ranges_count=:structural))
        @test e isa DGGSFormatError && e.check === :structural_phantom_slots
        @test RANGES_COUNTS == (:existence, :structural)
    end

    ZARR_LOADED = try
        @eval using Zarr
        true
    catch
        false
    end

    if !ZARR_LOADED
        @info "Zarr.jl is unavailable: the ranges_count round trips are skipped."
    else
        @testset "ranges_count is declared on write and read back" begin
            L = 3
            cells = sort!(reduce(vcat, [collect(descendants(SYS, Z7Cell(c), L))
                                        for c in ("0812", "0911", "1004")]))
            stack = DD.DimStack((elevation=Float32.(1:length(cells)),),
                (Cells(CellLookup(CellVector(SYS, L, cells))),))
            for (merge, count) in ((:mono, "structural"), (:step, "structural"),
                (:rank, "existence"))
                path = joinpath(mktempdir(), "rc_$merge.zarr")
                DGG.dggwrite(path, stack; encoding=:ranges, merge)
                z = Zarr.zopen(path)
                @test z.attrs["dggs"]["ranges_count"] == count
                back = dggread(path)
                @test DD.metadata(back)["description"].ranges_count === Symbol(count)
                @test collect(DD.lookup(back, DD.dims(back)[1])) == cells
            end
            # a dense store says nothing about ranges
            path = joinpath(mktempdir(), "rc_dense.zarr")
            DGG.dggwrite(path, stack; encoding=:dense)
            @test !haskey(Zarr.zopen(path).attrs["dggs"], "ranges_count")
        end

        # The layout of the gridlook demo stores and the Python IGEO7 tools: the
        # whole level as one interval, a value per structural slot, NaN at the
        # pentagon phantoms, `ranges_count` beside the `dggs` object.
        function phantomstore(L; inner=nothing, outer=nothing, n=nothing)
            g = levelgrid(SYS, L)
            lo, hi = idselect(g, 0), idselect(g, DGG.ncells(g) - 1)
            slots = structural_count_between(g, lo, hi)
            real = Set(idslot(g, rawid(DGG.cellindex(g, k))) for k in 1:DGG.ncells(g))
            vals = Float32[m in real ? Float32(m) : NaN32 for m in 0:slots-1]
            n === nothing || (vals = vals[1:n])
            path = joinpath(mktempdir(), "phantom.zarr")
            dggs = Dict{String,Any}("name" => "igeo7", "refinement_level" => L,
                "spatial_dimension" => "cell_ids", "coordinate" => "cell_id_ranges",
                "compression" => "ranges")
            inner === nothing || (dggs["ranges_count"] = inner)
            attrs = Dict{String,Any}("dggs" => dggs,
                "zarr_conventions" => Any[deepcopy(DGG.ZARR_DGGS_DECLARATION)])
            outer === nothing || (attrs["ranges_count"] = outer)
            z = Zarr.zgroup(path; attrs)
            r = Zarr.zcreate(UInt64, z, "cell_id_ranges", 2, 1; chunks=(2, 1),
                attrs=Dict("_ARRAY_DIMENSIONS" => ["ranges", "bounds"]))
            r[:, :] = reshape([lo, hi], 2, 1)
            v = Zarr.zcreate(Float32, z, "noise", length(vals); chunks=(100,),
                fill_value=NaN32, attrs=Dict("_ARRAY_DIMENSIONS" => ["cell_ids"]))
            v[:] = vals
            Zarr.consolidate_metadata(z)
            return path, g, slots
        end

        @testset "a structural store with phantom slots reads as its cells" begin
            for (inner, outer) in ((nothing, "structural"), ("structural", nothing),
                ("structural", "structural"), (nothing, nothing))
                path, g, slots = phantomstore(3; inner, outer)
                @test slots == 12 * 7^3
                back = dggread(path)
                lk = DD.lookup(back, Cells)
                @test length(lk) == DGG.ncells(g) == 3432
                @test collect(lk) == [DGG.cellindex(g, k) for k in 1:3432]
                # each cell's value is the one at its own structural slot
                vals = Array(back[:noise])
                @test vals == Float32[idslot(g, rawid(c)) for c in lk]
                @test !any(isnan, vals)
                c = DGG.cellindex(g, 2000)
                @test back[:noise][Cells(DD.At(c))] == Float32(idslot(g, rawid(c)))
                @test DD.metadata(back)["description"].ranges_count ===
                      (inner === nothing && outer === nothing ? nothing : :structural)
            end
        end

        @testset "the classic Z7 monotonic layout is written and read back" begin
            g = levelgrid(SYS, 3)
            N = DGG.ncells(g)
            cells = [DGG.cellindex(g, k) for k in 1:N]
            cv = CellVector(SYS, 3, cells)
            slot(c) = Float32(idslot(g, rawid(c)))
            noise = DD.DimArray(slot.(cells), (Cells(CellLookup(cv)),); name=:noise)
            b = DD.DimArray([Float64(k + 1000t) for k in 1:N, t in 1:2],
                (Cells(CellLookup(cv)), DD.Ti(1:2)); name=:b)
            path = joinpath(mktempdir(), "classic.zarr")
            DGG.dggwrite(path, DD.DimStack((noise=noise, b=b)); encoding=:ranges,
                merge=:rank, ranges_count=:structural, chunks=500)
            z = Zarr.zopen(path)
            # one row, a slot per digit string, NaN at the 684 phantoms
            @test size(z["cell_id_ranges"]) == (2, 1)
            @test z.attrs["dggs"]["ranges_count"] == "structural"
            raw = z["noise"][:]
            @test length(raw) == 12 * 7^3 == 4116
            @test count(isnan, raw) == 4116 - N
            @test all(isnan(raw[m+1]) || raw[m+1] == m for m in 0:4115)
            @test size(z["b"]) == (4116, 2)
            # chunks over slots are no runs of cells, so no manifest
            @test !haskey(z.arrays, "cell_chunk_manifest")
            back = dggread(path)
            @test collect(DD.lookup(back, Cells)) == cells
            @test Array(back[:noise]) == slot.(cells)
            @test Array(back[:b]) == Array(b)
            # the same layout as the store the phantom-store helper builds
            ref, _, _ = phantomstore(3; outer="structural")
            @test isequal(raw, Zarr.zopen(ref)["noise"][:])
            @test z["cell_id_ranges"][:, :] == Zarr.zopen(ref)["cell_id_ranges"][:, :]
        end

        @testset "ranges_count on write: defaults, combinations, refusals" begin
            g = levelgrid(SYS, 3)
            cells = [DGG.cellindex(g, k) for k in 1:DGG.ncells(g)]
            A = DD.DimArray(Float32.(1:length(cells)),
                (Cells(CellLookup(CellVector(SYS, 3, cells))),); name=:v)
            out() = joinpath(mktempdir(), "w.zarr")
            for (kw, count, len) in (((;), "structural", 3432),
                ((merge=:rank,), "existence", 3432),
                ((merge=:mono, ranges_count=:existence), "existence", 3432),
                ((merge=:mono, ranges_count=:structural), "structural", 3432),
                ((merge=:rank, ranges_count=:structural), "structural", 4116))
                p = out()
                DGG.dggwrite(p, A; encoding=:ranges, kw...)
                z = Zarr.zopen(p)
                @test z.attrs["dggs"]["ranges_count"] == count
                @test length(z["v"]) == len
                @test Array(dggread(p)[:v]) == Float32.(1:length(cells))
            end
            # an integer layer has no fill for a phantom slot
            Ai = DD.DimArray(collect(1:length(cells)),
                (Cells(CellLookup(CellVector(SYS, 3, cells))),); name=:i)
            @test thrown(() -> DGG.dggwrite(out(), Ai; merge=:rank,
                ranges_count=:structural)) isa ArgumentError
            # ... which is fine where no row spans a phantom
            regional = sort!(collect(descendants(SYS, Z7Cell("0812"), 3)))
            Ar = DD.DimArray(collect(1:length(regional)),
                (Cells(CellLookup(CellVector(SYS, 3, regional))),); name=:i)
            p = out()
            DGG.dggwrite(p, Ar; merge=:rank, ranges_count=:structural)
            @test haskey(Zarr.zopen(p).arrays, "cell_chunk_manifest")
            @test Array(dggread(p)[:i]) == 1:length(regional)
            # only an igeo7 ranges coordinate has two counts
            @test thrown(() -> DGG.dggwrite(out(), A; encoding=:dense,
                ranges_count=:structural)) isa ArgumentError
            @test thrown(() -> DGG.dggwrite(out(), A; ranges_count=:slots)) isa ArgumentError
            hg = levelgrid(HEALPixSystem(), 2)
            H = DD.DimArray(Float32.(1:10), (Cells(CellLookup(CellVector(HEALPixSystem(), 2,
                [DGG.cellindex(hg, k) for k in 1:10]))),); name=:h)
            @test thrown(() -> DGG.dggwrite(out(), H; ranges_count=:existence)) isa ArgumentError
        end

        @testset "a phantom store that says otherwise is refused" begin
            # declared existence, length structural
            path, _, _ = phantomstore(2; outer="existence")
            e = thrown(() -> dggread(path))
            @test e isa DGGSFormatError && e.check === :count_mismatch
            # the two places disagree
            path, _, _ = phantomstore(2; inner="structural", outer="existence")
            e = thrown(() -> dggread(path))
            @test e isa DGGSFormatError && e.check === :ranges_count_disagreement
            # a length that is neither count
            path, _, _ = phantomstore(2; n=500)
            e = thrown(() -> dggread(path))
            @test e isa DGGSFormatError && e.check in (:count_mismatch,
                :dimension_length_disagreement)
        end

        @testset "an unknown ranges_count is refused" begin
            cells = sort!(collect(descendants(SYS, Z7Cell("0812"), 3)))
            stack = DD.DimStack((elevation=Float32.(1:length(cells)),),
                (Cells(CellLookup(CellVector(SYS, 3, cells))),))
            path = joinpath(mktempdir(), "rc_bad.zarr")
            DGG.dggwrite(path, stack; encoding=:ranges)
            f = joinpath(path, ".zattrs")
            s = read(f, String)
            t = replace(s, r"(\"ranges_count\":\s*)\"structural\"" => s"\g<1>\"slots\"")
            @test t != s
            write(f, t)
            e = thrown(() -> dggread(path))
            @test e isa DGGSFormatError && e.check === :unknown_ranges_count
        end
    end
end

end # module DGGSIORangesCountTests
