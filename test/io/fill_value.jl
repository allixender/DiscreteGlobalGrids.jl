# A layer's no-data value is its Zarr `fill_value`: NaN for a float layer, and
# for a class or mask layer whatever `fill_value` or its `_FillValue` metadata
# names. `missing` is written as it and a fill that is not NaN reads back as
# `missing`, as xarray masks it; the phantom slots of the classic Z7 layout hold
# it too, so integer layers can take that layout.

module DGGSIOFillValueTests

using Test
import DiscreteGlobalGrids as DGG
using DiscreteGlobalGrids: IGeo7System, HEALPixSystem, LevelIndex, CellVector, CellLookup,
    Cells, levelgrid, cellindex, ncells
import DimensionalData as DD

thrown(f) = try
    f()
    nothing
catch e
    e
end

ZARR_LOADED = try
    @eval using Zarr
    true
catch
    false
end

@testset "fill_value" begin
    if !ZARR_LOADED
        @info "Zarr.jl is unavailable: the fill value round trips are skipped."
    else
        SYS = IGeo7System()
        g = levelgrid(SYS, 3)
        cells = [cellindex(g, k) for k in 1:ncells(g)]
        N = length(cells)
        C() = Cells(CellLookup(CellVector(SYS, 3, cells)))
        out() = joinpath(mktempdir(), "s.zarr")
        zfill(p, k) = Zarr.zopen(p).arrays[k].metadata.fill_value

        classes = UInt8[1 + k % 12 for k in 1:N]
        holes = Union{Missing,UInt8}[isodd(k) ? missing : classes[k] for k in 1:N]
        legend = Dict{String,Any}("flag_values" => collect(UInt8, 1:12),
            "flag_meanings" => join(("c$k" for k in 1:12), " "))

        @testset "an integer layer declares no fill unless asked" begin
            p = out()
            DGG.dggwrite(p, DD.DimArray(classes, (C(),); name=:lc, metadata=legend))
            @test zfill(p, "lc") === nothing
            back = DGG.dggread(p)
            @test eltype(back[:lc]) === UInt8 && collect(back[:lc]) == classes
            @test !haskey(DD.metadata(back[:lc]), "_FillValue")
            @test DD.metadata(back[:lc])["flag_meanings"] == legend["flag_meanings"]
        end

        @testset "_FillValue metadata becomes the array's fill_value" begin
            md = merge(legend, Dict{String,Any}("_FillValue" => 0x00))
            p = out()
            DGG.dggwrite(p, DD.DimArray(classes, (C(),); name=:lc, metadata=md))
            @test zfill(p, "lc") === 0x00
            @test !haskey(Zarr.zopen(p).arrays["lc"].attrs, "_FillValue")
            back = DGG.dggread(p)
            @test eltype(back[:lc]) === Union{Missing,UInt8}
            @test isequal(collect(back[:lc]), classes)   # no cell holds the fill
            @test DD.metadata(back[:lc])["_FillValue"] === 0x00
        end

        @testset "missing is written as the fill and read back as missing" begin
            A = DD.DimArray(holes, (C(),); name=:soil)
            for fv in (255, Dict("soil" => 255), Dict(:soil => 0xff), (soil=255,))
                p = out()
                DGG.dggwrite(p, A; fill_value=fv)
                @test zfill(p, "soil") === 0xff
                @test count(==(0xff), Zarr.zopen(p).arrays["soil"][:]) == N ÷ 2
                @test isequal(collect(DGG.dggread(p)[:soil]), holes)
            end
            # A float layer writes `missing` as NaN, which reads as NaN.
            F = DD.DimArray(Union{Missing,Float32}[isodd(k) ? missing : 1f0 for k in 1:N],
                (C(),); name=:f)
            p = out()
            DGG.dggwrite(p, F)
            @test isnan(zfill(p, "f"))
            back = DGG.dggread(p)[:f]
            @test eltype(back) === Float32 && count(isnan, collect(back)) == N ÷ 2
        end

        @testset "a float layer with a fill that is not NaN" begin
            v = Float32[isodd(k) ? -9999 : k for k in 1:N]
            p = out()
            DGG.dggwrite(p, DD.DimArray(v, (C(),); name=:t); fill_value=-9999)
            @test zfill(p, "t") === -9999f0
            back = collect(DGG.dggread(p)[:t])
            @test count(ismissing, back) == N ÷ 2 && back[2] == 2f0
        end

        @testset "Bool masks" begin
            m = [isodd(k) for k in 1:N]
            p = out()
            DGG.dggwrite(p, DD.DimArray(m, (C(),); name=:mask))
            @test Zarr.zopen(p).arrays["mask"].metadata.dtype == "|b1"
            @test zfill(p, "mask") === nothing
            back = DGG.dggread(p)[:mask]
            @test eltype(back) === Bool && collect(back) == m
        end

        @testset "a time dimension keeps its missing values" begin
            v = Union{Missing,Int16}[(k + t) % 5 == 0 ? missing : Int16(k + t)
                                     for k in 1:N, t in 1:3]
            p = out()
            DGG.dggwrite(p, DD.DimArray(v, (C(), DD.Ti(1:3)); name=:v); fill_value=-1)
            @test zfill(p, "v") === Int16(-1)
            @test isequal(collect(DGG.dggread(p)[:v]), v)
        end

        @testset "classic Z7 layout: integer layers fill the phantom slots" begin
            st = DD.DimStack((soil=DD.DimArray(holes, (C(),)),
                lc=DD.DimArray(classes, (C(),); metadata=Dict("_FillValue" => 0)),
                f=DD.DimArray(Float32.(1:N), (C(),))))
            p = out()
            DGG.dggwrite(p, st; encoding=:ranges, merge=:rank, ranges_count=:structural,
                fill_value=Dict("soil" => 255))
            z = Zarr.zopen(p)
            nphantom = 12 * 7^3 - N
            @test size(z.arrays["soil"]) == (12 * 7^3,)
            @test count(==(0xff), z.arrays["soil"][:]) == N ÷ 2 + nphantom
            @test count(==(0x00), z.arrays["lc"][:]) == nphantom
            @test count(isnan, z.arrays["f"][:]) == nphantom
            back = DGG.dggread(p)
            @test isequal(collect(back[:soil]), holes)
            @test isequal(collect(back[:lc]), classes)
            @test collect(back[:f]) == Float32.(1:N)

            # A read stack carries its fills, so writing it again keeps them.
            p2 = out()
            DGG.dggwrite(p2, back; encoding=:ranges, merge=:rank, ranges_count=:structural)
            z2 = Zarr.zopen(p2)
            @test z2.arrays["soil"].metadata.fill_value === 0xff
            @test z2.arrays["lc"].metadata.fill_value === 0x00
            for k in ("soil", "lc")
                @test z2.arrays[k][:] == z.arrays[k][:]
            end
        end

        @testset "refusals" begin
            A = DD.DimArray(classes, (C(),); name=:lc)
            H = DD.DimArray(holes, (C(),); name=:soil)
            msg(e) = sprint(showerror, e)
            e = thrown(() -> DGG.dggwrite(out(), H))
            @test e isa ArgumentError && occursin("holds `missing`", msg(e))
            e = thrown(() -> DGG.dggwrite(out(), A; encoding=:ranges, merge=:rank,
                ranges_count=:structural))
            @test e isa ArgumentError && occursin("declare none", msg(e))
            e = thrown(() -> DGG.dggwrite(out(), DD.DimArray(trues(N), (C(),); name=:m);
                encoding=:ranges, merge=:rank, ranges_count=:structural))
            @test e isa ArgumentError && occursin("Bool mask", msg(e))
            @test thrown(() -> DGG.dggwrite(out(), A; fill_value=300)) isa ArgumentError
            @test thrown(() -> DGG.dggwrite(out(), A; fill_value=NaN)) isa ArgumentError
            @test thrown(() -> DGG.dggwrite(out(), A; fill_value="x")) isa ArgumentError
        end

        @testset "ring order carries missing values through the permutation" begin
            HPX = HEALPixSystem()
            hcells = [LevelIndex(2, k) for k in 1:ncells(levelgrid(HPX, 2))]
            v = Union{Missing,UInt8}[k % 3 == 0 ? missing : UInt8(k % 200) for k in 1:length(hcells)]
            A = DD.DimArray(v, (Cells(CellLookup(CellVector(HPX, 2, hcells))),); name=:c)
            p = out()
            DGG.dggwrite(p, A; indexing_scheme=:ring, fill_value=255)
            @test isequal(collect(DGG.dggread(p)[:c]), v)
        end
    end
end

end # module DGGSIOFillValueTests
