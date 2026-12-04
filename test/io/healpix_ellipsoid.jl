# The reference body of a HEALPix store, as `zarr-conventions/dggs`, xdggs and
# healpix-geo declare it: no ellipsoid, or a sphere, is the sphere; an ellipsoid
# puts the cells at geodetic latitude on it (`AuthalicSystem`). IGEO7 is
# geodetic on WGS84 by definition and does not follow the declaration.

module DGGSIOHealpixEllipsoidTests

using Test
import DiscreteGlobalGrids as DGG
using DiscreteGlobalGrids: HEALPixSystem, IGeo7System, AuthalicSystem, Ellipsoid,
    StoreDescription, StoreSnapshot, ArrayEntry, DGGSFormatError, describe_store,
    describedsystem, ellipsoid_transform, transform_ellipsoid, KNOWN_ELLIPSOIDS,
    CellVector, CellLookup, Cells, levelgrid, cellindex, cell_centroid
import DimensionalData as DD

const HPX = HEALPixSystem()
const WGS84 = DGG.Helpers.WGS84_AUTHALIC

d(pairs...) = Dict{String,Any}(pairs...)

function thrown(f)
    try
        f()
        return nothing
    catch e
        return e
    end
end

hpxdesc(ell) = StoreDescription(gridname="healpix", system=HPX, idscheme=:nested,
    level=3, ellipsoid=ell)

e2(sys) = sys.transform.eccentricity_squared

@testset "healpix ellipsoid" begin

    @testset "no ellipsoid, or a sphere, is the sphere" begin
        for ell in (nothing, DGG.DEFAULT_ELLIPSOID, Ellipsoid(radius=1.0),
            Ellipsoid(name="sphere"), Ellipsoid(name=" Sphere "),
            Ellipsoid(name="flat", semi_major_axis=6.4e6, inverse_flattening=0.0),
            Ellipsoid(name="round", semi_major_axis=6.4e6, semi_minor_axis=6.4e6))
            @test describedsystem(hpxdesc(ell)) === HPX
        end
    end

    @testset "an ellipsoid is the authalic frame on its own axes" begin
        full = describedsystem(hpxdesc(KNOWN_ELLIPSOIDS["wgs84"]))
        @test full isa AuthalicSystem && parent(full) === HPX
        @test e2(full) == WGS84.eccentricity_squared
        # healpix-geo / xdggs bare name, any case
        for name in ("WGS84", "wgs84")
            @test e2(describedsystem(hpxdesc(Ellipsoid(name=name)))) ==
                  WGS84.eccentricity_squared
        end
        # semi-minor spelling of the same body
        b = 6378137.0 * (1 - 1 / 298.257223563)
        minor = describedsystem(hpxdesc(Ellipsoid(name="WGS 84",
            semi_major_axis=6378137.0, semi_minor_axis=b)))
        @test isapprox(e2(minor), WGS84.eccentricity_squared; rtol=1e-12)
        # the numbers decide, not the name
        grs = describedsystem(hpxdesc(Ellipsoid(name="WGS84",
            semi_major_axis=6378137.0, inverse_flattening=298.257222101)))
        @test e2(grs) != WGS84.eccentricity_squared
        @test e2(grs) == e2(describedsystem(hpxdesc(Ellipsoid(name="GRS80"))))
    end

    @testset "a declaration that names no body is refused" begin
        e = thrown(() -> describedsystem(hpxdesc(Ellipsoid(name="Bessel 1841"))))
        @test e isa DGGSFormatError && e.check === :unknown_ellipsoid
        for ell in (Ellipsoid(name="x", semi_major_axis=6.4e6),
            Ellipsoid(name="x", inverse_flattening=300.0),
            Ellipsoid(name="x", semi_major_axis=6.4e6, inverse_flattening=300.0,
                semi_minor_axis=6.38e6))
            e = thrown(() -> describedsystem(hpxdesc(ell)))
            @test e isa DGGSFormatError && e.check === :incomplete_ellipsoid
        end
    end

    @testset "IGEO7 and a caller's system do not follow the declaration" begin
        igeo = StoreDescription(gridname="igeo7", system=IGeo7System(), level=3,
            ellipsoid=DGG.DEFAULT_ELLIPSOID)
        @test describedsystem(igeo) === IGeo7System()
        mine = AuthalicSystem(HPX)
        @test describedsystem(hpxdesc(nothing), mine) === mine
    end

    @testset "the written ellipsoid is the transform's" begin
        @test transform_ellipsoid(WGS84) == KNOWN_ELLIPSOIDS["wgs84"]
        t = DGG.Helpers.AuthalicTransform(; semimajor_axis=6.4e6, inverse_flattening=250.0)
        e = transform_ellipsoid(t)
        @test e.name == "custom" && e.semi_major_axis == 6.4e6
        @test isapprox(e.inverse_flattening, 250.0; rtol=1e-9)
        @test isapprox(ellipsoid_transform(e).eccentricity_squared,
            t.eccentricity_squared; rtol=1e-12)
        @test DGG.gridparameters(AuthalicSystem(HPX)).ellipsoid == KNOWN_ELLIPSOIDS["wgs84"]
    end

    @testset "a healpix-geo store reads in the frame it declares" begin
        # xdggs flat attrs on the coordinate, as healpix-geo writes them
        coord(ell) = ArrayEntry(name="cell_ids", attrs=d("_ARRAY_DIMENSIONS" => Any["cell_ids"],
                "grid_name" => "healpix", "level" => 3, "indexing_scheme" => "nested",
                (ell === nothing ? () : ("ellipsoid" => ell,))...),
            shape=(10,), eltype=Int64, dims=["cell_ids"])
        snap(ell) = StoreSnapshot(identifier="mem://hpx", attrs=d(), arrays=[coord(ell)])
        for (ell, frame) in (("WGS84", :authalic), (d("name" => "WGS84",
                "semimajor_axis" => 6378137.0, "inverse_flattening" => 298.257223563), :authalic),
            (d("name" => "sphere", "radius" => 6370997.0), :sphere), (nothing, :sphere))
            sys = describedsystem(describe_store(snap(ell)))
            @test frame === :sphere ? sys === HPX :
                  (sys isa AuthalicSystem && e2(sys) == WGS84.eccentricity_squared)
        end
    end

    ZARR_LOADED = try
        @eval using Zarr
        true
    catch
        false
    end

    if !ZARR_LOADED
        @info "Zarr.jl is unavailable: the HEALPix ellipsoid round trips are skipped."
    else
        @testset "authalic HEALPix is written as healpix with its ellipsoid" begin
            A = AuthalicSystem(HPX)
            g = levelgrid(A, 3)
            cells = [cellindex(g, k) for k in 5:3:200]
            stack = DD.DimStack((v=Float32.(1:length(cells)),),
                (Cells(CellLookup(CellVector(A, 3, cells))),))
            for encoding in (:ranges, :dense)
                path = joinpath(mktempdir(), "hpx_$encoding.zarr")
                DGG.dggwrite(path, stack; encoding)
                z = Zarr.zopen(path)
                @test z.attrs["dggs"]["name"] == "healpix"
                @test z.attrs["dggs"]["ellipsoid"]["semi_major_axis"] == 6378137.0
                @test z.attrs["dggs"]["ellipsoid"]["inverse_flattening"] == 298.257223563
                encoding === :dense &&
                    @test z["cell_ids"].attrs["ellipsoid"]["semimajor_axis"] == 6378137.0
                back = DGG.dggread(path)
                lk = DD.lookup(back, DD.dims(back)[1])
                rg = lk.axis.grid
                @test DGG.system(rg) isa AuthalicSystem
                @test e2(DGG.system(rg)) == WGS84.eccentricity_squared
                @test collect(lk) == cells
                @test isempty(DD.metadata(back)["parameter_notes"])
                # geometry is the geodetic one, not the sphere's
                c = cells[10]
                @test cell_centroid(rg, c) == cell_centroid(g, c)
                @test cell_centroid(rg, c) != cell_centroid(levelgrid(HPX, 3), c)
            end
        end

        @testset "spherical HEALPix declares no ellipsoid and reads as itself" begin
            g = levelgrid(HPX, 3)
            cells = [cellindex(g, k) for k in 1:50]
            stack = DD.DimStack((v=Float32.(1:50),),
                (Cells(CellLookup(CellVector(HPX, 3, cells))),))
            path = joinpath(mktempdir(), "hpx_sphere.zarr")
            DGG.dggwrite(path, stack)
            @test !haskey(Zarr.zopen(path).attrs["dggs"], "ellipsoid")
            back = DGG.dggread(path)
            @test DGG.system(DD.lookup(back, DD.dims(back)[1]).axis.grid) === HPX
        end

        @testset "an authalic system with a fixed-frame name is refused on write" begin
            A = AuthalicSystem(DGG.ISEA7HSystem())
            g = levelgrid(A, 2)
            cells = [cellindex(g, k) for k in 1:20]
            stack = DD.DimStack((v=Float32.(1:20),),
                (Cells(CellLookup(CellVector(A, 2, cells))),))
            e = thrown(() -> DGG.dggwrite(joinpath(mktempdir(), "x.zarr"), stack))
            @test e isa DGGSFormatError && e.check === :unknown_grid_name
        end
    end
end

end # module DGGSIOHealpixEllipsoidTests
