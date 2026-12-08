# `dggread`: open a store, describe it, build its cell axis, and hand back a
# DimensionalData cube over the arrays that share it.
#
# The pipeline is
#
#   open -> snapshot -> describe_store -> cellaxis -> DimStack
#
# and every step but the first two lives in `src/io/`: this file supplies the
# store access and nothing format-semantic. Errors from those layers cross the
# API boundary through `with_store_context`, which fills in the store
# identifier and the conventions that fired without changing the error.

import DimensionalData as DD
using DimensionalData: Lookups

using DiscreteGlobalGrids: StoreDescription, DGGSFormatError, Cells,
    ChunkManifest, ChunkedCellLookup, with_store_context, arrays_on, getarray, ncells
using DiscreteGlobalGrids.Encodings: CellEncoding, DenseEncoding, RangesEncoding,
    ImplicitEncoding, cellaxis, encodingname, idtype, hasidscheme, fromscheme,
    toscheme, SchemeIds, zuniq_level, preservesorder, idcount_between,
    structural_count_between, idslot, slotpositions

"""
    LAZY_SAMPLES

How many ids per chunk `validate = :lazy` checks for existence. Both ends of
the chunk — the ids the manifest publishes — plus an even interior spread. A
phantom between two samples survives, which is what the opt-out buys.
"""
const LAZY_SAMPLES = 8

"What `dggread` will open: an already-open group, a store, or a path or URL."
const StoreLike = Union{Zarr.ZGroup,Zarr.AbstractStore,AbstractString}

# The persisted chunk manifest's TRUST contract, spelled once for both halves of
# the extension: the write half imports these to stamp what this half reads.
# The array's own name and dimensions are the write half's business — a manifest
# is found by the marker it carries, not by what it is called.

"""
    MANIFEST_MARKER

The attribute a chunk-manifest sidecar carries. Its `writer`, `format` and
`validated` fields say whose manifest it is and how far it was checked when it
was written; its `grid` and `level` fields say what it was checked AGAINST, since
the same ids are a clean axis at one level and nothing but phantoms at another;
its `spatial_dimension`, `chunk_length` and `length` fields say which chunk grid
of which axis it describes. All eight have to agree with the store in hand before
`persistedmanifest` hands one over.
"""
const MANIFEST_MARKER = "dggs_chunk_manifest"

"The only `writer` this reader builds an axis from without scanning it."
const MANIFEST_WRITER = "DiscreteGlobalGrids.jl"

"The sidecar layout version this reader understands."
const MANIFEST_FORMAT = 1

"The `validated` level that attests every id was checked when it was written."
const MANIFEST_VALIDATED = "strict"

# ===========================================================================
# The API surface
# ===========================================================================

"""
    dggread(store; vars = All(), lazy = true, validate = :strict,
            conventions = CONVENTION_REGISTRY, description = nothing,
            ancestors = nothing) -> DimStack
    dggread(store, var::Symbol; kwargs...) -> DimArray

Zarr implementation of [`dggread`](@ref DiscreteGlobalGrids.dggread). The generic function documents the
common read contract. `s3://` additionally requires `using AWSS3`.

For ancestor-subzone stores, `ancestors` selects ancestor cells or column indices.
The default includes the full level, including unwritten columns that read as fill.
The result still has a `Cells` dimension; its data use the subzone layout lazily.
Its metadata contain `"layout"` instead of ordinary encoding/convention/description
entries. Other dimensions use stored coordinates when available.

See [Workflow execution details](@ref) for validation, manifest trust, and the
metadata keys retained for a rewrite.
"""
function DiscreteGlobalGrids.dggread(store::StoreLike; vars=DD.All(), lazy::Bool=true,
    validate::Symbol=:strict, conventions=DiscreteGlobalGrids.CONVENTION_REGISTRY,
    description::Union{StoreDescription,Nothing}=nothing, ancestors=nothing)
    samples = validation_samples(validate)
    group, identifier = opengroup(store)
    return with_store_context(identifier) do
        snap = snapshot(group; identifier)
        # The two-dimensional layout is recognized before the conventions are
        # asked, and by its own attribute rather than by one of theirs: its data
        # arrays share no cell dimension, so there is nothing for a convention to
        # describe and no `StoreDescription` that could describe it.
        if DiscreteGlobalGrids.issubzonestore(snap.attrs)
            description === nothing || throw(ArgumentError(
                "`description` asserts a one-dimensional cell axis; this store is " *
                "the ancestor-subzone layout, whose shape is in its own attributes."))
            return DGGSZarrSubzones.assemble(group, snap, identifier, vars, lazy, ancestors)
        end
        ancestors === nothing || throw(ArgumentError(
            "`ancestors` selects the columns of an ancestor-subzone store, and " *
            "this store is not one."))
        desc, names = describe(snap, conventions, description)
        with_store_context(identifier; conventions=names) do
            assemble(group, snap, desc, names, vars, lazy, validate, samples)
        end
    end
end

function DiscreteGlobalGrids.dggread(store::StoreLike, var::Symbol; kwargs...)
    haskey(kwargs, :vars) && throw(ArgumentError(
        "`dggread(store, var)` reads the one variable named; `vars` is the " *
        "DimStack method's keyword."))
    return DiscreteGlobalGrids.dggread(store; vars=(var,), kwargs...)[var]
end

"""
    validation_samples(validate) -> Union{Int,Nothing}

How many ids per chunk the scan checks for existence under `validate`, and
`nothing` for all of them. `:scan` differs from `:strict` only in what it does
to a store this reader would otherwise trust (`storedaxis`); once the
scan is running, the two ask it for exactly the same work.
"""
function validation_samples(validate::Symbol)
    (validate === :strict || validate === :scan) && return nothing
    validate === :lazy && return LAZY_SAMPLES
    throw(ArgumentError(
        "`validate` is `:strict` (every id checked, and a chunk manifest this " *
        "package wrote taken on its word), `:scan` (the same checks, on every " *
        "store, sidecar or not) or `:lazy` (sampled), not $(repr(validate))"))
end

# ===========================================================================
# Opening
# ===========================================================================

"""
    normalize_store_url(url) -> String

`gs://BUCKET/PATH` as `https://storage.googleapis.com/BUCKET/PATH`, and every
other string unchanged.

Both forms reach the same anonymous Google Cloud Storage endpoint, so this is
a spelling, not a capability: a bucket that is not public-read is unreadable
either way, and needs credentials that this package does not carry.
"""
function normalize_store_url(url::AbstractString)
    startswith(url, "gs://") || return String(url)
    return string(GCS_BASE, lstrip(SubString(url, 6), '/'))
end

"""
    opengroup(store) -> (ZGroup, identifier)

The group `store` names, and the URL or path to report it by.
"""
opengroup(g::Zarr.ZGroup) = (g, storeidentifier(g))

function opengroup(s::Zarr.AbstractStore)
    g = Zarr.zopen(s, "r")
    return requiregroup(g, storeurl(s))
end

function opengroup(url::AbstractString)
    u = normalize_store_url(url)
    startswith(u, "s3://") && !s3_supported() && throw(DGGSFormatError(
        check=:unsupported_store_scheme, store=u, declared="s3://",
        detail="Zarr.jl reads s3:// through its own AWSS3 extension: run " *
               "`using AWSS3` first, or open the store by its https:// URL."))
    # Zarr's own error says what is wrong with a path or a host; a store that
    # does not open is not a DGGS format failure and is not reported as one.
    return requiregroup(Zarr.zopen(u, "r"), u)
end

requiregroup(g::Zarr.ZGroup, identifier) = (g, String(identifier))

requiregroup(x, identifier) = throw(DGGSFormatError(check=:not_a_group,
    store=String(identifier), observed=string(nameof(typeof(x))),
    detail="a DGGS store is a GROUP of arrays sharing one cell dimension; " *
           "this path names a single array."))

s3_supported() = Base.get_extension(Zarr, :ZarrAWSS3Ext) !== nothing

# ===========================================================================
# Description
# ===========================================================================

# Detection runs twice: once for the names the errors and the provenance
# report, once inside `describe_store`, which reconciles but does not say who
# spoke. Both passes only read attribute dictionaries.
function describe(snap, conventions, ::Nothing)
    names = String[DiscreteGlobalGrids.conventionname(det.convention)
                   for det in DiscreteGlobalGrids.detections(snap; conventions)]
    return DiscreteGlobalGrids.describe_store(snap; conventions), names
end

# A supplied description is an assertion, so nothing is detected and nothing is
# merged; it still has to name a layout and a data dimension.
function describe(snap, conventions, description::StoreDescription)
    desc = DiscreteGlobalGrids.applydefaults(description)
    return DiscreteGlobalGrids.requirecomplete(desc; store=snap.identifier), String[]
end

# ===========================================================================
# Assembly
# ===========================================================================

function assemble(group, snap, desc, names, vars, lazy, validate, samples)
    desc = zuniqlevel(group, snap, desc)
    grid = describedgrid(desc)
    dim = desc.spatial_dimension
    n = axislength(snap, dim)
    # A scheme that reorders the cells (HEALPix ring) still reads as the grid's
    # ascending axis; what changes is where each cell's data sit in the store,
    # which `positions` says and every layer is viewed through.
    scheme = mappedscheme(desc)
    axis, positions = if scheme !== nothing && !preservesorder(grid, scheme)
        reorderedaxis(desc.encoding, grid, group, snap, desc, n, scheme)
    elseif desc.encoding isa RangesEncoding
        # A structural ranges store may hold a slot for each pentagon phantom
        # inside its intervals; the axis is the cells, and the layers skip them.
        rangesaxis(desc.encoding, grid, group, snap, desc, n)
    else
        storedaxis(desc.encoding, grid, group, snap, desc, n, validate, samples), nothing
    end
    lookup = ChunkedCellLookup(axis)

    available = desc.variables === nothing ?
                arrays_on(snap, dim; exclude=(desc.coordinate,)) : desc.variables
    selected = selectvars(available, vars)

    otherdims = Dict{String,Any}()
    layers = map(selected) do name
        entry = getarray(snap, name)
        raw, fill = maskedlayer(group[name])
        z = storedview(raw, entry, dim, positions)
        dims = layerdims(entry, dim, lookup, group, snap, otherdims)
        metadata = deepcopy(entry.attrs)
        fill === nothing || (metadata["_FillValue"] = fill)
        DD.DimArray(lazy ? z : Array(z), dims; name=Symbol(name), metadata=metadata)
    end

    notes = DiscreteGlobalGrids.warn_parameter_notes(
        DiscreteGlobalGrids.parameter_notes(desc, DiscreteGlobalGrids.system(grid);
            ownwriter=ownmanifest(snap)), snap.identifier)

    metadata = Dict{String,Any}(
        "source" => snap.identifier,
        "conventions" => names,
        "encoding" => encodingname(desc.encoding),
        "attrs" => deepcopy(snap.attrs),
        "description" => desc,
        "parameter_notes" => notes)
    return DD.DimStack(NamedTuple{Tuple(Symbol.(selected))}(Tuple(layers)); metadata)
end

# Whether the store carries a chunk manifest this package wrote, whatever its
# geometry: here the marker is asked who wrote the store, not whether to trust it.
function ownmanifest(snap)
    return any(snap.arrays) do a
        marker = get(a.attrs, MANIFEST_MARKER, nothing)
        marker isa AbstractDict && get(marker, "writer", nothing) == MANIFEST_WRITER
    end
end

# --- the grid ---------------------------------------------------------------

function describedgrid(desc::StoreDescription)
    ref = get(DiscreteGlobalGrids.GRID_REFERENCE, desc.gridname, nothing)
    # A description that names the system and the scheme itself needs no table
    # entry: that is what the escape hatch is for. Anything less is looked up,
    # and an unregistered name raises there with the registry listed.
    ref === nothing && (desc.system === nothing || desc.idscheme === nothing) &&
        (ref = DiscreteGlobalGrids.gridreference(desc.gridname))
    system = desc.system === nothing ? ref.system : desc.system
    scheme = desc.idscheme === nothing ? ref.idscheme : desc.idscheme
    desc.level === nothing && throw(DGGSFormatError(check=:missing_level,
        declared=desc.gridname,
        detail="the store declares no refinement level, and a stored cell axis " *
               "is read at one level; pass `description` to assert it."))
    # The declared reference body picks the frame: an ellipsoid puts a HEALPix
    # store's cells at geodetic latitude, its absence keeps them on the sphere.
    grid = DiscreteGlobalGrids.levelgrid(
        DiscreteGlobalGrids.describedsystem(desc, system), desc.level)
    # Ids of another scheme are the same integers in a different order, so
    # reading them as the canonical one would misplace every cell silently. A
    # scheme the grid maps (`hasidscheme`) is read through that mapping.
    ref === nothing || scheme === ref.idscheme || hasidscheme(grid, scheme) ||
        throw(DGGSFormatError(
            check=:unsupported_indexing_scheme, declared=scheme, observed=ref.idscheme,
            detail="the id arithmetic of `$(desc.gridname)` is implemented for the " *
                   "`$(ref.idscheme)` scheme; ids written in `$scheme` have to be " *
                   "reindexed before they can be read as a cell axis."))
    return grid
end

# The stored ids' scheme when it is not the grid's own, else `nothing`: what the
# dense path maps the coordinate through.
function mappedscheme(desc::StoreDescription)
    ref = get(DiscreteGlobalGrids.GRID_REFERENCE, desc.gridname, nothing)
    (desc.idscheme === nothing || ref === nothing || desc.idscheme === ref.idscheme) &&
        return nothing
    return desc.idscheme
end

# A zuniq id carries its depth, and healpix-geo / xdggs write a zuniq store with
# `level = null`. A dense axis at one depth then reads at the depth of its first
# id; every other id is checked against it as it is read (`fromscheme`), so an
# axis of several depths is refused rather than half read.
function zuniqlevel(group, snap, desc::StoreDescription)
    (desc.idscheme === :zuniq && desc.level === nothing) || return desc
    desc.encoding isa DenseEncoding || return desc
    z = coordinatearray(group, snap, desc, 1)
    length(z) >= 1 || return desc
    first_id = z[1]
    d = first_id isa Integer ? zuniq_level(first_id) : nothing
    d === nothing && throw(DGGSFormatError(check=:invalid_zuniq_id,
        declared=desc.coordinate, observed=first_id,
        detail="the store declares no level and its first id, $first_id, is no " *
               "HEALPix zuniq id to read one from."))
    return StoreDescription(desc; level=d)
end

# --- the axis length --------------------------------------------------------

# The spatial dimension's extent, which every array carrying it must agree on:
# Zarr stores a shape per array and nothing anywhere says they match.
function axislength(snap, dim)
    onaxis = [a for a in snap.arrays if dim in a.dims]
    isempty(onaxis) && throw(DGGSFormatError(check=:unknown_axis_length,
        declared=dim,
        detail="no array in this group has a dimension named `$dim`, so the " *
               "cell axis has no length to read."))
    lengths = unique(Int[a.shape[findfirst(==(dim), a.dims)] for a in onaxis])
    length(lengths) == 1 || throw(DGGSFormatError(
        check=:dimension_length_disagreement, declared=dim,
        observed=Dict(a.name => a.shape[findfirst(==(dim), a.dims)] for a in onaxis),
        detail="the arrays on dimension `$dim` declare $(join(lengths, " and ")) " *
               "cells; one dimension has one length."))
    return only(lengths)
end

# --- the axis ---------------------------------------------------------------

"""
    storedaxis(encoding, grid, group, snapshot, desc, n, validate, samples)
        -> ChunkedCellVector

The store's cell axis, read the way its encoding keeps it: a chunked pass over
the id array, the small range array read whole, or no read at all.

A dense store that persisted its own chunk grid is the fourth case and the
cheapest: the manifest stands in for the pass, and no id is read until one is
asked for (`persistedmanifest`).

`validate` is consulted before the encoding is: `:scan` refuses the fourth case
outright, so a store this reader would have trusted is read the way a foreign
one is. The arithmetic encodings scan nothing under any setting — there is no id
array to scan — so the keyword reaches only the dense path.

**This is the read-side extension point**, and the only one: a downstream
encoding is read by registering an instance in `ENCODING_REGISTRY`, implementing
`cellaxis` for it — the axis constructor, which sees ids and never a store — and
adding one method here to say what to hand it, which array to open and how much
of it to read. An encoding with no method of this function is refused by name
below rather than by `MethodError`.
"""
function storedaxis(enc::DenseEncoding, grid, group, snap, desc, n, validate, samples)
    stored = coordinatearray(group, snap, desc, 1)
    cl = chunklength(stored)
    # Ids in another scheme are mapped as each chunk is read, so the axis, the
    # manifest and every lookup see the grid's own ids.
    scheme = mappedscheme(desc)
    z = scheme === nothing ? stored : SchemeIds(stored, grid, scheme)
    # A manifest this package persisted is the chunk grid, and skipping the scan
    # for it is what makes a store of tens of millions of cells open at all —
    # which is also exactly what `:scan` is for declining.
    if validate !== :scan
        found = persistedmanifest(group, snap, desc, grid, Int(n), Int(cl))
        found === nothing || return cellaxis(enc, grid, z, found.manifest;
            store=snap.identifier, sidecar=found.sidecar)
    end
    # One block per stored chunk, so the scan reads each chunk exactly once and
    # the lookup's later per-chunk reads land on the same boundaries.
    return cellaxis(enc, grid, z; chunklength=cl, declared_length=n, samples)
end

function storedaxis(enc::RangesEncoding, grid, group, snap, desc, n, validate, samples)
    unmapped(enc, desc)
    z = coordinatearray(group, snap, desc, 2)
    # Kilobytes even for a store of tens of millions of cells, and the axis is
    # arithmetic over it from there: `(n, 2)` as Zarr declares it, which is
    # `(2, n)` in Julia's own order.
    return cellaxis(enc, grid, permutedims(Array(z)); declared_length=n,
        ranges_count=desc.ranges_count)
end

storedaxis(enc::ImplicitEncoding, grid, group, snap, desc, n, validate, samples) =
    (unmapped(enc, desc); cellaxis(enc, grid, n))

# A range of zuniq ids is no run of cells, and an implicit axis has no ids to
# map: zarr-conventions/dggs pairs ranges with nested ids only. Refused by name
# rather than read as the grid's own scheme.
function unmapped(enc, desc)
    scheme = mappedscheme(desc)
    scheme === nothing && return nothing
    throw(DGGSFormatError(check=:unsupported_indexing_scheme, declared=scheme,
        observed=encodingname(enc),
        detail="ids in `$scheme` are read from a dense coordinate only; the " *
               "$(encodingname(enc)) layout is defined on the grid's own " *
               "`$(DiscreteGlobalGrids.gridreference(desc.gridname).idscheme)` ids."))
end

"""
    reorderedaxis(encoding, grid, group, snapshot, desc, n, scheme)
        -> (ChunkedCellVector, positions)

The axis of a store whose scheme does not keep the grid's order (HEALPix
`ring`), and `positions[k]`, the store index of the axis's `k`-th cell.

An implicit store is the whole level with the index as the stored id, healpy's
layout: the axis is the level and the positions are arithmetic. A dense store's
ids are read once, mapped, and sorted; the sort permutation is the positions. A
ranges store is refused: zarr-conventions/dggs pairs ranges with nested ids.
"""
function reorderedaxis(enc::ImplicitEncoding, grid, group, snap, desc, n, scheme)
    # The first n ring pixels are no first n cells of the grid's order, so an
    # implicit ring axis is the whole level or nothing.
    n == ncells(grid) || throw(DGGSFormatError(check=:invalid_axis_length,
        declared=Int(n), observed=ncells(grid),
        detail="an implicit $scheme axis is the whole level, $(ncells(grid)) " *
               "cells at level $(DiscreteGlobalGrids.level(grid)); this one has $n."))
    axis = cellaxis(enc, grid, n)
    return axis, Int[toscheme(grid, scheme, p) + 1 for p in 0:n-1]
end

function reorderedaxis(enc::DenseEncoding, grid, group, snap, desc, n, scheme)
    stored = coordinatearray(group, snap, desc, 1)
    ids = idtype(grid)[fromscheme(grid, scheme, x) for x in Array(stored)]
    order = sortperm(ids)
    cells = ids[order]
    for k in 2:length(cells)
        cells[k] == cells[k-1] && throw(DGGSFormatError(check=:duplicate_cell_id,
            declared=desc.coordinate, observed=stored[order[k]],
            detail="the $scheme id $(stored[order[k]]) appears twice in the cell " *
                   "coordinate; a cell axis names each cell once."))
    end
    return cellaxis(enc, grid, cells; chunklength=chunklength(stored),
        declared_length=n), order
end

reorderedaxis(enc::CellEncoding, grid, group, snap, desc, n, scheme) =
    (unmapped(enc, desc); nothing)

"""
    rangesaxis(encoding, grid, group, snapshot, desc, n) -> (axis, positions)

The axis of a ranges store, and `positions` when its data are laid out on the
structural line rather than one value per cell.

Z7 intervals can be counted two ways ([`RANGES_COUNTS`](@ref
DiscreteGlobalGrids.RANGES_COUNTS)): by the cells inside them, or by the
well-formed digit strings, which include the slots under each pentagon's
deleted digit. A store whose arrays are as long as the structural count, with
phantom slots inside its intervals, keeps a (fill) value at each phantom slot —
the layout gridlook and the Python IGEO7 tools read, and the natural one for a
global store written as a single interval. Unless the store declares
`ranges_count = "existence"`, that store is read as its cells, with every layer
viewed through the slot of each cell; `positions` is `nothing` otherwise.
"""
function rangesaxis(enc::RangesEncoding, grid, group, snap, desc, n)
    unmapped(enc, desc)
    R = permutedims(Array(coordinatearray(group, snap, desc, 2)))
    layout = phantomlayout(grid, R, n, desc.ranges_count)
    layout === nothing && return cellaxis(enc, grid, R; declared_length=n,
        ranges_count=desc.ranges_count), nothing
    axis = cellaxis(enc, grid, R; declared_length=layout.cells, ranges_count=:existence)
    return axis, slotpositions(grid, layout.starts, layout.stops, axis)
end

# The two counts of the intervals, when the store's length is the structural one
# and differs from the cells it holds; `nothing` for every other store, which
# the ordinary path validates and refuses by its own rules.
function phantomlayout(grid, R, n, ranges_count)
    ranges_count === :existence && return nothing
    size(R, 2) == 2 || return nothing
    I = idtype(grid)
    starts = I[DiscreteGlobalGrids.Encodings.storedid(I, x) for x in view(R, :, 1)]
    stops = I[DiscreteGlobalGrids.Encodings.storedid(I, x) for x in view(R, :, 2)]
    all(i -> stops[i] >= starts[i], eachindex(starts)) || return nothing
    cells = sum((idcount_between(grid, a, b) for (a, b) in zip(starts, stops)); init=0)
    slots = sum((structural_count_between(grid, a, b) for (a, b) in zip(starts, stops));
        init=0)
    (slots != cells && n == slots) || return nothing
    return (; cells, slots, starts, stops)
end

# A layer and its declared fill value. A fill that is not NaN reads as
# `missing`, as xarray masks it: an integer class or mask layer has no other
# way to say "no data here". A NaN fill already says it, and a float layer that
# declares one reads unchanged. The fill goes into the layer's metadata as
# `_FillValue`, where `dggwrite` finds it again.
function maskedlayer(z)
    fill = z.metadata.fill_value
    (fill === nothing || fill isa AbstractFloat && isnan(fill)) && return z, fill
    Missing <: eltype(z) && return z, fill
    return Zarr.ZArray(z.storage, "r", z.path; fill_as_missing=true), fill
end

# A layer as the axis reads it: unchanged, or viewed through the positions along
# its cell dimension, which stays lazy over a Zarr array.
storedview(z, entry, dim, ::Nothing) = z
function storedview(z, entry, dim, positions)
    k = findfirst(==(dim), reverse(entry.dims))
    return view(z, ntuple(i -> i == k ? positions : Colon(), ndims(z))...)
end

function storedaxis(enc::CellEncoding, grid, group, snap, desc, n, validate, samples)
    throw(DGGSFormatError(check=:unsupported_encoding, observed=encodingname(enc),
        detail="the Zarr reader implements the dense, ranges and implicit " *
               "layouts; `$(encodingname(enc))` names an encoding it has no " *
               "read path for."))
end

function coordinatearray(group, snap, desc, n::Int)
    name = desc.coordinate
    name === nothing && throw(DGGSFormatError(check=:missing_coordinate,
        declared=encodingname(desc.encoding),
        detail="the $(encodingname(desc.encoding)) layout stores its cell ids " *
               "in an array, and the description names none."))
    haskey(group, name) || throw(DGGSFormatError(check=:missing_coordinate,
        declared=name, observed=sort!(collect(keys(group.arrays))),
        detail="the store's cell coordinate `$name` is not one of its arrays."))
    z = group[name]
    ndims(z) == n || throw(DGGSFormatError(check=:invalid_coordinate_shape,
        declared=n, observed=reverse(size(z)),
        detail="the $(encodingname(desc.encoding)) layout's coordinate `$name` " *
               "is $n-dimensional; this one has $(ndims(z)) dimensions."))
    return z
end

chunklength(z::Zarr.ZArray) = first(z.metadata.chunks)

# --- the persisted manifest -------------------------------------------------

"""
    persistedmanifest(group, snapshot, desc, grid, n, chunklength)
        -> Union{NamedTuple, Nothing}

The chunk manifest a store PERSISTED and the array it came out of, when the axis
may be built from it instead of scanned — and `nothing` whenever it may not,
which is never an error: a manifest this reader cannot use is an extra array and
is ignored like any other.

Trust is granted on the marker (`MANIFEST_MARKER`) and on what the store
in hand can be checked against: our own `writer`, a `format` this reader knows,
`validated == "strict"`, the level and grid name the description resolved to,
the description's spatial dimension, the coordinate array's own chunk length,
and the length every array on the axis declares. The rows are then read —
kilobytes — and checked for the ascending, disjoint chunk intervals the
two-level search needs; anything else falls back to the scan.

The level and the grid are as load-bearing as the geometry. A manifest says the
ids under it were validated, and validated AGAINST something: the same bytes are
a valid axis at one level and a phantom-ridden one at another, so a marker that
does not name the level it was written at cannot be trusted by a reader that
believes the store's attributes about it.

What is NOT checked is what the scan would have proved: that the ids are sorted,
unique and cells of this level. `validated == "strict"` is the writer's
attestation of exactly that, and the bound on believing it is the spot check
[`cellaxis`](@ref) makes on each chunk it later decodes — first id, last id,
length, and nothing about a chunk's interior.
"""
function persistedmanifest(group, snap, desc, grid, n::Int, cl::Int)
    (n >= 1 && cl >= 1) || return nothing
    entry = manifestentry(snap, desc, n, cl)
    entry === nothing && return nothing
    nc = cld(n, cl)
    # Zarr's `(n_chunks, 2)` as the snapshot reports it, which is the shape the
    # array really has: `arrayentry` reads it off the same `ZArray` the rows are
    # then read from.
    (entry.shape == (nc, 2) && entry.eltype <: Integer) || return nothing
    haskey(group, entry.name) || return nothing
    rows = group[entry.name][:, :]      # `(2, n_chunks)` in Julia's own order
    I = idtype(grid)
    firstids = storedids(I, view(rows, 1, :))
    lastids = storedids(I, view(rows, 2, :))
    (firstids === nothing || lastids === nothing) && return nothing
    # The sidecar holds the coordinate's own values, so a mapped scheme maps
    # them too; one that names no cell of this level is a manifest declined.
    scheme = mappedscheme(desc)
    if scheme !== nothing
        firstids = mappedids(grid, scheme, firstids)
        lastids = mappedids(grid, scheme, lastids)
        (firstids === nothing || lastids === nothing) && return nothing
    end
    disjointrows(firstids, lastids) || return nothing
    # Zarr chunks are uniform by format, so the shape of the grid follows from
    # the two numbers the marker was believed on.
    lengths = Int[c == nc ? n - (nc - 1) * cl : cl for c in 1:nc]
    offsets = Int[(c - 1) * cl for c in 1:nc]
    return (manifest=ChunkManifest(firstids, lastids, lengths, offsets, cl),
        sidecar=entry.name)
end

# The sidecar, found by the marker it carries rather than by its name: the name
# is one writer's spelling and the marker is the contract. EVERY marked array is
# tried, because "the first one" is a name-order accident — a foreign manifest
# called `aaa_manifest` would otherwise shadow ours and cost the store its fast
# open.
function manifestentry(snap, desc, n::Int, cl::Int)
    for a in snap.arrays
        marker = get(a.attrs, MANIFEST_MARKER, nothing)
        marker === nothing && continue
        trustedmarker(marker, desc, n, cl) && return a
    end
    return nothing
end

function trustedmarker(marker, desc, n::Int, cl::Int)
    marker isa AbstractDict || return false
    for (key, want) in (("writer", MANIFEST_WRITER), ("format", MANIFEST_FORMAT),
        ("validated", MANIFEST_VALIDATED),
        ("spatial_dimension", desc.spatial_dimension),
        ("grid", desc.gridname), ("level", desc.level),
        ("chunk_length", cl), ("length", n))
        get(marker, key, nothing) == want || return false
    end
    return true
end

function mappedids(grid, scheme, ids)
    try
        return [fromscheme(grid, scheme, x) for x in ids]
    catch e
        e isa DGGSFormatError || rethrow()
        return nothing
    end
end

# Stored ids as the grid's own integer type, or `nothing` where one of them does
# not fit it — a manifest of another width describes another store.
function storedids(::Type{I}, values) where {I<:Integer}
    out = Vector{I}(undef, length(values))
    for (i, x) in pairs(values)
        typemin(I) <= x <= typemax(I) || return nothing
        out[i] = x % I
    end
    return out
end

# The two-level search binary-searches `lastids`, so a manifest whose chunk
# intervals do not ascend and stay disjoint would resolve ids into the wrong
# chunk rather than fail.
function disjointrows(firstids, lastids)
    for c in eachindex(firstids)
        firstids[c] <= lastids[c] || return false
        c == 1 || lastids[c-1] < firstids[c] || return false
    end
    return true
end

# --- the layers -------------------------------------------------------------

function selectvars(available, vars)
    selected = varnames(available, vars)
    isempty(selected) && throw(DGGSFormatError(check=:no_data_variables,
        observed=available,
        detail="no data variable was selected; the store's cell axis carries " *
               (isempty(available) ? "no arrays." : join(available, ", ") * ".")))
    return selected
end

varnames(available, ::DD.All) = available
varnames(available, ::Colon) = available
varnames(available, ::Nothing) = available
varnames(available, v::Union{Symbol,AbstractString}) = varnames(available, (v,))

function varnames(available, vars)
    out = String[]
    for v in vars
        name = String(v)
        name in available || throw(DGGSFormatError(check=:unknown_variable,
            declared=name, observed=available,
            detail="the store has no data variable `$name`; it has " *
                   join(available, ", ") * "."))
        push!(out, name)
    end
    return out
end

# Julia's dimension order is the reverse of the store's, so the cell dimension
# of a `(time, cell)` array is the FIRST here and its data stays contiguous.
#
# One dimension has one length, whatever it is named: `axislength` says so for
# the cell axis, and this is the same check for every other one, since two
# layers disagreeing about `time` is the same lie about the same store.
function layerdims(entry, spatial, lookup, group, snap, cache)
    return map(reverse(Tuple(entry.dims)), reverse(entry.shape)) do name, len
        name == spatial && return Cells(lookup)
        d = get!(cache, name) do
            otherdim(name, len, group, snap)
        end
        length(d) == len || throw(DGGSFormatError(
            check=:dimension_length_disagreement, declared=name,
            observed=Dict(entry.name => len),
            detail="array `$(entry.name)` gives dimension `$name` $len steps, " *
                   "which the arrays read before it made $(length(d)) long."))
        return d
    end
end

# A dimension with a like-named one-dimensional array is that array's values —
# the CF coordinate-variable convention, and small enough to read. Anything
# else is a bare axis: DimensionalData indexes it by local index.
function otherdim(name, len, group, snap)
    entry = getarray(snap, name)
    D = DD.Dim{Symbol(name)}
    if entry !== nothing && entry.dims == [name] && entry.shape == (len,)
        return D(Array(group[name]))
    end
    return D(Lookups.NoLookup(Base.OneTo(len)))
end
