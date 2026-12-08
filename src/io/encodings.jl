# The two halves of a stored cell axis.
#
#   * A GRID owns id ARITHMETIC: rank, select, and the count in an id interval,
#     over the complete level in canonical order. Three functions per grid.
#   * An ENCODING owns the LAYOUT the store keeps that axis in: dense ids, an
#     inclusive-range array, or nothing at all. One set of verbs per encoding.
#
# Neither knows the other, so a new grid gains every encoding by implementing
# the arithmetic, and a new encoding works on every grid that has it. The verbs
# that need the axis and manifest TYPES are declared here and implemented in
# `chunked_lookup.jl`, which defines them.

"""
    Encodings

Grid id arithmetic and the pluggable cell-axis encodings a DGGS store can be
written in.

[`idrank`](@ref), [`idselect`](@ref) and [`idcount_between`](@ref) are the grid
side: closed-form rank/select over one complete level, defined on every
`UInt64`/`Int64` rather than only on ids that name cells, so a reader can count
what a stored interval holds without enumerating it.

[`CellEncoding`](@ref) and its three singletons are the layout side, resolved
from a store's vocabulary through [`ENCODING_REGISTRY`](@ref).
"""
module Encodings

import ..DiscreteGlobalGrids: AbstractGrid, AbstractCellIndex, AuthalicGrid,
    HierarchicalLevelGrid, AbstractZ7System, HEALPixSystem, Z7Cell, LevelIndex,
    ncells, cellindex, level, rawid
# The Z7 digit tables, validity predicate and inverse-rank walk are the system's
# own; this file adds only the rank that is total on ids naming no cell.
import ..DiscreteGlobalGrids: IGeo7
# The ring <-> nested codec is the HEALPix system's own chart arithmetic.
import ..DiscreteGlobalGrids: HEALPix
# From `errors.jl`, which the including module reads before this file.
import ..DGGSFormatError

# WIRING: rejections here throw `DGGSFormatError` with no store context, because
# this layer sees ids and lengths and never a store. The extension that opened
# the store adds the identifier and the conventions that fired on the way out,
# with `with_store_context`.

export CellEncoding, DenseEncoding, RangesEncoding, ImplicitEncoding
export ENCODING_REGISTRY, encodingname, register_encoding!
export idrank, idselect, idcount_between, idvalid, idcell, idtype, idlevel, idslot
export structural_count_between, RANGES_COUNTS
export idranges, write_eligible, validate_ranges, checkrangescount, cellaxis, storedid
export hasidscheme, fromscheme, toscheme, SchemeIds, zuniq_level, preservesorder
export slotpositions

# ===========================================================================
# The grid side: id arithmetic over one complete level
# ===========================================================================

"""
    idrank(grid::AbstractGrid, id::Integer) -> Int

The number of cells of `grid` whose raw id is strictly less than `id` — a
COUNT, so it is a zero-based rank and `idrank(grid, rawid(c)) + 1` is
[`globalindex`](@ref DiscreteGlobalGrids.globalindex)`(grid, c)`.

**Total on the integer type.** `id` need not name a cell: an id above every
cell of the level answers `ncells(grid)`, one below every cell answers `0`, and
one that is well formed but names nothing — a Z7 phantom on a pentagon's
deleted branch — answers where it would sit. That totality is the whole point:
a stored `[start, stop]` interval is counted by subtracting two ranks, and an
interval's endpoints are not required to be cells.

`grid` is a complete level grid; rank is meaningless against a subset, which
has [`localindex`](@ref DiscreteGlobalGrids.localindex) instead.

**Required** of a grid that is to be read from a store, together with
[`idselect`](@ref) and [`idcount_between`](@ref).
"""
function idrank end

"""
    idselect(grid::AbstractGrid, r::Integer) -> Integer

The raw id of the cell at zero-based rank `r` in `grid`'s canonical order — the
inverse of [`idrank`](@ref):

    idrank(grid, idselect(grid, r)) == r          for r in 0:ncells(grid)-1
    idselect(grid, idrank(grid, x)) == x          for every cell id x

Equivalently `rawid(cellindex(grid, r + 1))`, without constructing the typed id.
`r` outside `0:ncells(grid)-1` throws a `BoundsError`.
"""
function idselect end

"""
    idcount_between(grid::AbstractGrid, lo::Integer, hi::Integer) -> Int

The number of cells of `grid` whose raw id lies in the INCLUSIVE interval
`[lo, hi]`; zero when `hi < lo`. Neither endpoint need name a cell.

This is what makes a `ranges` store readable without touching a data array: the
axis length is the sum of this over the stored intervals, and the same sum
prefixed gives the index of every interval's first cell.

The generic implementation is the rank difference, and is correct for any grid
that implements [`idrank`](@ref).
"""
function idcount_between end

"""
    idslot(grid::AbstractGrid, id::Integer) -> Integer

The position of a cell id on the grid's structural number line: the line on
which the children of one parent are consecutive and every subtree is one
aligned block, whether or not each position names a cell.

The default is [`idrank`](@ref), which is that line wherever every well-formed
id is a cell (HEALPix nested). Z7 differs: a pentagon's deleted digit leaves
positions that name nothing, and the line that counts them is the one the
Python IGEO7 tooling chunks, coarsens and merges ranges on.
"""
idslot(grid::AbstractGrid, id::Integer) = idrank(grid, id)

"""
    structural_count_between(grid::AbstractGrid, lo::Integer, hi::Integer) -> Int

The number of positions of `grid`'s structural number line ([`idslot`](@ref))
in the INCLUSIVE id interval `[lo, hi]`; zero when `hi < lo`.

The structural line has a position for every well-formed id at the level, also
for ids that name no cell. For Z7 that is the base-7 place value of the digit
string (`IGeo7.z7_to_mono`), on which a pentagon's deleted branch keeps its
slots; the IGEO7 range stores written by z7py and xdggs-dggrid4py count their
intervals this way. A grid where every well-formed id is a cell has no second
line, and the generic method is [`idcount_between`](@ref).

The difference to [`idcount_between`](@ref) over an interval is the number of
phantom slots inside it, zero unless the interval crosses a pentagon's deleted
branch.
"""
structural_count_between(grid::AbstractGrid, lo::Integer, hi::Integer) =
    idcount_between(grid, lo, hi)

"""
    RANGES_COUNTS

How a ranges store counts its intervals, as the `ranges_count` key of its
`dggs` attribute declares it: `:existence` counts the cells inside
`[start, stop]` ([`idcount_between`](@ref)), `:structural` every position of
the grid's structural line ([`structural_count_between`](@ref)). The data arrays
hold one value per counted position, so the two disagree exactly when an
interval crosses ids that name no cell.
"""
const RANGES_COUNTS = (:existence, :structural)

"""
    idvalid(grid::AbstractGrid, id::Integer) -> Bool

Whether `id` names a cell **of this grid's level**. Never throws.

The ingest-time check for a dense axis: a Z7 id can be well formed and still
name nothing (the twelve pentagons delete one child digit each), and DGGRID
itself does not reject those, so a reader must.
"""
function idvalid end

"""
    idlevel(grid::AbstractGrid, id::Integer) -> Union{Int,Nothing}

The level `id` names a cell of, read out of the id ITSELF, or `nothing` where
the id scheme carries no level to read.

**Optional**, and informational only: a stored axis is read at the level the
store declares, and this never overrides it. What it is for is the error a
level-lying store produces — "names no cell of level 3" is more useful with
"and is a cell of level 4" after it, and that second half is the id's own claim,
not a second opinion about the store's.

Z7 pads its digit slots to a fixed width, so the level is the count of leading
non-pad digits and every well-formed id answers. HEALPix nested ids carry
nothing: `0:12*4^L-1` is a prefix of `0:12*4^(L+1)-1`, so a level-2 id is a
structurally valid level-3 id and the honest answer is `nothing` rather than a
guess. A grid that does not implement this gets the default, which is the same
answer.
"""
idlevel(::AbstractGrid, ::Integer) = nothing

"""
    idcell(grid::AbstractGrid, id::Integer) -> AbstractCellIndex

The typed cell id for a raw stored integer at this grid's level. The inverse of
`rawid` given the level, which the raw integer does not always carry.
"""
function idcell end

"""
    idtype(grid::AbstractGrid) -> Type{<:Integer}

The integer type this grid's raw ids are stored in. The generic implementation
asks the first cell, which is exact but not free; grids with a fixed width
should say so directly.
"""
idtype(grid::AbstractGrid) = typeof(rawid(cellindex(grid, 1)))

"""
    storedid(::Type{I}, x) -> I

A value out of a store's cell coordinate as the grid's own id type `I`.

**A stored id is REINTERPRETED, not converted.** Integer width and signedness
are a writer's choice and no part of a cell's identity: an IGEO7 id in base cell
8 or above sets the top bit, so a store whose coordinate is `Int64` — which is
what a producer gets by letting the ids through any signed dtype — holds those
cells as negative integers whose bits are exactly the same cells. A signed value
of `I`'s own width is therefore read as those bits.

Nothing downstream takes that on trust: a bit pattern naming no cell is what
[`idvalid`](@ref) rejects in the scan, and this function decides only whether
the bits fit. Anything that fits neither the reinterpretation nor a plain
conversion — a fractional float, a value of another width — is a malformed
coordinate and raises `DGGSFormatError(check = :coordinate_width)` naming the
value, rather than the `InexactError` a bare `convert` raises with no store in
it.

A persisted chunk manifest is deliberately stricter: one written at another
width is DECLINED rather than reinterpreted, because declining it costs a scan
and nothing else, where declining the coordinate would make the store
unreadable.
"""
function storedid(::Type{I}, x::Integer) where {I<:Integer}
    typemin(I) <= x <= typemax(I) && return x % I
    # The same width read with the other signedness: the bits are the id.
    (x isa Signed && sizeof(x) == sizeof(I)) && return x % I
    return _coordinate_width(I, x)
end

# A coordinate stored as something other than an integer. Zarr keeps whatever
# dtype the writer chose, and a float array is an id array only where each of
# its values is exactly one id.
function storedid(::Type{I}, x) where {I<:Integer}
    (isinteger(x) && typemin(I) <= x <= typemax(I)) && return convert(I, x)
    return _coordinate_width(I, x)
end

@noinline _coordinate_width(::Type{I}, x) where {I<:Integer} =
    throw(DGGSFormatError(check=:coordinate_width, declared=I, observed=x,
        detail="the stored value $x is no cell id of type $I. A cell coordinate " *
               "holds the grid's own ids: at $I, or at the same width read with " *
               "the other signedness, which is read as the same bits."))

@noinline function _no_arithmetic(grid)
    name = string(nameof(typeof(grid)))
    throw(DGGSFormatError(check=:no_id_arithmetic, observed=name,
        detail="$name has no id arithmetic: reading a DGGS store needs " *
               "`idrank`, `idselect` and `idcount_between` on its complete " *
               "level grid."))
end

idrank(grid::AbstractGrid, ::Integer) = _no_arithmetic(grid)
idselect(grid::AbstractGrid, ::Integer) = _no_arithmetic(grid)
idcell(grid::AbstractGrid, ::Integer) = _no_arithmetic(grid)
idvalid(grid::AbstractGrid, ::Integer) = _no_arithmetic(grid)

function idcount_between(grid::AbstractGrid, lo::Integer, hi::Integer)
    I = idtype(grid)
    a = convert(I, lo)
    b = convert(I, hi)
    b < a && return 0
    # `b + 1` would wrap at the top of the integer type; every cell is <= b there.
    upper = b == typemax(I) ? ncells(grid) : idrank(grid, b + one(I))
    return upper - idrank(grid, a)
end

# --- IGEO7 / Z7: the existence model ---------------------------------------
#
# A level-L Z7 id is a base cell and L base-7 digits, tail-padded with the 7
# sentinel, so ascending integers are ascending mixed-radix numerals and rank is
# a digit walk. The correction is the pentagon chain: at every all-zero-prefix
# node one child digit is deleted (2 for bases 0:5, 5 for bases 6:11), which
# leaves `10*7^L + 2` cells rather than `12*7^L` well-formed strings. Both walks
# below carry `azero`, the "prefix so far is all zeros" flag that is exactly the
# condition under which the deletion applies.

const _Z7Grid = HierarchicalLevelGrid{<:AbstractZ7System}

idtype(::_Z7Grid) = UInt64
idcell(::_Z7Grid, id::Integer) = Z7Cell(UInt64(id))

function idrank(grid::_Z7Grid, id::Integer)
    L = grid.level
    x = UInt64(id)
    b = Int(x >> 60)
    # Above every cell: the four high bits name a base cell that does not exist.
    b >= IGeo7.Z7_NUM_BASES && return Int(IGeo7.num_cells(L))
    K = @inbounds IGeo7.Z7_DELETED_DIGIT[b+1]
    cnt = b * (@inbounds IGeo7.PENT_COUNT[L+1])
    azero = true
    @inbounds for j in 1:L
        e = IGeo7._z7_digit(x, j)
        w = IGeo7.POW7[L-j+1]
        if azero
            if e > 0
                # digit 0 keeps the pentagon chain and precedes every other
                # digit; the hexagon siblings below `e` are 1:(e-1) less `K`.
                cnt += IGeo7.PENT_COUNT[L-j+1] + (e - 1 - (K < e ? 1 : 0)) * w
            end
        else
            cnt += e * w
        end
        # A pad digit here, or the deleted digit on the chain, means `x` is not
        # a cell and every cell sharing this prefix has already been counted.
        (e <= 6 && !(azero && e == K)) || return Int(cnt)
        azero &= e == 0
    end
    # Exact prefix match: the one cell with this prefix has an all-7 tail, which
    # is maximal, so it is >= x and contributes nothing.
    return Int(cnt)
end

# The package's own inverse-rank walk is this level's select, one-based.
idselect(grid::_Z7Grid, r::Integer) = IGeo7.index_to_cell(Int(r) + 1, grid.level)

idslot(::_Z7Grid, id::Integer) = IGeo7.z7_to_mono(UInt64(id))

# --- IGEO7 / Z7: the structural count --------------------------------------
#
# The digit walk of `idrank` without the deletion: every level-L digit string
# has a slot, `12*7^L` of them, and the count below an id is its place value
# read in base 7 (`z7_to_mono` on a level-L string), made total on ids that are
# not level-L strings the way `idrank` is.

# The number of level-`L` digit strings, phantoms included, whose packed id is
# strictly below `x`.
function _z7_slotrank(x::UInt64, L::Int)
    b = Int(x >> 60)
    b >= IGeo7.Z7_NUM_BASES && return Int(IGeo7.z7_num_slots(L))
    cnt = b * (@inbounds IGeo7.POW7[L+1])
    @inbounds for j in 1:L
        e = IGeo7._z7_digit(x, j)
        w = IGeo7.POW7[L-j+1]
        # A pad digit here: every string sharing the prefix sits below `x`.
        e == 7 && return cnt + 7 * w
        cnt += e * w
    end
    # The string equal to the prefix has an all-7 tail, which is maximal, so it
    # is >= x and contributes nothing.
    return cnt
end

function structural_count_between(grid::_Z7Grid, lo::Integer, hi::Integer)
    a = UInt64(lo)
    b = UInt64(hi)
    b < a && return 0
    L = grid.level
    upper = b == typemax(UInt64) ? Int(IGeo7.z7_num_slots(L)) :
            _z7_slotrank(b + one(UInt64), L)
    return upper - _z7_slotrank(a, L)
end

idvalid(grid::_Z7Grid, id::Integer) =
    id >= 0 && IGeo7.is_valid_z7(UInt64(id)) &&
    IGeo7._z7_leading_resolution(UInt64(id)) == grid.level

# The leading-resolution walk is the level: the padding tail says where the
# digits stop. A structurally invalid id has none to report — a broken padding
# tail or a deleted-digit prefix names no cell at ANY level, so there is nothing
# to tell the reader about it.
function idlevel(::_Z7Grid, id::Integer)
    id >= 0 && IGeo7.is_valid_z7(UInt64(id)) || return nothing
    return Int(IGeo7._z7_leading_resolution(UInt64(id)))
end

# --- HEALPix nested: the contiguous model ----------------------------------

const _HPXGrid = HierarchicalLevelGrid{HEALPixSystem}

idtype(::_HPXGrid) = Int64
idcell(grid::_HPXGrid, id::Integer) = LevelIndex(grid.level, Int64(id))

# Nested ids are exactly `0:12*4^L-1` in canonical order, so rank is the id
# itself, clamped to the level at both ends.
function idrank(grid::_HPXGrid, id::Integer)
    n = ncells(grid)
    id <= 0 && return 0
    return id >= n ? n : Int(id)
end

function idselect(grid::_HPXGrid, r::Integer)
    n = ncells(grid)
    # The rank as given: `idselect` is zero-based, and reporting `r + 1` would
    # name an index the caller never passed.
    0 <= r < n || throw(BoundsError(grid, Int(r)))
    return Int64(r)
end

idvalid(grid::_HPXGrid, id::Integer) = 0 <= id < ncells(grid)

# No `idlevel`: the default `nothing` is the correct answer here and not a gap.
# Every level-L nested id is also a well-formed level-(L+1) id, so an id names
# no level of its own and a reader cannot be told one.

# --- the authalic wrapper: ids are not geometry ------------------------------
#
# `AuthalicGrid` reads a grid's geometry at geodetic latitude and leaves every
# id where it is, so its id arithmetic is the arithmetic of the grid it wraps,
# and a store of geodetic cells uses the same layouts.

idtype(grid::AuthalicGrid) = idtype(parent(grid))
idcell(grid::AuthalicGrid, id::Integer) = idcell(parent(grid), id)
idrank(grid::AuthalicGrid, id::Integer) = idrank(parent(grid), id)
idselect(grid::AuthalicGrid, r::Integer) = idselect(parent(grid), r)
idslot(grid::AuthalicGrid, id::Integer) = idslot(parent(grid), id)
idvalid(grid::AuthalicGrid, id::Integer) = idvalid(parent(grid), id)
idlevel(grid::AuthalicGrid, id::Integer) = idlevel(parent(grid), id)
structural_count_between(grid::AuthalicGrid, lo::Integer, hi::Integer) =
    structural_count_between(parent(grid), lo, hi)

# --- stored id schemes: another packing of the same cells -------------------
#
# A store may keep its ids in a scheme other than the one the grid's arithmetic
# runs on: HEALPix `zuniq` is nested ids with the level packed in. The mapping
# sits at the store boundary, in both directions, so the axis, the lookups and
# the geometry never see a stored id.

"""
    hasidscheme(grid::AbstractGrid, scheme::Symbol) -> Bool

Whether stored ids in `scheme` map onto the ids of `grid` one to one, through
[`fromscheme`](@ref) and [`toscheme`](@ref). The grid's own scheme needs no
mapping and answers `false` here. HEALPix maps `:zuniq` at a fixed level and
`:ring` (0-based); [`preservesorder`](@ref) says which of them keeps the
grid's order.
"""
hasidscheme(::AbstractGrid, ::Symbol) = false

"""
    fromscheme(grid::AbstractGrid, scheme::Symbol, x::Integer) -> id

The id of `grid` that the stored id `x`, written in `scheme`, names. A stored id
that names no cell of the grid's level is a `DGGSFormatError`.
"""
function fromscheme end

"""
    toscheme(grid::AbstractGrid, scheme::Symbol, id::Integer) -> stored id

The inverse of [`fromscheme`](@ref): the id of `grid` as `scheme` stores it.
"""
function toscheme end

# HEALPix `zuniq` (healpix-geo, xdggs): the nested id at depth `d` packed with a
# sentinel bit at depth 29, `((ipix << 1) | 1) << 2(29 - d)`. The trailing zeros
# say the depth, so one id names its own level.
const ZUNIQ_DEPTH = 29

"""
    zuniq_level(x::Integer) -> Union{Int, Nothing}

The HEALPix depth a `zuniq` id is packed at, or `nothing` when `x` is no zuniq
id: non-positive, an odd number of trailing zeros, or a nested part outside
`0:12*4^d-1`.
"""
function zuniq_level(x::Integer)
    x > 0 || return nothing
    t = trailing_zeros(x)
    (iseven(t) && t <= 2ZUNIQ_DEPTH) || return nothing
    d = ZUNIQ_DEPTH - t ÷ 2
    (x >> (t + 1)) < 12 * (Int64(4)^d) || return nothing
    return d
end

"""
    preservesorder(grid::AbstractGrid, scheme::Symbol) -> Bool

Whether [`toscheme`](@ref) is increasing, so that an ascending axis is
ascending in `scheme` too and a store keeps its cells in the grid's order.
`zuniq` at one level is; HEALPix `ring` is not, and a ring store holds its
cells, and the data on them, in another order.
"""
preservesorder(grid::AbstractGrid, scheme::Symbol) = scheme !== :ring

hasidscheme(::_HPXGrid, scheme::Symbol) = scheme === :zuniq || scheme === :ring

function toscheme(grid::_HPXGrid, scheme::Symbol, id::Integer)
    _checkscheme(grid, scheme)
    # healpy, healpix-geo and xdggs number ring pixels from 0; the system's own
    # `HEALPixRingIndex` follows Healpix.jl and numbers them from 1.
    scheme === :ring && return HEALPix.nested_to_ring(Int64(id), nside(grid)) - 1
    return ((Int64(id) << 1) | 1) << (2 * (ZUNIQ_DEPTH - level(grid)))
end

nside(grid::_HPXGrid) = Int64(2)^level(grid)

function fromscheme(grid::_HPXGrid, scheme::Symbol, x::Integer)
    _checkscheme(grid, scheme)
    scheme === :ring && return _fromring(grid, x)
    z = storedid(Int64, x)
    d = zuniq_level(z)
    d === nothing && throw(DGGSFormatError(check=:invalid_zuniq_id, observed=x,
        detail="$x is no HEALPix zuniq id: it packs a nested id with a sentinel " *
               "bit, `((ipix << 1) | 1) << 2(29 - depth)`, and this value has none."))
    d == level(grid) || throw(DGGSFormatError(check=:zuniq_level_disagreement,
        declared=level(grid), observed=d,
        detail="the zuniq id $x is a depth-$d cell and the axis is read at level " *
               "$(level(grid)). A zuniq axis of cells at several depths is " *
               "multi-order, which is not read yet."))
    return z >> (2 * (ZUNIQ_DEPTH - d) + 1)
end

function _fromring(grid::_HPXGrid, x::Integer)
    r = storedid(Int64, x)
    0 <= r < ncells(grid) || throw(DGGSFormatError(check=:invalid_cell_id,
        declared=level(grid), observed=x,
        detail="$x is no 0-based HEALPix ring id at level $(level(grid)), which " *
               "runs 0:$(ncells(grid) - 1)."))
    return HEALPix.ring_to_nested(r + 1, nside(grid))
end

@noinline _checkscheme(grid, scheme) = hasidscheme(grid, scheme) ||
    throw(DGGSFormatError(check=:unsupported_indexing_scheme, declared=scheme,
        observed=string(nameof(typeof(grid))),
        detail="ids in `$scheme` have no mapping onto this grid's ids."))

hasidscheme(grid::AuthalicGrid, scheme::Symbol) = hasidscheme(parent(grid), scheme)
preservesorder(grid::AuthalicGrid, scheme::Symbol) = preservesorder(parent(grid), scheme)
fromscheme(grid::AuthalicGrid, scheme::Symbol, x::Integer) =
    fromscheme(parent(grid), scheme, x)
toscheme(grid::AuthalicGrid, scheme::Symbol, id::Integer) =
    toscheme(parent(grid), scheme, id)

"""
    SchemeIds(stored::AbstractVector, grid, scheme) <: AbstractVector

A stored id array read as the ids of `grid`, lazily: each slice is read from
`stored` and mapped through [`fromscheme`](@ref), so a Zarr coordinate stays on
disk until a chunk is asked for, exactly as the unmapped array would.
"""
struct SchemeIds{I,V<:AbstractVector,G} <: AbstractVector{I}
    stored::V
    grid::G
    scheme::Symbol
end

function SchemeIds(stored::AbstractVector, grid::AbstractGrid, scheme::Symbol)
    _checkscheme(grid, scheme)
    return SchemeIds{idtype(grid),typeof(stored),typeof(grid)}(stored, grid, scheme)
end

Base.size(v::SchemeIds) = size(v.stored)
Base.IndexStyle(::Type{<:SchemeIds}) = IndexLinear()
Base.getindex(v::SchemeIds, i::Int) = fromscheme(v.grid, v.scheme, v.stored[i])
Base.getindex(v::SchemeIds{I}, r::AbstractUnitRange{<:Integer}) where {I} =
    I[fromscheme(v.grid, v.scheme, x) for x in v.stored[r]]

# ===========================================================================
# The encoding side
# ===========================================================================

"""
    CellEncoding

How a store lays its cell axis out. The three shipped layouts are
[`DenseEncoding`](@ref), [`RangesEncoding`](@ref) and
[`ImplicitEncoding`](@ref); a downstream package adds its own by subtyping this
and registering an instance in [`ENCODING_REGISTRY`](@ref).

An encoding implements [`cellaxis`](@ref) (build the axis, and with it the
chunk manifest), its own validation, and [`write_eligible`](@ref), which
`encoding = :auto` consults. It never touches id arithmetic: everything it
needs about the ids themselves is [`idrank`](@ref) / [`idselect`](@ref) /
[`idcount_between`](@ref) on the grid.
"""
abstract type CellEncoding end

"""
    DenseEncoding()

One stored id per cell. Universal and the interop escape hatch; the axis costs
a chunked pass over the id array to verify and to build the manifest from.
"""
struct DenseEncoding <: CellEncoding end

"""
    RangesEncoding()

An `(n, 2)` array of INCLUSIVE `[start, stop]` raw-id intervals at one level.
The axis is computed from the intervals by rank/select, so it needs no id
storage at all and no data IO: the length, every chunk's first and last id, and
every selector are closed-form.
"""
struct RangesEncoding <: CellEncoding end

"""
    ImplicitEncoding()

No stored axis: index `k` is the cell at rank `k - 1` of the level. The
whole-level case, as written by the DKRZ-style conventions.
"""
struct ImplicitEncoding <: CellEncoding end

"""
    ENCODING_REGISTRY

Store vocabulary (`"none"`, `"ranges"`, `"implicit"`) to [`CellEncoding`](@ref)
instance. Conventions resolve an attribute's string through this table, and
keyword symbols are sugar over the same entries, so a downstream encoding
becomes usable by adding one pair — [`register_encoding!`](@ref).
"""
const ENCODING_REGISTRY = Dict{String,CellEncoding}(
    "none" => DenseEncoding(),
    "ranges" => RangesEncoding(),
    "implicit" => ImplicitEncoding(),
)

"""
    register_encoding!(name::AbstractString, enc::CellEncoding) -> ENCODING_REGISTRY

Register `enc` under the vocabulary string `name`, the way a store spells it.

A store's `compression` attribute, and `dggwrite`'s `encoding` keyword, are both
resolved through [`ENCODING_REGISTRY`](@ref), so this is what makes a downstream
encoding reachable by name. Reading it also needs [`cellaxis`](@ref) and writing
it the write path's own verbs; an encoding that registers without them is
refused by name rather than by `MethodError`.
"""
register_encoding!(name::AbstractString, enc::CellEncoding) =
    setindex!(ENCODING_REGISTRY, enc, String(name))

"""
    encodingname(enc::CellEncoding) -> String

The [`ENCODING_REGISTRY`](@ref) key `enc` is registered under — what a writer
stamps into the store's attributes.
"""
encodingname(::DenseEncoding) = "none"
encodingname(::RangesEncoding) = "ranges"
encodingname(::ImplicitEncoding) = "implicit"

"""
    cellaxis(enc::CellEncoding, grid::AbstractGrid, source; kw...) -> ChunkedCellVector

The stored axis as an `AbstractVector` of typed cell ids. `source` is whatever
the encoding reads:

| encoding | `source` | cost |
|---|---|---|
| [`RangesEncoding`](@ref) | the `(n, 2)` inclusive-range array | arithmetic, no IO |
| [`ImplicitEncoding`](@ref) | the axis length | arithmetic, no IO |
| [`DenseEncoding`](@ref) | the id vector, lazy or not | one chunked pass |

Implemented in `chunked_lookup.jl`, where the axis type lives.
"""
function cellaxis end

# --- write-side eligibility and range construction -------------------------

"""
    write_eligible(enc::CellEncoding, grid::AbstractGrid, ids::AbstractVector) -> Bool

Whether `ids` can be written in `enc`. This is what `encoding = :auto` asks:
[`RangesEncoding`](@ref) is eligible exactly when the ids are sorted, unique,
and all cells of `grid`'s single level; [`ImplicitEncoding`](@ref) additionally
requires them to be the whole level; [`DenseEncoding`](@ref) always is, which
is what makes `:auto` total.

`ids` may be raw integers or typed cell ids.
"""
write_eligible(::DenseEncoding, ::AbstractGrid, ::AbstractVector) = true

write_eligible(::RangesEncoding, grid::AbstractGrid, ids::AbstractVector) =
    _sorted_unique_cells(grid, ids)

function write_eligible(::ImplicitEncoding, grid::AbstractGrid, ids::AbstractVector)
    length(ids) == ncells(grid) || return false
    _sorted_unique_cells(grid, ids) || return false
    return _rawid(grid, first(ids)) == idselect(grid, 0)
end

function _sorted_unique_cells(grid::AbstractGrid, ids::AbstractVector)
    previous = nothing
    for c in ids
        x = _rawid(grid, c)
        (x === nothing || !idvalid(grid, x)) && return false
        previous === nothing || x > previous || return false
        previous = x
    end
    return true
end

# A typed id from another level is not a cell of this grid, and says so by
# answering `nothing` rather than by handing over a raw id that would validate.
_rawid(grid::AbstractGrid, x::Integer) = convert(idtype(grid), x)
_rawid(grid::AbstractGrid, c::AbstractCellIndex) =
    level(c) == level(grid) ? convert(idtype(grid), rawid(c)) : nothing

"""
    idranges(grid::AbstractGrid, ids::AbstractVector; merge = :rank) -> Matrix

The `(n, 2)` inclusive-range array for a sorted, unique, single-level `ids`, one
row per run. `merge` chooses what counts as a run:

  - `:rank` — maximal runs of CONSECUTIVE CELLS. An interval is read back by
    counting the cells inside it, not by stepping through the integers, so a run
    may span integers that name nothing: at a Z7 digit rollover it always does,
    since a 3-bit slot holds eight values and a base-7 digit uses seven, and
    across a pentagon's deleted branch it may.
  - `:step` — runs of ids ADJACENT AS INTEGERS, at the level's unit increment.
    No interval can then span an id that names nothing, so a reader that counts
    well-formed digit strings rather than cells gets the same answer. It costs
    rows: the whole res-3 earth is 504 runs of at most 7 cells this way, and one
    single run the other.
  - `:mono` — runs of ids ADJACENT ON THE STRUCTURAL NUMBER LINE
    ([`idslot`](@ref)): each id is the next numeral after the one before, digit
    rollovers included. A run ends only where a cell is absent or an id names
    nothing, so no interval spans a phantom and a run is as long as the cells
    allow: 37 runs for the whole res-3 earth.

All three encode the same axis, and [`cellaxis`](@ref) reads any of them back
to it. The difference is interop and size. A reader that counts well-formed
digit strings rather than cells is right about `:step` and `:mono` intervals
and overcounts `:rank` ones. `:mono` is the rule of the Python IGEO7 writer and
what the published IGEO7 range stores hold; `:step` describes the same cells in
many more rows. Where every id is a cell, `:mono` and `:rank` are one rule.
`dggwrite` declares `ranges_count = "structural"` for an IGEO7 store written
with `:mono` or `:step` and `"existence"` for `:rank`
([`RANGES_COUNTS`](@ref)).

Throws a `DGGSFormatError` when `ids` is not [`write_eligible`](@ref) for
[`RangesEncoding`](@ref).

!!! note "Runs across a pentagon's deleted branch"
    Under `:rank` a structural-count reader overcounts an interval by the
    phantoms inside it — 4 116 against 3 432 on the whole res-3 level. The
    published IGEO7 range stores contain no such interval: their writer merges
    on the structural number line, where a phantom always ends a run.
"""
function idranges(grid::AbstractGrid, ids::AbstractVector; merge::Symbol=:rank)
    merge in (:mono, :rank, :step) || throw(ArgumentError(
        "the ranges merge rule is `:mono`, `:rank` or `:step`, not $(repr(merge))"))
    write_eligible(RangesEncoding(), grid, ids) || throw(DGGSFormatError(
        check=:not_range_eligible, declared=level(grid),
        detail="ranges encoding needs sorted, unique cell ids from level $(level(grid))."))
    I = idtype(grid)
    isempty(ids) && return Matrix{I}(undef, 0, 2)
    unit = merge === :step ? _idunit(grid) : nothing
    starts = I[]
    stops = I[]
    previous = _rawid(grid, first(ids))
    rank = idrank(grid, previous)
    push!(starts, previous)
    for k in 2:length(ids)
        x = _rawid(grid, ids[k])
        r = idrank(grid, x)
        run = r == rank + 1 && (unit === nothing || x - previous == unit) &&
              (merge !== :mono || idslot(grid, x) == idslot(grid, previous) + 1)
        run || (push!(stops, previous); push!(starts, x))
        previous = x
        rank = r
    end
    push!(stops, previous)
    return [starts stops]
end

# The id distance between two cells that are adjacent in canonical order with
# nothing rolling over between them — the level's unit increment, `2^(3(20-L))`
# for Z7 and 1 for HEALPix nested. Read off the first two cells of the level,
# which every grid with a hierarchical id orders as siblings.
function _idunit(grid::AbstractGrid)
    ncells(grid) >= 2 || return one(idtype(grid))
    return idselect(grid, 1) - idselect(grid, 0)
end

"""
    rangeindex(grid::AbstractGrid, ranges::AbstractMatrix)
        -> (starts, stops, rstart, offsets)

Validate an `(n, 2)` inclusive-range array and reduce it to the rank/select
dictionary the axis is read through: `rstart[i]` is the global rank of interval
`i`'s first cell, and `offsets[i]` the number of cells before it, with
`offsets[end]` the total.

Each row must be a non-empty interval and the rows must ascend and be disjoint;
anything else is a malformed store and throws a `DGGSFormatError` naming the row.
The whole thing is `O(n * level)` digit arithmetic over an array that is
kilobytes even for a store of tens of millions of cells, and it reads no data.
"""
function rangeindex(grid::AbstractGrid, ranges::AbstractMatrix)
    size(ranges, 2) == 2 || throw(DGGSFormatError(check=:invalid_ranges_shape,
        observed=size(ranges),
        detail="a ranges array is (n, 2) inclusive [start, stop] pairs, got " *
               "$(size(ranges, 1))x$(size(ranges, 2))."))
    I = idtype(grid)
    n = size(ranges, 1)
    starts = I[storedid(I, ranges[i, 1]) for i in 1:n]
    stops = I[storedid(I, ranges[i, 2]) for i in 1:n]
    rstart = Vector{Int}(undef, n)
    offsets = Vector{Int}(undef, n + 1)
    offsets[1] = 0
    for i in 1:n
        stops[i] >= starts[i] || throw(DGGSFormatError(check=:empty_range_row,
            declared=starts[i], observed=stops[i],
            detail="ranges row $i is empty: stop $(stops[i]) is below start $(starts[i])."))
        i == 1 || starts[i] > stops[i-1] || throw(DGGSFormatError(
            check=:overlapping_ranges, declared=stops[i-1], observed=starts[i],
            detail="ranges row $i starts at $(starts[i]), which does not follow " *
                   "the previous row's stop $(stops[i-1]); rows must ascend and " *
                   "be disjoint."))
        rstart[i] = idrank(grid, starts[i])
        offsets[i+1] = offsets[i] + idcount_between(grid, starts[i], stops[i])
    end
    return starts, stops, rstart, offsets
end

"""
    validate_ranges(grid::AbstractGrid, ranges::AbstractMatrix, declared::Integer;
        ranges_count = nothing)

Check an `(n, 2)` inclusive-range array against the length the store declares
for its data arrays, and throw a `DGGSFormatError` naming the failure otherwise.

[`rangeindex`](@ref)'s structural checks, and then the normative one: the total
cell count is `declared`. That last comparison is what catches an
expansion-semantics disagreement (an exclusive `stop`, a wrong step) before a
single data byte is read. `ranges_count` is the store's declared count model,
one of [`RANGES_COUNTS`](@ref) or `nothing`; see [`checkrangescount`](@ref).
"""
function validate_ranges(grid::AbstractGrid, ranges::AbstractMatrix, declared::Integer;
    ranges_count::Union{Symbol,Nothing}=nothing)
    starts, stops, _, offsets = rangeindex(grid, ranges)
    checkrangescount(grid, starts, stops, offsets[end], declared, ranges_count)
    return nothing
end

"""
    checkrangescount(grid, starts, stops, total, declared, ranges_count)

Check the existence count `total` of the intervals `starts[i]:stops[i]`
against the `declared` length of the data, under the store's declared count
model `ranges_count` (one of [`RANGES_COUNTS`](@ref), or `nothing` when the
store does not say).

An `:existence` store is checked with [`checkcount`](@ref). A `:structural`
store is read the same way when its intervals hold no phantom slots, because
the two counts then agree. When they do hold phantom slots, the data arrays
carry a value for each of them and the axis of cells no longer lines up with
the data, so this throws `DGGSFormatError(check = :structural_phantom_slots)`;
reading such a store needs a data view that skips those slots, which this
reader does not have yet. A store that declares no count model and whose
length matches only the structural count gets the same error, because that is
the cause of the mismatch, rather than a bare `:count_mismatch`.
"""
function checkrangescount(grid::AbstractGrid, starts::AbstractVector,
    stops::AbstractVector, total::Integer, declared::Union{Integer,Nothing},
    ranges_count::Union{Symbol,Nothing})
    ranges_count === nothing || ranges_count in RANGES_COUNTS || throw(ArgumentError(
        "a ranges count is one of $(RANGES_COUNTS), not $(repr(ranges_count))"))
    mismatch = declared !== nothing && total != declared
    if ranges_count === :structural || (ranges_count === nothing && mismatch)
        structural = 0
        for i in eachindex(starts, stops)
            structural += structural_count_between(grid, starts[i], stops[i])
        end
        phantoms = structural - total
        if phantoms != 0 && (ranges_count === :structural || structural == declared)
            what = ranges_count === :structural ?
                   "the store counts its ranges on the structural line" :
                   "the store declares no `ranges_count`, and its length " *
                   "$declared is the structural count of its ranges, not the " *
                   "existence count $total"
            throw(DGGSFormatError(check=:structural_phantom_slots,
                declared=declared === nothing ? structural : Int(declared),
                observed=Int(total),
                detail="$what. $phantoms positions inside its intervals are " *
                       "pentagon deleted-branch slots that name no cell of level " *
                       "$(level(grid)), and the data arrays hold a value for each. " *
                       "An axis of cells alone cannot skip those slots: `dggread` " *
                       "reads such a store through a data view that does, and " *
                       "`cellaxis` builds its cells with the existence count as " *
                       "`declared_length`. Ranges written with `merge = :mono` or " *
                       "`:step` never cross such a slot."))
        end
    end
    declared === nothing || checkcount(grid, total, declared)
    return nothing
end

"""
    slotpositions(grid::AbstractGrid, starts, stops, cells) -> Vector{Int}

The 1-based store index of each cell in a ranges layout counted on the
structural line, where every interval keeps a slot for each well-formed digit
string, including those under a pentagon's deleted digit (`ranges_count =
"structural"` with phantom slots). `cells` are the cells inside the intervals,
in order, as typed cells or raw ids.

A cell's index is the slots of the intervals before its own plus its distance
from its interval's start on the structural line ([`idslot`](@ref)). The
indices ascend, and the store indices no cell takes are the phantom slots.
"""
function slotpositions(grid::AbstractGrid, starts::AbstractVector,
    stops::AbstractVector, cells)
    positions = Int[]
    sizehint!(positions, length(cells))
    rest = Iterators.Stateful(cells)
    before = 0
    for (a, b) in zip(starts, stops)
        base = before - idslot(grid, a)
        for _ in 1:idcount_between(grid, a, b)
            c = popfirst!(rest)
            push!(positions, base + idslot(grid, c isa Integer ? c : rawid(c)) + 1)
        end
        before += structural_count_between(grid, a, b)
    end
    isempty(rest) || throw(ArgumentError(
        "more cells than the intervals hold: the cells and the ranges disagree"))
    return positions
end

"""
    checkcount(grid::AbstractGrid, total::Integer, declared::Integer)

Throw unless a closed-form cell count matches the length the store declares.
"""
function checkcount(grid::AbstractGrid, total::Integer, declared::Integer)
    total == declared || throw(DGGSFormatError(check=:count_mismatch,
        declared=Int(declared), observed=Int(total),
        detail="the cell axis holds $total cells of level $(level(grid)) but " *
               "the store declares $declared; the axis and the data disagree."))
    return nothing
end

end # module Encodings
