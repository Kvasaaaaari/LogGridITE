# VectorInterface shim for Telum tensors (TELUM-1 Phase 0, T3).
#
# `AbstractTLArray <: AbstractArray`, so without these methods VectorInterface
# would apply its `AbstractArray` implementations, which index elements and
# write in place; Telum's `q[i]` indexes sectors and `TLArray` has no
# `setindex!`.  KrylovKit 0.8.3 (the version `env/telum` resolves, see
# `docs/telum_migration.md` §7) calls only the out-of-place and `!!` methods
# below on the generic (non-`Array`) path.  The in-place methods throw so that
# any other caller fails loudly instead of falling back to element access.

using LinearAlgebra
using Telum
using VectorInterface
import VectorInterface as VI

_eager(x::TLArray) = x
_eager(x::TLArrayView) = copy(x)
_num(α::Number, ::Type{T}) where {T} = α isa VI.One ? one(T) : α isa VI.Zero ? zero(T) : α

VI.scalartype(::Type{<:AbstractTLArray{T}}) where {T} = T

# Zero tensor with the sectors, leg data and spaces of `x`.  Its element type is
# `promote_type(eltype(x), S)`: KrylovKit only asks for S at least as wide as
# the scalar type of `x`, so this equals S in practice.
VI.zerovector(x::AbstractTLArray, ::Type{S}) where {S<:Number} = _eager(x * zero(S))
VI.zerovector!!(x::AbstractTLArray) = VI.zerovector(x)
VI.zerovector!!(x::AbstractTLArray, ::Type{S}) where {S<:Number} = VI.zerovector(x, S)

VI.scale(x::AbstractTLArray, α::Number) =
    α isa VI.One ? _eager(x) : _eager(x * _num(α, VI.scalartype(x)))
VI.scale!!(x::AbstractTLArray, α::Number) = VI.scale(x, α)
VI.scale!!(y::AbstractTLArray, x::AbstractTLArray, α::Number) = VI.scale(x, α)

VI.add(y::AbstractTLArray, x::AbstractTLArray, α::Number, β::Number) =
    _eager(VI.scale(y, β) + VI.scale(x, α))
VI.add!!(y::AbstractTLArray, x::AbstractTLArray, α::Number, β::Number) = VI.add(y, x, α, β)

# Full contraction of conj(x) with y: Telum pairs every leg by tags, plev and
# direction.  A leg that fails to pair leaves a rank > 0 result and `[]` throws.
VI.inner(x::AbstractTLArray, y::AbstractTLArray) = (x' * y)[]

_no_inplace(f) = throw(ArgumentError("$f is not available for Telum tensors (immutable sectors); " *
                                     "use the out-of-place or !! method"))
VI.zerovector!(::AbstractTLArray) = _no_inplace(VI.zerovector!)
VI.scale!(::AbstractTLArray, ::Number) = _no_inplace(VI.scale!)
VI.scale!(::AbstractTLArray, ::AbstractTLArray, ::Number) = _no_inplace(VI.scale!)
VI.add!(::AbstractTLArray, ::AbstractTLArray, ::Number, ::Number) = _no_inplace(VI.add!)
