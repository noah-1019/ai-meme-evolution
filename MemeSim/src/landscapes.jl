# Fitness landscapes and the class (Hamming-distance) representation.
#
# A meme with L propositions is summarized by k = number of false propositions.
# With fitness depending only on k and copying errors independent across
# sites, the class counts are a sufficient statistic: the whole simulation can
# be run on L+1 numbers instead of N bit strings.

abstract type Landscape end

"""Each true proposition multiplies fitness by r: f(k) = r^(-k) (Section 4.2)."""
struct Multiplicative <: Landscape
    r::Float64
end

"""Only the fully true meme is favored: f(0) = σ, f(k>0) = 1 (Section 4.3)."""
struct SinglePeak <: Landscape
    σ::Float64
end

"""No selection: f(k) = 1."""
struct Flat <: Landscape end

fitness(ls::Multiplicative, k, L) = ls.r^(-k)
fitness(ls::SinglePeak, k, L) = k == 0 ? ls.σ : 1.0
fitness(::Flat, k, L) = 1.0

"""Fitness of classes k = 0..L as a vector (index k+1)."""
fitness_vector(ls::Landscape, L::Integer) = [fitness(ls, k, L) for k in 0:L]

function _binompdf_vec(n::Integer, p::Real)
    # pmf of Binomial(n, p) at 0..n, computed in log space for stability
    out = zeros(Float64, n + 1)
    if p <= 0
        out[1] = 1.0
        return out
    elseif p >= 1
        out[end] = 1.0
        return out
    end
    lp, lq = log(p), log1p(-p)
    lf = cumsum([0.0; log.(1:n)])          # log factorials, lf[m+1] = log(m!)
    for x in 0:n
        out[x+1] = exp(lf[n+1] - lf[x+1] - lf[n-x+1] + x * lp + (n - x) * lq)
    end
    return out
end

"""
    class_mutation_matrix(L, μ, ν)

Column-stochastic (L+1)×(L+1) matrix M with M[k'+1, k+1] = P(child in class
k' | parent in class k). A class-k parent has L-k true sites, each corrupted
with probability μ (i new errors), and k false sites, each corrected with
probability ν (j corrections), so k' = k + i - j.
"""
function class_mutation_matrix(L::Integer, μ::Real, ν::Real)
    M = zeros(Float64, L + 1, L + 1)
    for k in 0:L
        pi = _binompdf_vec(L - k, μ)       # i = 0..L-k new errors
        pj = _binompdf_vec(k, ν)           # j = 0..k corrections
        for i in 0:(L-k), j in 0:k
            w = pi[i+1] * pj[j+1]
            w == 0 && continue
            M[k+i-j+1, k+1] += w
        end
    end
    return M
end

class_mutation_matrix(L::Integer, x::Rates) = class_mutation_matrix(L, x.μ, x.ν)

"""
    class_step(x, f, M)

One generation of the deterministic (infinite-population) class model:
x' = M (f ∘ x) / Σ f∘x. This is the discrete-time quasispecies equation.
"""
function class_step(x::AbstractVector, f::AbstractVector, M::AbstractMatrix)
    y = M * (f .* x)
    return y ./ sum(y)
end

"""Iterate the class model to convergence from the all-true state."""
function class_equilibrium_iterate(f, M; tol=1e-13, maxiter=1_000_000)
    x = zeros(length(f)); x[1] = 1.0
    for _ in 1:maxiter
        xn = class_step(x, f, M)
        if maximum(abs.(xn .- x)) < tol
            return xn
        end
        x = xn
    end
    return x
end

"""
    class_equilibrium_eigen(f, M)

Equilibrium as the Perron eigenvector of W = M·diag(f) (Section 4.5).
Returns (x, λ₀) with x normalized to sum 1 and λ₀ the mean fitness.
"""
function class_equilibrium_eigen(f, M)
    W = M * Diagonal(f)
    E = eigen(W)
    i = argmax(real.(E.values))
    v = real.(E.vectors[:, i])
    v = abs.(v) ./ sum(abs.(v))
    return v, real(E.values[i])
end
