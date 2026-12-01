# Finite populations, Moran dynamics (Stage 2).
#
# Moran: overlapping generations. One event = one birth and one death:
#   * a parent is chosen with probability ∝ fitness,
#   * its copy is mutated (class drawn from the parent's column of M),
#   * a uniformly random individual dies and is replaced by the copy.
# N events make one generation. The deterministic fixed point is the same as
# Wright–Fisher's (the expected change per event is ∝ g(p) - p), but the
# drift variance per generation is twice as large, so the effective population
# size is about N/2.

function _sample_from(rng, K::MutationKernel, j::Int)
    s = K.supp[j]
    length(s) == 1 && return s[1]
    u = rand(rng)
    acc = 0.0
    @inbounds for i in s
        acc += K.M[i, j]
        u < acc && return i
    end
    return last(s)
end

"""
    moran_generation!(rng, pop, f, K)

N Moran birth–death events in place.
"""
function moran_generation!(rng::AbstractRNG, pop::ClassPop, f::AbstractVector,
                           K::MutationKernel)
    N = popsize(pop)
    n = pop.n
    @inbounds for _ in 1:N
        for i in eachindex(pop.w)
            pop.w[i] = f[i] * n[i]
        end
        parent = sample_categorical(rng, pop.w)
        child = _sample_from(rng, K, parent)
        dead = sample_categorical(rng, n)
        n[dead] -= 1
        n[child] += 1
    end
    return pop
end
