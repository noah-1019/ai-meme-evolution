# Exact random samplers built on Random's rand/randn.
#
# The standard library has no binomial sampler, and the population simulations
# need one that is exact (the counts near extinction are small, so a normal
# approximation would be wrong exactly where it matters) and fast for large n
# (Wright–Fisher draws Binomial(N, p) with N up to 10^5 every generation).

"""
    randgamma(rng, a)

Gamma(a, 1) random variate, Marsaglia–Tsang (2000) squeeze method.
For a < 1 uses the boost Gamma(a) = Gamma(a + 1) * U^(1/a).
"""
function randgamma(rng::AbstractRNG, a::Real)
    a = Float64(a)
    a > 0 || throw(ArgumentError("shape must be positive"))
    if a < 1
        u = rand(rng)
        return randgamma(rng, a + 1.0) * u^(1 / a)
    end
    d = a - 1 / 3
    c = 1 / sqrt(9d)
    while true
        x = randn(rng)
        v = 1 + c * x
        v <= 0 && continue
        v = v^3
        u = rand(rng)
        if u < 1 - 0.0331 * x^4 || log(u) < 0.5 * x^2 + d * (1 - v + log(v))
            return d * v
        end
    end
end

"""
    randbeta(rng, a, b)

Beta(a, b) random variate as X / (X + Y) with X ~ Gamma(a), Y ~ Gamma(b).
"""
function randbeta(rng::AbstractRNG, a::Real, b::Real)
    x = randgamma(rng, a)
    y = randgamma(rng, b)
    return x / (x + y)
end

"""
    randbinomial(rng, n, p)

Exact Binomial(n, p) random variate.

* Small mean (n·min(p,1-p) < 30): inversion, walking up the pmf with the
  recurrence P(x+1)/P(x) = (n-x)/(x+1) · p/(1-p).
* Large mean: Knuth's order-statistic recursion. The a-th smallest of n
  uniforms, a = 1 + n÷2, is Beta(a, n+1-a). Conditioning on it splits the
  problem into a binomial on about half the trials, so the depth is O(log n).
"""
function randbinomial(rng::AbstractRNG, n::Integer, p::Real)
    n <= 0 && return 0
    p <= 0 && return 0
    p >= 1 && return Int(n)
    if p > 0.5
        return Int(n) - randbinomial(rng, n, 1 - p)
    end
    if n * p < 30
        return _binv(rng, Int(n), Float64(p))
    end
    a = 1 + n ÷ 2
    b = n + 1 - a
    X = randbeta(rng, a, b)
    if X >= p
        return randbinomial(rng, a - 1, p / X)
    else
        return a + randbinomial(rng, b - 1, (p - X) / (1 - X))
    end
end

# Inversion for small n*p (p <= 0.5).
function _binv(rng::AbstractRNG, n::Int, p::Float64)
    q = 1 - p
    s = p / q
    a = (n + 1) * s
    r = q^n
    u = rand(rng)
    x = 0
    while u > r
        u -= r
        x += 1
        x > n && return _binv(rng, n, p)   # round-off: retry (vanishingly rare)
        r *= (a / x - s)
    end
    return x
end

"""
    randmultinomial!(out, rng, n, probs)

Multinomial(n, probs) by sequential conditional binomials:
count_i ~ Binomial(remaining n, p_i / remaining probability mass).
`probs` need not be normalized.
"""
function randmultinomial!(out::AbstractVector{Int}, rng::AbstractRNG, n::Integer,
                          probs::AbstractVector{<:Real})
    fill!(out, 0)
    remaining_n = Int(n)
    remaining_p = sum(probs)
    for i in eachindex(probs)
        remaining_n == 0 && break
        pi = probs[i]
        if i == lastindex(probs) || remaining_p <= pi
            out[i] = remaining_n
            break
        end
        c = pi <= 0 ? 0 : randbinomial(rng, remaining_n, pi / remaining_p)
        out[i] = c
        remaining_n -= c
        remaining_p -= pi
    end
    return out
end

randmultinomial(rng::AbstractRNG, n::Integer, probs::AbstractVector{<:Real}) =
    randmultinomial!(zeros(Int, length(probs)), rng, n, probs)

"""
    sample_categorical(rng, w)

Index i drawn with probability w[i] / sum(w). Linear scan; fine for the short
vectors used here (class distributions, neighbor lists, screens).
"""
function sample_categorical(rng::AbstractRNG, w::AbstractVector{<:Real})
    total = sum(w)
    u = rand(rng) * total
    acc = 0.0
    for i in eachindex(w)
        acc += w[i]
        u < acc && return i
    end
    return lastindex(w)
end
