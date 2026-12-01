# Closed-form and mean-field results. Section numbers refer to
# "Truth Under Copying: The Derivations From First Principles".

# ---------------------------------------------------------------------------
# Derivation 1: one proposition (Section 3)
# ---------------------------------------------------------------------------

"""
    recursion(p, r, μ, ν)

One generation of selection then mutation (Section 3.4):

    p' = [r p (1-μ) + (1-p) ν] / [r p + (1-p)]
"""
recursion(p, r, μ, ν) = (r * p * (1 - μ) + (1 - p) * ν) / (r * p + (1 - p))

"""
    Fpoly(p, r, μ, ν)

Fixed-point polynomial (Section 3.5): F(p) = (r-1)p² + (1 - r + rμ + ν)p - ν.
F(p) = w̄(p)·[p - g(p)], so F < 0 means truth rises next generation.
"""
Fpoly(p, r, μ, ν) = (r - 1) * p^2 + (1 - r + r * μ + ν) * p - ν

"""
    pstar(r, μ, ν)

Equilibrium truth fraction: the unique root of F in [0, 1] (Section 3.8).
Special cases handled exactly: r = 1 gives ν/(μ+ν); ν = 0 gives the
threshold solution max(0, 1 - rμ/(r-1)).
"""
function pstar(r::Real, μ::Real, ν::Real)
    if ν == 0
        return r * (1 - μ) > 1 ? 1 - r * μ / (r - 1) : 0.0
    end
    if abs(r - 1) < 1e-12
        return ν / (μ + ν)
    end
    a = r - 1
    b = 1 - r + r * μ + ν
    c = -ν
    D = b^2 - 4a * c
    sq = sqrt(max(D, 0.0))
    # numerically stable pair of roots
    q = -(b + copysign(sq, b)) / 2
    roots = [clamp(x, 0.0, 1.0) for x in (q / a, c / q) if -1e-12 <= x <= 1 + 1e-12]
    isempty(roots) && error("no root of F in [0,1] for r=$r, μ=$μ, ν=$ν")
    length(roots) == 1 && return roots[1]
    # Two roots in [0,1] happens only at μ = 0 with r < 1, where p = 1 is an
    # unstable fixed point. Return the stable one (F crosses zero upward).
    return argmax(x -> Fp(x, r, μ, ν), roots)
end

pstar(r::Real, x::Rates) = pstar(r, x.μ, x.ν)

"""Threshold corruption rate with no correction: μ_c = 1 - 1/r (Section 3.7)."""
mu_threshold(r) = 1 - 1 / r

"""Expected accurate descendants of a rare true copy: R₀ = r(1-μ)."""
R0(r, μ) = r * (1 - μ)

# ---------------------------------------------------------------------------
# Derivation 3: adding AI (Section 5)
# ---------------------------------------------------------------------------

"""∂F/∂p, positive at the physical root (Section 5.2)."""
Fp(p, r, μ, ν) = 2 * (r - 1) * p + 1 - r + r * μ + ν

dpstar_dmu(r, μ, ν) = (p = pstar(r, μ, ν); -r * p / Fp(p, r, μ, ν))
dpstar_dnu(r, μ, ν) = (p = pstar(r, μ, ν); (1 - p) / Fp(p, r, μ, ν))
dpstar_dr(r, μ, ν) = (p = pstar(r, μ, ν); p * (1 - μ - p) / Fp(p, r, μ, ν))

"""Equilibrium truth fraction of a mixed ecosystem at its current α."""
pstar_alpha(e::Ecosystem) = pstar(e.r, effective_rates(e))

"""
    dpstar_dalpha(e)

Chain rule along the mixing line (Section 5.3):
dp*/dα = [(1-p*)(ν_A-ν_H) - r p*(μ_A-μ_H)] / F_p.
"""
function dpstar_dalpha(e::Ecosystem)
    x = effective_rates(e)
    p = pstar(e.r, x)
    num = (1 - p) * (e.ai.ν - e.human.ν) - e.r * p * (e.ai.μ - e.human.μ)
    return num / Fp(p, e.r, x.μ, x.ν)
end

"""
    ai_helps_margin(e)

Left minus right side of the "AI helps" condition
(1-p*)(ν_A-ν_H) > r p*(μ_A-μ_H). Positive means more AI raises truth.
"""
function ai_helps_margin(e::Ecosystem)
    p = pstar_alpha(e)
    return (1 - p) * (e.ai.ν - e.human.ν) - e.r * p * (e.ai.μ - e.human.μ)
end

"""
    alpha_c(r, μH, μA)

Critical AI fraction with no correction (Section 5.4):
α_c = (1 - 1/r - μ_H) / (μ_A - μ_H). Returns Inf if the AI never pushes the
system over the threshold.
"""
function alpha_c(r, μH, μA)
    μA > μH || return Inf
    return (1 - 1 / r - μH) / (μA - μH)
end

# ---------------------------------------------------------------------------
# Derivation 2: Eigen's single-peak threshold (Section 4)
# ---------------------------------------------------------------------------

"""
    master_singlepeak(σ, μ, L)

Equilibrium master-sequence fraction on the single-peak landscape with no
back-mutation: x* = max(0, (σQ - 1)/(σ - 1)), Q = (1-μ)^L (Section 4.3).
"""
function master_singlepeak(σ, μ, L)
    Q = (1 - μ)^L
    return max(0.0, (σ * Q - 1) / (σ - 1))
end

"""Exact single-peak threshold: σ(1-μ)^L = 1  ⇒  μ_c = 1 - σ^(-1/L)."""
mu_c_singlepeak(σ, L) = 1 - σ^(-1 / L)

"""Eigen's approximation μ_c ≈ ln σ / L (Section 4.4)."""
mu_c_singlepeak_approx(σ, L) = log(σ) / L

# ---------------------------------------------------------------------------
# Derivation 4: information loss (Section 6)
# ---------------------------------------------------------------------------

"""Half-life of a fact in copies: ln 2 / |ln(1-μ-ν)| (Section 6.2)."""
fact_halflife(μ, ν) = log(2) / abs(log(1 - μ - ν))

_h(x) = (x <= 0 || x >= 1) ? 0.0 : -x * log2(x) - (1 - x) * log2(1 - x)

"""
    mutual_information(n, μ, ν, p0)

I(X₀; Xₙ) in bits for the two-state copying chain started true with
probability p0 (Section 6.5).
"""
function mutual_information(n, μ, ν, p0)
    λ = 1 - μ - ν
    πT = ν / (μ + ν)
    a = πT + (1 - πT) * λ^n
    b = πT * (1 - λ^n)
    q = p0 * a + (1 - p0) * b
    return _h(q) - (p0 * _h(a) + (1 - p0) * _h(b))
end

# ---------------------------------------------------------------------------
# Finite-population checks (Stage 2)
# ---------------------------------------------------------------------------

"""
    invasion_probability(R)

Survival probability of a Galton–Watson branching process with Poisson(R)
offspring: the root π > 0 of 1 - π = exp(-Rπ), or 0 if R ≤ 1. In a large
Wright–Fisher population a single rare true copy leaves Poisson(r) children,
each accurate with probability 1-μ, so R = r(1-μ).
"""
function invasion_probability(R)
    R <= 1 && return 0.0
    π = 1.0
    for _ in 1:200          # Newton on f(π) = 1 - π - exp(-Rπ)
        f = 1 - π - exp(-R * π)
        df = -1 + R * exp(-R * π)
        π_new = π - f / df
        abs(π_new - π) < 1e-14 && return π_new
        π = π_new
    end
    return π
end

"""
    haigh_n0(N, U, s)

Expected size of the least-loaded class at mutation–selection balance,
n₀ = N·exp(-U/s), with genomic error rate U = Lμ and cost s per false
proposition (Haigh 1978). The ratchet clicks quickly when n₀ is small.
"""
haigh_n0(N, U, s) = N * exp(-U / s)

# ---------------------------------------------------------------------------
# Limited attention (Stage 4)
# ---------------------------------------------------------------------------

"""
    attention_selection_prob(p, r, S)

Probability that an agent with a full screen of S posts, each independently
true with probability p, reshares a true post when it picks a post with
probability proportional to fitness (true r, false 1):

    s_S(p) = Σ_T Binom(S, p)(T) · rT / (rT + S - T)

s_1(p) = p (no choice, so no selection) and s_∞(p) = rp/(rp + 1 - p).
"""
function attention_selection_prob(p, r, S::Integer)
    S >= 1 || throw(ArgumentError("S ≥ 1"))
    pmf = _binompdf_vec(S, p)
    total = 0.0
    for T in 1:S
        total += pmf[T+1] * r * T / (r * T + S - T)
    end
    return total
end

"""Unlimited attention (S → ∞): s_∞(p) = rp / (rp + 1 - p)."""
attention_selection_prob(p, r, ::Nothing) = r * p / (r * p + 1 - p)

"""
    pstar_attention(r, rates, S; p_new, q0)

Mean-field truth fraction of posts in the limited-attention model: a fraction
p_new of posts are new claims (true with probability q0); the rest are
reshares chosen from an S-post screen and copied through `rates`.
Pass `S = nothing` for unlimited attention.
"""
function pstar_attention(r, rates::Rates, S::Union{Integer,Nothing}; p_new=0.05, q0=0.5,
                         iters=10_000)
    p = 0.5
    for _ in 1:iters
        s = attention_selection_prob(p, r, S)
        pn = p_new * q0 + (1 - p_new) * ((1 - rates.μ) * s + rates.ν * (1 - s))
        abs(pn - p) < 1e-13 && return pn
        p = pn
    end
    return p
end
