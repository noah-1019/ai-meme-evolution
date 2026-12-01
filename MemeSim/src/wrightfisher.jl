# Finite populations, Wright–Fisher dynamics (Stage 2).
#
# Wright–Fisher: non-overlapping generations. All N offspring are drawn at once:
#   1. parents:  counts per class ~ Multinomial(N, f_k n_k / Σ f n)   (selection)
#   2. children: offspring of class-k parents spread over classes as
#                Multinomial(parents_k, M[:, k])                       (mutation)
# Both steps are exact, and the cost per generation is independent of N.

"""
    ClassPop

A finite population summarized by class counts n[k+1] = number of memes with
k false propositions, k = 0..L.
"""
mutable struct ClassPop
    n::Vector{Int}
    L::Int
    # work buffers
    parents::Vector{Int}
    newn::Vector{Int}
    tmp::Vector{Int}
    w::Vector{Float64}
end

ClassPop(n::Vector{Int}) = ClassPop(n, length(n) - 1, zeros(Int, length(n)),
                                    zeros(Int, length(n)), zeros(Int, length(n)),
                                    zeros(Float64, length(n)))

"""Population of N fully true memes with L propositions."""
function alltrue_pop(N::Integer, L::Integer)
    n = zeros(Int, L + 1)
    n[1] = N
    return ClassPop(n)
end

popsize(p::ClassPop) = sum(p.n)

"""Fraction of all propositions in the population that are true."""
truth_fraction(p::ClassPop) = 1 - sum((k) * p.n[k+1] for k in 0:p.L) / (p.L * popsize(p))

"""Fraction of memes that are fully true (class 0, the master sequence)."""
master_fraction(p::ClassPop) = p.n[1] / popsize(p)

"""Smallest occupied class: the 'least-loaded class' of Muller's ratchet."""
min_class(p::ClassPop) = findfirst(>(0), p.n) - 1

# Support (first:last nonzero row) of each column of M, so that the multinomial
# for a class only loops over classes its offspring can reach.
function column_support(M::AbstractMatrix; tol=1e-300)
    [begin
         col = view(M, :, j)
         a = findfirst(>(tol), col)
         b = findlast(>(tol), col)
         a:b
     end for j in axes(M, 2)]
end

"""
    MutationKernel(M)

Class mutation matrix plus the support of each column (precomputed once).
"""
struct MutationKernel
    M::Matrix{Float64}
    supp::Vector{UnitRange{Int}}
end
MutationKernel(M::Matrix{Float64}) = MutationKernel(M, column_support(M))
MutationKernel(L::Integer, x::Rates) = MutationKernel(class_mutation_matrix(L, x))

"""
    wf_generation!(rng, pop, f, K)

One Wright–Fisher generation (selection then mutation) in place.
"""
function wf_generation!(rng::AbstractRNG, pop::ClassPop, f::AbstractVector,
                        K::MutationKernel)
    N = popsize(pop)
    @inbounds for i in eachindex(pop.w)
        pop.w[i] = f[i] * pop.n[i]
    end
    randmultinomial!(pop.parents, rng, N, pop.w)
    fill!(pop.newn, 0)
    @inbounds for j in eachindex(pop.parents)
        np = pop.parents[j]
        np == 0 && continue
        s = K.supp[j]
        if length(s) == 1
            pop.newn[s[1]] += np
            continue
        end
        out = view(pop.tmp, 1:length(s))
        randmultinomial!(out, rng, np, view(K.M, s, j))
        for (t, i) in enumerate(s)
            pop.newn[i] += out[t]
        end
    end
    copyto!(pop.n, pop.newn)
    return pop
end

"""
    simulate_classpop(rng; N, L, landscape, rates, generations, method=:wf,
                      record_every=1, init=nothing)

Run a finite population and record, every `record_every` generations, the
truth fraction, the master fraction and the least-loaded class.
`method` is `:wf` (Wright–Fisher) or `:moran` (N birth–death events per
generation).
"""
function simulate_classpop(rng::AbstractRNG; N::Integer, L::Integer=1,
                           landscape::Landscape, rates::Rates, generations::Integer,
                           method::Symbol=:wf, record_every::Integer=1,
                           init::Union{Nothing,Vector{Int}}=nothing)
    pop = init === nothing ? alltrue_pop(N, L) : ClassPop(copy(init))
    f = fitness_vector(landscape, L)
    K = MutationKernel(L, rates)
    nrec = generations ÷ record_every + 1
    t = Int[]; truth = Float64[]; master = Float64[]; minc = Int[]
    sizehint!(t, nrec); sizehint!(truth, nrec)
    push!(t, 0); push!(truth, truth_fraction(pop)); push!(master, master_fraction(pop))
    push!(minc, min_class(pop))
    step! = method === :wf ? wf_generation! :
            method === :moran ? moran_generation! :
            throw(ArgumentError("method must be :wf or :moran"))
    for g in 1:generations
        step!(rng, pop, f, K)
        if g % record_every == 0
            push!(t, g); push!(truth, truth_fraction(pop))
            push!(master, master_fraction(pop)); push!(minc, min_class(pop))
        end
    end
    return (t=t, truth=truth, master=master, minclass=minc, final=pop)
end

"""
    extinction_time(rng; N, r, μ, tmax, method=:wf)

One proposition, no correction (ν = 0), started all true. Returns the
generation at which the last true copy is lost, or `tmax + 1` if truth is
still present at `tmax` (a censored run).
"""
function extinction_time(rng::AbstractRNG; N::Integer, r::Real, μ::Real,
                         tmax::Integer, method::Symbol=:wf)
    pop = alltrue_pop(N, 1)
    f = fitness_vector(Multiplicative(r), 1)
    K = MutationKernel(1, Rates(μ, 0.0))
    step! = method === :wf ? wf_generation! : moran_generation!
    for g in 1:tmax
        step!(rng, pop, f, K)
        pop.n[1] == 0 && return g
    end
    return tmax + 1
end

"""
    invasion_trial(rng; N, r, μ, target=0.1, tmax=10_000)

A single true copy in a population of N false copies, ν = 0. Returns `true`
if truth reaches a fraction `target` of the population (it has escaped
early extinction), `false` if it dies out first.
"""
function invasion_trial(rng::AbstractRNG; N::Integer, r::Real, μ::Real,
                        target::Real=0.1, tmax::Integer=10_000)
    pop = ClassPop([1, N - 1])
    f = fitness_vector(Multiplicative(r), 1)
    K = MutationKernel(1, Rates(μ, 0.0))
    for _ in 1:tmax
        wf_generation!(rng, pop, f, K)
        pop.n[1] == 0 && return false
        pop.n[1] >= target * N && return true
    end
    return true
end

"""
    ratchet_run(rng; N, U, s, L=600, generations, burnin)

Muller's ratchet. Each false proposition multiplies fitness by (1 - s); each
copy adds Binomial(L - k, U/L) ≈ Poisson(U) new errors; no correction.
The population starts at the deterministic mutation–selection balance
(Poisson(U/s) errors per meme). Returns the number of ratchet clicks (losses
of the least-loaded class) per generation after burn-in, plus the
trajectory of the least-loaded class.
"""
function ratchet_run(rng::AbstractRNG; N::Integer, U::Real, s::Real, L::Integer=600,
                     generations::Integer=2000, burnin::Integer=200)
    λ = U / s
    # deterministic balance: Poisson(λ) class distribution
    probs = [exp(-λ + k * log(λ) - sum(log.(1:k); init=0.0)) for k in 0:L]
    n0 = randmultinomial(rng, N, probs)
    pop = ClassPop(n0)
    f = fitness_vector(Multiplicative(1 / (1 - s)), L)
    K = MutationKernel(L, Rates(U / L, 0.0))
    traj = Int[]
    for g in 1:(burnin+generations)
        wf_generation!(rng, pop, f, K)
        g > burnin && push!(traj, min_class(pop))
        if min_class(pop) > L - 50
            error("ratchet ran out of sites; increase L")
        end
    end
    clicks = traj[end] - traj[1]
    return (rate=clicks / (generations - 1), clicks=clicks, minclass=traj)
end
