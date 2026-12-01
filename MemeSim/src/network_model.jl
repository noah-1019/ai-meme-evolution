# Copying on a social network with human and AI agents (Stage 3).
#
# Each node holds one meme (its class k = number of false propositions).
# Asynchronous "death–birth" imitation dynamics; one update:
#   1. pick a focal node i uniformly at random,
#   2. i picks a neighbor j with probability ∝ fitness of j's meme (selection),
#   3. i replaces its meme with a copy of j's, made through i's own channel:
#      AI nodes copy with (μ_A, ν_A), human nodes with (μ_H, ν_H) (mutation).
# N updates make one generation. A fraction α of nodes are AI, so a fraction
# α of copy events pass through the AI channel, matching Derivation 3.
# On the complete graph the expected change per update reduces to the
# mean-field recursion, so p* is the Stage-1 prediction.

"""
    simulate_network(rng, g; L=1, landscape, human, ai, α, placement=:random,
                     generations, burnin, init=:alltrue)

Returns a NamedTuple with the time-averaged truth fraction after burn-in
(`truth`), the truth fraction among AI and human nodes, the excess
same-state edge fraction (`clustering`, L = 1 only: observed fraction of
edges joining nodes in the same state minus the fraction expected under
random mixing) and the truth time series.
"""
function simulate_network(rng::AbstractRNG, g::Graph; L::Integer=1,
                          landscape::Landscape, human::Rates, ai::Rates, α::Real,
                          placement::Symbol=:random, generations::Integer=1000,
                          burnin::Integer=300, init::Symbol=:alltrue)
    N = length(g)
    isai = assign_ai(rng, g, α; placement=placement)
    f = fitness_vector(landscape, L)
    Kh = MutationKernel(L, human)
    Ka = MutationKernel(L, ai)
    state = init === :alltrue ? zeros(Int, N) : rand(rng, 0:L, N)
    counts = zeros(Int, L + 1)          # used on the complete graph
    for s in state
        counts[s+1] += 1
    end
    w = zeros(Float64, L + 1)
    nbw = Float64[]
    series = Float64[]
    acc_truth = 0.0; acc_ai = 0.0; acc_hum = 0.0; acc_clu = 0.0; nacc = 0
    nai = count(isai)
    for gen in 1:generations
        for _ in 1:N
            i = rand(rng, 1:N)
            si = state[i]
            if g.complete
                # choose among the other N-1 nodes by class
                counts[si+1] -= 1
                @inbounds for c in eachindex(w)
                    w[c] = f[c] * counts[c]
                end
                sj = sample_categorical(rng, w) - 1
                counts[si+1] += 1
            else
                nb = g.adj[i]
                isempty(nb) && continue
                resize!(nbw, length(nb))
                @inbounds for (t, j) in enumerate(nb)
                    nbw[t] = f[state[j]+1]
                end
                sj = state[nb[sample_categorical(rng, nbw)]]
            end
            K = isai[i] ? Ka : Kh
            snew = _sample_from(rng, K, sj + 1) - 1
            if snew != si
                counts[si+1] -= 1
                counts[snew+1] += 1
                state[i] = snew
            end
        end
        tf = 1 - sum(state) / (L * N)
        push!(series, tf)
        if gen > burnin
            acc_truth += tf
            if nai > 0
                acc_ai += 1 - sum(state[isai]) / (L * nai)
            end
            if nai < N
                acc_hum += 1 - sum(state[.!isai]) / (L * (N - nai))
            end
            if L == 1 && !g.complete
                acc_clu += _excess_agreement(g, state)
            end
            nacc += 1
        end
    end
    return (truth=acc_truth / nacc,
            truth_ai=nai > 0 ? acc_ai / nacc : NaN,
            truth_human=nai < N ? acc_hum / nacc : NaN,
            clustering=(L == 1 && !g.complete) ? acc_clu / nacc : NaN,
            series=series)
end

# Fraction of edges joining same-state nodes, minus p² + (1-p)².
function _excess_agreement(g::Graph, state)
    same = 0; tot = 0
    for i in eachindex(g.adj), j in g.adj[i]
        j > i || continue
        tot += 1
        same += state[i] == state[j]
    end
    p = 1 - mean(state)
    return same / tot - (p^2 + (1 - p)^2)
end
