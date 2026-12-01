# Limited attention (Stage 4), after Weng, Flammini, Vespignani & Menczer (2012).
#
# Agents sit on a social graph. Each agent has a screen holding the S most
# recent posts it received. One step:
#   * a random agent i acts;
#   * with probability p_new (or if its screen is empty) it posts a brand-new
#     meme (new id), true with probability q0;
#   * otherwise it reshares a post from its screen, picked with probability
#     ∝ fitness (true r, false 1), and the reshare is copied through the AI
#     channel with probability α, else the human channel (corruption μ,
#     correction ν);
#   * the post is pushed onto every neighbor's screen, evicting the oldest.
# Small S means fierce competition for attention: with S = 1 there is nothing
# to choose between, so selection for truth vanishes.

"""
    simulate_attention(rng, g; S, r, human, ai=human, α=0, p_new=0.05, q0=0.5,
                       steps_per_agent=200, burnin_per_agent=50)

Returns a NamedTuple:
* `truth` — fraction of posts that are true after burn-in,
* `popularity` — number of posts of each meme id (ids born after burn-in),
* `meme_truth` — fraction of each meme's posts that are true (same ids),
* `screen_entropy` — mean Shannon entropy (bits) of meme ids across all
  screens, a measure of how many memes share collective attention.
"""
function simulate_attention(rng::AbstractRNG, g::Graph; S::Integer, r::Real,
                            human::Rates, ai::Rates=human, α::Real=0.0,
                            p_new::Real=0.05, q0::Real=0.5,
                            steps_per_agent::Integer=200, burnin_per_agent::Integer=50)
    g.complete && throw(ArgumentError("use a sparse graph for the attention model"))
    N = length(g)
    scr_id = zeros(Int, S, N)
    scr_tr = falses(S, N)
    scr_len = zeros(Int, N)
    scr_head = ones(Int, N)            # next slot to overwrite
    pop = Int[]                        # posts per meme id
    ntrue = Int[]
    born = Int[]                       # step at which each id was created
    w = zeros(Float64, S)
    total_steps = steps_per_agent * N
    burn = burnin_per_agent * N
    posts = 0; trueposts = 0
    ent_acc = 0.0; ent_n = 0
    for step in 1:total_steps
        i = rand(rng, 1:N)
        if scr_len[i] == 0 || rand(rng) < p_new
            push!(pop, 0); push!(ntrue, 0); push!(born, step)
            id = length(pop)
            tr = rand(rng) < q0
        else
            m = scr_len[i]
            @inbounds for t in 1:m
                w[t] = scr_tr[t, i] ? r : 1.0
            end
            t = sample_categorical(rng, view(w, 1:m))
            id = scr_id[t, i]
            tr0 = scr_tr[t, i]
            ch = rand(rng) < α ? ai : human
            tr = tr0 ? (rand(rng) >= ch.μ) : (rand(rng) < ch.ν)
        end
        pop[id] += 1
        ntrue[id] += tr
        if step > burn
            posts += 1
            trueposts += tr
        end
        @inbounds for j in g.adj[i]
            h = scr_head[j]
            scr_id[h, j] = id
            scr_tr[h, j] = tr
            scr_head[j] = h == S ? 1 : h + 1
            scr_len[j] = min(scr_len[j] + 1, S)
        end
        if step > burn && step % (10N) == 0
            ent_acc += _screen_entropy(scr_id, scr_len)
            ent_n += 1
        end
    end
    keep = findall(>(burn), born)
    # drop the youngest memes, whose popularity is still growing
    keep = filter(k -> born[k] <= total_steps - 10N, keep)
    return (truth=trueposts / posts,
            popularity=pop[keep],
            meme_truth=ntrue[keep] ./ max.(pop[keep], 1),
            screen_entropy=ent_n > 0 ? ent_acc / ent_n : NaN)
end

function _screen_entropy(scr_id, scr_len)
    counts = Dict{Int,Int}()
    tot = 0
    for j in axes(scr_id, 2), t in 1:scr_len[j]
        id = scr_id[t, j]
        counts[id] = get(counts, id, 0) + 1
        tot += 1
    end
    H = 0.0
    for c in values(counts)
        q = c / tot
        H -= q * log2(q)
    end
    return H
end
