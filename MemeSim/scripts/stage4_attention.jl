# Stage 4 — Limited attention (Weng et al. 2012 style).
#
# Agents on a scale-free follower network (N = 1000, Barabási–Albert m = 3)
# reshare posts from a screen of the S most recent posts they received.
#   (a) truth vs screen size S, compared with the mean-field formula
#       s_S(p) = E[rT/(rT + S - T)], T ~ Binomial(S, p);
#   (b) popularity distribution of memes: heavy tails appear with or without
#       a truth advantage (r = 1 vs r = 1.5);
#   (c) are popular memes more accurate? truth of a meme's posts vs its size;
#   (d) AI channel under limited attention: α sweep at S = 1 and S = 20;
#   (e) collective attention: Shannon entropy of meme ids on screens.

include("common.jl")

banner("Stage 4: limited attention")

const N = 1000
const STEPS = QUICK ? 60 : 300          # posts per agent
const BURN = QUICK ? 20 : 60
const REPS = QUICK ? 2 : 5

human = Rates(0.10, 0.01)
ai_hurt = Rates(0.15, 0.10)
p_new, q0 = 0.05, 0.5
Ss = [1, 2, 3, 5, 10, 20, 50]

graph(rng) = barabasi_albert(rng, N, 3)

# ---------------------------------------------------------------------------
# (a, e) truth and screen entropy vs S
# ---------------------------------------------------------------------------
jobs_a = [(r, S) for r in (1.0, 1.5, 3.0) for S in Ss]
res_a = parallel_map(length(jobs_a)) do i
    r, S = jobs_a[i]
    rng = job_rng(41, i)
    out = [simulate_attention(rng, graph(rng); S=S, r=r, human=human, p_new=p_new, q0=q0,
                              steps_per_agent=STEPS, burnin_per_agent=BURN) for _ in 1:REPS]
    t = [o.truth for o in out]
    mf = pstar_attention(r, human, S; p_new=p_new, q0=q0)
    mf_inf = pstar_attention(r, human, nothing; p_new=p_new, q0=q0)
    (r, S, mean(t), std(t) / sqrt(REPS), mf, mf_inf, mean(o.screen_entropy for o in out))
end
write_csv("stage4_screen_size.csv",
          ["r", "S", "truth", "se", "meanfield", "meanfield_unlimited", "screen_entropy_bits"], res_a)
println("(a) fraction of true posts vs screen size S (p_new = 0.05, q0 = 0.5, μ = 0.10, ν = 0.01)")
for x in res_a
    @printf("    r = %.1f  S = %2d: sim %.4f ± %.4f   mean field %.4f   (unlimited attention %.4f)   screen entropy %.2f bits\n", x...)
end

# ---------------------------------------------------------------------------
# (b, c) popularity distribution and truth vs popularity
# ---------------------------------------------------------------------------
pop_rows = Tuple[]
truthpop_rows = Tuple[]
for (k, (r, S)) in enumerate([(1.0, 10), (1.5, 10), (1.5, 1)])
    local rng = job_rng(42, k)
    out = simulate_attention(rng, graph(rng); S=S, r=r, human=human, p_new=p_new, q0=q0,
                             steps_per_agent=STEPS, burnin_per_agent=BURN)
    for (pz, mt) in zip(out.popularity, out.meme_truth)
        push!(pop_rows, (r, S, pz, mt))
    end
    # truth of posts by popularity bin (posts-weighted)
    edges = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 10^9]
    for b in 1:length(edges)-1
        idx = findall(p -> edges[b] <= p < edges[b+1], out.popularity)
        isempty(idx) && continue
        posts = sum(out.popularity[idx])
        trueposts = sum(out.popularity[idx] .* out.meme_truth[idx])
        push!(truthpop_rows, (r, S, edges[b], length(idx), trueposts / posts))
    end
    pz = out.popularity
    @printf("(b) r = %.1f, S = %2d: %d memes, median size %d, top 1%% of memes carry %.0f%% of posts, largest %d\n",
            r, S, length(pz), median(pz),
            100 * sum(sort(pz; rev=true)[1:max(1, length(pz) ÷ 100)]) / sum(pz), maximum(pz))
end
write_csv("stage4_popularity.csv", ["r", "S", "popularity", "meme_truth"], pop_rows)
write_csv("stage4_truth_by_popularity.csv", ["r", "S", "bin_lower", "n_memes", "truth"], truthpop_rows)
println("(c) fraction of true posts by meme size (posts-weighted):")
for (r, S) in [(1.0, 10), (1.5, 10), (1.5, 1)]
    rows = filter(x -> x[1] == r && x[2] == S, truthpop_rows)
    @printf("    r = %.1f, S = %2d: ", r, S)
    for x in rows
        @printf("[%d+] %.2f  ", x[3], x[5])
    end
    println()
end

# ---------------------------------------------------------------------------
# (d) AI under limited attention
# ---------------------------------------------------------------------------
αs = collect(0.0:0.25:1.0)
jobs_d = [(S, α) for S in (1, 20) for α in αs]
res_d = parallel_map(length(jobs_d)) do i
    S, α = jobs_d[i]
    rng = job_rng(43, i)
    out = [simulate_attention(rng, graph(rng); S=S, r=1.5, human=human, ai=ai_hurt, α=α,
                              p_new=p_new, q0=q0, steps_per_agent=STEPS, burnin_per_agent=BURN)
           for _ in 1:REPS]
    t = [o.truth for o in out]
    eff = Rates((1 - α) * human.μ + α * ai_hurt.μ, (1 - α) * human.ν + α * ai_hurt.ν)
    (S, α, mean(t), std(t) / sqrt(REPS), pstar_attention(1.5, eff, S; p_new=p_new, q0=q0))
end
write_csv("stage4_alpha.csv", ["S", "alpha", "truth", "se", "meanfield"], res_d)
println("(d) the 'hurts' AI (μ = 0.15, ν = 0.10) under limited attention, r = 1.5")
for S in (1, 20)
    @printf("    S = %2d: ", S)
    for x in filter(y -> y[1] == S, res_d)
        @printf("α=%.2f → %.3f (mf %.3f)  ", x[2], x[3], x[5])
    end
    println()
end
