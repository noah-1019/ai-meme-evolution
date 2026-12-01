# Stage 3 — Network structure with human and AI agents.
#
# N = 1000 agents on four topologies with the same mean degree (4) except the
# complete graph: complete (well-mixed), ring lattice, small-world
# (Watts–Strogatz, β = 0.1) and scale-free (Barabási–Albert, m = 2).
#   (a) α = 0: does topology alone change the truth level? Clustering of
#       true and false copies (local "echo chambers").
#   (b) α sweep for an AI that hurts truth and one that helps it
#       (the two worked examples of Section 5.3), AI placed at random.
#   (c) same sweep with AI placed on the highest-degree nodes (hubs).

include("common.jl")

banner("Stage 3: networks with human and AI agents")

const N = 1000
const GENS = QUICK ? 400 : 1500
const BURN = QUICK ? 150 : 500
const REPS = QUICK ? 2 : 6

r = 1.5
human = Rates(0.10, 0.01)
ai_types = [("hurts", Rates(0.15, 0.10)), ("helps", Rates(0.15, 0.25))]

make_graph(name, rng) =
    name == "complete" ? complete_graph(N) :
    name == "ring" ? ring_lattice(N, 2) :
    name == "small-world" ? watts_strogatz(rng, N, 2, 0.1) :
    name == "scale-free" ? barabasi_albert(rng, N, 2) : error(name)

topologies = ["complete", "ring", "small-world", "scale-free"]

function run_point(seed, i; topo, ai, α, placement, humanr=human)
    rng = job_rng(seed, i)
    vals = map(1:REPS) do _
        g = make_graph(topo, rng)
        simulate_network(rng, g; L=1, landscape=Multiplicative(r), human=humanr, ai=ai,
                         α=α, placement=placement, generations=GENS, burnin=BURN)
    end
    t = [v.truth for v in vals]
    (mean(t), std(t) / sqrt(REPS), mean(v.clustering for v in vals),
     mean(v.truth_ai for v in vals), mean(v.truth_human for v in vals))
end

# ---------------------------------------------------------------------------
# (a) topology alone (α = 0), two corruption levels
# ---------------------------------------------------------------------------
jobs_a = [(topo, μH) for topo in topologies for μH in (0.10, 0.20)]
res_a = parallel_map(length(jobs_a)) do i
    topo, μH = jobs_a[i]
    h = Rates(μH, 0.01)
    m, se, clu, _, _ = run_point(31, i; topo=topo, ai=h, α=0.0, placement=:random, humanr=h)
    (topo, μH, m, se, pstar(r, μH, 0.01), clu)
end
write_csv("stage3_topology.csv", ["topology", "muH", "truth", "se", "meanfield", "clustering"], res_a)
println("(a) truth fraction by topology, no AI (r = 1.5, ν = 0.01)")
for x in res_a
    @printf("    %-12s μ = %.2f: %.4f ± %.4f   mean field %.4f   excess same-state edges %+.4f\n",
            x[1], x[2], x[3], x[4], x[5], x[6])
end

# ---------------------------------------------------------------------------
# (b, c) α sweep, random and hub placement
# ---------------------------------------------------------------------------
αs = collect(0.0:0.1:1.0)
configs = [(topo, :random) for topo in topologies]
append!(configs, [("scale-free", :hubs), ("small-world", :hubs)])
jobs_b = [(topo, pl, name, ai, α) for (topo, pl) in configs for (name, ai) in ai_types for α in αs]
res_b = parallel_map(length(jobs_b)) do i
    topo, pl, name, ai, α = jobs_b[i]
    m, se, clu, tai, thu = run_point(32, i; topo=topo, ai=ai, α=α, placement=pl)
    mf = pstar_alpha(Ecosystem(r=r, human=human, ai=ai, α=α))
    (topo, string(pl), name, α, m, se, mf, tai, thu)
end
# Effective selection: the r_eff for which the mean-field p* equals the truth
# level a topology reaches with no AI. If sparse networks act like a weaker r,
# the mean field with r_eff should predict the whole α curve.
function r_effective(target, μ, ν)
    lo, hi = 1e-3, 1e3
    for _ in 1:200
        mid = sqrt(lo * hi)
        pstar(mid, μ, ν) < target ? (lo = mid) : (hi = mid)
    end
    return sqrt(lo * hi)
end
reff = Dict{Tuple{String,String},Float64}()
for (topo, pl) in configs
    base = filter(y -> y[1] == topo && y[2] == string(pl) && y[4] == 0.0, res_b)
    reff[(topo, string(pl))] = r_effective(mean(y[5] for y in base), human.μ, human.ν)
end
res_b = map(res_b) do x
    topo, pl, name, α = x[1], x[2], x[3], x[4]
    ai = only(a for (n, a) in ai_types if n == name)
    pr = pstar_alpha(Ecosystem(r=reff[(topo, pl)], human=human, ai=ai, α=α))
    (x..., reff[(topo, pl)], pr)
end
write_csv("stage3_alpha_sweep.csv",
          ["topology", "placement", "ai_type", "alpha", "truth", "se", "meanfield",
           "truth_ai_nodes", "truth_human_nodes", "r_eff", "meanfield_reff"],
          res_b)
println("    effective selection strength fitted at α = 0 (true r = $r):")
for (topo, pl) in configs
    rows = filter(y -> y[1] == topo && y[2] == string(pl), res_b)
    err = maximum(abs(y[5] - y[11]) for y in rows)
    @printf("      %-23s r_eff = %.3f   max |sim - meanfield(r_eff)| over all α = %.3f\n",
            "$topo/$(pl)", reff[(topo, string(pl))], err)
end
println("(b, c) truth fraction vs AI fraction α")
for (name, _) in ai_types
    println("    AI that $(name) truth in mean field:")
    print("      config                  "); foreach(a -> @printf("%7.1f", a), αs[1:2:end]); println()
    mfline = [pstar_alpha(Ecosystem(r=r, human=human, ai=only(a for (n, a) in ai_types if n == name), α=a)) for a in αs[1:2:end]]
    print("      mean field              "); foreach(v -> @printf("%7.3f", v), mfline); println()
    for (topo, pl) in configs
        @printf("      %-23s ", "$topo/$(pl)")
        for a in αs[1:2:end]
            local x = only(filter(y -> y[1] == topo && y[2] == string(pl) && y[3] == name && y[4] == a, res_b))
            @printf("%7.3f", x[5])
        end
        println()
    end
end
