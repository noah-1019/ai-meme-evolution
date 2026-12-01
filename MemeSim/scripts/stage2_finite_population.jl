# Stage 2 — Finite populations: drift, extinction, invasion, Muller's ratchet.
#
#   (a) Wright–Fisher vs Moran vs mean field: same equilibrium, different noise.
#   (b) Extinction time of truth (ν = 0): exponential in N above the threshold,
#       logarithmic below it. The infinite-population threshold becomes a
#       crossover in time scales.
#   (c) Invasion of a single true copy: survival probability vs the
#       branching-process prediction π solving 1 - π = exp(-r(1-μ)π).
#   (d) Muller's ratchet: the fully accurate class is lost by chance even when
#       the deterministic model keeps it, at a rate set by n₀ = N e^(-U/s).

include("common.jl")

banner("Stage 2: finite populations")

# ---------------------------------------------------------------------------
# (a) Wright–Fisher vs Moran
# ---------------------------------------------------------------------------
r, μ, ν = 1.5, 0.2, 0.01
ps = pstar(r, μ, ν)
Ns_a = [100, 1000, 10_000]
gens_a = QUICK ? 1000 : 4000
jobs_a = [(m, N) for m in (:wf, :moran) for N in Ns_a if !(m === :moran && N > 1000 && QUICK)]
res_a = parallel_map(length(jobs_a)) do i
    m, N = jobs_a[i]
    g = m === :moran && N == 10_000 ? gens_a ÷ 4 : gens_a
    out = simulate_classpop(job_rng(21, i); N=N, L=1, landscape=Multiplicative(r),
                            rates=Rates(μ, ν), generations=g, method=m)
    v = out.truth[201:end]
    (string(m), N, mean(v), std(v), ps)
end
write_csv("stage2_wf_vs_moran.csv", ["method", "N", "mean", "sd", "analytic"], res_a)
@printf("(a) r = %.1f, μ = %.2f, ν = %.2f, analytic p* = %.4f\n", r, μ, ν, ps)
for x in res_a
    @printf("    %-5s N = %6d: mean %.4f, sd %.4f\n", x[1], x[2], x[3], x[4])
end

# ---------------------------------------------------------------------------
# (b) extinction time of truth, ν = 0, r = 1.5 (μ_c = 1/3)
# ---------------------------------------------------------------------------
r = 1.5
μs_b = [0.20, 0.25, 0.30, 1 / 3, 0.36, 0.40, 0.45]
Ns_b = [16, 32, 64, 128, 256, 512, 1024]
reps_b = QUICK ? 40 : 200
tmax_b = QUICK ? 5_000 : 50_000
jobs_b = [(μx, N) for μx in μs_b for N in Ns_b]
res_b = parallel_map(length(jobs_b)) do i
    μx, N = jobs_b[i]
    rng = job_rng(22, i)
    ts = [extinction_time(rng; N=N, r=r, μ=μx, tmax=tmax_b) for _ in 1:reps_b]
    cens = count(>(tmax_b), ts) / reps_b
    (μx, N, mean(min.(ts, tmax_b)), median(ts), cens, R0(r, μx))
end
write_csv("stage2_extinction.csv", ["mu", "N", "mean_time_capped", "median_time", "censored_frac", "R0"], res_b)
@printf("(b) median generations until truth is lost (r = 1.5, ν = 0, μ_c = 1/3, cap %d)\n", tmax_b)
print("      μ \\ N  "); foreach(N -> @printf("%8d", N), Ns_b); println()
for μx in μs_b
    @printf("    %6.3f  ", μx)
    for N in Ns_b
        local x = only(filter(y -> y[1] == μx && y[2] == N, res_b))
        x[5] >= 0.5 ? print("   >cap ") : @printf("%8.0f", x[4])
    end
    println()
end

# Moran vs WF at the threshold: Moran's effective size is about N/2.
jobs_bm = [(m, N) for m in (:wf, :moran) for N in (32, 64, 128)]
res_bm = parallel_map(length(jobs_bm)) do i
    m, N = jobs_bm[i]
    rng = job_rng(23, i)
    ts = [extinction_time(rng; N=N, r=r, μ=0.3, tmax=tmax_b, method=m) for _ in 1:reps_b]
    (string(m), N, median(ts))
end
write_csv("stage2_extinction_moran.csv", ["method", "N", "median_time"], res_bm)
println("    μ = 0.30, median extinction time, Wright–Fisher vs Moran:")
for N in (32, 64, 128)
    wf = only(filter(x -> x[1] == "wf" && x[2] == N, res_bm))[3]
    mo = only(filter(x -> x[1] == "moran" && x[2] == N, res_bm))[3]
    @printf("      N = %4d: WF %8.0f, Moran %8.0f\n", N, wf, mo)
end

# ---------------------------------------------------------------------------
# (c) invasion probability of a single true copy
# ---------------------------------------------------------------------------
μs_c = collect(0.0:0.05:0.5)
reps_c = QUICK ? 2_000 : 20_000
res_c = parallel_map(length(μs_c)) do i
    μx = μs_c[i]
    rng = job_rng(24, i)
    wins = count(_ -> invasion_trial(rng; N=10_000, r=r, μ=μx, target=0.05), 1:reps_c)
    p = wins / reps_c
    (μx, R0(r, μx), p, sqrt(p * (1 - p) / reps_c), invasion_probability(R0(r, μx)))
end
write_csv("stage2_invasion.csv", ["mu", "R0", "sim", "sim_se", "branching"], res_c)
println("(c) invasion of one true copy into N = 10000 false copies (r = 1.5, ν = 0)")
for x in res_c
    @printf("    μ = %.2f  R₀ = %.3f  simulated %.4f ± %.4f  branching theory %.4f\n", x...)
end

# ---------------------------------------------------------------------------
# (d) Muller's ratchet
# ---------------------------------------------------------------------------
s = 0.05
Us = [0.1, 0.15, 0.2, 0.25]
Ns_d = [100, 300, 1000, 3000, 10_000]
reps_d = QUICK ? 3 : 10
gens_d = QUICK ? 800 : 3000
jobs_d = [(U, N) for U in Us for N in Ns_d]
res_d = parallel_map(length(jobs_d)) do i
    U, N = jobs_d[i]
    rng = job_rng(25, i)
    rates = [ratchet_run(rng; N=N, U=U, s=s, L=1000, generations=gens_d).rate for _ in 1:reps_d]
    (U, N, s, haigh_n0(N, U, s), mean(rates), std(rates))
end
write_csv("stage2_ratchet.csv", ["U", "N", "s", "n0", "click_rate", "click_rate_sd"], res_d)
println("(d) Muller's ratchet: clicks per generation (s = 0.05; each click = the most")
println("    accurate class remaining is lost for good)")
for x in sort(res_d; by=x -> x[4])
    @printf("    U = %.2f  N = %6d  n₀ = N e^(-U/s) = %9.2f  rate = %.4f ± %.4f\n",
            x[1], x[2], x[4], x[5], x[6])
end
