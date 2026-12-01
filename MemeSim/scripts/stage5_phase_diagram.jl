# Stage 5 — Phase diagrams and finite-size scaling.
#
#   (a) analytic p*(μ, r) on a fine grid, with and without correction;
#   (b) Wright–Fisher (N = 1000) on a coarse grid vs the analytic surface;
#   (c) truth vs AI fraction α for the two worked AI examples (Section 5.3);
#   (d) the critical AI fraction α_c (Section 5.4) in finite populations;
#   (e) finite-size scaling of the error threshold: the apparent threshold
#       μ₅₀(N) (where truth survives 2000 generations half the time)
#       approaches μ_c = 1/3 as N grows; fit μ_c - μ₅₀ ∝ N^(-a);
#   (f) single-peak (μ, L) phase diagram: Eigen's threshold μ_c = 1 - σ^(-1/L),
#       sharp with ν = 0 and smoothed by correction (ν = 0.01).

include("common.jl")

banner("Stage 5: phase diagrams and finite-size scaling")

# ---------------------------------------------------------------------------
# (a) analytic surface
# ---------------------------------------------------------------------------
rows_a = [(ν, μ, r, pstar(r, μ, ν)) for ν in (0.0, 0.01) for μ in 0.0:0.01:0.6 for r in 0.5:0.05:3.0]
write_csv("stage5_phase_analytic.csv", ["nu", "mu", "r", "pstar"], rows_a)
println("(a) analytic p*(μ, r) written for ν = 0 and ν = 0.01 (", length(rows_a), " points)")

# ---------------------------------------------------------------------------
# (b) simulated surface
# ---------------------------------------------------------------------------
gens_b = QUICK ? 1000 : 3000
jobs_b = [(μ, r) for μ in 0.0:0.05:0.6 for r in 0.5:0.25:3.0]
res_b = parallel_map(length(jobs_b)) do i
    μ, r = jobs_b[i]
    out = simulate_classpop(job_rng(51, i); N=1000, L=1, landscape=Multiplicative(r),
                            rates=Rates(μ, 0.01), generations=gens_b, init=[500, 500])
    (μ, r, mean(out.truth[301:end]), pstar(r, μ, 0.01))
end
write_csv("stage5_phase_sim.csv", ["mu", "r", "wf_mean", "analytic"], res_b)
d = [x[3] - x[4] for x in res_b]
@printf("(b) Wright–Fisher N = 1000 vs analytic over %d grid points: mean bias %+.4f, max |error| %.4f\n",
        length(res_b), mean(d), maximum(abs.(d)))
worst = res_b[argmax(abs.(d))]
@printf("    largest error at μ = %.2f, r = %.2f (near the threshold r(1-μ) = %.3f)\n",
        worst[1], worst[2], R0(worst[2], worst[1]))

# ---------------------------------------------------------------------------
# (c) α sweep: analytic vs simulation
# ---------------------------------------------------------------------------
human = Rates(0.10, 0.01)
ais = [("hurts", Rates(0.15, 0.10)), ("helps", Rates(0.15, 0.25))]
αs = collect(0.0:0.05:1.0)
jobs_c = [(name, ai, α) for (name, ai) in ais for α in αs]
res_c = parallel_map(length(jobs_c)) do i
    name, ai, α = jobs_c[i]
    e = Ecosystem(r=1.5, human=human, ai=ai, α=α)
    out = simulate_classpop(job_rng(52, i); N=10_000, L=1, landscape=Multiplicative(1.5),
                            rates=effective_rates(e), generations=QUICK ? 800 : 2500)
    (name, α, mean(out.truth[201:end]), pstar_alpha(e), dpstar_dalpha(e), ai_helps_margin(e))
end
write_csv("stage5_alpha.csv", ["ai_type", "alpha", "wf_mean", "analytic", "dpda", "helps_margin"], res_c)
println("(c) p*(α), r = 1.5, humans μ = 0.10, ν = 0.01")
for (name, _) in ais
    rows = filter(x -> x[1] == name, res_c)
    @printf("    AI %-5s: p*(0) = %.3f → p*(1) = %.3f; max |WF - analytic| = %.4f; dp*/dα at α=0: %+.4f\n",
            name, rows[1][4], rows[end][4], maximum(abs(x[3] - x[4]) for x in rows), rows[1][5])
end

# ---------------------------------------------------------------------------
# (d) critical AI fraction in finite populations (ν = 0)
# ---------------------------------------------------------------------------
r, μH, μA = 1.5, 0.10, 0.50
αc = alpha_c(r, μH, μA)
αs_d = collect(0.0:0.025:1.0)
Ns_d = [100, 1000, 10_000]
reps_d = QUICK ? 30 : 150
T_d = 1000
jobs_d = [(N, α) for N in Ns_d for α in αs_d]
res_d = parallel_map(length(jobs_d)) do i
    N, α = jobs_d[i]
    rng = job_rng(53, i)
    μ = (1 - α) * μH + α * μA
    f = fitness_vector(Multiplicative(r), 1)
    K = MemeSim.MutationKernel(1, Rates(μ, 0.0))
    surv = 0; tr = 0.0
    for _ in 1:reps_d
        pop = alltrue_pop(N, 1)
        for _ in 1:T_d
            wf_generation!(rng, pop, f, K)
            pop.n[1] == 0 && break
        end
        surv += pop.n[1] > 0
        tr += truth_fraction(pop)
    end
    (N, α, surv / reps_d, tr / reps_d, pstar(r, μ, 0.0))
end
write_csv("stage5_alpha_critical.csv", ["N", "alpha", "survival", "mean_truth", "analytic"], res_d)
@printf("(d) critical AI fraction: r = 1.5, μ_H = 0.10, μ_A = 0.50, ν = 0 → α_c = %.4f\n", αc)
for N in Ns_d
    rows = filter(x -> x[1] == N, res_d)
    i50 = findfirst(x -> x[3] < 0.5, rows)
    a50 = i50 === nothing ? NaN : rows[i50][2]
    @printf("    N = %6d: truth survives %d generations in under half the runs once α ≥ %.3f\n", N, T_d, a50)
end

# ---------------------------------------------------------------------------
# (e) finite-size scaling of the threshold
# ---------------------------------------------------------------------------
r = 1.5
μc = mu_threshold(r)
μs_e = collect(0.20:0.004:0.344)
Ns_e = [100, 316, 1000, 3162, 10_000, 31_623]
reps_e = QUICK ? 60 : 300
T_e = 2000
jobs_e = [(N, μ) for N in Ns_e for μ in μs_e]
res_e = parallel_map(length(jobs_e)) do i
    N, μ = jobs_e[i]
    rng = job_rng(54, i)
    s = count(_ -> extinction_time(rng; N=N, r=r, μ=μ, tmax=T_e) > T_e, 1:reps_e)
    (N, μ, s / reps_e)
end
write_csv("stage5_fss_survival.csv", ["N", "mu", "survival"], res_e)
mu50 = map(Ns_e) do N
    rows = sort(filter(x -> x[1] == N, res_e); by=x -> x[2])
    j = findfirst(x -> x[3] < 0.5, rows)
    (j === nothing || j == 1) && return (N, NaN)
    a, b = rows[j-1], rows[j]
    (N, a[2] + (a[3] - 0.5) / (a[3] - b[3]) * (b[2] - a[2]))
end
xs = [log(x[1]) for x in mu50 if !isnan(x[2])]
ys = [log(μc - x[2]) for x in mu50 if !isnan(x[2])]
slope = sum((xs .- mean(xs)) .* (ys .- mean(ys))) / sum((xs .- mean(xs)) .^ 2)
write_csv("stage5_fss_mu50.csv", ["N", "mu50", "shift"], [(x[1], x[2], μc - x[2]) for x in mu50])
@printf("(e) finite-size threshold, r = 1.5, ν = 0, μ_c = %.4f, survival to %d generations\n", μc, T_e)
for x in mu50
    @printf("    N = %6d: μ₅₀ = %.4f   shift μ_c - μ₅₀ = %.4f\n", x[1], x[2], μc - x[2])
end
@printf("    fitted μ_c - μ₅₀ ∝ N^(%.3f)   (heuristic expectation: exponent -1/2)\n", slope)

# ---------------------------------------------------------------------------
# (f) single-peak (μ, L) phase diagram
# ---------------------------------------------------------------------------
σ = 2.0
rows_f = Tuple[]
for L in 1:30, μ in 0.0:0.005:0.3
    f = fitness_vector(SinglePeak(σ), L)
    local x, _ = class_equilibrium_eigen(f, class_mutation_matrix(L, μ, 0.01))
    push!(rows_f, (L, μ, master_singlepeak(σ, μ, L), x[1], mu_c_singlepeak(σ, L)))
end
write_csv("stage5_singlepeak_phase.csv", ["L", "mu", "master_nu0", "master_nu001", "mu_c"], rows_f)
println("(f) single-peak phase diagram written (σ = 2, L = 1..30)")
for L in (5, 10, 20, 30)
    @printf("    L = %2d: μ_c = %.4f  (ln σ / L = %.4f)\n", L, mu_c_singlepeak(σ, L), mu_c_singlepeak_approx(σ, L))
end
