# Stage 1 — Validation in the large-population limit.
#
# Checks that the stochastic Wright–Fisher simulation reproduces the analytic
# results of Derivations 1 and 2 when N is large:
#   (a) one proposition: p*(μ) for several r, with and without correction;
#   (b) single-peak landscape: master fraction (σQ-1)/(σ-1) and the threshold
#       μ_c = 1 - σ^(-1/L) for several L;
#   (c) multiplicative landscape: master fraction = (p*)^L (sites decouple);
#   (d) the linearization trick: iterating the nonlinear class model gives the
#       Perron eigenvector of W = M·diag(f).

include("common.jl")

banner("Stage 1: validation against the analytic results")

const N_BIG = QUICK ? 20_000 : 100_000
const GENS = QUICK ? 600 : 2000
const BURN = 400

# Time average of the truth (or master) fraction after burn-in.
function wf_average(rng; N, L, landscape, rates, gens=GENS, burn=BURN, what=:truth)
    # One proposition starts 50/50: at μ = 0 an all-true start would sit on the
    # unstable fixed point p = 1 forever (nothing can create a false copy).
    init = L == 1 ? [N ÷ 2, N - N ÷ 2] : nothing
    res = simulate_classpop(rng; N=N, L=L, landscape=landscape, rates=rates,
                            generations=gens, init=init)
    x = what === :truth ? res.truth : res.master
    v = x[(burn+2):end]
    return mean(v), std(v)
end

# ---------------------------------------------------------------------------
# (a) one proposition
# ---------------------------------------------------------------------------
μgrid = collect(0.0:0.025:0.6)
cases = [(0.8, 0.01), (1.5, 0.01), (2.0, 0.01), (1.5, 0.0), (2.0, 0.0)]
jobs = [(r, ν, μ) for (r, ν) in cases for μ in μgrid]
res_a = parallel_map(length(jobs)) do i
    r, ν, μ = jobs[i]
    an = pstar(r, μ, ν)
    p = 0.5
    for _ in 1:200_000
        p = recursion(p, r, μ, ν)
    end
    m, s = wf_average(job_rng(11, i); N=N_BIG, L=1, landscape=Multiplicative(r),
                      rates=Rates(μ, ν))
    (r, ν, μ, an, p, m, s)
end
write_csv("stage1_single.csv", ["r", "nu", "mu", "analytic", "iterated", "wf_mean", "wf_sd"], res_a)
err_iter = maximum(abs(x[4] - x[5]) for x in res_a)
err_wf = maximum(abs(x[4] - x[6]) for x in res_a)
@printf("(a) one proposition, %d cases, N = %d\n", length(res_a), N_BIG)
@printf("    max |analytic - iterated recursion| = %.2e\n", err_iter)
@printf("    max |analytic - Wright-Fisher mean| = %.4f\n", err_wf)

# ---------------------------------------------------------------------------
# (b) single-peak landscape, ν = 0
# ---------------------------------------------------------------------------
σ = 2.0
Ls = [5, 10, 20]
jobs_b = [(L, μ) for L in Ls for μ in 0.0:0.005:0.16]
res_b = parallel_map(length(jobs_b)) do i
    L, μ = jobs_b[i]
    an = master_singlepeak(σ, μ, L)
    f = fitness_vector(SinglePeak(σ), L)
    M = class_mutation_matrix(L, μ, 0.0)
    x = class_equilibrium_iterate(f, M; tol=1e-12, maxiter=200_000)
    m, s = wf_average(job_rng(12, i); N=N_BIG, L=L, landscape=SinglePeak(σ),
                      rates=Rates(μ, 0.0), what=:master)
    (L, μ, an, x[1], m, s, mu_c_singlepeak(σ, L), mu_c_singlepeak_approx(σ, L))
end
write_csv("stage1_singlepeak.csv",
          ["L", "mu", "analytic", "class_model", "wf_mean", "wf_sd", "mu_c_exact", "mu_c_approx"], res_b)
println("(b) single-peak landscape, σ = 2, ν = 0")
for L in Ls
    rows = filter(x -> x[1] == L, res_b)
    e1 = maximum(abs(x[3] - x[4]) for x in rows)
    e2 = maximum(abs(x[3] - x[5]) for x in rows)
    @printf("    L = %2d: μ_c exact %.4f (ln σ/L = %.4f); max err class model %.1e, WF %.4f\n",
            L, mu_c_singlepeak(σ, L), mu_c_singlepeak_approx(σ, L), e1, e2)
end

# ---------------------------------------------------------------------------
# (c) multiplicative landscape: master = p*^L
# ---------------------------------------------------------------------------
r, ν, L = 1.5, 0.01, 10
res_c = map(0.0:0.02:0.3) do μ
    f = fitness_vector(Multiplicative(r), L)
    M = class_mutation_matrix(L, μ, ν)
    x, λ = class_equilibrium_eigen(f, M)
    ps = pstar(r, μ, ν)
    (μ, ps^L, x[1], 1 - sum((0:L) .* x) / L, ps)
end
write_csv("stage1_multiplicative.csv", ["mu", "pstar_pow_L", "class_master", "class_truth", "pstar"], res_c)
@printf("(c) multiplicative, L = %d: max |p*^L - master| = %.2e, max |p* - per-site truth| = %.2e\n",
        L, maximum(abs(x[2] - x[3]) for x in res_c), maximum(abs(x[4] - x[5]) for x in res_c))

# ---------------------------------------------------------------------------
# (d) linearization: iterate vs Perron eigenvector
# ---------------------------------------------------------------------------
worst = 0.0
for (ls, Lx, μ, νx) in [(SinglePeak(3.0), 12, 0.05, 0.01), (Multiplicative(1.5), 8, 0.1, 0.02),
                        (SinglePeak(10.0), 20, 0.08, 0.005)]
    f = fitness_vector(ls, Lx)
    M = class_mutation_matrix(Lx, μ, νx)
    xi = class_equilibrium_iterate(f, M)
    xe, λ = class_equilibrium_eigen(f, M)
    global worst = max(worst, maximum(abs.(xi .- xe)), abs(λ - sum(f .* xi)))
end
@printf("(d) nonlinear iteration vs Perron eigenvector: max difference %.1e\n", worst)
println("    (eigenvalue λ₀ equals the equilibrium mean fitness)")

# ---------------------------------------------------------------------------
# (e) Derivation 4: memory and information decay along copying lineages
# ---------------------------------------------------------------------------
μ, ν, p0 = 0.05, 0.01, 0.5
nlin = QUICK ? 200_000 : 2_000_000
nmax = 40
rng = Xoshiro(15)
x0 = rand(rng, nlin) .< p0
x = copy(x0)
rows_e = Tuple[]
_h2(q) = (q <= 0 || q >= 1) ? 0.0 : -q * log2(q) - (1 - q) * log2(1 - q)
for n in 0:nmax
    if n > 0
        u = rand(rng, nlin)
        @. x = ifelse(x, u >= μ, u < ν)
    end
    # empirical I(X0;Xn) = H(Xn) - H(Xn | X0), and memory a_n - b_n
    a = mean(x[x0]); b = mean(x[.!x0]); q = mean(x)
    Iemp = _h2(q) - (mean(x0) * _h2(a) + (1 - mean(x0)) * _h2(b))
    push!(rows_e, (n, a - b, (1 - μ - ν)^n, Iemp, mutual_information(n, μ, ν, p0)))
end
write_csv("stage1_information.csv", ["n", "memory_sim", "memory_theory", "MI_sim", "MI_theory"], rows_e)
@printf("(e) copying lineages (μ = %.2f, ν = %.2f, %d lineages): fact half-life %.2f copies\n",
        μ, ν, nlin, fact_halflife(μ, ν))
@printf("    max |memory sim - λⁿ| = %.4f, max |I sim - I theory| = %.4f bits\n",
        maximum(abs(r[2] - r[3]) for r in rows_e), maximum(abs(r[4] - r[5]) for r in rows_e))
i12 = findfirst(r -> r[5] <= rows_e[1][5] / 2, rows_e)
@printf("    information halves after %d copies; the memory λⁿ halves after %.1f\n",
        rows_e[i12][1], fact_halflife(μ, ν))
