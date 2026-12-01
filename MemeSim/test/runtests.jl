using MemeSim
using Random
using Statistics
using Test

@testset "MemeSim" begin

    @testset "samplers" begin
        rng = Xoshiro(1)
        for (n, p) in [(20, 0.3), (1000, 0.02), (100_000, 0.4), (500, 0.97)]
            x = [randbinomial(rng, n, p) for _ in 1:40_000]
            m, v = n * p, n * p * (1 - p)
            @test abs(mean(x) - m) < 5 * sqrt(v / 40_000)
            @test abs(var(x) / v - 1) < 0.05
            @test all(0 .<= x .<= n)
        end
        @test randbinomial(rng, 10, 0.0) == 0
        @test randbinomial(rng, 10, 1.0) == 10
        c = randmultinomial(rng, 1000, [0.2, 0.3, 0.5])
        @test sum(c) == 1000
        g = [randgamma(rng, 2.5) for _ in 1:40_000]
        @test abs(mean(g) - 2.5) < 0.05
    end

    @testset "Derivation 1" begin
        for r in (0.6, 1.0, 1.5, 3.0), μ in (0.0, 0.1, 0.3), ν in (0.0, 0.01, 0.2)
            (μ == 0 && ν == 0) && continue
            p = pstar(r, μ, ν)
            @test 0 <= p <= 1
            @test abs(Fpoly(p, r, μ, ν)) < 1e-10
            @test abs(recursion(p, r, μ, ν) - p) < 1e-10
        end
        @test pstar(1.0, 0.09, 0.01) ≈ 0.1
        @test pstar(1.5, 0.2, 0.0) ≈ 0.4
        @test pstar(1.5, 0.4, 0.0) == 0.0             # above μ_c = 1/3
        @test isapprox(pstar(1.5, 0.2, 0.01), 0.427; atol=1e-3)   # guide, Section 3.9
        @test isapprox(pstar(0.8, 0.0, 0.01), 0.05; atol=1e-12)   # stable root, not p = 1
        @test mu_threshold(2.0) ≈ 0.5
    end

    @testset "Derivation 2" begin
        σ, L = 2.0, 10
        @test master_singlepeak(σ, mu_c_singlepeak(σ, L), L) < 1e-12
        f = fitness_vector(SinglePeak(σ), L)
        M = class_mutation_matrix(L, 0.03, 0.0)
        @test all(abs.(sum(M; dims=1) .- 1) .< 1e-12)
        x = class_equilibrium_iterate(f, M)
        @test x[1] ≈ master_singlepeak(σ, 0.03, L) atol = 1e-9
        xe, λ = class_equilibrium_eigen(f, M)
        @test maximum(abs.(x .- xe)) < 1e-8
        # multiplicative landscape: master fraction = p*^L
        f2 = fitness_vector(Multiplicative(1.5), 6)
        x2, _ = class_equilibrium_eigen(f2, class_mutation_matrix(6, 0.1, 0.02))
        @test x2[1] ≈ pstar(1.5, 0.1, 0.02)^6 atol = 1e-10
    end

    @testset "Derivation 3" begin
        hurt = Ecosystem(r=1.5, human=Rates(0.10, 0.01), ai=Rates(0.15, 0.10), α=0.0)
        help = Ecosystem(r=1.5, human=Rates(0.10, 0.01), ai=Rates(0.15, 0.25), α=0.0)
        @test ai_helps_margin(hurt) < 0 && dpstar_dalpha(hurt) < 0
        @test ai_helps_margin(help) > 0 && dpstar_dalpha(help) > 0
        # derivative matches a finite difference
        h = 1e-6
        e1 = Ecosystem(r=1.5, human=hurt.human, ai=hurt.ai, α=0.3)
        e2 = Ecosystem(r=1.5, human=hurt.human, ai=hurt.ai, α=0.3 + h)
        @test (pstar_alpha(e2) - pstar_alpha(e1)) / h ≈ dpstar_dalpha(e1) atol = 1e-5
        @test alpha_c(1.5, 0.1, 0.5) ≈ (1 / 3 - 0.1) / 0.4
        @test (pstar(1.5 + h, 0.2, 0.01) - pstar(1.5, 0.2, 0.01)) / h ≈ dpstar_dr(1.5, 0.2, 0.01) atol = 1e-5
    end

    @testset "Derivation 4" begin
        @test fact_halflife(0.05, 0.01) ≈ log(2) / -log(0.94)
        @test mutual_information(0, 0.05, 0.01, 0.5) ≈ 1.0
        @test mutual_information(20, 0.05, 0.01, 0.5) < mutual_information(10, 0.05, 0.01, 0.5)
    end

    @testset "branching and attention formulas" begin
        @test invasion_probability(0.9) == 0.0
        π = invasion_probability(1.5)
        @test 1 - π ≈ exp(-1.5π)
        @test attention_selection_prob(0.3, 2.0, 1) ≈ 0.3                    # no choice
        @test attention_selection_prob(0.3, 2.0, nothing) ≈ 0.6 / 1.3
    end

    @testset "finite populations" begin
        rng = Xoshiro(7)
        out = simulate_classpop(rng; N=50_000, L=1, landscape=Multiplicative(1.5),
                                rates=Rates(0.2, 0.01), generations=1500)
        @test isapprox(mean(out.truth[301:end]), pstar(1.5, 0.2, 0.01); atol=0.01)
        pop = alltrue_pop(100, 3)
        f = fitness_vector(Flat(), 3)
        K = MemeSim.MutationKernel(3, Rates(0.1, 0.1))
        for _ in 1:10
            wf_generation!(rng, pop, f, K)
            moran_generation!(rng, pop, f, K)
        end
        @test sum(pop.n) == 100
        @test extinction_time(rng; N=50, r=1.5, μ=0.6, tmax=10_000) <= 10_000
    end

    @testset "networks" begin
        rng = Xoshiro(3)
        @test all(degrees(ring_lattice(100, 2)) .== 4)
        ws = watts_strogatz(rng, 200, 2, 0.1)
        @test sum(degrees(ws)) == 2 * 400
        ba = barabasi_albert(rng, 500, 2)
        @test isapprox(mean_degree(ba), 4.0; atol=0.05)
        @test count(assign_ai(rng, ba, 0.1; placement=:hubs)) == 50
        res = simulate_network(rng, complete_graph(400); landscape=Multiplicative(1.5),
                               human=Rates(0.1, 0.01), ai=Rates(0.1, 0.01), α=0.0,
                               generations=400, burnin=150)
        @test isapprox(res.truth, pstar(1.5, 0.1, 0.01); atol=0.03)
    end

    @testset "attention" begin
        rng = Xoshiro(5)
        g = barabasi_albert(rng, 300, 3)
        out = simulate_attention(rng, g; S=1, r=3.0, human=Rates(0.1, 0.01),
                                 steps_per_agent=80, burnin_per_agent=20)
        mf = pstar_attention(3.0, Rates(0.1, 0.01), 1)
        @test isapprox(out.truth, mf; atol=0.05)    # S = 1: selection switched off
    end
end
