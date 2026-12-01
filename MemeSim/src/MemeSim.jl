"""
    MemeSim

Simulations of how true and false versions of a claim (a meme in Dawkins's sense)
evolve under copying, selection and AI-mediated transmission.

The package follows the derivations in "Truth Under Copying: The Derivations From
First Principles". Every model has a closed-form or mean-field prediction in
`analytic.jl`, and the stochastic simulations are checked against them.

Only Julia's standard library is used, so the package runs offline.

Model in one paragraph: a meme carries `L` propositions, each true or false. A copy
of a meme is made by (1) choosing a parent with probability proportional to its
fitness, then (2) copying each proposition with corruption probability `μ`
(true -> false) and correction probability `ν` (false -> true). A meme with `k`
false propositions is in "class k"; class 0 is the fully true master sequence.
"""
module MemeSim

using Random
using Statistics
using LinearAlgebra
using Printf

include("rng.jl")
include("params.jl")
include("analytic.jl")
include("landscapes.jl")
include("wrightfisher.jl")
include("moran.jl")
include("networks.jl")
include("network_model.jl")
include("attention.jl")
include("io.jl")

# samplers
export randbinomial, randmultinomial, randgamma, randbeta, sample_categorical
# parameters
export Rates, Ecosystem, effective_rates
# analytic results
export recursion, Fpoly, pstar, mu_threshold, R0, Fp, dpstar_dmu, dpstar_dnu, dpstar_dr,
       dpstar_dalpha, ai_helps_margin, alpha_c, pstar_alpha,
       master_singlepeak, mu_c_singlepeak, mu_c_singlepeak_approx,
       fact_halflife, mutual_information, invasion_probability,
       attention_selection_prob, pstar_attention, haigh_n0
# landscapes and class model
export Landscape, Multiplicative, SinglePeak, Flat, fitness_vector,
       class_mutation_matrix, class_step, class_equilibrium_iterate, class_equilibrium_eigen
# finite populations
export ClassPop, alltrue_pop, wf_generation!, moran_generation!, simulate_classpop,
       truth_fraction, master_fraction, min_class,
       extinction_time, invasion_trial, ratchet_run
# networks
export Graph, complete_graph, ring_lattice, watts_strogatz, barabasi_albert,
       degrees, mean_degree, assign_ai, simulate_network
# attention
export simulate_attention
# io
export write_csv, results_dir, figures_dir, project_root

end # module
