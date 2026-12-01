# Run all five stages in order. From the MemeSim folder:
#     julia --project=. -t auto scripts/run_all.jl
# then make the figures with
#     python3 plots/make_figures.py

for s in ["stage1_validate.jl", "stage2_finite_population.jl", "stage3_networks.jl",
          "stage4_attention.jl", "stage5_phase_diagram.jl"]
    t = @elapsed include(joinpath(@__DIR__, s))
    println("\n[$s finished in $(round(t; digits=1)) s]")
end
