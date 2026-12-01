# Shared setup for the stage scripts.
#
# Run any stage from the MemeSim folder, e.g.
#     julia --project=. -t auto scripts/stage1_validate.jl
# Set MEMESIM_QUICK=1 for a fast low-replicate pass.

using MemeSim
using Random
using Statistics
using Printf

const QUICK = get(ENV, "MEMESIM_QUICK", "0") == "1"

"""Independent, reproducible RNG for job `i` of a script with base `seed`."""
job_rng(seed::Integer, i::Integer) = Xoshiro(hash((seed, i)))

"""Run f(i) for i in 1:n on all threads; results returned in order."""
function parallel_map(f, n::Integer)
    out = Vector{Any}(undef, n)
    Threads.@threads for i in 1:n
        out[i] = f(i)
    end
    return [x for x in out]
end

banner(s) = println("\n", "="^72, "\n", s, "\n", "="^72)
