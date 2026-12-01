# Parameter containers.

"""
    Rates(μ, ν)

Copying error rates for one transmission channel.
* `μ` — corruption: probability a true proposition is copied as false.
* `ν` — correction: probability a false proposition is copied as true.
"""
struct Rates
    μ::Float64
    ν::Float64
    function Rates(μ::Real, ν::Real)
        (0 <= μ <= 1 && 0 <= ν <= 1) || throw(ArgumentError("rates must lie in [0, 1]"))
        new(Float64(μ), Float64(ν))
    end
end

"""
    Ecosystem(; r, human, ai, α)

A mixed human/AI copying ecosystem (Derivation 3).
* `r` — relative fitness of a true proposition (false has fitness 1).
* `human`, `ai` — `Rates` for human-to-human and AI-mediated copying.
* `α` — fraction of copy events that pass through the AI channel.
"""
Base.@kwdef struct Ecosystem
    r::Float64 = 1.5
    human::Rates = Rates(0.10, 0.01)
    ai::Rates = Rates(0.15, 0.10)
    α::Float64 = 0.0
end

"""
    effective_rates(eco)

μ_eff = (1-α)μ_H + αμ_A and ν_eff = (1-α)ν_H + αν_A (law of total probability
over which channel a copy event uses).
"""
function effective_rates(e::Ecosystem)
    α = e.α
    return Rates((1 - α) * e.human.μ + α * e.ai.μ, (1 - α) * e.human.ν + α * e.ai.ν)
end
