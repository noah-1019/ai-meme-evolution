# Minimal CSV output and project paths.

"""Root folder of the MemeSim project."""
project_root() = normpath(joinpath(@__DIR__, ".."))
results_dir() = mkpath(joinpath(project_root(), "results"))
figures_dir() = mkpath(joinpath(project_root(), "figures"))

_fmt(x::AbstractFloat) = isnan(x) ? "NaN" : @sprintf("%.10g", x)
_fmt(x::Bool) = x ? "true" : "false"
_fmt(x) = string(x)

"""
    write_csv(name, header, rows)

Write `rows` (a vector of tuples or vectors) to results/<name> with the given
header. Returns the full path.
"""
function write_csv(name::AbstractString, header::Vector{String}, rows)
    path = joinpath(results_dir(), name)
    open(path, "w") do io
        println(io, join(header, ","))
        for row in rows
            println(io, join((_fmt(x) for x in row), ","))
        end
    end
    return path
end
