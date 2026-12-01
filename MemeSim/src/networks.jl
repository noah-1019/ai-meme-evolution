# Undirected graphs as adjacency lists (Stage 3).

"""
    Graph

Undirected simple graph on nodes 1..N stored as adjacency lists. `complete`
marks the complete graph, which simulations handle with population counts
instead of neighbor lists (identical dynamics, O(1) per update).
"""
struct Graph
    adj::Vector{Vector{Int}}
    complete::Bool
    name::String
end

Base.length(g::Graph) = length(g.adj)
degrees(g::Graph) = g.complete ? fill(length(g) - 1, length(g)) : length.(g.adj)
mean_degree(g::Graph) = mean(degrees(g))
nedges(g::Graph) = g.complete ? length(g) * (length(g) - 1) ÷ 2 : sum(length.(g.adj)) ÷ 2

"""Complete graph K_N (the well-mixed population)."""
complete_graph(N::Integer) = Graph([Int[] for _ in 1:N], true, "complete")

function _add_edge!(adj, i, j)
    (i == j || j in adj[i]) && return false
    push!(adj[i], j); push!(adj[j], i)
    return true
end

"""Ring lattice: each node linked to its K nearest neighbors on each side (degree 2K)."""
function ring_lattice(N::Integer, K::Integer)
    adj = [Int[] for _ in 1:N]
    for i in 1:N, d in 1:K
        _add_edge!(adj, i, mod1(i + d, N))
    end
    return Graph(adj, false, "ring")
end

"""
    watts_strogatz(rng, N, K, β)

Small-world graph: start from a ring lattice of degree 2K and rewire the far
end of each lattice edge with probability β to a uniformly random node,
avoiding self-loops and duplicate edges.
"""
function watts_strogatz(rng::AbstractRNG, N::Integer, K::Integer, β::Real)
    adj = [Int[] for _ in 1:N]
    for i in 1:N, d in 1:K
        _add_edge!(adj, i, mod1(i + d, N))
    end
    for i in 1:N, d in 1:K
        j = mod1(i + d, N)
        (j in adj[i] && rand(rng) < β) || continue
        # pick a new endpoint
        for _ in 1:100
            k = rand(rng, 1:N)
            if k != i && !(k in adj[i])
                filter!(!=(j), adj[i]); filter!(!=(i), adj[j])
                _add_edge!(adj, i, k)
                break
            end
        end
    end
    return Graph(adj, false, "small-world")
end

"""
    barabasi_albert(rng, N, m)

Scale-free graph by preferential attachment: start from a complete graph on
m+1 nodes; each new node attaches to m distinct existing nodes chosen with
probability proportional to degree. Degree distribution ~ k^-3.
"""
function barabasi_albert(rng::AbstractRNG, N::Integer, m::Integer)
    adj = [Int[] for _ in 1:N]
    targets = Int[]                 # node list with multiplicity = degree
    for i in 1:(m+1), j in (i+1):(m+1)
        _add_edge!(adj, i, j)
        push!(targets, i, j)
    end
    for v in (m+2):N
        chosen = Int[]
        while length(chosen) < m
            u = targets[rand(rng, 1:length(targets))]
            u in chosen || push!(chosen, u)
        end
        for u in chosen
            _add_edge!(adj, v, u)
            push!(targets, v, u)
        end
    end
    return Graph(adj, false, "scale-free")
end

"""
    assign_ai(rng, g, α; placement=:random)

Boolean vector marking AI nodes: a fraction α of the N nodes, placed either
uniformly at random (`:random`) or on the highest-degree nodes (`:hubs`).
"""
function assign_ai(rng::AbstractRNG, g::Graph, α::Real; placement::Symbol=:random)
    N = length(g)
    nai = round(Int, α * N)
    isai = falses(N)
    nai == 0 && return isai
    if placement === :random
        isai[randperm(rng, N)[1:nai]] .= true
    elseif placement === :hubs
        d = degrees(g) .+ 1e-6 .* rand(rng, N)   # random tie-breaking
        isai[sortperm(d; rev=true)[1:nai]] .= true
    else
        throw(ArgumentError("placement must be :random or :hubs"))
    end
    return isai
end
