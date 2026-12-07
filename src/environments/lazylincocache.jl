struct LazyLincoCache{A <: LinearCombination, C <: Tuple} <: AbstractMPSEnvironments
    operator::A
    envs::C
end

function environments(below, H::LinearCombination, above = below; kwargs...)
    return LazyLincoCache(H, broadcast(o -> environments(below, o, above; kwargs...), H.opps))
end

environment_storage(envs::LazyLincoCache) = environment_storage(envs.envs)

function release_outdated_halves!(envs::LazyLincoCache, state, direction, site)
    return foreach(e -> release_outdated_halves!(e, state, direction, site), envs.envs)
end

function memory_environments(envs::LazyLincoCache)
    new = memory_environments_map(envs.envs)
    return isnothing(new) ? envs : LazyLincoCache(envs.operator, Tuple(new))
end

function compact_environments!(envs::LazyLincoCache; kwargs...)
    return mapreduce(e -> compact_environments!(e; kwargs...), |, envs.envs; init = false)
end
