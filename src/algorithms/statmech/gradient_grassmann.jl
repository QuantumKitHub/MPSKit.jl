function leading_boundary(
        state::InfiniteMultilineMPS,
        operator::InfiniteMultilineMPO,
        alg::GradientGrassmann,
        envs::MultilineEnvironments = environments(state, operator, state; storage = grassmann_storage(state), alg.backend)
    )
    # read the scheduler here rather than in `fg`, so that the allocator it selects is inferable
    scheduler = Defaults.scheduler[]
    # persistent scratch allocators, so that every call of `fg` reuses the same buffers
    scratch = GrassmannMPS.fg_scratch(state)
    fg(x) = GrassmannMPS.fg(x, operator, envs; alg.backend, scheduler, scratch)
    x, f, g, _, normgradhistory = optimize(
        fg, state,
        alg.method;
        GrassmannMPS.transport!,
        GrassmannMPS.retract,
        GrassmannMPS.inner,
        GrassmannMPS.scale!,
        GrassmannMPS.add!,
        GrassmannMPS.precondition,
        alg.finalize!,
        alg.hasconverged,
        alg.shouldstop,
        isometrictransport = true
    )

    info = _optimkit_info(alg, x, f, g, normgradhistory)
    return x, envs, info
end
