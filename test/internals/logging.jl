println("
---------------------
|   Logging tests    |
---------------------
")

using .TestSetup
using Test
using MPSKit: IterLog, loginit!, logiter!, logfinish!, logcancel!

@testset "IterLog accepts non-Float64 Real errors" begin
    for T in (Float32, Float64, BigFloat, Int)
        err = T === Int ? 1 : T(1.5e-5)
        log = IterLog("test")
        loginit!(log, err)
        @test log.error == Float64(err)
        logiter!(log, 1, err)
        @test log.error == Float64(err)
        logfinish!(log, 2, err)
        @test log.error == Float64(err)
        logcancel!(log, 3, err)
        @test log.error == Float64(err)
    end
end
