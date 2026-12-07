using FastSolvers
using Test
using ForwardDiff
using QuasiMonteCarlo
using SparseArrays: spzeros
using NonlinearSolve: NonlinearLeastSquaresProblem, solve

@testset "Public API" begin
    @test all(name -> isdefined(FastSolvers, name), names(FastSolvers))
    @test BVP() isa FastSolvers.BVPSolver
    @test IVP() isa FastSolvers.IVPSolver
    @test_throws MethodError SquaredExponentialKernel("1.0")
    @test_throws MethodError Matern52Kernel("1.0", "2.0")
end

@testset "RKHS kernels" begin
    include("kernels/interface.jl")
    include("kernels/derivatives.jl")
    include("kernels/function_approx.jl")
end

@testset "Wavelets" begin
    include("wavelets/interface.jl")
    include("wavelets/derivatives.jl")
    include("wavelets/function_approx.jl")
end

@testset "Random feature neural networks" begin
    include("rfnn/interface.jl")
    include("rfnn/derivatives.jl")
    include("rfnn/function_approx.jl")
end

@testset "Explicit Imports" begin
    include("explicit_imports.jl")
end

@testset "JET static analysis" begin
    include("jet.jl")
end
