using MRIgeneralizedBloch
using Test
using LinearAlgebra
using StaticArrays
using FiniteDifferences
R2slT = precompute_R2sl()

function calc_CRB(ω1, TRF, w, grad_moment)
    _, gradients = simulate_linearapprox(ω1 .* TRF, TRF, TR, ω0, B1, 1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT; grad_list, grad_moment)
    F = real.(gradients' * gradients)
    return dot(w, diag(inv(F)))
end

# Brute-force oracle for the Dₛ-optimal criterion D = det((F⁻¹)_{s,s}), computed
# directly from the full Fisher matrix (no Schur complement), independent of the
# implementation in d_optimal_and_derivatives/schur_complement.
function calc_D(ω1, TRF, parameters_of_interest, grad_moment)
    _, gradients = simulate_linearapprox(ω1 .* TRF, TRF, TR, ω0, B1, 1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT; grad_list, grad_moment)
    F = real.(gradients' * gradients)
    idx_s = findall(parameters_of_interest)
    return det(inv(F)[idx_s, idx_s])
end

##
Npulse = 100
α = [π; abs.(π / 2 * sin.(π * ((0:Npulse-2) / (Npulse - 2))))]
TRF = 300e-6 .+ 200e-6 * cos.(π * (1:Npulse) / Npulse)
TRF[1] = 500e-6
ω1 = α ./ TRF
TR = 3.5e-3

grad_moment = [i == 1 ? :spoiler_dual : :balanced for i ∈ eachindex(ω1)]

B1 = 1
ω0 = 0
m0s = 0.25
R1f = 0.3
R1s = 2
R2f = 1 / 65e-3
T2s = 10e-6
Rex = 20

grad_list = (grad_M0(), grad_m0s(), grad_R1f(), grad_R2f(), grad_Rex(), grad_R1s(), grad_T2s(), grad_ω0(), grad_B1())
w = transpose([1, 1 / m0s, 1 / R1f, 1 / R2f, 0, 0, 0, 0, 0] .^ 2)
poi = [false, true, true, true, false, false, false, false, false] # parameters of interest for Dₛ-optimality: m0s, R1f, R2f; M0, Rex, R1s, T2s, ω0, B1 are marginalized out as nuisance parameters

## ########################################################################
# Test crb_and_derivatives
###########################################################################
# m = simulate_linearapprox(α, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT; grad_list)
# CRB_fd, d_fd = dCRBdm_fd(m,w)

# m = simulate_linearapprox(α, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT; grad_list, output=:realmagnetization)
# CRB, d = MRIgeneralizedBloch.crb_and_derivatives(m, w)

# _dCRBdm    = [d(t,r,g)[i]    for t=1:size(m,1), r=1:size(m,2), g=1:size(m,3), i ∈ 1:11]
# _dCRBdm_fd = [d_fd(t,r,g)[i] for t=1:size(m,1), r=1:size(m,2), g=1:size(m,3), i ∈ 1:11]
# # _dCRBdm_fd[isnan.(_dCRBdm_fd)]
# @test _dCRBdm ≈ _dCRBdm_fd rtol = 1e-2


## ########################################################################
# Test OCT gradients: single loop
###########################################################################
# crb_gradient: analytical

_, _, _ = crb_gradient(ω1, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad_list, w) # test default grad_moment
F0, grad_ω1, grad_TRF = crb_gradient(ω1, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad_list, w; grad_moment)

f_ω1 = _ω1 -> calc_CRB(_ω1, TRF, w, grad_moment)
f_TRF = _TRF -> calc_CRB(ω1, _TRF, w, grad_moment)

_grad_ω1_fd = grad(central_fdm(5, 1; factor=1e6), f_ω1, ω1)[1] # Finite Difference gradient: ω1
@test grad_ω1 ≈ _grad_ω1_fd rtol = 1e-3

_grad_TRF_fd = grad(central_fdm(5, 1; factor=1e6, max_range=5e-8), f_TRF, TRF)[1] # Finite Difference gradient: TRF
@test grad_TRF ≈ _grad_TRF_fd rtol = 1e-3


## ########################################################################
# Test OCT gradients: single loop (d_optimal_gradient)
###########################################################################
# d_optimal_gradient: analytical
_, _, _ = d_optimal_gradient(ω1, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad_list) # test default grad_moment and parameters_of_interest
D0, grad_ω1_D, grad_TRF_D = d_optimal_gradient(ω1, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad_list; parameters_of_interest=poi, grad_moment)

# Cross-check the value of D against the brute-force oracle (full-matrix inverse
# instead of the Schur-complement-based implementation). The full Fisher matrix
# is poorly conditioned here (several nuisance parameters have weak signal
# derivatives), so D is large and the two independent code paths (Schur
# complement vs. explicit full-matrix inverse) only agree to a loose tolerance.
@test D0 ≈ calc_D(ω1, TRF, poi, grad_moment) rtol = 1e-4

f_ω1_D  = _ω1  -> calc_D(_ω1, TRF, poi, grad_moment)
f_TRF_D = _TRF -> calc_D(ω1, _TRF, poi, grad_moment)

_grad_ω1_D_fd = grad(central_fdm(5, 1; factor=1e6), f_ω1_D, ω1)[1] # Finite Difference gradient: ω1
@test grad_ω1_D ≈ _grad_ω1_D_fd rtol = 1e-3

_grad_TRF_D_fd = grad(central_fdm(5, 1; factor=1e5, max_range=5e-8), f_TRF_D, TRF)[1] # Finite Difference gradient: TRF
@test grad_TRF_D ≈ _grad_TRF_D_fd rtol = 1e-3


## ########################################################################
# Test OCT gradients: double loop
###########################################################################
α = hcat(α, α)
ω1 = hcat(ω1, ω1)
TRF = hcat(TRF, TRF)
grad_moment = hcat(grad_moment, grad_moment)

##
F0, grad_ω1_2, grad_TRF_2 = crb_gradient(ω1, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad_list, w; grad_moment)
grad_ω1_2 .*= 4
grad_TRF_2 .*= 4

@test grad_ω1 ≈ grad_ω1_2[1:end÷2] rtol = 1e-5
@test grad_ω1 ≈ grad_ω1_2[end÷2+1:end] rtol = 1e-5
@test grad_TRF ≈ grad_TRF_2[1:end÷2] rtol = 1e-5
@test grad_TRF ≈ grad_TRF_2[end÷2+1:end] rtol = 1e-5


## ########################################################################
# Test OCT gradients: double loop (d_optimal_gradient)
###########################################################################
# Duplicating the (identical) sequence scales the full Fisher matrix F by c = 2,
# hence the Schur complement S by c as well (S is a linear congruence of F),
# so D = det(S⁻¹) scales by c^(-q) and dD/dθ (which involves S⁻¹ twice through
# tr(S⁻¹ dS) plus the overall D prefactor) scales by c^(-(q+1)), where
# q = count(poi) is the number of parameters of interest.
D0, grad_ω1_D2, grad_TRF_D2 = d_optimal_gradient(ω1, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad_list; parameters_of_interest=poi, grad_moment)
c = 2.0^(count(poi) + 1)
grad_ω1_D2 .*= c
grad_TRF_D2 .*= c

@test grad_ω1_D ≈ grad_ω1_D2[1:end÷2] rtol = 1e-5
@test grad_ω1_D ≈ grad_ω1_D2[end÷2+1:end] rtol = 1e-5
@test grad_TRF_D ≈ grad_TRF_D2[1:end÷2] rtol = 1e-5
@test grad_TRF_D ≈ grad_TRF_D2[end÷2+1:end] rtol = 1e-5


## ########################################################################
# Test helper functions
###########################################################################
ω1_min=fill(π/2e-3, size(ω1))
ω1_max=fill(π/1e-3, size(ω1))
TRF_min=fill(200e-6, size(TRF))
TRF_max=fill(400e-6, size(TRF))

_ω1 = copy(ω1)
_TRF = copy(TRF)

x = bound_omega1_TRF!(_ω1, _TRF; ω1_min, ω1_max, TRF_min, TRF_max)
ω1_b, TRF_b = get_bounded_omega1_TRF(x; NSeq=2, ω1_min, ω1_max, TRF_min, TRF_max)

@test ω1_b ≈ _ω1
@test TRF_b ≈ _TRF
@test all(ω1_b .<= ω1_max)
@test all(ω1_b .>= ω1_min)
@test all(TRF_b .<= TRF_max)
@test all(TRF_b .>= TRF_min)

##
ω1_min=zeros(size(ω1))
ω1_max=fill(1e6, size(ω1))
TRF_min=fill(0, size(TRF))
TRF_max=fill(1, size(TRF))

_ω1 = copy(ω1)
_TRF = copy(TRF)

x = bound_omega1_TRF!(_ω1, _TRF; ω1_min, ω1_max, TRF_min, TRF_max)
ω1_b, TRF_b = get_bounded_omega1_TRF(x; NSeq=2, ω1_min, ω1_max, TRF_min, TRF_max)

@test ω1_b ≈ ω1
@test TRF_b ≈ TRF
@test ω1_b ≈ _ω1
@test TRF_b ≈ _TRF
@test all(ω1_b .<= ω1_max)
@test all(ω1_b .>= ω1_min)
@test all(TRF_b .<= TRF_max)
@test all(TRF_b .>= TRF_min)

##
function fg!(F, G, x)
    ω1, TRF = get_bounded_omega1_TRF(x; NSeq=2, ω1_min, ω1_max, TRF_min, TRF_max)

    F, grad_ω1, grad_TRF = crb_gradient(ω1, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad_list, w; grad_moment)
    F = abs(F)

    F += penalty_alpha_curvature!(grad_ω1, grad_TRF, ω1, TRF; grad_moment, λ=1e4)
    F += penalty_RF_power!(grad_ω1, grad_TRF, ω1, TRF; λ=1e-3, Pmax=3e6, TR)
    F += penalty_TRF_variation!(grad_TRF, TRF; grad_moment, λ=1e3)

    apply_bounds_to_grad!(G, x, grad_ω1, grad_TRF; ω1_min, ω1_max, TRF_min, TRF_max)
    return F
end

G = similar(x)
_G = similar(x)
G_fd = grad(central_fdm(5, 1), x -> fg!(nothing, _G, x), x)[1] # Finite Difference gradient

F = fg!(nothing, G, x)

@test G ≈ G_fd rtol = 5e-2