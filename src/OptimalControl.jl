# ============================================================================
# Optimal Control for Cramér-Rao Bound Minimization
#
# State vector convention (11 components per gradient parameter):
#   [xf, yf, zf, xs, zs, ∂xf/∂θ, ∂yf/∂θ, ∂zf/∂θ, ∂xs/∂θ, ∂zs/∂θ, 1]
#    1    2    3   4   5     6       7        8       9       10      11
#
# The measured signal is s = xf + i·yf (components 1 and 2).
# The signal derivative wrt. parameter θ is ∂s/∂θ = m[6] + i·m[7].
#
# The Fisher information matrix is the real-valued matrix:
#   F[g1,g2] = Σ_t (∂xf/∂θ_g1 · ∂xf/∂θ_g2 + ∂yf/∂θ_g1 · ∂yf/∂θ_g2)
#            = Re{ Σ_t conj(∂s/∂θ_g1) · ∂s/∂θ_g2 }
#
# Adjoint-state optimal control pipeline (per sequence):
#   1. build_propagators            – E[t,g] and derivatives dE/dω₁, dE/dTRF
#   2. steady_state_operator        – cycle operator Q[g] for periodic boundaries
#   3. steady_state_magnetization   – solve for and propagate the periodic state
#   4. assemble_fisher_matrix       – F from steady-state signal derivatives
#   5. crb_and_derivatives          – CRB = wᵀ diag(F⁻¹) and ∂CRB/∂m sources
#      d_optimal_and_derivatives    – D = det((F⁻¹)_{s,s}) via Schur complement and ∂D/∂m sources
#   6. adjoint_backpropagate        – co-state P driven by ∂CRB/∂m (or ∂D/∂m) sources
#   7. control_gradients            – ∂CRB/∂ω₁ and ∂CRB/∂TRF via ⟨P, dE·m⟩
# ============================================================================

"""
    CRB, grad_ω1, grad_TRF = crb_gradient(ω1, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad_list, weights; grad_moment=...)

Calculate the Cramér-Rao bound (CRB) and its gradients wrt. the RF controls
`ω1` (amplitude) and `TRF` (duration) using the adjoint state method.

The CRB is computed as `wᵀ diag(F⁻¹)`, where `F` is the Fisher information
matrix assembled from the steady-state signal derivatives, and `w` are
user-supplied weights for each fitted parameter.

# Arguments
- `ω1`: RF amplitude per pulse in rad/s. Vector (single sequence) or matrix (columns = sequences).
- `TRF`: RF pulse duration per pulse in seconds. Same shape as `ω1`.
- `TR::Real`: Repetition time in seconds
- `ω0::Real`: Off-resonance frequency in rad/s
- `B1::Real`: Normalized transmit B1 field, i.e. B1 = 1 corresponds to a well-calibrated B1 field
- `m0s::Real`: Fractional size of the semi-solid pool; should be in range of 0 to 1
- `R1f::Real`: Longitudinal relaxation rate of the free pool in 1/seconds
- `R2f::Real`: Transversal relaxation rate of the free pool in 1/seconds
- `Rex::Real`: Exchange rate between the two spin pools in 1/seconds
- `R1s::Real`: Longitudinal relaxation rate of the semi-solid pool in 1/seconds
- `T2s::Real`: Transversal relaxation time of the semi-solid pool in seconds
- `R2slT::NTuple{3, Function}`: Tuple of three functions: R2sl(TRF, ω1, B1, T2s), dR2sldB1(TRF, ω1, B1, T2s), and R2sldT2s(TRF, ω1, B1, T2s). Can be generated with [`precompute_R2sl`](@ref)
- `grad_list::Tuple{<:grad_param}`: Tuple that specifies the gradients that are calculated; any subset/order of `(grad_M0(), grad_m0s(), grad_R1f(), grad_R2f(), grad_Rex(), grad_R1s(), grad_T2s(), grad_ω0(), grad_B1())`; the derivative wrt. to apparent `R1a = R1f = R1s` can be calculated with `grad_R1a()`. Including `grad_M0()` is recommended to account for the equilibrium magnetization in the CRB.
- `weights::transpose(Vector{Real})`: Row vector of weights applied to the Cramér-Rao bounds of the individual parameters, matching `grad_list` in order and length.

# Optional Keyword Arguments:
- `grad_moment`: Gradient spoiling scheme per pulse (`:balanced`, `:crusher`, `:spoiler_dual`, `:spoiler_prepulse`). `:balanced` simulates a TR with all gradient moments nulled. `:crusher` assumes equivalent (non-zero) gradient moments before and simulates the refocussing path of the extended phase graph. `:spoiler_prepulse` nulls all transverse magnetization before the RF pulse, emulating an idealized FLASH. `:spoiler_dual` nulls all transverse magnetization before and after the RF pulse.

# Examples
```jldoctest
julia> CRB, grad_ω1, grad_TRF = crb_gradient(range(pi/2, π, 100), range(100e-6, 400e-6, 100), 3.5e-3, 0, 1, 0.15, 0.5, 15, 30, 4, 10e-6, precompute_R2sl(), [grad_M0(), grad_m0s(), grad_R2f()], transpose([0, 1, 1]));

```
See also: [Optimal Control](@ref)
"""
function crb_gradient(ω1, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad_list, weights; grad_moment=[i[1] == 1 ? :spoiler_dual : :balanced for i ∈ CartesianIndices(ω1)])
    nSeq = size(ω1, 2)
    @assert length(weights) == length(grad_list) "weights must have the same length as grad_list"

    propagators   = Vector{Matrix{SMatrix{11,11,Float64}}}(undef, nSeq)
    dprop_dω1     = similar(propagators)
    dprop_dTRF    = similar(propagators)
    cycle_ops     = Vector{Vector{SMatrix{11,11,Float64}}}(undef, nSeq)
    magnetization = Vector{Matrix{SVector{11,Float64}}}(undef, nSeq)

    grad_ω1  = similar(ω1)
    grad_TRF = similar(ω1)

    # Forward pass: build propagators and compute steady-state magnetization
    Threads.@threads for iSeq ∈ eachindex(propagators)
        propagators[iSeq], dprop_dω1[iSeq], dprop_dTRF[iSeq] = @views build_propagators(
            ω1[:, iSeq], TRF[:, iSeq], TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad_list;
            grad_moment=grad_moment[:, iSeq])
        cycle_ops[iSeq]     = steady_state_operator(propagators[iSeq])
        magnetization[iSeq] = steady_state_magnetization(cycle_ops[iSeq], propagators[iSeq])
    end

    # CRB and its derivative wrt. magnetization components
    CRB, crb_source = crb_and_derivatives(magnetization, weights)

    # Backward pass: adjoint backpropagation → control gradients
    for iSeq ∈ eachindex(propagators)
        source_iSeq = (t, g) -> crb_source(iSeq, t, g)
        costate = adjoint_backpropagate(source_iSeq, cycle_ops[iSeq], propagators[iSeq])
        grad_ω1[:, iSeq], grad_TRF[:, iSeq] = control_gradients(
            costate, magnetization[iSeq], propagators[iSeq], dprop_dω1[iSeq], dprop_dTRF[iSeq])
    end

    return CRB, grad_ω1, grad_TRF
end

"""
    D, grad_ω1, grad_TRF = d_optimal_gradient(ω1, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad_list; parameters_of_interest=trues(length(grad_list)), grad_moment=...)

Calculate the Dₛ-optimal design criterion `D = det((F⁻¹)_{s,s})` — the
determinant of the principal submatrix of the inverse Fisher information
matrix `F⁻¹` restricted to the "parameters of interest" `s` — and its
gradients wrt. the RF controls `ω1` and `TRF`, using the adjoint state
method.

Parameters not marked as of interest (nuisance parameters, e.g. `grad_ω0()`
near `ω0 = 0`, or `grad_M0()`) are *marginalized out* via the Schur
complement rather than simply dropped from the matrix. This is the
statistically correct generalization of the per-parameter weighting used in
[`crb_gradient`](@ref) (A-optimality) to the determinant/D-optimal criterion
and is known as Dₛ-optimality: `(F⁻¹)_{s,s} = S⁻¹`, where
`S = F_{s,s} - F_{s,n} F_{n,n}⁻¹ F_{n,s}` is the Schur complement of the
nuisance block `n`. `S` is computed via Cholesky factorizations instead of
explicit matrix inversion, which is numerically more stable, in particular
when a nuisance parameter has a (near-)vanishing signal derivative (e.g.
`ω0` close to `0`), which would otherwise make the full Fisher matrix `F`
poorly conditioned.

No additional per-parameter unit/scale normalization (as used for the `w` in
[`crb_gradient`](@ref)) is applied here: for a fixed `parameters_of_interest` mask, rescaling
the kept parameters by constants only rescales `D` by a constant positive
factor (a diagonal congruence of `S`), which does not change the location
of the optimum nor the gradients' directions, only the reported scale of
`D`.

# Arguments
Same as [`crb_gradient`](@ref), except that `weights` is replaced by the keyword argument `parameters_of_interest` below.

# Optional Keyword Arguments:
- `parameters_of_interest::Vector{Bool}`: Boolean mask, same length and order as `grad_list`. `true` marks a parameter of interest that is included in the determinant; `false` marks a nuisance parameter that is marginalized out via the Schur complement. At least one entry must be `true`. Defaults to `trues(length(grad_list))`, i.e. no nuisance parameters and `D = det(F⁻¹)`.
- `grad_moment`: Same as [`crb_gradient`](@ref).

# Examples
```jldoctest
julia> D, grad_ω1, grad_TRF = d_optimal_gradient(range(pi/2, π, 100), range(100e-6, 400e-6, 100), 3.5e-3, 0, 1, 0.15, 0.5, 15, 30, 4, 10e-6, precompute_R2sl(), [grad_M0(), grad_m0s(), grad_R2f()]; parameters_of_interest=[false, true, true]);

```
See also: [`crb_gradient`](@ref), [Optimal Control](@ref)
"""
function d_optimal_gradient(ω1, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad_list; parameters_of_interest=trues(length(grad_list)), grad_moment=[i[1] == 1 ? :spoiler_dual : :balanced for i ∈ CartesianIndices(ω1)])
    nSeq = size(ω1, 2)
    @assert length(parameters_of_interest) == length(grad_list) "parameters_of_interest must have the same length as grad_list"

    propagators   = Vector{Matrix{SMatrix{11,11,Float64}}}(undef, nSeq)
    dprop_dω1     = similar(propagators)
    dprop_dTRF    = similar(propagators)
    cycle_ops     = Vector{Vector{SMatrix{11,11,Float64}}}(undef, nSeq)
    magnetization = Vector{Matrix{SVector{11,Float64}}}(undef, nSeq)

    grad_ω1  = similar(ω1)
    grad_TRF = similar(ω1)

    # Forward pass: build propagators and compute steady-state magnetization
    Threads.@threads for iSeq ∈ eachindex(propagators)
        propagators[iSeq], dprop_dω1[iSeq], dprop_dTRF[iSeq] = @views build_propagators(
            ω1[:, iSeq], TRF[:, iSeq], TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad_list;
            grad_moment=grad_moment[:, iSeq])
        cycle_ops[iSeq]     = steady_state_operator(propagators[iSeq])
        magnetization[iSeq] = steady_state_magnetization(cycle_ops[iSeq], propagators[iSeq])
    end

    # D-optimal criterion and its derivative wrt. magnetization components
    D, d_source = d_optimal_and_derivatives(magnetization, parameters_of_interest)

    # Backward pass: adjoint backpropagation → control gradients
    for iSeq ∈ eachindex(propagators)
        source_iSeq = (t, g) -> d_source(iSeq, t, g)
        costate = adjoint_backpropagate(source_iSeq, cycle_ops[iSeq], propagators[iSeq])
        grad_ω1[:, iSeq], grad_TRF[:, iSeq] = control_gradients(
            costate, magnetization[iSeq], propagators[iSeq], dprop_dω1[iSeq], dprop_dTRF[iSeq])
    end

    return D, grad_ω1, grad_TRF
end


# ============================================================================
# Step 1: Build propagators and their derivatives wrt. ω₁ and TRF
# ============================================================================

"""
    E, dEdω1, dEdTRF = build_propagators(ω1, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad_list; grad_moment)

Compute the per-pulse propagator `E[t, g]` and its derivatives `dE/dω₁[t, g]`
and `dE/dTRF[t, g]` for each time step `t` and gradient parameter index `g`.

Each propagator maps the 11-component state vector from one TR to the next,
incorporating free precession, RF pulse, phase cycling, and gradient spoiling.

Derivatives are computed via augmented 22×22 matrix exponentials:
`exp([H 0; dH/dθ H] · τ)` yields both `exp(H·τ)` and `d(exp(H·τ))/dθ`
in a single matrix exponential.
"""
function build_propagators(ω1, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad_list; grad_moment)
    E      = Array{SMatrix{11,11,Float64,121}}(undef, length(ω1), length(grad_list))
    dEdω1  = Array{SMatrix{11,11,Float64,121}}(undef, length(ω1), length(grad_list))
    dEdTRF = Array{SMatrix{11,11,Float64,121}}(undef, length(ω1), length(grad_list))

    cache = ExponentialUtilities.alloc_mem(zeros(22, 22), ExpMethodHigham2005Base())
    augmented_H = zeros(Float64, 22, 22)

    prop_phasecycle = z_rotation_propagator(π, grad_m0s())
    for g ∈ eachindex(grad_list)
        grad = grad_list[g]

        for t ∈ 1:length(ω1)
            if grad_moment[t] == :crusher
                build_crushed_propagator!(E, dEdω1, dEdTRF, t, g, ω1[t], TRF[t], TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad, prop_phasecycle, augmented_H, cache)
            else
                build_pulse_propagator!(E, dEdω1, dEdTRF, t, g, ω1[t], TRF[t], TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad, prop_phasecycle, augmented_H, cache, grad_moment[t])
            end
        end
    end
    return E, dEdω1, dEdTRF
end

"""
    build_pulse_propagator!(E, dEdω1, dEdTRF, t, g, ...)

Compute the propagator and its ω₁/TRF derivatives for a single non-crushed
RF pulse at time index `t` and gradient parameter index `g`, writing results
into `E[t,g]`, `dEdω1[t,g]`, and `dEdTRF[t,g]`.

The full TR propagator is: `prop_freeprec · prop_pulse · prop_phasecycle · prop_freeprec`,
where `prop_freeprec` includes gradient spoiling and half-TR free precession.
"""
function build_pulse_propagator!(E, dEdω1, dEdTRF, t, g, ω1, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad, prop_phasecycle, augmented_H, cache, grad_moment)
    # Free-precession Hamiltonian (no RF) and half-TR propagator with spoiling
    H_freeprec = hamiltonian_linear(0.0, B1, ω0, 1.0, 1.0, m0s, R1f, R2f, Rex, R1s, 0.0, 0.0, 0.0, grad)
    spoiler = grad_moment == :spoiler_dual ? xy_destructor(H_freeprec) : xs_destructor(H_freeprec)
    prop_freeprec = spoiler * exp(H_freeprec * ((TR - TRF) / 2))

    # Pulse Hamiltonian (during RF)
    H_pulse = hamiltonian_linear(ω1, B1, ω0, 1, 1.0, m0s, R1f, R2f, Rex, R1s,
        R2slT.R2sl(TRF, ω1 * TRF, B1, T2s),
        R2slT.dR2sl_dT2s(TRF, ω1 * TRF, B1, T2s),
        R2slT.dR2sl_dB1(TRF, ω1 * TRF, B1, T2s),
        grad)

    # --- Derivative wrt. ω₁ via augmented matrix exponential ---
    dHdω1 = d_hamiltonian_linear_dω1(B1, 1,
        R2slT.dR2sl_dω1(TRF, ω1 * TRF, B1, T2s),
        R2slT.d2R2sl_dT2s_dω1(TRF, ω1 * TRF, B1, T2s),
        R2slT.d2R2sl_dB1_dω1(TRF, ω1 * TRF, B1, T2s),
        grad)

    # Augmented system: [H_pulse, 0; dH/dω₁, H_pulse] * TRF
    @views augmented_H[1:11, 1:11]   .= H_pulse
    @views augmented_H[12:22, 12:22] .= H_pulse
    @views augmented_H[1:11, 12:22]  .= 0
    @views augmented_H[12:22, 1:11]  .= dHdω1
    augmented_H .*= TRF
    exp_aug = exponential!(augmented_H, ExpMethodHigham2005Base(), cache)

    prop_pulse      = SMatrix{11,11}(@view exp_aug[1:11, 1:11])
    dprop_pulse_dω1 = SMatrix{11,11}(@view exp_aug[12:end, 1:11])
    E[t, g]     = prop_freeprec * prop_pulse * prop_phasecycle * prop_freeprec
    dEdω1[t, g] = prop_freeprec * dprop_pulse_dω1 * prop_phasecycle * prop_freeprec

    # --- Derivative wrt. TRF via augmented matrix exponential ---
    dHdTRF = H_pulse + d_hamiltonian_linear_dTRF_add(TRF,
        R2slT.dR2sl_dTRF(TRF, ω1 * TRF, B1, T2s),
        R2slT.d2R2sl_dT2s_dTRF(TRF, ω1 * TRF, B1, T2s),
        R2slT.d2R2sl_dB1_dTRF(TRF, ω1 * TRF, B1, T2s),
        grad)
    H_pulse *= TRF
    @views augmented_H[1:11, 1:11]   .= H_pulse
    @views augmented_H[12:22, 12:22] .= H_pulse
    @views augmented_H[1:11, 12:22]  .= 0
    @views augmented_H[12:22, 1:11]  .= dHdTRF
    exp_aug = exponential!(augmented_H, ExpMethodHigham2005Base(), cache)

    prop_pulse        = SMatrix{11,11}(@view exp_aug[1:11, 1:11])
    dprop_pulse_dTRF  = SMatrix{11,11}(@view exp_aug[12:end, 1:11])
    # Chain rule: TRF also affects the free-precession duration (TR - TRF)/2
    dEdTRF[t, g] = prop_freeprec * ((dprop_pulse_dTRF - (1 / 2 * H_freeprec * prop_pulse)) * prop_phasecycle - (1 / 2 * prop_pulse * prop_phasecycle * H_freeprec)) * prop_freeprec
    return nothing
end

"""
    build_crushed_propagator!(E, dEdω1, dEdTRF, t, g, ...)

Compute the propagator for a crushed (inversion) pulse at time index `t` and
gradient parameter index `g`. Crushed pulses have zero derivatives wrt. ω₁
and TRF (they are not optimized).
"""
function build_crushed_propagator!(E, dEdω1, dEdTRF, t, g, ω1, TRF, TR, ω0, B1, m0s, R1f, R2f, Rex, R1s, T2s, R2slT, grad, prop_phasecycle, _, _)
    prop_freeprec = exp(hamiltonian_linear(0, B1, ω0, TR / 2, 1.0, m0s, R1f, R2f, Rex, R1s, 0, 0, 0, grad))
    prop_freeprec = xs_destructor(prop_freeprec) * prop_freeprec
    prop_pulse = propagator_linear_crushed_pulse(ω1, TRF, B1,
        R2slT.R2sl(TRF, ω1 * TRF, B1, T2s),
        R2slT.dR2sl_dT2s(TRF, ω1 * TRF, B1, T2s),
        R2slT.dR2sl_dB1(TRF, ω1 * TRF, B1, T2s),
        grad)
    E[t, g] = prop_freeprec * prop_pulse * prop_phasecycle * prop_freeprec
    dEdω1[t, g]  = @SMatrix zeros(11, 11)
    dEdTRF[t, g] = @SMatrix zeros(11, 11)
    return nothing
end


# ============================================================================
# Steps 2-3: Steady-state boundary conditions and magnetization propagation
# ============================================================================

"""
    cycle_ops = steady_state_operator(propagators)

Compute the cycle operator `Q[g] = A₀(A) - A` for each gradient parameter,
where `A = E[1] · E[end] · ... · E[2]` is the full-cycle propagator. The
steady-state magnetization satisfies `Q · m = c`, where `c` encodes the
thermal equilibrium source and `A₀` zeroes the affine (thermal equilibrium) row.
"""
function steady_state_operator(propagators)
    cycle_ops = Vector{SMatrix{11,11,Float64}}(undef, size(propagators, 2))

    for g ∈ axes(propagators, 2)
        A = propagators[1, g]
        for t = size(propagators, 1):-1:2
            A = A * propagators[t, g]
        end
        cycle_ops[g] = A0(A) - A
    end
    return cycle_ops
end

"""
    magnetization = steady_state_magnetization(cycle_ops, propagators)

Solve for the periodic steady-state magnetization and propagate it through
all time steps. Returns `magnetization[t, g]` as an 11-component `SVector`
for each time step `t` and gradient parameter `g`.
"""
function steady_state_magnetization(cycle_ops, propagators)
    magnetization = similar(propagators, SVector{11,Float64})

    for g ∈ axes(propagators, 2)
        m = cycle_ops[g] \ C(cycle_ops[g])
        magnetization[1, g] = m
        for t = 2:size(propagators, 1)
            m = propagators[t, g] * m
            magnetization[t, g] = m
        end
    end
    return magnetization
end


# ============================================================================
# Steps 4-5: Fisher information matrix, CRB, and ∂CRB/∂m
# ============================================================================

"""
    CRBSourceTerms(dCRB_dxf, dCRB_dyf)

Callable struct storing the source terms `∂CRB/∂m` for adjoint backpropagation.
Call as `source(iSeq, t, g)` to get an 11-component `SVector` with non-zero
entries at positions 6 (∂CRB/∂(∂xf/∂θ)) and 7 (∂CRB/∂(∂yf/∂θ)).
"""
struct CRBSourceTerms
    dCRB_dxf::Vector{Array{Float64}}
    dCRB_dyf::Vector{Array{Float64}}
end

function (s::CRBSourceTerms)(iSeq, t, g)
    @SVector [0, 0, 0, 0, 0, s.dCRB_dxf[iSeq][t, g], s.dCRB_dyf[iSeq][t, g], 0, 0, 0, 0]
end

"""
    fisher = assemble_fisher_matrix(magnetization)

Assemble the Fisher information matrix from the steady-state magnetization.

The signal derivative wrt. parameter `g` at time `t` has real part `m[t,g][6]`
(= ∂xf/∂θ_g) and imaginary part `m[t,g][7]` (= ∂yf/∂θ_g). The FIM is the
real symmetric matrix:

    F[g1, g2] = Σ_{t,seq} (∂xf/∂θ_g1 · ∂xf/∂θ_g2 + ∂yf/∂θ_g1 · ∂yf/∂θ_g2)
"""
function assemble_fisher_matrix(magnetization)
    N_grad = size(magnetization[1], 2)
    fisher = zeros(Float64, N_grad, N_grad)
    for iSeq ∈ eachindex(magnetization), g2 ∈ 1:N_grad, g1 ∈ 1:N_grad, t ∈ axes(magnetization[iSeq], 1)
        fisher[g1, g2] += magnetization[iSeq][t, g1][6] * magnetization[iSeq][t, g2][6] +
                          magnetization[iSeq][t, g1][7] * magnetization[iSeq][t, g2][7]
    end
    return fisher
end

"""
    CRB, crb_source = crb_and_derivatives(magnetization, weights)

Compute the weighted Cramér-Rao bound `CRB = wᵀ diag(F⁻¹)` and the source
terms `∂CRB/∂m` needed to drive the adjoint backpropagation.

Returns `crb_source` as a [`CRBSourceTerms`](@ref) callable struct, where
`crb_source(iSeq, t, g)` returns an 11-component `SVector` with non-zero
entries only at positions 6 (∂CRB/∂(∂xf/∂θ)) and 7 (∂CRB/∂(∂yf/∂θ)).
These source terms use the chain rule through `CRB = wᵀ diag(F⁻¹)` and
`∂F⁻¹/∂x = -F⁻¹ (∂F/∂x) F⁻¹`.
"""
function crb_and_derivatives(magnetization, weights)
    N_grad = size(magnetization[1], 2)

    fisher = assemble_fisher_matrix(magnetization)
    fisher_inv = inv(fisher)
    CRB = dot(weights, diag(fisher_inv))

    # Compute ∂CRB/∂(∂xf/∂θ) and ∂CRB/∂(∂yf/∂θ) for each (t, g, seq)
    dCRB_dxf = [Array{Float64}(undef, size(Yi, 1), size(Yi, 2)) for Yi ∈ magnetization]
    dCRB_dyf = [Array{Float64}(undef, size(Yi, 1), size(Yi, 2)) for Yi ∈ magnetization]
    dFdm = similar(fisher)
    tmp  = similar(fisher)

    for iSeq ∈ eachindex(magnetization), g1 ∈ 1:N_grad, t ∈ axes(magnetization[iSeq], 1)
        # ∂CRB/∂(∂xf/∂θ_g1) at time t: uses ∂F/∂(∂xf/∂θ_g1)
        dFdm .= 0
        for g2 ∈ 1:N_grad
            dFdm[g1, g2] = magnetization[iSeq][t, g2][6]
            dFdm[g2, g1] = magnetization[iSeq][t, g2][6]
        end
        dFdm[g1, g1] = 2 * magnetization[iSeq][t, g1][6]
        mul!(dFdm, fisher_inv, mul!(tmp, dFdm, fisher_inv))
        dCRB_dxf[iSeq][t, g1] = dot(weights, diag(dFdm))

        # ∂CRB/∂(∂yf/∂θ_g1) at time t: uses ∂F/∂(∂yf/∂θ_g1)
        dFdm .= 0
        for g2 ∈ 1:N_grad
            dFdm[g1, g2] = magnetization[iSeq][t, g2][7]
            dFdm[g2, g1] = magnetization[iSeq][t, g2][7]
        end
        dFdm[g1, g1] = 2 * magnetization[iSeq][t, g1][7]
        mul!(dFdm, fisher_inv, mul!(tmp, dFdm, fisher_inv))
        dCRB_dyf[iSeq][t, g1] = dot(weights, diag(dFdm))
    end

    return CRB, CRBSourceTerms(dCRB_dxf, dCRB_dyf)
end

"""
    S, L, chol_S = schur_complement(fisher, idx_s, idx_n)

Compute the Schur complement `S = F_{s,s} - F_{s,n} F_{n,n}⁻¹ F_{n,s}` of the
nuisance block `n = idx_n` in the Fisher matrix `fisher`, restricted to the
parameters of interest `s = idx_s`. `L = F_{n,n}⁻¹ F_{n,s}` is returned
alongside for reuse in [`trace_Sinv_dS`](@ref), and `chol_S` is the Cholesky
factorization of `S`, used for stable `logdet` and `S⁻¹ · (⋅)` evaluations.

If `idx_n` is empty (no nuisance parameters), `S = F_{s,s}` directly.

Both `F_{n,n}⁻¹ F_{n,s}` and the final `S⁻¹` are evaluated via Cholesky
factorization/back-substitution rather than explicit matrix inversion,
which avoids the numerical instabilities that `inv` can introduce when a
nuisance parameter (e.g. `grad_ω0()` near `ω0 = 0`) has a near-vanishing
signal derivative and hence makes the full Fisher matrix poorly conditioned.
"""
function schur_complement(fisher, idx_s, idx_n)
    F_ss = fisher[idx_s, idx_s]
    if isempty(idx_n)
        L = zeros(0, length(idx_s))
        S = Symmetric(F_ss)
    else
        F_sn = fisher[idx_s, idx_n]
        chol_nn = cholesky(Symmetric(fisher[idx_n, idx_n]))
        L = chol_nn \ fisher[idx_n, idx_s]
        S = Symmetric(F_ss - F_sn * L)
    end
    return S, L, cholesky(S)
end

"""
    t = trace_Sinv_dS(dFdm, idx_s, idx_n, L, chol_S)

Compute `tr(S⁻¹ · dS) = d(log det S)`, where `dS` is the differential of the
Schur complement `S` induced by the Fisher-matrix differential `dFdm`:

    dS = dF_ss - dF_sn·L - (dF_sn·L)ᵀ + Lᵀ·dF_nn·L

with `L = F_{n,n}⁻¹ F_{n,s}` (from [`schur_complement`](@ref)). `S⁻¹ · dS`
is evaluated via the Cholesky factorization `chol_S` (back-substitution)
rather than an explicit `inv(S)`, for the same numerical-stability reasons
as in [`schur_complement`](@ref).
"""
function trace_Sinv_dS(dFdm, idx_s, idx_n, L, chol_S)
    dF_ss = dFdm[idx_s, idx_s]
    if isempty(idx_n)
        dS = dF_ss
    else
        dF_snL = dFdm[idx_s, idx_n] * L
        dS = dF_ss - dF_snL - transpose(dF_snL) + transpose(L) * dFdm[idx_n, idx_n] * L
    end
    return tr(chol_S \ dS)
end

"""
    D, d_source = d_optimal_and_derivatives(magnetization, parameters_of_interest)

Compute the Dₛ-optimal design criterion `D = det((F⁻¹)_{s,s})`, where
`s = findall(parameters_of_interest)`, and the source terms `∂D/∂m` needed to drive the
adjoint backpropagation.

`(F⁻¹)_{s,s}` equals `S⁻¹`, where `S` is the Schur complement of the
nuisance block `n = findall(.!parameters_of_interest)`, computed by [`schur_complement`](@ref).
Working in log-space, `log D = -log det S`, so `D = exp(-logdet(chol_S))`;
this avoids directly forming the (potentially tiny or huge) determinant.

The derivative of `D` wrt. a Fisher-matrix perturbation `dF` follows from
Jacobi's formula for the log-determinant, `d(log det S) = tr(S⁻¹ dS)`
(evaluated by [`trace_Sinv_dS`](@ref)), combined with `D = exp(-log det S)`:

    dD = -D · d(log det S) = -D · tr(S⁻¹ dS)

Note that `d_source`, like [`crb_and_derivatives`](@ref)'s `crb_source`, stores
the *negated* derivative `-dD = +D · tr(S⁻¹ dS)`. This matches the sign
convention of [`crb_and_derivatives`](@ref) (whose source terms are also the
negative of `∂CRB/∂m`, since `∂F⁻¹/∂x = -F⁻¹ (∂F/∂x) F⁻¹` introduces an
implicit minus sign there too), which is required for consistency with
[`adjoint_backpropagate`](@ref) and [`control_gradients`](@ref).

Returns `d_source` as a [`CRBSourceTerms`](@ref) callable struct, where
`d_source(iSeq, t, g)` returns an 11-component `SVector` with non-zero
entries only at positions 6 (∂D/∂(∂xf/∂θ)) and 7 (∂D/∂(∂yf/∂θ)).
"""
function d_optimal_and_derivatives(magnetization, parameters_of_interest)
    N_grad = size(magnetization[1], 2)
    idx_s = findall(parameters_of_interest)
    idx_n = findall(.!parameters_of_interest)

    fisher = assemble_fisher_matrix(magnetization)
    _, L, chol_S = schur_complement(fisher, idx_s, idx_n)
    D = exp(-logdet(chol_S))

    # Compute ∂D/∂(∂xf/∂θ) and ∂D/∂(∂yf/∂θ) for each (t, g, seq)
    dCRB_dxf = [Array{Float64}(undef, size(Yi, 1), size(Yi, 2)) for Yi ∈ magnetization]
    dCRB_dyf = [Array{Float64}(undef, size(Yi, 1), size(Yi, 2)) for Yi ∈ magnetization]
    dFdm = similar(fisher)

    for iSeq ∈ eachindex(magnetization), g1 ∈ 1:N_grad, t ∈ axes(magnetization[iSeq], 1)
        # ∂D/∂(∂xf/∂θ_g1) at time t: uses ∂F/∂(∂xf/∂θ_g1)
        dFdm .= 0
        for g2 ∈ 1:N_grad
            dFdm[g1, g2] = magnetization[iSeq][t, g2][6]
            dFdm[g2, g1] = magnetization[iSeq][t, g2][6]
        end
        dFdm[g1, g1] = 2 * magnetization[iSeq][t, g1][6]
        dCRB_dxf[iSeq][t, g1] = D * trace_Sinv_dS(dFdm, idx_s, idx_n, L, chol_S)

        # ∂D/∂(∂yf/∂θ_g1) at time t: uses ∂F/∂(∂yf/∂θ_g1)
        dFdm .= 0
        for g2 ∈ 1:N_grad
            dFdm[g1, g2] = magnetization[iSeq][t, g2][7]
            dFdm[g2, g1] = magnetization[iSeq][t, g2][7]
        end
        dFdm[g1, g1] = 2 * magnetization[iSeq][t, g1][7]
        dCRB_dyf[iSeq][t, g1] = D * trace_Sinv_dS(dFdm, idx_s, idx_n, L, chol_S)
    end

    return D, CRBSourceTerms(dCRB_dxf, dCRB_dyf)
end


# ============================================================================
# Step 6: Adjoint backpropagation
# ============================================================================

"""
    costate = adjoint_backpropagate(crb_source, cycle_ops, propagators)

Compute the adjoint (co-state) variables by backpropagating the CRB source
terms through the pulse sequence.

The adjoint equation is the time-reversed analog of the forward propagation,
driven by the source terms `∂CRB/∂m(t,g)`. The computation has two phases:

**Phase 1 — Accumulate boundary condition:** Sum all source contributions
backward through the sequence to find `λ = Σ_t E[T→t]ᵀ · source(t)`,
then solve the periodic boundary condition `P[end] = Q⁻ᵀ · λ`.

**Phase 2 — Backward propagation:** Starting from `P[end]`, propagate the
co-state backward: `P[t-1] = E[t+1]ᵀ · P[t] + source(t)`, accumulating
source terms at each step.
"""
function adjoint_backpropagate(crb_source, cycle_ops, propagators)
    costate = similar(propagators, Array{Float64})

    # Phase 1: accumulate source terms backward to find boundary λ
    λ = @view costate[end, :]
    for g ∈ 1:size(propagators, 2)
        λ[g] = crb_source(size(propagators, 1), g)
    end
    for t = size(propagators, 1)-1:-1:1
        for g ∈ axes(propagators, 2)
            λ[g] = transpose(propagators[t+1, g]) * λ[g]
            λ[g] += crb_source(t, g)
        end
    end

    # Solve periodic boundary condition: P[end] = Q⁻ᵀ · λ
    for g ∈ axes(propagators, 2)
        costate[end, g] = inv(transpose(cycle_ops[g])) * λ[g]
    end

    # Phase 2: backward propagation with source injection
    for t ∈ size(propagators, 1):-1:2
        for g ∈ axes(propagators, 2)
            next_prop = propagators[mod(t, size(propagators, 1))+1, g]
            costate[t-1, g] = transpose(next_prop) * costate[t, g]
            costate[t-1, g] .+= crb_source(t, g)
        end
    end
    return costate
end


# ============================================================================
# Step 7: Control gradients via inner product ⟨costate, dE · magnetization⟩
# ============================================================================

"""
    grad_ω1, grad_TRF = control_gradients(costate, magnetization, propagators, dprop_dω1, dprop_dTRF)

Compute the gradients of the CRB wrt. the RF controls `ω1` and `TRF` by
evaluating the inner product `⟨P[t-1], dE[t]/dθ · m[t-1]⟩` at each time step,
where `P` is the co-state (adjoint variable) and `m` is the magnetization.
"""
function control_gradients(costate, magnetization, propagators, dprop_dω1, dprop_dTRF)
    grad_ω1  = zeros(size(propagators, 1))
    grad_TRF = zeros(size(propagators, 1))

    for g ∈ axes(magnetization, 2), t ∈ axes(magnetization, 1)
        t_prev = mod1(t - 1, size(magnetization, 1))
        grad_ω1[t]  -= transpose(costate[t_prev, g]) * (dprop_dω1[t, g]  * magnetization[t_prev, g])
        grad_TRF[t] -= transpose(costate[t_prev, g]) * (dprop_dTRF[t, g] * magnetization[t_prev, g])
    end
    return grad_ω1, grad_TRF
end