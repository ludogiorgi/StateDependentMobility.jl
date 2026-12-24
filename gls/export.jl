# Export the derivative design, common support and published reference fit.
include(joinpath(@__DIR__, "..", "2D", "fixed_basis", "dtstudy", "dt2d_fit.jl"))
using HDF5

function export_design()
    b = BSON.load(joinpath(O, "grid", "gridsums_iscore.bson"))
    r = BSON.load(joinpath(O, "grid", "results_iscore.bson"))
    G, st = b[:G], b[:st]
    ks = FB.candidate_ks(b[:dirs], 2, 2)
    rec = r[:results][((:quad, :TQ), 2, 2)]
    _, states, _ = load_states(get(ENV, "CSM_2D_DATA", joinpath(O, "data", "sim_alpha3.h5")))
    X = reshape(permutedims(states[b[:start]:end, :, :], (1, 3, 2)), :, 2)
    support = FB.support_points(X, b[:xr], b[:yr]; nx=80, ny=80)[1]
    h5open("ref.h5", "w") do h
        h["mu"] = st.mu
        h["sd"] = st.sd
        h["means"] = [b[:means][k] for k in FB.monomial_exponents(5)]
        h["psi"] = b[:psi_center]
        h["support"] = support
        h["csym"] = r[:csym_ref][ks]
        h["c"] = rec[:c]
        h["phi"] = r[:Phi]
        h["cse"] = rec[:cSE]
        h["rgrid"] = r[:refgrid_assess][3]
        h["xg"] = r[:refgrid_assess][1]
        h["yg"] = r[:refgrid_assess][2]
        li = findall(l -> 5 <= l <= 100, G.lags_B)
        for i in 1:36
            P = FB.grid_primitives(G, [i], 0.01)
            B, _, _, _, _ = FB.grid_design(P, G.K, 1:5, 1:9, true, li)
            E, y0 = grid_design_phi(P, G.K, 1:5, 1:9, li)
            h["A$i"] = hcat(B[:, ks], E[:, [1, 3, 2, 4]], y0)
            h["P$i"] = P.Φ
        end
    end
end

export_design()
