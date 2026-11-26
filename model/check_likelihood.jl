# Cross-check: run DSGE.jl's own Kalman filter and smoother on a data matrix
# produced by the Python pipeline, and write the results for comparison.
#
#   julia +lts --project=model model/check_likelihood.jl data.csv out.json
#
# data.csv: first column "date" (quarter start), then one column per
# observable in the model's order; empty cells are missing.

using DSGE, ModelConstructors, JSON3, OrderedCollections, Dates, DelimitedFiles

infile, outfile = ARGS[1], ARGS[2]
m = Model1002("ss10")

raw, header = readdlm(infile, ',', Any, '\n'; header = true)
obs_cols = vec(string.(header))[2:end]
@assert obs_cols == [string(k) for k in sort(collect(keys(m.observables)), by = k -> m.observables[k])]
tofloat(x) = x isa Number ? Float64(x) : (strip(string(x)) == "" ? NaN : parse(Float64, string(x)))
data = permutedims(map(tofloat, raw[:, 2:end]))   # observables x T
start_date = Date(string(raw[1, 1]))
@assert Dates.lastdayofquarter(start_date) == date_presample_start(m)

system = compute_system(m)
kal = DSGE.filter(m, data, system; include_presample = true)
n_pre = n_presample_periods(m)
loglh_main = sum(kal[:loglh][(n_pre + 1):end])

regime_inds = DSGE.zlb_regime_indices(m, data, date_presample_start(m))
TTTs, RRRs, CCCs, QQs, ZZs, DDs, EEs = DSGE.zlb_regime_matrices(m, system, date_presample_start(m))
s_0, P_0 = DSGE.init_stationary_states(TTTs[1], RRRs[1], CCCs[1], QQs[1])
states, shocks = DSGE.durbin_koopman_smoother(regime_inds, data, TTTs, RRRs, CCCs, QQs, ZZs, DDs, EEs,
                                              s_0, P_0; draw_states = false)

result = OrderedDict(
    "loglh_main" => loglh_main,
    "loglh" => collect(kal[:loglh]),
    "smoothed_last" => collect(states[:, end]),
    "smoothed_shocks_last" => collect(shocks[:, end]),
    "smoothed_states" => [collect(states[:, t]) for t in 1:size(states, 2)],
)
open(outfile, "w") do io
    JSON3.write(io, result)
end
println("loglh (main sample) = ", loglh_main)
