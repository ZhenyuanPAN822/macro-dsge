# Posterior mode of Model 1002 on a given data matrix, for point-in-time parameter
# vintages (the backtest re-estimates the parameters using only the data that was
# public on each re-estimation date).
#
#   julia +lts --project=model model/estimate_mode.jl data.csv out.json [start.json] [iterations]
#
# data.csv: same layout as check_likelihood.jl (date column, then the observables in
#   model order, empty = missing), starting at the presample.
# start.json: {"param_key": value, ...} to start the optimizer from (e.g. the previous
#   vintage's mode). Without it the optimizer starts from the prior means, so no
#   later estimate leaks in through the starting point.
# out.json: {"params": {...}, "log_posterior": ..., "log_likelihood": ..., ...}

using DSGE, ModelConstructors, JSON3, OrderedCollections, Dates, DelimitedFiles, Random
const mean = ModelConstructors.Distributions.mean

# DSGE.jl's catch_errors covers solution failures but not every linear-algebra error
# (a LAPACKException far from the mode stops the whole run). Treat any failure as an
# impossible point so the optimizer steps away from it.
function DSGE.posterior(m::Model1002{Float64}, data::Matrix{Float64}; kwargs...)
    try
        invoke(DSGE.posterior, Tuple{Union{DSGE.AbstractDSGEModel{Float64}, DSGE.AbstractVARModel{Float64}}, AbstractArray},
               m, data; kwargs...)
    catch err
        err isa InterruptException && rethrow()
        -Inf
    end
end

infile, outfile = ARGS[1], ARGS[2]
startfile = length(ARGS) >= 3 && ARGS[3] != "-" ? ARGS[3] : ""
iterations = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 200

m = Model1002("ss10")
Random.seed!(m.rng, 20261126)

raw, header = readdlm(infile, ',', Any, '\n'; header = true)
obs_cols = vec(string.(header))[2:end]
@assert obs_cols == [string(k) for k in sort(collect(keys(m.observables)), by = k -> m.observables[k])]
tofloat(x) = x isa Number ? Float64(x) : (strip(string(x)) == "" ? NaN : parse(Float64, string(x)))
data = permutedims(map(tofloat, raw[:, 2:end]))
start_date = Date(string(raw[1, 1]))
@assert Dates.lastdayofquarter(start_date) == date_presample_start(m)

start_source = "prior means"
if startswith(startfile, "prior-draw:")
    # a random draw from the prior (several draws guard against a poor local mode)
    seed = parse(Int, split(startfile, ":")[2])
    rng = Random.MersenneTwister(seed)
    vec0 = Float64[]
    for p in m.parameters
        if p.fixed
            push!(vec0, p.value)
        else
            lo, hi = p.valuebounds
            x = rand(rng, get(p.prior))
            push!(vec0, clamp(x, lo + 1e-6 * max(1, abs(lo)), hi - 1e-6 * max(1, abs(hi))))
        end
    end
    DSGE.update!(m, vec0)
    start_source = "prior draw (seed $seed)"
elseif isempty(startfile)
    vec0 = Float64[]
    for p in m.parameters
        if p.fixed
            push!(vec0, p.value)
        else
            mu = mean(get(p.prior))
            # keep the start inside the parameter's bounds
            lo, hi = p.valuebounds
            push!(vec0, clamp(mu, lo + 1e-6 * max(1, abs(lo)), hi - 1e-6 * max(1, abs(hi))))
        end
    end
    DSGE.update!(m, vec0)
else
    parsed = JSON3.read(read(startfile, String))
    values = Dict{String, Float64}(string(k) => Float64(v) for (k, v) in (haskey(parsed, :params) ? parsed[:params] : parsed))
    DSGE.update!(m, [haskey(values, string(p.key)) ? values[string(p.key)] : p.value for p in m.parameters])
    start_source = basename(startfile)
end

t0 = time()
lp0 = posterior(m, data; catch_errors = true)
println("start ($start_source): log posterior = $lp0  (", round(time() - t0, digits = 2), " s per evaluation)")
flush(stdout)

t1 = time()
out, H = DSGE.optimize!(m, data; method = :csminwel, iterations = iterations,
                        ftol = 1e-10, xtol = 1e-10, grtol = 1e-10, show_trace = false)
elapsed = time() - t1

lp = posterior(m, data; catch_errors = true)
ll = likelihood(m, data; catch_errors = true)
println("mode: log posterior = $lp, log likelihood = $ll, ", round(elapsed / 60, digits = 1), " min")

result = OrderedDict(
    "params" => OrderedDict(string(p.key) => p.value for p in m.parameters),
    "log_posterior" => lp,
    "log_likelihood" => ll,
    "start" => start_source,
    "start_log_posterior" => lp0,
    "iterations" => iterations,
    "minutes" => elapsed / 60,
    "converged" => try Bool(out.converged) catch; nothing end,
    "data_first" => string(start_date),
    "data_last_quarter" => string(raw[end, 1]),
)
open(outfile, "w") do io
    JSON3.write(io, result)
end
