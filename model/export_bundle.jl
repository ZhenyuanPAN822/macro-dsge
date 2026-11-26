# Export the solved NY Fed Model 1002 as a language-neutral JSON "bundle".
#
# The bundle holds everything the daily Python pipeline needs: the state-space
# matrices for each regime, the names of states/shocks/observables, parameter
# and steady-state values with their descriptions, and the sample dates.
#
# Usage (from the project root):
#   julia +lts --project=model model/export_bundle.jl [subspec] [params.json] [out.json]
#
# out.json defaults to bundle/m1002_<subspec>.json (the bundle the daily run uses);
# the backtest writes its parameter vintages elsewhere. A params.json may be either
# {"key": value, ...} or estimate_mode.jl's output ({"params": {...}, ...}).
#
# Without params.json the parameters are DSGE.jl's built-in Model 1002 values
# (the NY Fed's posterior mode shipped with the package).

using DSGE, ModelConstructors, JSON3, OrderedCollections, Dates, Pkg

subspec = length(ARGS) >= 1 ? ARGS[1] : "ss10"
param_file = length(ARGS) >= 2 && ARGS[2] != "-" ? ARGS[2] : ""
out_arg = length(ARGS) >= 3 ? ARGS[3] : ""

m = Model1002(subspec)
param_source = "DSGE.jl built-in Model1002 values"
if !isempty(param_file)
    parsed = JSON3.read(read(param_file, String))
    pvals = Dict{String, Float64}(string(k) => Float64(v) for (k, v) in (haskey(parsed, :params) ? parsed[:params] : parsed))
    vec = [haskey(pvals, string(p.key)) ? pvals[string(p.key)] : p.value for p in m.parameters]
    DSGE.update!(m, vec)
    param_source = "file: $(basename(param_file))"
end

system = compute_system(m)
TTT, RRR, CCC = system[:TTT], system[:RRR], system[:CCC]
ZZ, DD, QQ, EE = system[:ZZ], system[:DD], system[:QQ], system[:EE]
ZZp, DDp = system[:ZZ_pseudo], system[:DD_pseudo]

function names_by_index(d::AbstractDict)
    out = Vector{String}(undef, length(d))
    lo = minimum(values(d))
    for (k, i) in d
        out[i - lo + 1] = string(k)
    end
    out
end

state_names = vcat(names_by_index(m.endogenous_states), names_by_index(m.endogenous_states_augmented))
@assert length(state_names) == size(TTT, 1)
shock_names = names_by_index(m.exogenous_shocks)
@assert length(shock_names) == size(RRR, 2)
obs_names = names_by_index(m.observables)
pseudo_names = names_by_index(m.pseudo_observables)

rows(A::AbstractMatrix) = [collect(A[i, :]) for i in 1:size(A, 1)]

# Pre-ZLB regime: anticipated policy shocks are switched off (DSGE.jl's
# zlb_regime_matrices). From date_zlb_start on, the full QQ applies.
QQ_pre = zeros(size(QQ))
keep = inds_shocks_no_ant(m)
QQ_pre[keep, keep] = QQ[keep, keep]

observables = [OrderedDict(
    "key" => k,
    "name" => m.observable_mappings[Symbol(k)].name,
    "longname" => m.observable_mappings[Symbol(k)].longname,
    "rev_transform" => string(nameof(m.observable_mappings[Symbol(k)].rev_transform)),
) for k in obs_names]

pseudo_observables = [OrderedDict(
    "key" => k,
    "name" => m.pseudo_observable_mappings[Symbol(k)].name,
    "longname" => m.pseudo_observable_mappings[Symbol(k)].longname,
    "rev_transform" => string(nameof(m.pseudo_observable_mappings[Symbol(k)].rev_transform)),
) for k in pseudo_names]

parameters = [OrderedDict(
    "key" => string(p.key),
    "value" => p.value,
    "tex" => p.tex_label,
    "description" => p.description,
    "fixed" => p.fixed,
) for p in m.parameters]

steady_state = [OrderedDict(
    "key" => string(p.key),
    "value" => p.value,
    "tex" => p.tex_label,
    "description" => p.description,
) for p in m.steady_state]

function dsge_revision()
    for (_, info) in Pkg.dependencies()
        if info.name == "DSGE"
            src = info.git_source === nothing ? "registry" : info.git_source
            rev = info.git_revision === nothing ? "" : info.git_revision
            tree = info.tree_hash === nothing ? "" : info.tree_hash
            return OrderedDict("version" => string(info.version), "source" => src,
                               "revision" => rev, "tree_hash" => tree)
        end
    end
    return OrderedDict()
end

bundle = OrderedDict(
    "schema" => "macro-dsge/bundle@1",
    "model" => OrderedDict(
        "spec" => "m1002",
        "subspec" => subspec,
        "description" => "NY Fed DSGE Model 1002 (SW + BGG financial frictions + time-varying inflation target + forward guidance)",
        "parameter_source" => param_source,
        "dsge_jl" => dsge_revision(),
        "julia" => string(VERSION),
        "exported_at" => string(now()),
    ),
    "dates" => OrderedDict(
        "presample_start" => string(date_presample_start(m)),
        "mainsample_start" => string(date_mainsample_start(m)),
        "zlb_start" => string(date_zlb_start(m)),
        "n_presample_periods" => n_presample_periods(m),
    ),
    "n_mon_anticipated_shocks" => n_mon_anticipated_shocks(m),
    "states" => state_names,
    "shocks" => shock_names,
    "observables" => observables,
    "pseudo_observables" => pseudo_observables,
    "parameters" => parameters,
    "steady_state" => steady_state,
    "transition" => OrderedDict("TTT" => rows(TTT), "RRR" => rows(RRR), "CCC" => collect(CCC)),
    "measurement" => OrderedDict("ZZ" => rows(ZZ), "DD" => collect(DD), "EE" => rows(EE)),
    "pseudo_measurement" => OrderedDict("ZZ" => rows(ZZp), "DD" => collect(DDp)),
    "regimes" => [
        OrderedDict("name" => "pre_zlb", "start" => string(date_presample_start(m)), "QQ" => rows(QQ_pre)),
        OrderedDict("name" => "zlb_and_after", "start" => string(date_zlb_start(m)), "QQ" => rows(QQ)),
    ],
)

outfile = isempty(out_arg) ? joinpath(@__DIR__, "..", "bundle", "m1002_$(subspec).json") : out_arg
mkpath(dirname(abspath(outfile)))
open(outfile, "w") do io
    JSON3.pretty(io, bundle, JSON3.AlignmentContext(indent = 1))
end
println("wrote ", normpath(outfile), "  states=", length(state_names), " shocks=", length(shock_names),
        " observables=", length(obs_names), " pseudo=", length(pseudo_names))
