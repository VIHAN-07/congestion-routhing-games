"""Deterministic CPU benchmark: atomic, unweighted, singleton congestion games."""
import argparse
import csv
import json
import platform
from itertools import product
from pathlib import Path
import numpy as np
import scipy
import nashpy
from congestion_routing_game import CongestionRoutingGame
from advanced_analysis import LearningDynamics, MechanismDesign

# Fixed analytic test suite, not sampled real traffic.
CASES = {
    "linear_6x3": (6,[lambda x: x]*3),
    "quadratic_6x3": (6,[lambda x: x*x]*3),
    "staircase_6x2": (6,[lambda x: 1 if x<=2 else 4]*2),
    "pigou_5x2": (5,[lambda x: x, lambda x: 4]),
    "heterogeneous_6x3": (6,[lambda x: 2*x, lambda x: 2+x, lambda x: 5+.5*x]),
    "traffic_10x3": (10,[lambda x:20+5*x*x,lambda x:35+2*x,lambda x:45+.5*x]),
    "large_100x4": (100,[lambda x: x*x,lambda x: 5+x*x,lambda x: 3+2*x,lambda x: 100+x]),
}

def oracle(game):
    """Independent exhaustive labeled profiles (small instances only)."""
    n,k=game.num_agents,game.num_routes
    best=float("inf"); pure=[]
    for prof in product(range(k),repeat=n):
        def costs(p):
            return [float(game.route_cost_functions[r](p.count(r))) for r in p]
        current=costs(prof)
        total=sum(current); best=min(best,total)
        if all(current[i]<=costs(prof[:i]+(r,)+prof[i+1:])[i]+1e-9
               for i in range(n) for r in range(k)):
            pure.append(total)
    return {"optimal":best,"pure_min":min(pure),"pure_max":max(pure),"pure_profile_count":len(pure)}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",required=True);ap.add_argument("--seeds",type=int,default=20)
    args=ap.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    rows=[]; checks=[]
    for name,(n,fs) in CASES.items():
        g=CongestionRoutingGame(n,len(fs),route_cost_functions=fs)
        opt=g.calculate_social_optimum()
        ref=oracle(g) if len(fs)**n<=100_000 else None
        try: extrema=g.pure_equilibrium_extrema()
        except ValueError: extrema=None
        if ref:
            assert np.isclose(opt["total_cost"],ref["optimal"])
            assert np.isclose(extrema["min_cost"],ref["pure_min"])
            assert np.isclose(extrema["max_cost"],ref["pure_max"])
        mixed=g.mixed_strategy_solver(max_iterations=100) if n<=10 else None
        uniform=np.full((n,len(fs)),1/len(fs))
        uniform_actual=sum(uniform[i]@g.expected_route_costs(uniform,i) for i in range(n))
        uniform_meanfield=sum(uniform[i,r]*fs[r](1+(n-1)/len(fs)) for i in range(n) for r in range(len(fs)))
        checks.append({"case":name,"cost_tables":g.costs.tolist(),"optimal":opt,"pure_extrema":extrema,
                       "oracle":ref,"mixed_cost":mixed["total_expected_cost"] if mixed else None,"mixed_max_deviation_gain":mixed["max_deviation_gain"] if mixed else None,
                       "logit_fixed_point":mixed["fixed_point_converged"] if mixed else None,"uniform_exact_cost":float(uniform_actual),
                       "uniform_mean_field_cost":float(uniform_meanfield)})
        toll=MechanismDesign(g).pigouvian_taxes()["load_dependent_tax_schedule"]
        taxed=CongestionRoutingGame(n,len(fs),route_cost_functions=[
            (lambda x,r=r: g.costs[r,int(x)]+toll[r][int(x)]) for r in range(len(fs))])
        for seed in range(args.seeds):
            rng=np.random.default_rng(seed)
            initial=rng.integers(len(fs),size=n).tolist()
            br=g.best_response_dynamics(seed=seed,initial_profile=initial)
            tb=taxed.best_response_dynamics(seed=seed,initial_profile=initial)
            eq = sum(g.profile_costs(tb["strategy_profile"]))
            equal=[i%len(fs) for i in range(n)]
            for method,cost,gain in [
                ("random",sum(g.profile_costs(initial)),g.deviation_gain(initial)),
                ("equal_load",sum(g.profile_costs(equal)),g.deviation_gain(equal)),
                ("strict_best_response",br["total_cost"],br["max_deviation_gain"]),
                ("marginal_toll_best_response",eq,tb["max_deviation_gain"])]:
                rows.append({"case":name,"seed":seed,"method":method,"cost":float(cost),
                             "ratio_to_exact_optimum":float(cost/opt["total_cost"]),"max_deviation_gain_in_method_game":float(gain)})
            assert br["converged"] and tb["converged"]
            assert all(a+1e-8>=b for a,b in zip(br["potential_history"],br["potential_history"][1:]))
            # Learning comparison is not a proof of convergence: empirical mean last 50 rounds.
            if n<=10:
                lr=LearningDynamics(g,seed=seed).reinforcement_learning(num_rounds=200)
                rr=LearningDynamics(g,seed=seed).regret_minimization(num_rounds=200)
                for method,cost,gain in [
                    ("epsilon_greedy_bandit",np.mean(np.sum(lr["cost_history"][-50:],axis=1)),None),
                    ("external_regret_matching",np.mean([sum(g.profile_costs(p)) for p in rr["strategy_history"][-50:]]),
                     rr["max_average_external_regret"])]:
                    rows.append({"case":name,"seed":seed,"method":method,"cost":float(cost),
                                 "ratio_to_exact_optimum":float(cost/opt["total_cost"]),"max_deviation_gain_in_method_game":gain})
    with (out/"runs.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)
    (out/"checks.json").write_text(json.dumps(checks,indent=2))
    (out/"manifest.json").write_text(json.dumps({"python":platform.python_version(),"numpy":np.__version__,
        "scipy":scipy.__version__,"nashpy":nashpy.__version__,"arguments":vars(args),"scope":"fixed synthetic games; not empirical traffic"},indent=2))
    for item in checks:
        print(item["case"],"optimum",item["optimal"]["total_cost"],"pure extrema",item["pure_extrema"],
              "uniform actual vs plug-in",item["uniform_exact_cost"],item["uniform_mean_field_cost"])
    for name in CASES:
        print(name)
        for method in sorted({r["method"] for r in rows if r["case"]==name}):
            values=[r["ratio_to_exact_optimum"] for r in rows if r["case"]==name and r["method"]==method]
            print(" ",method,"mean",round(np.mean(values),6),"min",round(min(values),6),"max",round(max(values),6))
if __name__=="__main__": main()
