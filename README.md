# Congestion Routing Games — Computational Game Theory

A Python framework for modeling how self-interested agents choose congested routes, computing Nash equilibria and comparing individual decisions with globally optimal route allocations.

**Status:** Reproducible computational study · 26 automated tests passed · 800 recorded method/case/seed observations.

[Research summary](PROJECT_SUMMARY.md) · [Reproducibility report](audit/REPORT.md) · [Experimental results](audit/results/) · [UI documentation](UI_README.md)

## Overview

When multiple agents choose the same route, congestion can increase the cost experienced by everyone using it. Agents optimize their own journeys, but collectively they may produce an inefficient allocation.

This project models **finite, atomic, unweighted singleton congestion games**: each agent chooses one route/resource, and its cost depends on the number of agents using that route. The framework supports route-specific cost functions, equilibrium computation, exact social optimization, mechanism-design experiments and interactive demonstrations.

It is suitable for studying algorithmic game theory, resource allocation and simplified routing problems. It is not a calibrated traffic model or a solver for arbitrary overlapping network paths.

## Core capabilities

| Component | Approach |
|---|---|
| Pure Nash equilibrium | Seeded sequential strict best-response dynamics with deviation-gain verification |
| Two-agent mixed equilibrium | Nashpy support enumeration; returned candidates are checked |
| Larger-game mixed candidates | Damped logit response, exact expected route costs and exploitability reporting |
| Social optimum | Exact load-allocation dynamic programming with a bounded workload |
| Pure price of anarchy | Worst pure equilibrium cost / exact optimum, when enumeration is within budget |
| Mechanism design | Load-dependent marginal-cost tolls and illustrative subsidies |
| Learning simulations | Epsilon-greedy learning, external-regret matching and replicator dynamics |
| Visualization | Matplotlib and legacy Streamlit/Plotly educational interfaces |

## Mathematical model

Let the number of agents on route $r$ be $x_r$, with per-agent cost $c_r(x_r)$.

- **Social cost:** $S(x)=\sum_r x_r c_r(x_r)$.
- **Pure Nash equilibrium:** no agent can reduce its individual cost by switching to another route. A deviation from occupied route $r$ to route $s$ costs $c_s(x_s+1)$.
- **Rosenthal potential:** $\Phi(x)=\sum_r\sum_{j=1}^{x_r}c_r(j)$. A strict unilateral improvement decreases the potential; the implementation checks the final deviation gain within the configured tolerance.
- **Pure price of anarchy (PoA):** the highest social cost of a pure equilibrium divided by the minimum feasible social cost, if positive. PoA = 1 indicates an efficient worst pure equilibrium.

The exact social optimizer distributes agents across routes using dynamic programming, with $O(k n^2)$ time for $n$ agents and $k$ routes. Mixed strategy expectations use the distribution of other agents' route selections, not the generally incorrect shortcut of applying a nonlinear cost function to mean congestion.

```mermaid
flowchart TD
    A["Agents, routes and cost functions"] --> B["Finite route-cost tables"]
    B --> C["Strict best-response dynamics"]
    B --> D["Exact social-cost dynamic program"]
    B --> E["Bounded pure-equilibrium enumeration"]
    C --> F["Deviation-gain certificate"]
    D --> G["Exact optimum"]
    E --> H["Worst / best pure equilibrium"]
    F --> I["Observed equilibrium ratio"]
    G --> I
    G --> J["Exact scoped pure PoA"]
    H --> J
```

## Quick start

The audited core uses Python 3.12 and pinned NumPy, SciPy, Nashpy, Matplotlib and pytest dependencies. CPU-only execution is sufficient.

```bash
git clone https://github.com/VIHAN-07/congestion-routhing-games.git
cd congestion-routhing-games

python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-audit.txt

MPLBACKEND=Agg python -m pytest -q test_congestion_game.py integration_test.py test_reproducibility.py
python -m audit.run_experiment --out audit/local-run --seeds 20
```

For Windows PowerShell, use `.venv\Scripts\Activate.ps1` and set `$env:MPLBACKEND = "Agg"` before testing. Use a new output directory for each benchmark run. See the [audit report](audit/REPORT.md) for exact reproduction and comparison commands.

## Python example

```python
from congestion_routing_game import CongestionRoutingGame

game = CongestionRoutingGame(
    num_agents=3,
    num_routes=2,
    cost_function=lambda load: load ** 2,
)

equilibrium = game.best_response_dynamics(seed=17)
optimum = game.calculate_social_optimum()
comparison = game.compare_nash_vs_social_optimum()

print("Equilibrium routes:", equilibrium["route_distribution"])
print("Converged:", equilibrium["converged"])
print("Maximum deviation gain:", equilibrium["max_deviation_gain"])
print("Equilibrium social cost:", equilibrium["total_cost"])
print("Optimal social cost:", optimum["total_cost"])
print("Exact pure PoA (within enumeration budget):",
      comparison["pure_price_of_anarchy"])
```

To model heterogeneous routes, pass `route_cost_functions` as a sequence of one cost function per route. The `price_of_anarchy` compatibility field refers to the scoped returned-equilibrium ratio; consult `price_of_anarchy_scope` and use `pure_price_of_anarchy` for the explicitly enumerated pure result.

## Verified experimental results

Seven fixed synthetic cases were evaluated with 20 paired initializations per case. Six small cases were independently cross-checked against exhaustive enumeration of labeled profiles.

| Scenario | Exact social optimum | Worst pure equilibrium | Pure PoA |
|---|---:|---:|---:|
| Linear (6 agents, 3 routes) | 12 | 12 | 1.000 |
| Quadratic (6, 3) | 24 | 24 | 1.000 |
| Staircase (6, 2) | 18 | 24 | 1.333 |
| Pigou-style (5, 2) | 16 | 20 | 1.250 |
| Heterogeneous (6, 3) | 28 | 28.5 | 1.018 |
| Traffic illustration (10, 3) | 434.5 | 444.5 | 1.023 |
| Large synthetic case (100, 4) | 10,668 | Not enumerated | Not established |

Key findings:

- Individually rational choices can be inefficient in some tested games; the staircase case has a pure PoA of 1.333.
- For the quadratic 6×3 case, exact expected total cost under independent uniform play is 49.3333, not the plug-in approximation 42.6667.
- Marginal-cost tolls reached the exact untaxed optimum in all 140 tested initializations. This is a fixed-instance result, not a general implementation guarantee.
- Repeated execution produced identical numerical benchmark artifacts in the audited environment.

These are synthetic experiments demonstrating established game-theoretic concepts. The project does not claim theoretical novelty, universal learning convergence or measured real-world traffic improvements. See the [research summary](PROJECT_SUMMARY.md) for complete interpretation.

## Interactive demonstrations

```bash
python simple_examples.py
python final_demo.py
```

For the Streamlit interfaces, install the broader application dependencies in a virtual environment:

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

See [UI_README.md](UI_README.md) and [WORKING_UI_SUMMARY.md](WORKING_UI_SUMMARY.md). The audited benchmark view reads measured CSV data; other legacy UI charts and scenarios may be illustrative. Full browser-based UI verification was not performed.

## Repository structure

```text
congestion-routhing-games/
├── congestion_routing_game.py    # Core cost model and solvers
├── advanced_analysis.py           # Learning and mechanism design
├── game_analysis_utils.py         # Illustrative analysis/visualization
├── network_routing_scenarios.py   # Synthetic routing examples
├── simple_examples.py
├── final_demo.py
├── streamlit_app.py                # Educational web interface
├── audit/
│   ├── run_experiment.py           # Deterministic benchmark
│   ├── REPORT.md                   # Methods and reproduction commands
│   └── results/                    # Runs, oracle checks and manifest
├── test_congestion_game.py
├── integration_test.py
├── test_reproducibility.py
├── PROJECT_SUMMARY.md
├── requirements-audit.txt
└── requirements.txt
```

## Evidence and references

| File | Purpose |
|---|---|
| [Research summary](PROJECT_SUMMARY.md) | Formal model, results, limitations and literature |
| [Reproducibility report](audit/REPORT.md) | Audit corrections, protocol and environment |
| [Experimental runs](audit/results/runs.csv) | 800 method × case × seed observations |
| [Oracle checks](audit/results/checks.json) | Exact optima, pure equilibrium extrema and independent checks |
| [Manifest](audit/results/manifest.json) | Experiment provenance |
| [Test log](audit/final-tests.log) | Recorded automated test execution |

Further reading: [Rosenthal, A Class of Games Possessing Pure-Strategy Nash Equilibria](https://ranger.uta.edu/~weems/NOTES6319/PAPERSONE/rosenthal1973.pdf) and [Exact Price of Anarchy for Polynomial Congestion Games](https://doi.org/10.1137/090748986).

## Limitations and future work

The study is limited to the defined singleton game model and synthetic workloads. Pure equilibrium enumeration has a combinatorial limit; logit fixed points are not automatically certified Nash equilibria; the learning simulations do not establish correlated-equilibrium or ESS guarantees. Broader game classes, real-world network calibration, runtime/memory benchmarking and a distinct research contribution are future work.

This repository is an educational computational game-theory and algorithms project, not a published paper.
