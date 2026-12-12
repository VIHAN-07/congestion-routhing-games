# Reproducibility verification: congestion routing games

## Provenance and scope

- Branch: reproducibility-audit; audited starting SHA `496791626283bde595555628ad71456fff0452c7`.
- The repository contains PROJECT_SUMMARY.md and README.md, not a separately submitted publication manuscript. These are treated as the manuscript/protocol. Prior claims remain accessible in Git history.
- CPU Linux/Python 3.12; NVIDIA GPU absent, unnecessary for this benchmark. See manifest and environment records. Core dependencies installed; UI dependencies also installed during audit. No proprietary traffic datasets or paid services.
- Research-grade scope: core cost/payoff model, pure and mixed calculations, learning simulations, mechanism calculations, exact optimization, network illustrations, automation, docs. All tracked Python files compile; historical demos/UI have not received interactive end-to-end certification.

## Corrections and claim trace

| Original issue | Correction/evidence |
|---|---|
| Common cost function despite traffic route claims | Optional route-specific finite cost tables; traffic scenario uses distinct cost functions. Other scenarios explicitly illustrative. |
| Exponential profile allocation | Existing audit bound retained; exact load-DP replaces brute-force/heuristic optimizer; bounded anonymous equilibrium enumeration. |
| Tie-changing best responses, false stability signal | Strict improvement, seeded initial profile, potential trace, unilateral-deviation certificate. |
| E[c(X)] approximated by c(E[X]), self probability substituted for conditional use | Poisson-binomial convolution includes exactly one focal agent; verify by independent profile enumeration. |
| “Fictitious play” / mixed NE claim | Explicit damped logit response, report exploitability and separate fixed-point status. |
| Observed ratio called global PoA | Separate exact pure extrema, bounded scopes, zero denominator handling. |
| Incorrect externality at target load | Load-dependent toll (j-1)(c(j)-c(j-1)); distinguish local equilibrium and global social optimum. |
| Unseeded learning, guaranteed CE/ESS | Local RNG, external regret diagnostic, candidate attractors, no universal guarantee. |
| Hard-coded UI performance charts | Benchmark page now reads raw measured CSV; other legacy UI has an explicit illustrative-data warning. |
| Claimed 100% coverage/guaranteed convergence/runtime | Withdrawn; test logs are not coverage, universal theorem or performance scaling proof. |

## Exact reproduction

From a new checkout on Linux, use Python 3.12:
```sh
git clone --branch reproducibility-audit https://github.com/VIHAN-07/congestion-routhing-games.git
cd congestion-routhing-games
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-audit.txt
MPLBACKEND=Agg python -m pytest -q test_congestion_game.py integration_test.py test_reproducibility.py
MPLBACKEND=Agg python test_full_functionality.py
python -m audit.run_experiment --out audit/local-run --seeds 20
python -m audit.run_experiment --out audit/local-repeat --seeds 20
cmp audit/local-run/runs.csv audit/local-repeat/runs.csv
cmp audit/local-run/checks.json audit/local-repeat/checks.json
```
Use fresh output paths to prevent overwriting raw evidence. Windows PowerShell activation: `.venv\Scripts\Activate.ps1`, `$env:MPLBACKEND = "Agg"`; use `Get-FileHash` for output comparison. The full dependency snapshot is recorded for context (not a portable lock; direct tested versions in requirements-audit.txt).

## Completed evidence

- `results/runs.csv`: 800 method × case × seed observations; 7 fixed cases, 20 paired initializations.
- `results/checks.json`: cost tables, exact optima, bounded pure extrema and independent exhaustive oracle results (six cases), exact and invalid plug-in mixed costs, exploitability.
- `results/manifest.json`: scope and environment.
- `experiment.log`, `repeat.log`, `final-tests.log`: raw execution outputs and exit markers.
- `legacy-full.log`: historical script's ten checks; not a browser UI validation. `legacy-pytest.log`: initial 13 core/integration checks; new 13 explicit regression/oracle tests.
- `dependency-install.log` and `environment.txt`: environment provenance.

The paired initializations are repeated runs on fixed problems, not 20 independent sampled traffic networks. Means/ranges are descriptive, no p-values or population inference. Random/equal-load are baselines; strict best response, marginal-toll best response, epsilon-greedy bandit and external-regret matching are alternatives. The learning methods use the mean social cost over their last 50 of 200 rounds; single-profile and learning averages are not equivalent convergence assessments.

Notable results: pure PoA 1.0 on linear/quadratic identical cases; 1.3333 on a monotone staircase case, 1.25 on Pigou-style case; measured best-response ratios on large case 1.10836–1.11736, no global pure/ mixed PoA claimed. The exact costs for independent uniform quadratic play differ from the original approximation by 6.6667. All tested toll runs reached the exact untaxed optimum; no general guarantee. See PROJECT_SUMMARY.md for full table and caveats.

## Outstanding work

Proposed, not completed: real routing workload, full mixed-equilibrium characterization, large-scale parameter sweeps with preregistered statistical unit, runtime/memory benchmarking, UI end-to-end validation, calibration, independent human review and full literature review. The supplied GPU is not needed; CPU is sufficient. No claim of novel scientific result or accepted paper. Suitable as a verified portfolio project.
