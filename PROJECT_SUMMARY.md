# Congestion routing games: independently audited computational study

**Audit date:** 2026-12-12. Starting commit: `496791626283bde595555628ad71456fff0452c7`. This document replaces the earlier promotional summary; the prior wording remains in Git history.

## Abstract

We implement and verify algorithms for finite, atomic, unweighted **singleton congestion games**: each agent chooses exactly one route/resource and experiences its load-dependent cost. A deterministic strict best-response method, exact load-allocation dynamic program, bounded pure-equilibrium enumeration, exact expected costs for independent mixed strategies, and load-dependent externality tolls are evaluated on seven fixed synthetic instances. Exhaustive enumeration of labeled profiles independently confirms the exact optimization and pure-equilibrium extrema on six small instances. Twenty initializations per instance compare equilibrium, equal-load and random baselines, with learning and toll variants where applicable. These are computational illustrations of established game theory, not a new equilibrium theorem, calibrated traffic study, or proof of general algorithmic superiority.

## Mathematical model and verification

For route loads x_r, individual cost is c_r(x_r), total social cost is S(x) = sum_r x_r c_r(x_r), and potential is Phi(x) = sum_r sum_{j=1}^{x_r} c_r(j). A strict unilateral improvement decreases Phi by exactly the cost reduction. The pure-equilibrium test compares c_r(x_r) to c_s(x_s+1) for every occupied r and alternative s. Equal-cost moves do not occur. A numerical iteration cap can prevent convergence, so report a deviation-gain certificate rather than assuming convergence.

The dynamic program minimizes S by allocating agents among routes: D(r,m) = min_{0<=j<=m}[D(r-1,m-j)+j c_r(j)]. It is exact for the supplied finite cost tables, with O(k n²) time and O(k n) reconstruction memory. The implementation imposes a workload cap. This model is not arbitrary network routing with overlapping paths, heterogeneous agent demands, or strategic provider pricing.

For independent mixed strategies, conditional route cost is E[c_r(1+X)] where X is the sum of the other agents' Bernoulli route choices. Convolve the Bernoulli distributions (Poisson-binomial) before applying c_r. In general E[c(X)] differs from c(E[X]). Expected own cost is the strategy-weighted sum of conditional route costs. The logit solver is a heuristic; report maximum unilateral expected-cost gain. Strategy stability alone is not Nash equilibrium.

The original field `price_of_anarchy` is retained for compatibility: it is a returned-equilibrium cost ratio, not a global PoA. The exact **pure** PoA uses the largest cost among all enumerated equilibrium load allocations divided by the exact optimum, when the denominator is positive. Mixed equilibria can have larger cost; degenerate support enumeration may omit continua of equilibria. Zero-cost denominators are undefined and returned as null.

Marginal-cost toll at occupied load j is (j-1)[c_r(j)-c_r(j-1)]. The taxed game's potential equals untaxed total social cost up to an additive constant. A local equilibrium of that potential is not necessarily a global optimum. The subsidy proposal is illustrative and no realized policy effect is established. External regret is a diagnostic for empirical coarse correlated equilibrium, not a guarantee of correlated equilibrium. Replicator endpoints are candidate attractors, not certified ESS.

## Completed experiments

Fixed synthetic cases, no real network observations. See [raw results](audit/results/), [audit report](audit/REPORT.md), [benchmark runner](audit/run_experiment.py).

| Case | Exact social cost | Worst pure equilibrium cost | Pure PoA |
|---|---:|---:|---:|
| Linear 6×3 | 12 | 12 | 1.000 |
| Quadratic 6×3 | 24 | 24 | 1.000 |
| Staircase 6×2 | 18 | 24 | 1.333 |
| Pigou-style 5×2 | 16 | 20 | 1.250 |
| Heterogeneous 6×3 | 28 | 28.5 | 1.018 |
| Traffic illustration 10×3 | 434.5 | 444.5 | 1.023 |
| Larger 100×4 | 10668 | Not enumerated | Not established |

In the quadratic 6×3 case, exact expected cost of independent uniform play is 49.3333, versus the invalid plug-in approximation 42.6667. Logit candidates in three heterogeneous small games had nonzero deviation gains; these are not verified mixed NE. Marginal tolls reached the exact untaxed optimum in all 140 tested initializations; this is limited to these cases, not a universal claim.

## Established versus not established

- Verified: exact optima and bounded pure extrema, strict-improvement certificate, arithmetic for mixed expected costs, deterministic fixed-instance comparisons.
- Not established: all mixed equilibria, global PoA for large games, real traffic/network efficiency gains, ESS, human behavior, timing scalability claims, guaranteed learning convergence, 100% test coverage, publication readiness or theoretical novelty.
- The UI contains historic illustrative/simulated charts. It is educational; do not treat these charts as raw experimental results.

## Novelty and publication potential

Congestion-game potential, equilibrium existence, and PoA have an extensive literature (Rosenthal 1973; polynomial PoA and atomic unsplittable routing results below). Exact dynamic programming and basic best-response dynamics are standard methods. The useful contribution here is a small reproducible educational/software artifact, not demonstrated research originality. A paper would need a specific new theoretical question, stronger algorithmic comparison or a real calibrated dataset, an external literature review, and independent validation.

References:
- R. W. Rosenthal, “A Class of Games Possessing Pure-Strategy Nash Equilibria,” 1973, https://ranger.uta.edu/~weems/NOTES6319/PAPERSONE/rosenthal1973.pdf
- “Exact Price of Anarchy for Polynomial Congestion Games,” https://doi.org/10.1137/090748986
- “The Price of Routing Unsplittable Flow,” https://doi.org/10.1137/070702370
- “Near-Optimal No-Regret Learning for Correlated Equilibria in Multi-Player General-Sum Games,” https://arxiv.org/abs/2111.06008

Resume: accurately describe implementation and independently checked synthetic benchmarks as an algorithmic/game-theory project, not a published or novel result.
