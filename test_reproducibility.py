import itertools
import numpy as np
import pytest
from congestion_routing_game import CongestionRoutingGame
from advanced_analysis import MechanismDesign, LearningDynamics
from audit.run_experiment import oracle

@pytest.mark.parametrize("n,k",[ (1,1),(2,2),(3,4),(5,2)])
def test_exact_dp_oracle(n,k):
    g=CongestionRoutingGame(n,k,route_cost_functions=[lambda x,r=r:r+x*x for r in range(k)])
    expected=oracle(g)
    assert g.calculate_social_optimum()["total_cost"]==pytest.approx(expected["optimal"])
    extrema=g.pure_equilibrium_extrema()
    assert extrema["max_cost"]==pytest.approx(expected["pure_max"])
    assert extrema["min_cost"]==pytest.approx(expected["pure_min"])
    br=g.best_response_dynamics(seed=34)
    assert br["converged"] and br["max_deviation_gain"]<=1e-9

def test_quadratic_expected_cost():
    g=CongestionRoutingGame(3,2)
    p=np.full((3,2),.5)
    assert g.expected_route_costs(p,0)==pytest.approx([4.5,4.5])
    assert g.mixed_strategy_solver()["total_expected_cost"]==pytest.approx(13.5)

def test_mixed_exact_against_independent_product():
    g=CongestionRoutingGame(3,2,route_cost_functions=[lambda x: x*x,lambda x: 2+x])
    p=np.array([[.3,.7],[.2,.8],[.8,.2]])
    for agent in range(3):
        other=[i for i in range(3) if i!=agent]
        expected=[sum(np.prod([p[i,r] for i,r in zip(other,prof)])*g.route_cost_functions[route](1+prof.count(route))
                      for prof in itertools.product(range(2),repeat=2)) for route in range(2)]
        assert g.expected_route_costs(p,agent)==pytest.approx(expected)

def test_pigou_and_marginal_toll():
    g=CongestionRoutingGame(5,2,route_cost_functions=[lambda x:x,lambda x:4])
    assert g.calculate_social_optimum()["total_cost"]==16
    assert g.pure_equilibrium_extrema()["max_cost"]==20
    assert MechanismDesign(g).pigouvian_taxes()["load_dependent_tax_schedule"][0]==[0,0,1,2,3,4]

def test_deviation_and_ties():
    g=CongestionRoutingGame(4,2,lambda x:1)
    br=g.best_response_dynamics(initial_profile=[1,1,1,1])
    assert br["moves"]==0 and br["converged"]
    assert g.pure_equilibrium_extrema()["equilibrium_load_count"]==5

def test_repeatability_and_large_game():
    g=CongestionRoutingGame(100,4)
    assert g.strategy_profiles is None
    assert g.best_response_dynamics(seed=1)==g.best_response_dynamics(seed=1)
    assert g.calculate_social_optimum()["total_cost"]==100*25**2

def test_learning_reproducible():
    g=CongestionRoutingGame(4,2)
    a=LearningDynamics(g,seed=30).regret_minimization(50)
    b=LearningDynamics(g,seed=30).regret_minimization(50)
    assert a["strategy_history"]==b["strategy_history"]
    assert a["max_average_external_regret"]>=0

@pytest.mark.parametrize("n,k",[(0,2),(2,0),(-1,2)])
def test_invalid_dimensions(n,k):
    with pytest.raises(ValueError): CongestionRoutingGame(n,k)
