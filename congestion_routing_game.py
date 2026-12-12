"""
Congestion Routing Game Implementation

This program models a congestion routing game where multiple agents choose among
several routes, and each agent's cost increases as more agents select the same route.

The program supports:
- User-specified number of agents and routes
- Payoff matrix construction based on congestion costs
- Nash Equilibrium computation using nashpy for 2-agent games
- Numerical approaches for larger games
- Visualization of equilibrium outcomes

Author: GitHub Copilot
Date: July 31, 2025
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import nashpy as nash
from itertools import product
from math import comb
from scipy.optimize import minimize
import warnings
import os

# Set matplotlib to non-interactive backend if no display
if os.environ.get('DISPLAY') is None:
    matplotlib.use('Agg')

class CongestionRoutingGame:
    """
    A class to model and solve congestion routing games.
    
    In a congestion routing game, agents choose among routes and experience
    costs that increase with the number of agents using the same route.
    """
    
    def __init__(self, num_agents, num_routes, cost_function=None, *, route_cost_functions=None):
        """
        Initialize the congestion routing game.
        
        Args:
            num_agents (int): Number of agents in the game
            num_routes (int): Number of available routes
            cost_function (callable): Function to calculate cost based on congestion
                                    Default: quadratic cost function
        """
        if not isinstance(num_agents, (int, np.integer)) or not isinstance(num_routes, (int, np.integer)) or min(num_agents, num_routes) < 1:
            raise ValueError("positive integer agent and route counts required")
        if route_cost_functions is not None and (cost_function is not None or len(route_cost_functions) != num_routes):
            raise ValueError("provide either a common cost function or one function per route")
        self.num_agents = num_agents
        self.num_routes = num_routes
        
        # Default quadratic cost function: cost = base_cost * (num_agents_on_route)^2
        if cost_function is None:
            self.cost_function = lambda congestion, base_cost=1: base_cost * (congestion ** 2)
        else:
            self.cost_function = cost_function
            
        self.route_cost_functions = tuple(route_cost_functions) if route_cost_functions is not None else (self.cost_function,) * num_routes
        self.costs = np.array([[f(k) for k in range(num_agents + 1)] for f in self.route_cost_functions], dtype=float)
        if not np.all(np.isfinite(self.costs)) or np.any(self.costs < 0):
            raise ValueError("costs must be finite and nonnegative")

        # Generate all possible strategy profiles (only for smaller games)
        if num_routes ** num_agents <= 100_000 and num_agents * num_routes ** num_agents <= 500_000:  # Bound exponential enumeration
            self.strategy_profiles = list(product(range(num_routes), repeat=num_agents))
        else:
            self.strategy_profiles = None  # Will compute on demand for large games
            print(f"Note: Strategy enumeration disabled for large game ({num_agents} agents, {num_routes} routes)")
        
        # Create payoff matrices
        self.payoff_matrices = self._create_payoff_matrices()
    
    def _create_payoff_matrices(self):
        """
        Create payoff (cost) matrices for all agents.
        
        Returns:
            list: List of payoff matrices, one for each agent
        """
        print(f"Creating payoff matrices for {self.num_agents} agents and {self.num_routes} routes...")
        
        # For each agent, create a payoff matrix
        payoff_matrices = []
        
        for agent_idx in range(self.num_agents):
            # Create matrix dimensions based on strategy space
            if self.num_agents == 2:
                # For 2-agent games, create traditional 2D matrices
                matrix = np.zeros((self.num_routes, self.num_routes))
                
                for i in range(self.num_routes):
                    for j in range(self.num_routes):
                        # Calculate congestion for each route
                        route_counts = [0] * self.num_routes
                        route_counts[i] += 1  # Agent 0's choice
                        route_counts[j] += 1  # Agent 1's choice
                        
                        # Agent's cost is based on congestion of their chosen route
                        if agent_idx == 0:
                            chosen_route = i
                        else:
                            chosen_route = j
                            
                        cost = self.costs[chosen_route, route_counts[chosen_route]]
                        matrix[i, j] = -cost  # Negative because nashpy expects utilities, not costs
                        
                payoff_matrices.append(matrix)
            else:
                # For n-agent games (n > 2), store costs for each strategy profile
                costs = {}
                for profile in (self.strategy_profiles or []):
                    # Count agents on each route
                    route_counts = [0] * self.num_routes
                    for route_choice in profile:
                        route_counts[route_choice] += 1
                    
                    # Calculate cost for this agent given the strategy profile
                    agent_route = profile[agent_idx]
                    cost = self.costs[agent_route, route_counts[agent_route]]
                    costs[profile] = cost
                
                payoff_matrices.append(costs)
        
        return payoff_matrices
    
    def solve_two_agent_game(self):
        """
        Solve the game for exactly 2 agents using nashpy.
        
        Returns:
            tuple: Nash equilibria and expected payoffs
        """
        if self.num_agents != 2:
            raise ValueError("This method is only for 2-agent games")
        
        print("\nSolving 2-agent game using nashpy...")
        
        # Create the game
        A = self.payoff_matrices[0]  # Player 1's payoff matrix
        B = self.payoff_matrices[1]  # Player 2's payoff matrix
        
        print(f"Player 1 payoff matrix (negative costs):\n{A}")
        print(f"Player 2 payoff matrix (negative costs):\n{B}")
        
        game = nash.Game(A, B)
        
        # Find Nash equilibria
        equilibria = list(game.support_enumeration())
        
        results = []
        for i, eq in enumerate(equilibria):
            strategy1, strategy2 = eq
            expected_payoff1 = np.sum(strategy1 @ A @ strategy2.T)
            expected_payoff2 = np.sum(strategy1 @ B @ strategy2.T)
            
            regret = max(np.max(A @ strategy2) - expected_payoff1,
                         np.max(strategy1 @ B) - expected_payoff2)
            if regret > 1e-8:
                continue
            results.append({
                'max_deviation_gain': float(regret),
                'equilibrium_id': i + 1,
                'strategy_player1': strategy1,
                'strategy_player2': strategy2,
                'expected_cost_player1': -expected_payoff1,  # Convert back to cost
                'expected_cost_player2': -expected_payoff2   # Convert back to cost
            })
        
        return results
    
    def profile_costs(self, profile):
        counts = np.bincount(profile, minlength=self.num_routes)
        return self.costs[np.asarray(profile), counts[profile]]

    def deviation_gain(self, profile):
        """Maximum unilateral cost reduction at a pure profile."""
        counts = np.bincount(profile, minlength=self.num_routes)
        return max(float(self.costs[r, counts[r]] - min(
            self.costs[j, counts[j] + (j != r)] for j in range(self.num_routes)))
            for r in np.flatnonzero(counts))

    def best_response_dynamics(self, max_iterations=1000, tolerance=1e-9, *, seed=0, initial_profile=None):
        """Sequential strict improvement; ties retain the current route."""
        if max_iterations < 1 or tolerance < 0:
            raise ValueError("invalid iteration limit or tolerance")
        rng = np.random.default_rng(seed)
        profile = list(rng.integers(self.num_routes, size=self.num_agents)) if initial_profile is None else list(initial_profile)
        if len(profile) != self.num_agents or any(not isinstance(r, (int, np.integer)) or not 0 <= r < self.num_routes for r in profile):
            raise ValueError("invalid initial profile")
        counts = np.bincount(profile, minlength=self.num_routes)
        moves = 0
        potential_history = [self.potential(counts)]
        for iteration in range(1, max_iterations + 1):
            for i, current in enumerate(profile):
                counts[current] -= 1
                options = self.costs[np.arange(self.num_routes), counts + 1]
                best = int(np.argmin(options))
                if options[current] - options[best] > tolerance:
                    profile[i] = best
                    moves += 1
                counts[profile[i]] += 1
            potential_history.append(self.potential(counts))
            if self.deviation_gain(profile) <= tolerance:
                break
        costs = self.profile_costs(profile)
        gain = self.deviation_gain(profile)
        return {'strategy_profile': list(map(int, profile)), 'route_distribution': counts.tolist(),
                'agent_costs': costs.tolist(), 'total_cost': float(costs.sum()),
                'converged': gain <= tolerance, 'iterations': iteration, 'moves': moves,
                'max_deviation_gain': gain, 'potential_history': potential_history,
                'equilibrium': list(map(int, profile))}

    def potential(self, counts):
        """Rosenthal potential (atomic singleton congestion game)."""
        return float(sum(self.costs[r, 1:n+1].sum() for r, n in enumerate(counts)))

    def _find_best_response(self, agent_idx, current_profile):
        counts = np.bincount(current_profile, minlength=self.num_routes)
        current = current_profile[agent_idx]
        counts[current] -= 1
        options = self.costs[np.arange(self.num_routes), counts + 1]
        return current if options[current] == options.min() else int(np.argmin(options))

    def calculate_social_optimum(self):
        """Exact dynamic program over load allocations, O(routes * agents^2)."""
        n, k = self.num_agents, self.num_routes
        if k * (n + 1)**2 > 20_000_000:
            raise ValueError("exact dynamic programming budget exceeded")
        previous = np.full(n+1, np.inf)
        previous[0] = 0
        choices = np.zeros((k, n+1), dtype=int)
        for route in range(k):
            current = np.full(n+1, np.inf)
            for total in range(n+1):
                loads = np.arange(total+1)
                values = previous[total-loads] + loads * self.costs[route, loads]
                best = int(np.argmin(values))
                current[total] = values[best]
                choices[route, total] = best
            previous = current
        counts = [0]*k
        remaining = n
        for route in reversed(range(k)):
            counts[route] = int(choices[route, remaining])
            remaining -= counts[route]
        profile = [r for r, count in enumerate(counts) for _ in range(count)]
        costs = self.profile_costs(profile)
        return {'strategy_profile': profile, 'route_distribution': counts, 'agent_costs': costs.tolist(),
                'total_cost': float(costs.sum()), 'average_cost': float(costs.mean()), 'exact': True}

    def pure_equilibrium_extrema(self, max_allocations=100_000):
        """Exact extrema among pure NE across anonymous load allocations, if within budget."""
        n, k = self.num_agents, self.num_routes
        count = comb(n+k-1, k-1)
        if count > max_allocations or k > 100:
            raise ValueError(f"{count} load allocations exceed enumeration budget")
        def allocations(remaining, routes):
            if routes == 1:
                yield (remaining,)
            else:
                for load in range(remaining+1):
                    for tail in allocations(remaining-load, routes-1):
                        yield (load,) + tail
        equilibria = []
        for counts in allocations(n,k):
            if all(self.costs[r, counts[r]] <= self.costs[j, counts[j]+1] + 1e-9
                   for r in range(k) if counts[r] for j in range(k) if j != r):
                equilibria.append((float(sum(counts[r]*self.costs[r,counts[r]] for r in range(k))), counts))
        if not equilibria:
            raise RuntimeError("no pure equilibrium found")
        return {'min_cost': min(equilibria)[0], 'max_cost': max(equilibria)[0],
                'min_loads': min(equilibria)[1], 'max_loads': max(equilibria)[1],
                'equilibrium_load_count': len(equilibria), 'allocations_examined': count}

    def compare_nash_vs_social_optimum(self):
        """Compare a certified equilibrium with exact optimum; distinguish pure/global scope."""
        social_opt = self.calculate_social_optimum()
        pure = self.best_response_dynamics()
        if not pure['converged']:
            raise RuntimeError("best response did not reach certified equilibrium")
        try:
            extrema = self.pure_equilibrium_extrema()
        except ValueError:
            extrema = None
        if self.num_agents == 2:
            nash_results = self.solve_two_agent_game()
            if not nash_results:
                raise RuntimeError("support enumeration returned no certified equilibrium")
            total = max(eq['expected_cost_player1'] + eq['expected_cost_player2'] for eq in nash_results)
            scope = 'maximum over returned two-agent equilibria (enumeration may be incomplete in degeneracy)'
        else:
            nash_results = pure
            total = pure['total_cost']
            scope = 'one certified pure equilibrium / exact optimum; not global PoA'
        optimal = social_opt['total_cost']
        return {'nash_equilibrium': nash_results, 'social_optimum': social_opt,
                'nash_total_cost': total, 'social_optimal_cost': optimal,
                'price_of_anarchy': total/optimal if optimal > 0 else None,
                'price_of_anarchy_scope': scope, 'efficiency_loss': total-optimal,
                'pure_extrema': extrema,
                'pure_price_of_anarchy': extrema['max_cost']/optimal if extrema and optimal > 0 else None}

    def expected_route_costs(self, strategies, agent):
        """Exact E[c(1+X)] for Poisson-binomial X, not c(E[1+X])."""
        strategies = np.asarray(strategies, dtype=float)
        if strategies.shape != (self.num_agents,self.num_routes) or np.any(strategies < 0) or not np.allclose(strategies.sum(axis=1),1):
            raise ValueError("invalid independent mixed strategies")
        result = []
        for route in range(self.num_routes):
            distribution = np.array([1.0])
            for i in range(self.num_agents):
                if i != agent:
                    p = strategies[i,route]
                    distribution = np.convolve(distribution, [1-p,p])
            result.append(float(distribution @ self.costs[route,1:]))
        return np.array(result)

    def mixed_strategy_solver(self, max_iterations=1000, learning_rate=0.1):
        """Damped logit-response iteration; only report Nash when exploitability is small."""
        if max_iterations < 1 or learning_rate <= 0:
            raise ValueError("positive iterations and inverse temperature required")
        strategies = np.full((self.num_agents,self.num_routes), 1/self.num_routes)
        history = [strategies.copy()]
        for iteration in range(1,max_iterations+1):
            old = strategies.copy()
            for i in range(self.num_agents):
                logits = -learning_rate * self.expected_route_costs(strategies,i)
                weights = np.exp(logits-logits.max())
                strategies[i] = .5*strategies[i]+.5*weights/weights.sum()
            history.append(strategies.copy())
            if np.max(np.abs(strategies-old)) <= 1e-9:
                break
        route_costs = np.array([self.expected_route_costs(strategies,i) for i in range(self.num_agents)])
        costs = (strategies*route_costs).sum(axis=1)
        regret = np.maximum(0.0, costs-route_costs.min(axis=1))
        return {'mixed_strategies': strategies, 'expected_costs': costs.tolist(),
                'total_expected_cost': float(costs.sum()), 'max_deviation_gain': float(regret.max()),
                'convergence_iterations': iteration, 'converged': bool(regret.max()<=1e-8),
                'fixed_point_converged': bool(np.max(np.abs(strategies-old)) <= 1e-9),
                'strategy_history': history}

    def analyze_convergence(self, results_history):
        """
        Analyze convergence properties of the algorithm.
        
        Args:
            results_history (list): History of strategy profiles
            
        Returns:
            dict: Convergence analysis
        """
        if not results_history:
            return {'error': 'No history provided'}
        
        # Calculate strategy variance over time
        num_iterations = len(results_history)
        strategy_variance = []
        
        for iteration in range(1, num_iterations):
            total_variance = 0
            for agent_idx in range(self.num_agents):
                current_strategy = results_history[iteration][agent_idx]
                previous_strategy = results_history[iteration-1][agent_idx]
                variance = np.sum((current_strategy - previous_strategy) ** 2)
                total_variance += variance
            strategy_variance.append(total_variance)
        
        return {
            'strategy_variance_history': strategy_variance,
            'final_variance': strategy_variance[-1] if strategy_variance else 0,
            'convergence_rate': np.mean(np.diff(strategy_variance)) if len(strategy_variance) > 1 else 0
        }
    
    def visualize_equilibrium(self, results, title="Nash Equilibrium Route Distribution", save_path=None):
        """
        Visualize the equilibrium outcome with a bar chart.
        
        Args:
            results (dict): Results from equilibrium computation
            title (str): Title for the plot
            save_path (str): Optional path to save the plot
        """
        try:
            plt.figure(figsize=(10, 6))
            
            if self.num_agents == 2 and 'strategy_player1' in results[0]:
                # For 2-agent games, show mixed strategies
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
                
                # Player 1 strategy
                routes = [f"Route {i+1}" for i in range(self.num_routes)]
                ax1.bar(routes, results[0]['strategy_player1'])
                ax1.set_title('Player 1 Strategy (Probabilities)')
                ax1.set_ylabel('Probability')
                ax1.set_ylim(0, 1)
                
                # Player 2 strategy
                ax2.bar(routes, results[0]['strategy_player2'])
                ax2.set_title('Player 2 Strategy (Probabilities)')
                ax2.set_ylabel('Probability')
                ax2.set_ylim(0, 1)
                
                plt.tight_layout()
            
            else:
                # For n-agent games, show route distribution
                routes = [f"Route {i+1}" for i in range(self.num_routes)]
                route_counts = results['route_distribution']
                
                bars = plt.bar(routes, route_counts)
                plt.title(title)
                plt.xlabel('Routes')
                plt.ylabel('Number of Agents')
                plt.ylim(0, max(route_counts) + 1)
                
                # Add value labels on bars
                for bar, count in zip(bars, route_counts):
                    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                            str(count), ha='center', va='bottom')
            
            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                print(f"Plot saved to: {save_path}")
            else:
                # Try to show, but handle gracefully if no display
                try:
                    plt.show()
                except Exception as e:
                    print(f"Cannot display plot (no GUI available): {e}")
                    print("Plot created successfully but cannot be displayed.")
                    
        except Exception as e:
            print(f"Error creating visualization: {e}")
            print("Continuing without visualization...")
        finally:
            plt.close('all')  # Clean up memory
    
    def print_results(self, results):
        """
        Print the results in a formatted way.
        
        Args:
            results: Results from equilibrium computation
        """
        print("\n" + "="*60)
        print("NASH EQUILIBRIUM RESULTS")
        print("="*60)
        
        if self.num_agents == 2 and isinstance(results, list):
            # 2-agent game results
            for result in results:
                print(f"\nEquilibrium {result['equilibrium_id']}:")
                print(f"Player 1 strategy: {result['strategy_player1']}")
                print(f"Player 2 strategy: {result['strategy_player2']}")
                print(f"Player 1 expected cost: {result['expected_cost_player1']:.4f}")
                print(f"Player 2 expected cost: {result['expected_cost_player2']:.4f}")
        
        else:
            # n-agent game results
            print(f"\nEquilibrium strategy profile: {results['strategy_profile']}")
            print(f"Route distribution: {results['route_distribution']}")
            print(f"Individual agent costs: {results['agent_costs']}")
            print(f"Total system cost: {results['total_cost']:.4f}")
            print(f"Average cost per agent: {results['total_cost']/self.num_agents:.4f}")


def example_cost_functions():
    """
    Define some example cost functions for different congestion models.
    """
    # Linear cost function
    linear_cost = lambda congestion, base_cost=1: base_cost * congestion
    
    # Quadratic cost function (default)
    quadratic_cost = lambda congestion, base_cost=1: base_cost * (congestion ** 2)
    
    # Exponential cost function
    exponential_cost = lambda congestion, base_cost=1: base_cost * np.exp(congestion - 1)
    
    return {
        'linear': linear_cost,
        'quadratic': quadratic_cost,
        'exponential': exponential_cost
    }


def main():
    """
    Main function to demonstrate the congestion routing game.
    """
    print("Congestion Routing Game Simulation")
    print("="*40)
    
    # Example 1: 2 agents, 2 routes (as specified in the problem)
    print("\nExample 1: 2 agents, 2 routes")
    print("-" * 30)
    
    # Custom cost function for the example scenario
    def example_cost(congestion):
        if congestion == 1:
            return 2  # Cost when alone on a route
        elif congestion == 2:
            return 5  # Cost when both agents on same route
        else:
            return congestion ** 2  # Fallback for other cases
    
    game1 = CongestionRoutingGame(num_agents=2, num_routes=2, cost_function=example_cost)
    results1 = game1.solve_two_agent_game()
    game1.print_results(results1)
    game1.visualize_equilibrium(results1)
    
    # Example 2: 4 agents, 3 routes with quadratic cost
    print("\n\nExample 2: 4 agents, 3 routes (quadratic cost)")
    print("-" * 45)
    
    game2 = CongestionRoutingGame(num_agents=4, num_routes=3)
    results2 = game2.best_response_dynamics()
    game2.print_results(results2)
    game2.visualize_equilibrium(results2, "4-Agent Game: Route Distribution at Equilibrium")
    
    # Example 3: User input scenario
    print("\n\nCustom Scenario")
    print("-" * 20)
    
    try:
        num_agents = int(input("Enter number of agents: "))
        num_routes = int(input("Enter number of routes: "))
        
        if num_agents <= 0 or num_routes <= 0:
            print("Invalid input. Using default values: 3 agents, 2 routes")
            num_agents, num_routes = 3, 2
        
        print(f"\nSetting up game with {num_agents} agents and {num_routes} routes...")
        
        # Choose cost function
        cost_functions = example_cost_functions()
        print("\nAvailable cost functions:")
        for name, func in cost_functions.items():
            print(f"- {name}")
        
        cost_choice = input("Choose cost function (linear/quadratic/exponential) [default: quadratic]: ").strip().lower()
        if cost_choice not in cost_functions:
            cost_choice = 'quadratic'
        
        chosen_cost_func = cost_functions[cost_choice]
        
        game3 = CongestionRoutingGame(num_agents, num_routes, chosen_cost_func)
        
        if num_agents == 2:
            results3 = game3.solve_two_agent_game()
        else:
            results3 = game3.best_response_dynamics()
        
        game3.print_results(results3)
        game3.visualize_equilibrium(results3, f"Custom Game: {num_agents} Agents, {num_routes} Routes")
        
    except (ValueError, KeyboardInterrupt):
        print("\nSkipping custom scenario.")
    
    print("\n" + "="*60)
    print("SIMULATION COMPLETE")
    print("="*60)


if __name__ == "__main__":
    # Suppress warnings for cleaner output
    warnings.filterwarnings('ignore')
    main()
