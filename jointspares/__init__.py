"""Joint spare-parts provisioning when the dependence between demands is uncertain."""
from .laws import Law, poisson_lognormal, negative_binomial, poisson_law, from_draws, with_events
from .separable import (Solution, solve_mckp, robust_plan, bonferroni_plan, quantile_plan,
                        greedy_plan, max_cover_plan, milp_plan, dp_plan, certify, plan_cost, dependence_window, reach)
from .mixture import Mixture, one_factor, block_factor
from .budget import break_even, fitted_load, record_load, response_load, together

__version__ = "2.0.0"
