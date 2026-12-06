"""Genetic programming engine, operators, P2/P4 modules, and P3 validity repair."""

from vrc_gp.gp.algorithm import VRCGPConfig, config_for_method, run_vrc_gp
from vrc_gp.gp.baselines import random_search
from vrc_gp.gp.constant_optimization import optimize_constants
from vrc_gp.gp.fitness import (
    INVALID_FITNESS,
    calculate_r2,
    calculate_rmse,
    evaluate_fitness,
    score_predictions,
)
from vrc_gp.gp.initialization import generate_random_tree, initialize_population
from vrc_gp.gp.operators import (
    crossover,
    get_node_paths,
    get_subtree,
    mutate_hoist,
    mutate_point,
    mutate_subtree,
    replace_subtree,
)
from vrc_gp.gp.repair import repair_tree, repair_tree_with_values
from vrc_gp.gp.selection import tournament_selection

__all__ = [
    "INVALID_FITNESS",
    "VRCGPConfig",
    "calculate_r2",
    "calculate_rmse",
    "config_for_method",
    "crossover",
    "evaluate_fitness",
    "generate_random_tree",
    "get_node_paths",
    "get_subtree",
    "initialize_population",
    "mutate_hoist",
    "mutate_point",
    "mutate_subtree",
    "optimize_constants",
    "random_search",
    "repair_tree",
    "repair_tree_with_values",
    "replace_subtree",
    "run_vrc_gp",
    "score_predictions",
    "tournament_selection",
]
