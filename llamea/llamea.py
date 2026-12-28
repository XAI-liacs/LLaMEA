"""LLaMEA - LLM powered Evolutionary Algorithm for code optimization
This module integrates OpenAI's language models to generate and evolve
algorithms to automatically evaluate (for example metaheuristics evaluated on BBOB).
"""

import concurrent.futures
import contextlib
import copy
import importlib.util
import logging
import math
import os
import pickle
import random
import re
import textwrap
import traceback
import warnings
from typing import Callable, Optional

import jsonlines
import numpy as np
from joblib import Parallel, delayed

from .feature_guidance import FeatureGuidance
from .llm import LLM
from .multi_objective_fitness import Fitness, is_multi_objective_fitness
from .operator import Operator
from .weight_updaters import DefaultWeightUpdater

try:
    from ConfigSpace import ConfigurationSpace
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    ConfigurationSpace = None

from .loggers import ExperimentLogger
from .pareto_archive import ParetoArchive
from .solution import Solution
from .static_check import StaticCheckError, resolve_static_check
from .utils import (
    NoCodeException,
    code_distance,
    discrete_power_law_distribution,
    handle_timeout,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# Imported where used: pymoo (multi-objective selection), lizard and networkx
# (AST features for feature-guided mutation) are not needed by llamea-lite.

#: Name -> prompt of the default mutation operators (picked with equal probability).
DEFAULT_OPERATOR_PROMPTS = {
    "refine": "Refine the strategy of the selected solution to improve it.",
    "new": (
        "Generate a new algorithm that is different from the algorithms you "
        "have tried before."
    ),
    "simplify": "Refine and simplify the selected algorithm to improve it.",
}

BLADE_URL = "https://github.com/XAI-liacs/BLADE"
_BLADE_HINT_SHOWN = False


def _show_blade_hint(f) -> None:
    """Point users who run LLaMEA directly to BLADE, once per process.

    Not shown when LLaMEA runs inside BLADE (the evaluation function is an
    ``iohblade`` problem) or when ``LLAMEA_NO_BLADE_HINT`` is set.
    """
    global _BLADE_HINT_SHOWN
    if _BLADE_HINT_SHOWN or os.environ.get("LLAMEA_NO_BLADE_HINT"):
        return
    module = getattr(type(f), "__module__", "") or ""
    if module.split(".")[0] == "iohblade":
        return
    _BLADE_HINT_SHOWN = True
    print(
        "Tip: to benchmark LLaMEA against other LLM-driven algorithm design "
        "methods on standard problems, with logging, plots and a web app, "
        f"use BLADE (pip install iohblade): {BLADE_URL}\n"
        "     Set LLAMEA_NO_BLADE_HINT=1 to hide this message."
    )


def _make_fitness(cls, values: dict):
    """A multi-objective fitness of class ``cls`` (llamea's if None)."""
    if cls is None or cls is Fitness:
        return Fitness(values)
    try:
        if hasattr(cls, "from_dict"):
            return cls.from_dict(dict(values))
        return cls(dict(values))
    except Exception:  # an unexpected constructor: fall back to llamea's
        return Fitness(values)


def _same(a, b) -> bool:
    """Equality that also treats two NaNs as equal."""
    try:
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a):
            return math.isnan(b)
    except TypeError:  # pragma: no cover - defensive
        pass
    return a == b


class LLaMEA:
    """
    A class that represents the Language Model powered Evolutionary Algorithm (LLaMEA).
    This class handles the initialization, evolution, and interaction with a language model
    to generate and refine algorithms.
    """

    # region __init__
    def __init__(
        self,
        f,
        llm,
        n_parents=5,
        n_offspring=5,
        role_prompt="",
        task_prompt="",
        example_prompt=None,
        output_format_prompt=None,
        multi_objective=False,
        multi_objective_keys: list[str] | None = None,
        experiment_name="",
        elitism=True,
        HPO=False,
        operators=None,
        operator_weight_updater=None,
        adaptive_mutation=False,
        adaptive_prompt=False,
        feature_guided_mutation: bool = False,
        budget=100,
        eval_timeout=3600,
        max_workers=10,
        parallel_backend="loky",
        log=True,
        minimization=False,
        _random=False,
        niching: Optional[str] = None,
        distance_metric: Optional[Callable[[Solution, Solution], float]] = None,
        niche_radius: Optional[float] = None,
        adaptive_niche_radius: bool = False,
        clearing_interval: Optional[int] = None,
        behavior_descriptor: Optional[Callable[[Solution], tuple]] = None,
        map_elites_bins: Optional[tuple[int, ...] | int] = None,
        novelty_k: int = 5,
        novelty_archive_size: Optional[int] = 100,
        evaluate_population=False,
        diff_mode: bool = False,
        parent_selection: str = "random",
        tournament_size: int = 3,
        static_check: Optional[str | Callable[[str], Optional[str]]] = None,
        static_check_repairs: int = 2,
    ):
        """
        Initializes the LLaMEA instance with provided parameters. Note that by default LLaMEA maximizes the objective.

        Args:
            f (callable): The evaluation function to measure the fitness of algorithms.
            llm (object): An instance of a language model that will be used to generate and evolve algorithms.
            n_parents (int): The number of parents in the population.
            n_offspring (int): The number of offspring each iteration.
            elitism (bool): Flag to decide if elitism (plus strategy) should be used in the evolutionary process or comma strategy.
            role_prompt (str): A prompt that defines the role of the language model in the optimization task.
            task_prompt (str): A prompt describing the task for the language model to generate optimization algorithms.
            example_prompt (str): An example prompt to guide the language model in generating code (or None for default).
            output_format_prompt (str): A prompt that specifies the output format of the language model's response.
            multi_objective (bool): Enable multi-objective optimization mode.
                When set to ``True``, the evaluation function should assign a
                :class:`~llamea.multi_objective_fitness.Fitness` object via
                :meth:`~llamea.solution.Solution.set_scores`.
            multi_objective_keys (list[str]): Ordered objective names used by
                the multi-objective pipeline (e.g. ``["Distance", "Fuel"]``).
                Each key must be present in every returned
                :class:`~llamea.multi_objective_fitness.Fitness` object.
            experiment_name (str): The name of the experiment for logging purposes.
            elitism (bool): Flag to decide if elitism should be used in the evolutionary process.
            HPO (bool): Flag to decide if hyper-parameter optimization is part of the evaluation function.
                In case it is, a configuration space should be asked from the LLM as additional output in json format.
            operators (list): A list of `Operator` | `str` to specify operators to the LLM model. If provided as `str` it is typecasted to `Operator`
                of `mutation` type. A single `Operator` or `str` is also accepted. Each mutation, a random choice from this list is made.
                If ``None`` (default) or empty, three mutation operators with equal weight are used: "refine", "new" and
                "simplify" (see ``DEFAULT_OPERATOR_PROMPTS``); with ``adaptive_mutation=True`` only "refine".
            operator_weight_updater (WeightUpdater | None): An operator weight updater (subclass of
                :class:`~llamea.weight_updaters.WeightUpdater`), e.g.
                :class:`~llamea.weight_updaters.DiscountedUCBState`. After every generation it
                receives a reward per offspring and returns the new weight of the operator that
                produced it. If ``None`` (default) the operator weights stay as configured.
            adaptive_mutation (bool): If set to True, the mutation prompt 'Change X% of the lines of code' will be used in an adaptive control setting.
                This overwrites operator.
            adaptive_prompt (bool): If True, the task prompt is optimized before each mutation, allowing it to co-evolve with the individuals.
            feature_guided_mutation (bool): Enable archive based mutation guidance that
                augments mutation prompts using XGBoost and TreeSHAP insights.
                Requires the optional ``feature-guidance`` extra
                (``pip install "llamea[feature-guidance]"``).
            budget (int): The total number of candidate solutions to generate and
                evaluate (including the initial population). This is the
                "LLM evaluation budget"; it is not a number of generations.
            eval_timeout (int): The number of seconds one evaluation can maximum take (to counter infinite loops etc.). Defaults to 1 hour.
            max_workers (int): The maximum number of parallel workers to use for evaluating individuals.
            parallel_backend (str): The backend to use for parallel processing (e.g., 'loky', 'threading').
            log (bool): Flag to switch of the logging of experiments.
            minimization (bool): Whether we minimize or maximize the objective function. Defaults to False.
            _random (bool): Flag to switch to random search (purely for debugging).
            niching (str | None): Niching strategy to use. Supports "sharing",
                "clearing", "novelty" and "map_elites". If ``None``, niching is disabled.
            distance_metric (callable | None): Function that computes a distance
                between two :class:`Solution` objects. Defaults to a simple AST
                based distance if not supplied.
            niche_radius (float | None): Radius for niche determination when
                using fitness sharing or clearing. If ``None`` a default of ``0.5``
                is used when a niching method is active.
            adaptive_niche_radius (bool): If ``True`` the niche radius adapts to
                the population each generation.
            clearing_interval (int | None): Interval (in generations) at which
                clearing is applied when ``niching`` is set to ``"clearing"``.
            behavior_descriptor (callable | None): Function returning a tuple
                that characterizes a :class:`Solution` for MAP-Elites. If not
                provided the descriptor is derived from basic code statistics.
            map_elites_bins (tuple[int, ...] | int | None): Number of bins per
                dimension for the MAP-Elites archive. If ``None`` a default of
                ten bins per descriptor dimension is used.
            novelty_k (int): Number of nearest neighbours considered when
                computing novelty scores if ``niching`` is set to
                ``"novelty"``.
            novelty_archive_size (int | None): Maximum size of the novelty
                archive when ``niching`` is set to ``"novelty"``. ``None``
                keeps all past individuals.
            evaluate_population (bool): If True, the evaluation function `f` should
                accept a list with the new population and a list of parents (optionally, to deal with elitism)
                and return a list of solutions that are evaluated, also the parents may receive new fitness values and should be returned.
                So `f` should have the signature
                `f(population, parents=None, logger=None) -> (evaluated_offspring, evaluated_parents)`.
            diff_mode (bool): If ``True``, the LLM is asked to generate unified diff
                patches instead of complete code when evolving solutions.
            parent_selection (str): Strategy for selecting parents to produce
                offspring. Options are ``"random"``, ``"tournament"``, which
                picks the best from a sampled subset, and fitness-proportionate
                roulette wheel selection ``"roulette"``.
            tournament_size (int): Number of candidates sampled in each
                tournament when using ``"tournament"`` selection.
            static_check (str | callable | None): Static check run on each
                candidate's code before it is evaluated. ``None`` (default)
                disables it; ``"basic"`` compiles the code; ``"ruff"`` also runs
                the fatal pyflakes rules of ruff (such as F821, undefined name),
                which needs the ``lint`` extra (``pip install "llamea[lint]"``);
                a callable ``checker(code) -> str | None`` returns an error
                report, or ``None`` when the code passes.
            static_check_repairs (int): How many times the LLM is asked to
                repair a candidate that fails the static check. A candidate
                that still fails is not evaluated: it gets the worst fitness
                and the error report.
                Repair queries do not count against ``budget``; each
                candidate's ``static_check`` metadata records them, and the
                running total is logged every generation.
        """
        self.llm: LLM = llm
        self.model = llm.model
        self.diff_mode = diff_mode
        self.static_checker = resolve_static_check(static_check)
        if static_check_repairs < 0:
            raise ValueError("static_check_repairs must be 0 or more.")
        self.static_check_repairs = static_check_repairs

        self.eval_timeout = eval_timeout
        self.f = f  # evaluation function, provides an individual as output.
        self.role_prompt = role_prompt
        self.parallel_backend = parallel_backend
        if HPO and ConfigurationSpace is None:
            warnings.warn(
                "ConfigSpace is not installed. Install ConfigSpace to enable HPO.",
                stacklevel=2,
            )
            HPO = False
        if role_prompt == "":
            self.role_prompt = (
                "You are a highly skilled computer scientist and Python expert."
            )
        if task_prompt == "":
            self.task_prompt = textwrap.dedent("""
                The optimization algorithm should handle a wide range of tasks, which is evaluated on the BBOB test suite of 24 noiseless functions. Your task is to write the optimization algorithm in Python code to minimize the function value. The code should contain an `__init__(self, budget, dim)` function and the function `def __call__(self, func)`, which should optimize the black box function `func` using `self.budget` function evaluations.
                The func() can only be called as many times as the budget allows, not more. Each of the optimization functions has a search space between -5.0 (lower bound) and 5.0 (upper bound). The dimensionality can be varied.

                Give an excellent and novel heuristic algorithm to solve this task.
                """)
        else:
            self.task_prompt = task_prompt

        if example_prompt is None:
            self.example_prompt = textwrap.dedent("""
                An example of such code (a simple random search), is as follows:
                ```
                import numpy as np

                class RandomSearch:
                    def __init__(self, budget=10000, dim=10):
                        self.budget = budget
                        self.dim = dim
                        self.f_opt = np.inf
                        self.x_opt = None

                    def __call__(self, func):
                        for i in range(self.budget):
                            x = np.random.uniform(func.bounds.lb, func.bounds.ub)

                            f = func(x)
                            if f < self.f_opt:
                                self.f_opt = f
                                self.x_opt = x

                        return self.f_opt, self.x_opt
                ```
                """)
        else:
            self.example_prompt = example_prompt

        if output_format_prompt is None:
            self.output_format_prompt = textwrap.dedent("""
                Provide the Python code and a one-line description with the main idea (without enters). Give the response in the format:
                # Description: <short-description>
                # Code:
                ```python
                <code>
                ```
                """)
            if HPO:
                self.output_format_prompt = textwrap.dedent("""
                    Provide the Python code, a one-line description with the main idea (without enters) and the SMAC3 Configuration space to optimize the code (in Python dictionary format). Give the response in the format:
                    # Description: <short-description>
                    # Code:
                    ```python
                    <code>
                    ```
                    Space: <configuration_space>
                    """)
        else:
            self.output_format_prompt = output_format_prompt
        self.diff_output_format_prompt = textwrap.dedent("""
            ---
            You MUST use the exact SEARCH/REPLACE diff format shown below to indicate changes:
            ```
            <<<<<<< SEARCH
            # Original code to find and replace (must match exactly)
            =======
            # New replacement code
            >>>>>>> REPLACE
            ```

            Example of valid diff format:
            ```
            <<<<<<< SEARCH
            for i in range(m):
                for j in range(p):
                    for k in range(n):
                        C[i, j] += A[i, k] * B[k, j]
            =======
            # Reorder loops for better memory access pattern
            for i in range(m):
                for k in range(n):
                    for j in range(p):
                        C[i, j] += A[i, k] * B[k, j]
            >>>>>>> REPLACE
            ```
            """)
        if operators is None:
            operators = []
        if isinstance(operators, (str, Operator)):
            # A single operator was passed; wrap it so a string is not
            # iterated character by character.
            operators = [operators]
        self.operators: list[Operator] = []
        if len(operators) == 0:
            # Adaptive mutation replaces the operator's prompt by its own refine
            # prompt, so the other defaults would only mislabel the logs.
            names = ["refine"] if adaptive_mutation else DEFAULT_OPERATOR_PROMPTS
            self.operators.extend(
                Operator(
                    prompt=DEFAULT_OPERATOR_PROMPTS[name],
                    name=name,
                    weight=1.0,
                    number_of_parents=1,
                )
                for name in names
            )
        for operator in operators:
            if isinstance(operator, str):
                self.operators.append(
                    Operator(
                        prompt=operator,
                        name="mutation",
                        weight=1.0,
                        number_of_parents=1,
                    )
                )
            else:
                assert (
                    operator.number_of_parents <= n_parents
                ), f"An operator cannot operate on more the {n_parents} individuals."
                assert operator.weight >= 0, "Cannot assign negative weight."
                self.operators.append(operator)

        # None keeps the configured weights fixed (no adaptive operator selection).
        self.operator_weight_updater = operator_weight_updater
        self._refresh_operator_weights()

        self.adaptive_mutation = adaptive_mutation

        self.budget = budget
        self.n_parents = n_parents
        self.n_offspring = n_offspring
        self.population = []
        self.elitism = elitism
        self.generation = 0
        self.run_history = []
        self.log = log
        self._random = _random
        self.HPO = HPO
        self.minimization = minimization
        self.evaluate_population = evaluate_population
        self.adaptive_prompt = adaptive_prompt
        if feature_guided_mutation and importlib.util.find_spec("xgboost") is None:
            raise ImportError(
                "feature_guided_mutation requires xgboost. Install it with: "
                'pip install "llamea[feature-guidance]"'
            )
        if feature_guided_mutation and multi_objective:
            raise ValueError(
                "feature_guided_mutation needs a scalar fitness and cannot be "
                "combined with multi_objective=True."
            )
        self.feature_guided_mutation = feature_guided_mutation
        self.feature_guidance: FeatureGuidance | None = None
        self.feature_guidance_message = ""
        self.worst_value = -np.inf
        if minimization:
            self.worst_value = np.inf
        if niching == "novelty" and self.minimization:
            raise ValueError("Novelty niching only supports maximization.")
        self.niching = niching
        self.distance_metric = distance_metric or code_distance
        self.niche_radius = niche_radius if niche_radius is not None else 0.5
        self.adaptive_niche_radius = adaptive_niche_radius
        self.clearing_interval = clearing_interval
        self.behavior_descriptor = behavior_descriptor
        self.map_elites_bins = map_elites_bins
        self.map_elites_archive = {}
        self.map_elites_bounds = None
        self.map_elites_descriptor_cache = {}
        self.map_elites_solutions = {}
        self.novelty_k = max(1, int(novelty_k))
        self.novelty_archive_size = (
            None if novelty_archive_size is None else max(1, int(novelty_archive_size))
        )
        self.novelty_archive: list[Solution] = []
        self.experiment_name = experiment_name
        self.parent_selection = parent_selection  # "random" | "roulette" | "tournament"
        self.tournament_size = tournament_size

        if self.log and getattr(self, "logger", None) is None:
            modelname = self.model.replace(":", "_").replace("/", "_")
            self.logger = ExperimentLogger(f"LLaMEA-{modelname}-{experiment_name}")
            self.llm.set_logger(self.logger)
        else:
            self.logger = None
        # More workers than jobs per batch (n_parents at initialisation,
        # n_offspring afterwards) would only sit idle.
        max_workers = max(1, min(max_workers, max(self.n_parents, self.n_offspring)))
        self.max_workers = max_workers

        self.multi_objective = multi_objective
        # The evaluator's multi-objective fitness class, learned from the
        # scores it returns (None: llamea's Fitness), see _ensure_fitness_evaluates.
        self._mo_fitness_cls = None
        self.multi_objective_keys = []
        if self.multi_objective:
            self.best_so_far = ParetoArchive(minimisation=self.minimization)
            self.multi_objective_keys = list(multi_objective_keys or [])
        else:
            self.best_so_far = Solution(name="", code="")
            self.best_so_far = self._ensure_fitness_evaluates([self.best_so_far])[0]
        self.warm_started = False
        self.pickle_archive()

    # endregion

    # region Warm Start
    @classmethod
    def warm_start(cls, path_to_archive_dir):
        """
        Class method for warm starts, takes a archive directory, and finds pickle archieve stored at path_to_archieve_dir/llamea_config.pkl,
        generates the object from it, and return it for warm start.
        Args:
            path_to_archive_dir: Directory of instance for which warm start needs to be executed.
        """
        try:
            with open(
                os.path.join(path_to_archive_dir, "llamea_config.pkl"), "rb"
            ) as file:
                print("Warm start called.")
                obj = pickle.load(file)
                print("Logger in warm start object:", getattr(obj, "logger", None))
                obj.warm_started = True
            return obj
        except Exception as e:
            print(
                f"Error unarchiving object from {path_to_archive_dir}/llamea_config.pkl: {e.__repr__()}"
            )
            return None

    def get_population_from(self, archive_path):
        """
        Loads the last ``n_parents`` individuals of archive_path/log.jsonl as the population.
        If the log holds fewer, initialize() generates the rest.
        Used to cold-start a run from a previous run's latest individuals.
        `Note`: Make sure the goal of initialisation of current instance of LLaMEA matches the population being selected.
        Args:
            archive_path: A directory from previous runs, to load well known population from.
        """

        data = []
        try:
            with jsonlines.open(os.path.join(archive_path, "log.jsonl")) as reader:
                for obj in reader:
                    data.append(obj)

        except Exception as e:
            print("Error reading population: " + e.__repr__())

        population = []
        for individual in data:
            if not individual.get("code"):
                continue
            configspace = individual.get("configspace")
            soln = Solution(
                code=individual["code"],
                name=individual.get("name", ""),
                description=individual.get("description", ""),
                configspace=None if configspace in ("", None) else configspace,
                operator=individual.get("operator"),
                task_prompt=individual.get("task_prompt", ""),
            )
            fitness = individual.get("fitness", self.worst_value)
            if isinstance(fitness, dict):
                fitness = Fitness(fitness)
            elif fitness is None:
                fitness = self.worst_value
            soln.set_scores(fitness, individual.get("feedback", ""))
            population.append(soln)
        population = self._ensure_fitness_evaluates(population)
        # The most recent n_parents logged individuals.
        population = population[-self.n_parents :] if self.n_parents else []
        self.logevent(
            f"Restored the last {len(population)} of {len(data)} logged "
            f"individuals (n_parents={self.n_parents})."
        )
        self.population = population
        if len(population) < self.n_parents:
            self.initialize()

    # endregion

    # region Pickle/Deepcopy Manager
    def __getstate__(self):
        return self.__dict__

    def __setstate__(self, to_state):
        self.__dict__.update(to_state)
        # Archives written before 1.6.0 always held a DefaultWeightUpdater,
        # which was never applied; keep their operator weights unchanged.
        if isinstance(
            self.__dict__.get("operator_weight_updater"), DefaultWeightUpdater
        ):
            self.operator_weight_updater = None

    def _find_unpicklable(self, obj, path="root"):
        try:
            pickle.dumps(obj)
            return None  # This object is fine
        except Exception:
            pass

            # Inspect containers
            if isinstance(obj, dict):
                for k, v in obj.items():
                    bad = self._find_unpicklable(v, f"{path}[{k!r}]")
                    if bad:
                        return bad
            elif isinstance(obj, (list, tuple, set)):
                for i, v in enumerate(obj):
                    bad = self._find_unpicklable(v, f"{path}[{i}]")
                    if bad:
                        return bad
            else:
                # It's a leaf object that failed
                return path
        return None

    def pickle_archive(self):
        """
        Store the llmea object, into a file, using pickle, to support warm start.
        """
        try:
            if self.logger:
                with open(f"{self.logger.dirname}/llamea_config.pkl", "wb") as file:
                    pickle.dump(self, file)
        except Exception as e:
            print(f"\tPickle error type: {e}, finding reason....")
            bad_path = self._find_unpicklable(self, "llamea")
            if bad_path:
                print(f"\t❗ First unpicklable element at: {bad_path}.")

    # endregion

    def logevent(self, event):
        print(event)

    # region initialise
    def initialize_single(self):
        """
        Initializes a single solution.
        """
        new_individual = Solution(name="", code="", generation=self.generation)
        session_messages = [
            {
                "role": "user",
                "content": self.role_prompt
                + "\n"
                + self.task_prompt
                + self.example_prompt
                + self.output_format_prompt,
            },
        ]
        try:
            new_individual = self.llm.sample_solution(session_messages, HPO=self.HPO)
            new_individual, lint_report = self._static_check(
                new_individual, session_messages
            )
            new_individual.generation = self.generation
            new_individual.task_prompt = self.task_prompt
            if lint_report:
                raise StaticCheckError(lint_report)
            if not self.evaluate_population:
                new_individual = self.evaluate_fitness(new_individual)
        except Exception as e:
            if self.multi_objective:
                new_individual.set_scores(
                    self._worst_mo_fitness(), feedback="", error=e
                )
            else:
                new_individual.set_scores(self.worst_value, feedback="", error=e)
            self.logevent(f"An exception occured: {traceback.format_exc()}.")
            if hasattr(self.f, "log_individual"):
                self.f.log_individual(new_individual)
        print("Releasing individual", new_individual)
        return new_individual

    def _run_static_checker(self, code: str) -> str | None:
        """Run the static checker; a failing checker skips the check.

        An error raised by the checker itself (for example ruff missing or
        crashing) is a harness problem, not a fault in the candidate, so it
        is logged and the candidate is treated as passing.
        """
        try:
            return self.static_checker(code)
        except Exception as e:
            self.logevent(f"Static checker failed ({e!r}); the check is skipped.")
            return None

    def _static_check(
        self,
        solution: Solution,
        session_messages: list,
        parent_ids: list | None = None,
    ) -> tuple[Solution, str | None]:
        """Statically check ``solution.code``; ask the LLM to repair failures.

        The repair request continues ``session_messages``: the LLM sees its
        own code and the error report, and is asked for the corrected full
        code, at most ``static_check_repairs`` times. If a repair query fails
        (for example the answer contains no code), the repairs stop and the
        latest candidate is rejected with the report and the query error.

        Returns:
            The last candidate and its error report (``None`` if it passes).
            The number of repair calls, of failed checks and whether the
            candidate passed are stored in its ``static_check`` metadata.
        """
        if self.static_checker is None:
            return solution, None
        report = self._run_static_checker(solution.code)
        repairs = 0
        failures = 0
        while report:
            failures += 1
            if repairs >= self.static_check_repairs:
                break
            repairs += 1
            self.logevent(
                f"Static check failed for {solution.name or 'a candidate'}; "
                f"repair {repairs}/{self.static_check_repairs}:\n{report}"
            )
            diff_note = (
                "Answer with the full code this time, even though earlier "
                "instructions asked for SEARCH/REPLACE blocks.\n"
                if self.diff_mode
                else ""
            )
            repair_messages = session_messages + [
                {
                    "role": "assistant",
                    "content": f"# Description: {solution.description}\n"
                    f"# Code:\n```python\n{solution.code}\n```",
                },
                {
                    "role": "user",
                    "content": textwrap.dedent("""\
                        Your code has the following static errors:
                        {report}

                        Please return the corrected full code (not a diff) in a
                        single ```python code block, in the same output format.
                        {diff_note}""").format(report=report, diff_note=diff_note),
                },
            ]
            try:
                repaired = self.llm.sample_solution(
                    repair_messages, parent_ids, HPO=self.HPO
                )
            except Exception as e:
                report = f"{report}\n(repair {repairs} failed: {e!r})"
                break
            if not repaired.description:
                repaired.description = solution.description
            if repaired.configspace is None:
                repaired.configspace = solution.configspace
            solution = repaired
            report = self._run_static_checker(solution.code)
        solution.add_metadata(
            "static_check",
            {"repairs": repairs, "failures": failures, "passed": report is None},
        )
        if report:
            self.logevent(
                f"Static check still fails after {repairs} repair(s); "
                "the candidate is not evaluated."
            )
        return solution, report

    @staticmethod
    def _passed_static_check(solution: Solution) -> bool:
        """Whether ``solution`` passed the static check (or was not checked)."""
        return solution.metadata.get("static_check", {}).get("passed", True)

    def _evaluate_population_checked(self, population: list) -> list:
        """:meth:`evaluate_population_fitness` on the candidates that passed
        the static check; rejected candidates are kept as they are, with the
        worst fitness, and never reach the evaluation function."""
        passed = [p for p in population if self._passed_static_check(p)]
        rejected = [p for p in population if not self._passed_static_check(p)]
        if passed:
            passed = self.evaluate_population_fitness(passed)
        return passed + rejected

    def _static_check_repair_total(self) -> int:
        """Total number of static-check repair queries in the run so far."""
        return sum(
            p.metadata.get("static_check", {}).get("repairs", 0)
            for p in self.run_history
        )

    def initialize(self):
        """
        Initializes the evolutionary process by generating the first parent population.
        """

        population = self.population
        # ``budget`` caps the total number of evaluated candidates.
        n_missing = min(
            self.n_parents - len(population),
            max(self.budget - len(self.run_history), 0 if population else 1),
        )
        new_individuals = self._run_parallel(
            [delayed(self.initialize_single)() for _ in range(n_missing)]
        )
        new_individuals += self._timed_out_individuals(n_missing - len(new_individuals))
        population.extend(new_individuals)

        if self.evaluate_population:
            population = self._evaluate_population_checked(population)

        population = self._ensure_fitness_evaluates(population)

        for p in population:
            self.run_history.append(p)

        if self.niching == "novelty":
            population = self.apply_niching(population)

        self.generation += 1
        self.population = population  # Save the entire population
        self.update_best()

    def _run_parallel(self, jobs) -> list[Solution]:
        """Run ``jobs`` (joblib ``delayed`` calls) and return the results.

        joblib raises a timeout (or a worker error) while the results are
        consumed, not when ``Parallel`` is created, so the results are
        collected inside the ``try``. Results that finished before the error
        are kept.
        """
        results: list[Solution] = []
        if not jobs:
            return results
        try:
            generator = Parallel(
                n_jobs=self.max_workers,
                backend=self.parallel_backend,
                timeout=self.eval_timeout + 15,
                return_as="generator_unordered",
            )(jobs)
            for result in generator:
                results.append(result)
        except Exception as e:
            self.logevent(
                f"Parallel evaluation stopped early ({e!r}); "
                f"{len(results)} of {len(jobs)} results were collected."
            )
        return results

    def _timed_out_individuals(self, count: int) -> list[Solution]:
        """Placeholders for jobs lost to a parallel timeout.

        They count towards the budget, so a run whose evaluations keep timing
        out still terminates.
        """
        placeholders = []
        for _ in range(max(0, count)):
            individual = Solution(generation=self.generation)
            individual.set_scores(
                self.worst_value,
                feedback="The evaluation did not finish within the time limit.",
                error=TimeoutError(
                    f"No result within eval_timeout ({self.eval_timeout} s)."
                ),
            )
            placeholders.append(individual)
        return self._ensure_fitness_evaluates(placeholders)

    # endregion
    # region Evaluator
    def _worst_mo_fitness(self):
        """Worst value on every objective, in the evaluator's fitness class."""
        values = {key: self.worst_value for key in self.multi_objective_keys}
        return _make_fitness(getattr(self, "_mo_fitness_cls", None), values)

    def _harmonise_mo_fitness(self, population: list[Solution]):
        """Learn the evaluator's fitness class and convert placeholders to it.

        An evaluator may use its own multi-objective fitness class (e.g.
        BLADE's). Its comparisons may not accept llamea's ``Fitness``, so the
        worst-value placeholders LLaMEA creates (for failed generations) must
        use the same class as the evaluator's scores.
        """
        if getattr(self, "_mo_fitness_cls", None) is None:
            for individual in population:
                fitness = individual.fitness
                if is_multi_objective_fitness(fitness) and not isinstance(
                    fitness, Fitness
                ):
                    self._mo_fitness_cls = type(fitness)
                    break
        cls = getattr(self, "_mo_fitness_cls", None)
        if cls is None:
            return
        for individual in list(population) + list(self.population):
            if type(individual.fitness) is Fitness:
                individual.fitness = _make_fitness(cls, individual.fitness.to_dict())

    def _ensure_fitness_evaluates(self, population: list[Solution]):
        if self.multi_objective:
            self._harmonise_mo_fitness(population)
        return_population = []
        for individual in population:
            if self.multi_objective:
                if not is_multi_objective_fitness(individual.fitness):
                    individual.fitness = self._worst_mo_fitness()
            else:
                if not math.isfinite(individual.fitness):
                    individual.fitness = self.worst_value
            return_population.append(individual)
        return return_population

    def evaluate_fitness(self, individual):
        """
        Evaluates the fitness of the provided individual by invoking the evaluation function `f`.
        This method handles error reporting and logs the feedback, fitness, and errors encountered.

        Args:
            individual (Solution): The solution instance to evaluate.

        Returns:
            Solution: The updated solution with feedback, fitness and error information filled in.
        """
        with contextlib.redirect_stdout(None):
            updated_individual = self.f(individual, self.logger)

        return updated_individual

    def evaluate_population_fitness(self, new_population):
        """Evaluate a full population of solutions."""
        with contextlib.redirect_stdout(None):
            # pass the new population and the parent population to the evaluation function
            evaluated_offspring, evaluated_parents = self.f(
                new_population, self.population, self.logger
            )
            self.population = evaluated_parents  # The parent population fitness might also be updated (this does not need to be logged)
        return evaluated_offspring

    # endregion

    # region Prompt
    def optimize_task_prompt(self, individual):
        """Use the LLM to improve the task prompt for a given individual."""

        error_message = ""
        if individual.error:
            error_message = f"""
### Error Encountered
{individual.error}

"""

        prompt = f"""{self.role_prompt}
You are tasked with refining the instructions (task prompt) that guides an LLM to generate algorithms.
### Current task prompt:
----
{individual.task_prompt}
----

### The current algorithm generated with that prompt:
```python
{individual.code}
```

### Feedback from the evaluation on this algorithm:
----
{individual.feedback}
----

{error_message}

Provide an improved / rephrased / augmented task prompt only. The intent of the task prompt should stay the same.
"""
        session_messages = [{"role": "user", "content": prompt}]
        try:
            new_prompt = self.llm.query(session_messages)
            return new_prompt.strip()
        except Exception as e:
            self.logevent(f"Prompt optimization failed: {e}")
            return individual.task_prompt

    def construct_prompt(
        self, individuals: list[Solution], operator: Optional[Operator] = None
    ):
        """
        Constructs a new session prompt for the language model based on a selected individual.

        Args:
            individuals (list[Solution]): The individuals to mutate or cross over.
            operator (Operator): The operator to apply; ``len(individuals)`` must
                equal ``operator.number_of_parents``.

        Returns:
            list: A list of dictionaries simulating a conversation with the language model for the next evolutionary step.
        """
        # Generate the current population summary
        population_summary = "\n".join([ind.get_summary() for ind in self.population])
        if self.feature_guided_mutation and self.run_history:
            for individual in individuals:
                self._update_feature_guidance(parent=individual)

        adaptive_mutation_prompt = None
        if self.adaptive_mutation and len(individuals) == 1:
            num_lines = len(individuals[0].code.split("\n"))
            prob = discrete_power_law_distribution(num_lines, 1.5)
            new_mutation_prompt = f"""Refine the strategy of the selected solution to improve it.
Make sure you only change {(prob*100):.1f}% of the code, which means if the code has 100 lines, you can only change {prob*100} lines, and the rest of the lines should remain unchanged.
This input code has {num_lines} lines, so you can only change {max(1, int(prob*num_lines))} lines, the rest {num_lines-max(1, int(prob*num_lines))} lines should remain unchanged.
This changing rate {(prob*100):.1f}% is a mandatory requirement, you cannot change more or less than this rate.
"""
            adaptive_mutation_prompt = new_mutation_prompt

        guidance_message = self.feature_guidance_message.strip()

        assert getattr(operator, "number_of_parents", 1) == len(
            individuals
        ), f"Operator expecting {getattr(operator, 'number_of_parents', 1)} parents, got {len(individuals)}."

        # Adaptive mutation (Yin et al., 2025) replaces the mutation prompt
        # with one that fixes the fraction of lines the LLM may change.
        mutation_operator = (
            adaptive_mutation_prompt
            if adaptive_mutation_prompt is not None
            else f"{operator.__repr__()}"
        )
        if guidance_message:
            mutation_operator = f"{mutation_operator}\n\n{guidance_message}"

        individual = random.choice(individuals)
        task_prompt = (
            individual.task_prompt if self.adaptive_prompt else self.task_prompt
        )
        final_prompt = f"""{task_prompt}
The current population of algorithms already evaluated (name, description, score) is:
{population_summary}

The selected solutions to update are:\n\n"""

        individuals_data = ""
        for index, individual in enumerate(individuals):
            individuals_data += f"# {index + 1}\n"
            individuals_data += f"## Description:\n\t {individual.description}\n"
            individuals_data += f"""## With Code
```python
{individual.code}
```
"""
            individuals_data += f"## Feedback:\n\t {individual.feedback}\n"
            individuals_data += (
                f"## Error:\n\t {individual.error}\n\n" if individual.error else "\n"
            )

        final_prompt = (
            final_prompt
            + individuals_data
            + mutation_operator
            + (
                self.diff_output_format_prompt
                if self.diff_mode
                else self.output_format_prompt
            )
        )

        session_messages = [
            {"role": "user", "content": self.role_prompt + "\n" + final_prompt},
        ]

        if self._random:  # not advised to use, only for debugging purposes
            session_messages = [
                {"role": "user", "content": self.role_prompt + "\n" + self.task_prompt},
            ]
        # Logic to construct the new prompt based on current evolutionary state.
        return session_messages

    # endregion
    # region FeatureGuidance
    def _update_feature_guidance(self, parent: Solution | None = None) -> None:
        """Train the archive model and refresh mutation guidance."""

        from .feature_guidance import compute_feature_guidance

        guidance = compute_feature_guidance(
            self.run_history, self.minimization, parent=parent
        )
        self.feature_guidance = guidance
        if guidance:
            self.feature_guidance_message = guidance.message
        elif parent is None:
            self.feature_guidance_message = ""
        if guidance:
            self.logevent(
                "Archive guidance suggests to "
                f"{guidance.action} {guidance.feature_name}."
            )
        if parent and guidance:
            parent.add_metadata("guidance_action", guidance.action)
            parent.add_metadata("guidance_feature_name", guidance.feature_name)

    # endregion
    # region HelperFunctions
    def update_best(self):
        """
        Update the best individual in the new population
        """
        if isinstance(self.best_so_far, ParetoArchive):
            self.best_so_far.add_solutions(self.population)
            return
        # Niching (sharing, clearing, novelty) replaces ``fitness`` by an
        # adjusted value; the best solution is judged on the raw fitness.
        pick = min if self.minimization else max
        best_individual = pick(self.population, key=self._raw_fitness)
        candidate = self._raw_fitness(best_individual)
        incumbent = self._raw_fitness(self.best_so_far)
        improved = candidate < incumbent if self.minimization else candidate > incumbent
        if improved:
            if best_individual.fitness != candidate:
                # Return a copy that reports the raw fitness to the user.
                best_individual = copy.deepcopy(best_individual)
                best_individual.fitness = candidate
            self.best_so_far = best_individual

    @staticmethod
    def _raw_fitness(individual: Solution):
        """Fitness of ``individual`` before any niching adjustment."""
        raw = individual.get_metadata("raw_fitness")
        niched = individual.get_metadata("niched_fitness")
        if raw is not None and niched is not None and _same(individual.fitness, niched):
            return raw
        return individual.fitness

    def _restore_raw_fitness(self, individual: Solution):
        """Reset ``individual.fitness`` to its raw value before niching.

        Without this, parents that survive several generations (elitism)
        would have their fitness divided by the niche count (sharing) or
        cleared again and again. A fitness changed by the evaluation function
        since the last niching step (e.g. ``evaluate_population``) is taken as
        the new raw fitness.
        """
        raw = self._raw_fitness(individual)
        individual.add_metadata("raw_fitness", raw)
        individual.fitness = raw
        return raw

    def adapt_niche_radius(self, population):
        """Adapt the niche radius based on the current population."""
        if not self.adaptive_niche_radius or len(population) < 2:
            return
        dists = []
        for i in range(len(population)):
            for j in range(i + 1, len(population)):
                dists.append(self.distance_metric(population[i], population[j]))
        if dists:
            self.niche_radius = float(np.mean(dists))

    def _ensure_map_elites_bins(self, descriptor: tuple[float, ...]):
        """Ensure the MAP-Elites bin configuration matches the descriptor."""

        if self.map_elites_bins is None:
            self.map_elites_bins = tuple(10 for _ in descriptor)
        elif isinstance(self.map_elites_bins, int):
            self.map_elites_bins = tuple(self.map_elites_bins for _ in descriptor)
        elif len(self.map_elites_bins) != len(descriptor):
            if len(self.map_elites_bins) == 1:
                self.map_elites_bins = tuple(
                    self.map_elites_bins[0] for _ in descriptor
                )
            else:
                raise ValueError(
                    "MAP-Elites bin configuration must match descriptor dimensionality."
                )

    def _update_map_bounds(self, descriptor: tuple[float, ...]) -> bool:
        """Update descriptor bounds and indicate if the archive needs rebuilding."""

        if self.map_elites_bounds is None:
            self.map_elites_bounds = [(value, value) for value in descriptor]
            return False

        changed = False
        bounds = list(self.map_elites_bounds)
        for i, value in enumerate(descriptor):
            min_val, max_val = bounds[i]
            if value < min_val:
                min_val = value
                changed = True
            if value > max_val:
                max_val = value
                changed = True
            bounds[i] = (min_val, max_val)
        self.map_elites_bounds = bounds
        return changed

    def _descriptor_to_cell(self, descriptor: tuple[float, ...]) -> tuple[int, ...]:
        """Convert a descriptor into a MAP-Elites grid cell index."""

        if self.map_elites_bounds is None:
            self.map_elites_bounds = [(value, value) for value in descriptor]

        coords: list[int] = []
        for i, value in enumerate(descriptor):
            min_val, max_val = self.map_elites_bounds[i]
            bins = self.map_elites_bins[i]
            if max_val - min_val <= 1e-12 or bins <= 1:
                coords.append(0)
                continue
            ratio = (value - min_val) / (max_val - min_val)
            ratio = max(0.0, min(1.0, ratio))
            index = int(round(ratio * (bins - 1)))
            index = min(bins - 1, max(0, index))
            coords.append(index)
        return tuple(coords)

    def _rebuild_map_archive(self):
        """Recompute archive cell assignments after bounds change."""

        new_archive: dict[tuple[int, ...], Solution] = {}
        for sol_id, descriptor in self.map_elites_descriptor_cache.items():
            solution = self.map_elites_solutions.get(sol_id)
            if solution is None:
                continue
            cell = self._descriptor_to_cell(descriptor)
            incumbent = new_archive.get(cell)
            if incumbent is None or self._is_better(solution, incumbent):
                new_archive[cell] = solution
        self.map_elites_archive = new_archive

    def get_behavior_descriptor(self, solution: Solution) -> tuple[float, ...]:
        """Return the behavior descriptor used for MAP-Elites."""

        descriptor = None
        if self.behavior_descriptor is not None:
            descriptor = self.behavior_descriptor(solution)
        elif solution.get_metadata("behavior_descriptor") is not None:
            descriptor = solution.get_metadata("behavior_descriptor")

        if descriptor is None:
            code = solution.code or ""
            lines = len(code.splitlines())
            tokens = re.findall(r"\w+", code)
            descriptor = (float(lines), float(len(set(tokens))))

        descriptor_tuple = tuple(float(x) for x in descriptor)
        if not descriptor_tuple:
            descriptor_tuple = (0.0,)
        return descriptor_tuple

    def _apply_map_elites(self, population):
        """Update the MAP-Elites archive with ``population`` and return elites."""

        elites: list[Solution] = []
        for individual in population:
            descriptor = self.get_behavior_descriptor(individual)
            self._ensure_map_elites_bins(descriptor)
            bounds_changed = self._update_map_bounds(descriptor)
            if bounds_changed:
                self._rebuild_map_archive()
            cell = self._descriptor_to_cell(descriptor)
            self.map_elites_descriptor_cache[individual.id] = descriptor
            self.map_elites_solutions[individual.id] = individual
            incumbent = self.map_elites_archive.get(cell)
            if incumbent is None or self._is_better(individual, incumbent):
                self.map_elites_archive[cell] = individual

        elites = list(self.map_elites_archive.values())
        return elites if elites else population

    def _is_better(self, candidate: Solution, incumbent: Solution) -> bool:
        """Return ``True`` if ``candidate`` dominates ``incumbent``."""

        if self.minimization:
            return candidate.fitness < incumbent.fitness
        return candidate.fitness > incumbent.fitness

    def _update_novelty_archive(self, candidates: list[Solution]):
        """Update the novelty archive with ``candidates``."""

        if not candidates:
            return

        unique: dict[str, Solution] = {ind.id: ind for ind in self.novelty_archive}
        for individual in candidates:
            unique[individual.id] = individual

        archive = list(unique.values())
        archive.sort(
            key=lambda x: (
                x.get_metadata("novelty_score")
                if x.get_metadata("novelty_score") is not None
                else -np.inf
            ),
            reverse=True,
        )

        if (
            self.novelty_archive_size is not None
            and len(archive) > self.novelty_archive_size
        ):
            archive = archive[: self.novelty_archive_size]
        self.novelty_archive = archive

    def _apply_novelty(self, population: list[Solution]):
        """Compute novelty scores for ``population`` and update the archive."""

        if not population:
            return population

        reference = list(population)
        reference.extend(self.novelty_archive)

        for individual in population:
            distances = [
                self.distance_metric(individual, other)
                for other in reference
                if other.id != individual.id
            ]

            if not distances:
                novelty_score = 0.0
            else:
                distances.sort()
                k = min(self.novelty_k, len(distances))
                novelty_score = float(np.mean(distances[:k]))

            self._restore_raw_fitness(individual)
            individual.add_metadata("novelty_score", novelty_score)
            individual.fitness = novelty_score
            individual.add_metadata("niched_fitness", novelty_score)

        self._update_novelty_archive(population)
        return population

    def apply_niching(self, population):
        """Apply the configured niching strategy to ``population``."""
        if self.niching == "map_elites":
            return self._apply_map_elites(population)

        if self.niching == "novelty":
            return self._apply_novelty(population)

        if self.niching not in {"sharing", "clearing"}:
            return population

        for ind in population:
            self._restore_raw_fitness(ind)
        if self.niching == "clearing" and (
            self.clearing_interval and self.generation % self.clearing_interval != 0
        ):
            return population

        self.adapt_niche_radius(population)

        if self.niching == "sharing":
            for i, ind in enumerate(population):
                niche_count = 1.0
                for j, other in enumerate(population):
                    if i == j:
                        continue
                    d = self.distance_metric(ind, other)
                    if d < self.niche_radius and self.niche_radius > 0:
                        niche_count += 1 - d / self.niche_radius
                if self.minimization:
                    ind.fitness *= niche_count
                else:
                    ind.fitness /= niche_count
        elif self.niching == "clearing":
            reverse = self.minimization == False
            population.sort(key=lambda x: x.fitness, reverse=reverse)
            niches = []
            for ind in population:
                if all(
                    self.distance_metric(ind, winner) >= self.niche_radius
                    for winner in niches
                ):
                    niches.append(ind)
                else:
                    ind.fitness = self.worst_value
        for ind in population:
            ind.add_metadata("niched_fitness", ind.fitness)
        return population

    # endregion

    # region Selection
    def selection(self, parents, offspring):
        """
        Select the new population based on the parents and the offspring and the current strategy.

        Args:
            parents (list): List of solutions.
            offspring (list): List of new solutions.

        Returns:
            list: List of new selected population.
        """
        if not self.multi_objective:
            reverse = self.minimization == False
            if self.niching == "novelty":
                reverse = True
            if self.niching == "map_elites":
                pool = parents + offspring if self.elitism else list(offspring)
                elites = self.apply_niching(pool)
                if len(elites) < self.n_parents:
                    remaining = [ind for ind in pool if ind not in elites]
                    remaining.sort(key=lambda x: x.fitness, reverse=reverse)
                    elites = elites + remaining[: self.n_parents - len(elites)]
                if len(elites) <= self.n_parents:
                    new_population = elites
                else:
                    new_population = random.sample(elites, self.n_parents)
            elif self.elitism:
                combined_population = parents + offspring
                combined_population = self.apply_niching(combined_population)
                combined_population.sort(key=lambda x: x.fitness, reverse=reverse)
                new_population = combined_population[: self.n_parents]
            else:
                offspring = self.apply_niching(list(offspring))
                offspring.sort(key=lambda x: x.fitness, reverse=reverse)
                new_population = offspring[: self.n_parents]

            return new_population
        else:
            pool: list[Solution] = offspring + parents if self.elitism else offspring
            fitness_vector = np.array([x.fitness.to_vector() for x in pool])
            from pymoo.operators.survival.rank_and_crowding.metrics import (
                calc_crowding_distance,
            )
            from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

            nds = NonDominatedSorting()
            sorted_pool = []
            # NonDominatedSorting minimises, so negate the objectives for
            # maximisation; reversed minimisation fronts are not the
            # maximisation fronts.
            sort_vector = fitness_vector if self.minimization else -fitness_vector
            fronts = nds.do(sort_vector, only_non_dominated_front=False)
            for front in fronts:
                if len(front) <= self.n_parents - len(sorted_pool):
                    sorted_pool += list(map(lambda x: pool[x], front))
                else:
                    final_front = list(map(lambda x: pool[x], front))
                    fitness_vector = np.array(
                        [x.fitness.to_vector() for x in final_front]
                    )
                    crowding_distance = list(
                        enumerate(calc_crowding_distance(fitness_vector))
                    )
                    crowding_distance = sorted(
                        crowding_distance, key=lambda x: x[1], reverse=True
                    )

                    sorted_front = [final_front[idx] for idx, _ in crowding_distance]
                    sorted_pool += sorted_front[: self.n_parents - len(sorted_pool)]
                    break
            return sorted_pool

    # endregion
    # region Operator management.
    def _operator_rewards(self, parents: list[Solution], offspring: Solution) -> float:
        if self.multi_objective:
            fitness = offspring.fitness.to_vector()
        else:
            fitness = [offspring.fitness]
        if any(not math.isfinite(x) for x in fitness):
            return -len(parents)

        score = 0

        for parent in parents:
            if is_multi_objective_fitness(parent.fitness):
                if not all([math.isfinite(fit) for fit in parent.fitness.to_vector()]):
                    score += 1
                    continue
            else:
                if not math.isfinite(parent.fitness):
                    score += 1
                    continue
            # +1 if the offspring is better, -1 if the parent is, and 0 if neither is
            # (equal, or mutually non-dominated for multi-objective fitness).
            if self.minimization:
                better = offspring.fitness < parent.fitness
                worse = parent.fitness < offspring.fitness
            else:
                better = offspring.fitness > parent.fitness
                worse = parent.fitness > offspring.fitness
            score += int(better) - int(worse)
        return score

    def update_weight(
        self, operator: Operator, parents: list[Solution], offspring: Solution
    ):
        if self.operator_weight_updater is None:
            return
        reward = self._operator_rewards(parents, offspring)
        weight = self.operator_weight_updater.update(operator.id, reward)
        operator.weight = weight

    def _update_operator_weights(self, offspring: list[Solution]):
        """Reward the operators that produced ``offspring`` (main process).

        Offspring are generated in worker processes, so the operator weights
        are updated here, after evaluation and before survivor selection.
        """
        if self.operator_weight_updater is None:
            return
        operators = {operator.id: operator for operator in self.operators}
        known = {ind.id: ind for ind in self.population}
        known.update({ind.id: ind for ind in self.run_history})
        for child in offspring:
            operator = operators.get(getattr(child, "operator_id", None))
            if operator is None:
                continue
            parents = [known[pid] for pid in child.parent_ids if pid in known]
            if not parents:
                continue
            try:
                self.update_weight(operator, parents, child)
            except Exception as e:  # never let bookkeeping stop a run
                self.logevent(f"Operator weight update failed: {e!r}")
        self._refresh_operator_weights()

    def _refresh_operator_weights(self):
        """Set every operator's weight to the updater's current score.

        ``update`` only returns the score of the operator it updated, but a
        discounted updater changes the scores of all operators, and an
        operator that was never tried must start at its exploration score
        (``inf`` for :class:`DiscountedUCBState`), not at its configured
        weight. Updaters without a ``score`` method are left as they are.
        """
        score = getattr(self.operator_weight_updater, "score", None)
        if not callable(score):
            return
        for operator in self.operators:
            try:
                operator.weight = score(operator.id)
            except Exception:  # e.g. an id the updater does not track
                pass

    # endregion

    # region Evolution
    def _operator_selection_weights(self) -> list[float]:
        """Sampling weights for the operators, valid for ``random.choices``.

        Weight updaters such as :class:`DiscountedUCBState` return ``inf``
        for operators that were never tried and may return negative scores;
        untried operators are tried first and negative scores are shifted.
        """
        weights = []
        for operator in self.operators:
            w = operator.weight
            if w is None or (isinstance(w, float) and math.isnan(w)):
                w = 1.0
            weights.append(float(w))
        if any(math.isinf(w) and w > 0 for w in weights):
            return [1.0 if (math.isinf(w) and w > 0) else 0.0 for w in weights]
        finite = [w if math.isfinite(w) else 0.0 for w in weights]
        lowest = min(finite)
        if lowest < 0:
            finite = [w - lowest for w in finite]
        if sum(finite) <= 0:
            return [1.0] * len(finite)
        return finite

    def evolve_solution(self, individual: Solution):
        weights = self._operator_selection_weights()
        operator = random.choices(self.operators, weights=weights, k=1)[0]
        return self._evolve_solution(individual, operator)

    def _evolve_solution(self, individual: Solution, operator: Operator):
        """
        Evolves a single solution by constructing a new prompt,
        querying the LLM, and evaluating the fitness.
        """
        individual_copy = individual.copy()
        if self.adaptive_prompt:
            individual_copy.task_prompt = self.optimize_task_prompt(individual_copy)

        new_prompt = ""
        parent_ids = []
        if operator.number_of_parents == 1:
            new_prompt = self.construct_prompt([individual_copy], operator)
            parent_ids = individual_copy.parent_ids
        else:
            parents = self._select_parents(
                count=(operator.number_of_parents or 2) - 1
            ) + [individual_copy]
            self.logevent(f"Parent count: {len(parents)}")
            # Record the original individual's id, not that of its fresh copy
            # (which is never logged), mirroring the single-parent branch.
            parent_ids = [parent.id for parent in parents[:-1]] + [individual.id]
            new_prompt = self.construct_prompt(parents, operator)

        evolved_individual = individual.empty_copy()
        try:
            evolved_individual = self.llm.sample_solution(
                new_prompt,
                parent_ids,
                HPO=self.HPO,
                base_code=individual.code,
                diff_mode=self.diff_mode,
            )
            evolved_individual, lint_report = self._static_check(
                evolved_individual, new_prompt, parent_ids
            )
            evolved_individual.generation = self.generation
            evolved_individual.task_prompt = individual_copy.task_prompt
            if lint_report:
                raise StaticCheckError(lint_report)

            # enhance the individual with AST features and feature guidance metadata (before logging).
            if self.feature_guided_mutation:
                try:
                    from .ast_features import extract_ast_features

                    ast_features = extract_ast_features(evolved_individual.code)
                    evolved_individual.add_metadata("ast_features", dict(ast_features))
                    evolved_individual.add_metadata(
                        "feature_guidance_action", self.feature_guidance.action
                    )
                    evolved_individual.add_metadata(
                        "feature_guidance_feature_name",
                        self.feature_guidance.feature_name,
                    )
                except Exception:
                    pass

            if not self.evaluate_population:
                evolved_individual = self.evaluate_fitness(evolved_individual)
        except Exception as e:
            evolved_individual.generation = self.generation
            evolved_individual.set_scores(
                self.worst_value, f"An exception occurred: {e.__repr__()}.", e
            )
            if hasattr(self.f, "log_individual"):
                self.f.log_individual(evolved_individual)
            self.logevent(f"An exception occured: {traceback.format_exc()}.")

        # self.progress_bar.update(1)
        evolved_individual.set_operator((operator, *parent_ids))
        return evolved_individual

    # endregion

    # region Parent Selection
    def _select_parents(self, count=None) -> list[Solution]:
        """
        Return list of parents (length = n_offspring) chosen according to
        self.parent_selection.
        """
        if count is None:
            count = self.n_offspring
        method = (self.parent_selection or "random").lower()
        if method == "random":
            # Sample indices rather than the Solution objects themselves: passing
            # the population to np.random.choice yields an object ndarray, and
            # `ndarray + list` then broadcasts `+` over Solutions (crossover).
            idx = np.random.choice(len(self.population), count, replace=True)
            return [self.population[i] for i in idx]
        elif method == "roulette":
            return self._roulette_wheel_selection(count)
        elif method == "tournament":
            return self._tournament_selection(count, self.tournament_size)
        else:
            raise ValueError(f"Unknown parent_selection: {self.parent_selection}")

    def _sorted_indices_by_fitness(self):
        """Return indices of population sorted by fitness (best first for maximizing)."""
        reverse = self.minimization == False  # maximize -> reverse True
        return sorted(
            range(len(self.population)),
            key=lambda i: self.population[i].fitness,
            reverse=reverse,
        )

    def _roulette_wheel_selection(self, k: int):
        """
        Rank-based roulette:
        - Convert ordering into weights (best gets largest weight).
        - Works robustly if raw fitness values are negative/inf.
        """
        n = len(self.population)
        if n == 0:
            return []
        sorted_idx = self._sorted_indices_by_fitness()
        # Assign rank weights: best -> n, worst -> 1
        weights = np.zeros(n, dtype=float)
        for pos, idx in enumerate(sorted_idx):
            weights[idx] = n - pos
        s = weights.sum()
        if s <= 0 or not np.isfinite(s):
            probs = np.ones(n) / n
        else:
            probs = weights / s
        chosen_indices = np.random.choice(range(n), size=k, replace=True, p=probs)
        return [self.population[i] for i in chosen_indices]

    def _tournament_selection(self, k: int, tournament_size: int = 3):
        """
        For each parent to choose, sample `tournament_size` candidates randomly
        and pick the best among them.
        """
        n = len(self.population)
        if n == 0:
            return []
        ts = max(1, min(tournament_size, n))
        selected = []
        for _ in range(k):
            if n >= ts:
                cand_idx = random.sample(range(n), ts)
            else:
                cand_idx = list(np.random.choice(range(n), size=ts, replace=True))
            if self.minimization:
                best_i = min(cand_idx, key=lambda i: self.population[i].fitness)
            else:
                best_i = max(cand_idx, key=lambda i: self.population[i].fitness)
            selected.append(self.population[best_i])
        return selected

    # endregion

    # region Run
    def run(self, archive_path=None):
        """
        Main loop to evolve the solutions until the evolutionary budget is exhausted.
        The method iteratively refines solutions through interaction with the language model,
        evaluates their fitness, and updates the best solution found.

        Args:
            archive_path: Runs the algorithm with a given known population, and performs
        Returns:
            tuple: A tuple containing the best scolution and its fitness at the end of the evolutionary process.
        """
        if archive_path != None:
            self.logevent(f"Loading population from {archive_path}/log.jsonl...")
            self.get_population_from(archive_path)
        else:
            # self.progress_bar = tqdm(total=self.budget)
            if not self.warm_started:
                self.logevent("No archive path provided, standard initialisation.")
                self.logevent("Initializing first population")
                self.initialize()  # Initialize a population
            # self.progress_bar.update(self.n_parents)
            else:
                if len(self.population) < self.n_parents:
                    self.logevent(
                        "Insufficient population size, re-initialising parent population."
                    )
                    self.initialize()
        if self.log:
            self.logger.log_population(self.population)

        log_message = ""
        if not isinstance(self.best_so_far, ParetoArchive):
            log_message = (
                f"Started evolutionary loop, best so far: {self.best_so_far.fitness}"
            )
        else:
            fitness_vector = "\n".join(
                [str(individual.fitness) for individual in self.best_so_far.get_best()]
            )
            log_message = (
                "Started evolutionary loop, best so far: " + fitness_vector + "."
            )

        self.logevent(log_message)
        _show_blade_hint(self.f)
        if self.feature_guided_mutation:
            self._update_feature_guidance()
        while len(self.run_history) < self.budget:
            # pick a new offspring population; the last generation is
            # trimmed so that no more than ``budget`` candidates are evaluated
            remaining = self.budget - len(self.run_history)
            new_offspring_population = self._select_parents(
                count=min(self.n_offspring, remaining)
            )

            new_population = self._run_parallel(
                [
                    delayed(self.evolve_solution)(individual)
                    for individual in new_offspring_population
                ]
            )
            if self.evaluate_population:
                new_population = self._evaluate_population_checked(new_population)
            # Non-finite single-objective fitness and missing multi-objective
            # fitness are replaced by the worst value here.
            new_population = self._ensure_fitness_evaluates(new_population)
            new_population += self._timed_out_individuals(
                len(new_offspring_population) - len(new_population)
            )
            self._update_operator_weights(new_population)
            for p in new_population:
                self.run_history.append(p)

            self.generation += 1

            if self.log:
                self.logger.log_population(new_population)

            # Update population and the best solution
            self.population = self.selection(self.population, new_population)
            self.update_best()
            log_message = ""
            if not isinstance(self.best_so_far, ParetoArchive):
                log_message = f"Generation {self.generation}, best so far: {self.best_so_far.fitness}"
            else:
                fitness_vector = "\n".join(
                    [
                        str(individual.fitness)
                        for individual in self.best_so_far.get_best()
                    ]
                )
                log_message = (
                    f"Generation {self.generation}, best so far: {fitness_vector}."
                )
            if self.static_checker is not None:
                log_message += (
                    " Static-check repair queries so far: "
                    f"{self._static_check_repair_total()}."
                )
            self.logevent(log_message)

            if self.feature_guided_mutation:
                self._update_feature_guidance()

            ## Archive progress.
            self.pickle_archive()
        if self.multi_objective:
            return self.best_so_far.get_best()
        return self.best_so_far


# endregion
