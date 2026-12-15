from unittest.mock import MagicMock

import numpy as np
import pytest

from llamea import LLaMEA, Ollama_LLM
from llamea.static_check import (
    basic_check,
    resolve_static_check,
    ruff_check,
)

GOOD = "# Description: Good\n# Code:\n```python\nclass Good:\n    pass\n```"
SYNTAX_ERROR = (
    "# Description: Broken\n# Code:\n```python\nclass Broken:\n    def f(:\n```"
)
UNDEFINED_NAME = (
    "# Description: Undefined\n# Code:\n```python\n"
    "class Undefined:\n    def __call__(self):\n        return missing_name\n```"
)


def make_optimizer(f, **kwargs):
    defaults = dict(
        n_parents=1,
        n_offspring=1,
        llm=Ollama_LLM("model"),
        budget=2,
        log=False,
        max_workers=1,
        parallel_backend="threading",
    )
    defaults.update(kwargs)
    return LLaMEA(f, **defaults)


def evaluate(ind, logger=None):
    ind.set_scores(1.0, "ok")
    return ind


# region checkers
def test_basic_check_reports_syntax_error_only():
    assert basic_check("x = 1\n") is None
    report = basic_check("def f(:\n    pass\n")
    assert report.startswith("SyntaxError: line 1")
    # an undefined name compiles fine
    assert basic_check("y = missing_name\n") is None


def test_ruff_check_reports_fatal_pyflakes_rules():
    assert ruff_check("import os\n") is None  # unused import is not fatal
    report = ruff_check("def f():\n    return missing_name\n")
    assert "F821" in report and "missing_name" in report
    assert ruff_check("def f(:\n").startswith("SyntaxError")


def test_resolve_static_check():
    def custom(code):
        return None

    assert resolve_static_check(None) is None
    assert resolve_static_check("basic") is basic_check
    assert resolve_static_check("ruff") is ruff_check
    assert resolve_static_check(custom) is custom
    with pytest.raises(ValueError):
        resolve_static_check("pylint")


def test_invalid_repairs_rejected():
    with pytest.raises(ValueError):
        make_optimizer(evaluate, static_check="basic", static_check_repairs=-1)


# endregion


# region hooks
def test_disabled_by_default_evaluates_broken_code():
    f = MagicMock(side_effect=evaluate)
    optimizer = make_optimizer(f)
    optimizer.llm.query = MagicMock(return_value=SYNTAX_ERROR)
    ind = optimizer.initialize_single()
    assert f.call_count == 1
    assert optimizer.llm.query.call_count == 1
    assert "static_check" not in ind.metadata


def test_initialize_single_repairs_then_evaluates():
    f = MagicMock(side_effect=evaluate)
    optimizer = make_optimizer(f, static_check="basic")
    optimizer.llm.query = MagicMock(side_effect=[SYNTAX_ERROR, GOOD])
    ind = optimizer.initialize_single()

    assert ind.name == "Good"
    assert ind.fitness == 1.0
    assert f.call_count == 1
    assert ind.metadata["static_check"] == {"repairs": 1, "failures": 1, "passed": True}
    # the repair continues the session with the code and the error report
    repair_session = optimizer.llm.query.call_args_list[1].args[0]
    assert repair_session[-2]["role"] == "assistant"
    assert "def f(:" in repair_session[-2]["content"]
    assert "SyntaxError" in repair_session[-1]["content"]


def test_initialize_single_gives_up_after_repairs():
    f = MagicMock(side_effect=evaluate)
    optimizer = make_optimizer(f, static_check="ruff", static_check_repairs=2)
    optimizer.llm.query = MagicMock(return_value=UNDEFINED_NAME)
    ind = optimizer.initialize_single()

    assert f.call_count == 0  # never evaluated
    assert optimizer.llm.query.call_count == 3  # first answer + 2 repairs
    assert ind.fitness == -np.inf
    assert "F821" in ind.error
    assert ind.metadata["static_check"] == {
        "repairs": 2,
        "failures": 3,
        "passed": False,
    }


def test_passing_code_needs_no_repair():
    f = MagicMock(side_effect=evaluate)
    optimizer = make_optimizer(f, static_check="ruff")
    optimizer.llm.query = MagicMock(return_value=GOOD)
    ind = optimizer.initialize_single()
    assert optimizer.llm.query.call_count == 1
    assert ind.fitness == 1.0
    assert ind.metadata["static_check"] == {"repairs": 0, "failures": 0, "passed": True}


def test_evolve_solution_repairs_with_custom_checker():
    def no_bad(code):
        return "uses Bad" if "Bad" in code else None

    bad = GOOD.replace("Good", "Bad")
    f = MagicMock(side_effect=evaluate)
    optimizer = make_optimizer(f, static_check=no_bad, minimization=True)
    optimizer.llm.query = MagicMock(side_effect=[GOOD, bad, GOOD])
    parent = optimizer.initialize_single()

    child = optimizer.evolve_solution(parent)
    assert child.name == "Good"
    assert child.fitness == 1.0
    assert child.metadata["static_check"] == {
        "repairs": 1,
        "failures": 1,
        "passed": True,
    }
    assert "uses Bad" in optimizer.llm.query.call_args_list[2].args[0][-1]["content"]


def test_evolve_solution_without_repairs_skips_evaluation():
    f = MagicMock(side_effect=evaluate)
    optimizer = make_optimizer(
        f, static_check="basic", static_check_repairs=0, minimization=True
    )
    optimizer.llm.query = MagicMock(side_effect=[GOOD, SYNTAX_ERROR])
    parent = optimizer.initialize_single()

    child = optimizer.evolve_solution(parent)
    assert f.call_count == 1  # only the parent
    assert optimizer.llm.query.call_count == 2
    assert child.fitness == np.inf
    assert "SyntaxError" in child.error
    assert child.metadata["static_check"] == {
        "repairs": 0,
        "failures": 1,
        "passed": False,
    }


def test_failed_repair_query_keeps_latest_candidate():
    f = MagicMock(side_effect=evaluate)
    optimizer = make_optimizer(f, static_check="basic", static_check_repairs=2)
    optimizer.llm.query = MagicMock(side_effect=[SYNTAX_ERROR, "No code here."])
    ind = optimizer.initialize_single()

    assert f.call_count == 0
    assert "def f(:" in ind.code
    assert ind.fitness == -np.inf
    assert "SyntaxError" in ind.error and "repair 1 failed" in ind.error
    assert ind.metadata["static_check"] == {
        "repairs": 1,
        "failures": 1,
        "passed": False,
    }


def test_failing_checker_skips_the_check():
    def crashing(code):
        raise RuntimeError("checker crashed")

    f = MagicMock(side_effect=evaluate)
    optimizer = make_optimizer(f, static_check=crashing)
    optimizer.llm.query = MagicMock(return_value=GOOD)
    ind = optimizer.initialize_single()

    assert f.call_count == 1
    assert ind.fitness == 1.0
    assert ind.metadata["static_check"]["passed"] is True


def test_evaluate_population_skips_rejected_candidates():
    seen = []

    def evaluate_pop(offspring, parents, logger):
        for o in offspring:
            seen.append(o.code)
            o.set_scores(1.0, "ok")
        return offspring, parents

    optimizer = make_optimizer(
        evaluate_pop,
        n_parents=2,
        static_check="basic",
        static_check_repairs=0,
        evaluate_population=True,
    )
    optimizer.llm.query = MagicMock(side_effect=[GOOD, SYNTAX_ERROR])
    optimizer.initialize()

    assert len(seen) == 1 and "class Good" in seen[0]
    fitnesses = sorted(p.fitness for p in optimizer.population)
    assert fitnesses == [-np.inf, 1.0]
    rejected = [p for p in optimizer.population if p.fitness == -np.inf][0]
    assert "SyntaxError" in rejected.error


def test_evaluate_population_all_rejected_skips_evaluator():
    evaluate_pop = MagicMock()
    optimizer = make_optimizer(
        evaluate_pop,
        static_check="basic",
        static_check_repairs=0,
        evaluate_population=True,
    )
    optimizer.llm.query = MagicMock(return_value=SYNTAX_ERROR)
    optimizer.initialize()

    evaluate_pop.assert_not_called()
    assert optimizer.population[0].fitness == -np.inf


def test_diff_mode_repair_asks_for_full_code():
    def no_bad(code):
        return "uses Bad" if "Bad" in code else None

    bad = GOOD.replace("Good", "Bad")
    f = MagicMock(side_effect=evaluate)
    optimizer = make_optimizer(
        f, static_check=no_bad, minimization=True, diff_mode=True
    )
    optimizer.llm.query = MagicMock(side_effect=[GOOD, bad, GOOD])
    parent = optimizer.initialize_single()

    child = optimizer.evolve_solution(parent)
    assert child.name == "Good"
    assert child.fitness == 1.0
    repair_request = optimizer.llm.query.call_args_list[2].args[0][-1]["content"]
    assert "SEARCH/REPLACE" in repair_request


def test_repair_total_counts_run_history():
    optimizer = make_optimizer(evaluate, static_check="basic")
    optimizer.llm.query = MagicMock(side_effect=[SYNTAX_ERROR, GOOD])
    optimizer.run_history.append(optimizer.initialize_single())
    assert optimizer._static_check_repair_total() == 1


# endregion
