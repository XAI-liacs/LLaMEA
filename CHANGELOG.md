# Changelog

## 1.8.0 (2026-12-28)

### Changed
- **Three default mutation operators**: without `operators`, `LLaMEA` now
  picks between *refine* (the previous single default), *new* (generate a
  different algorithm) and *simplify*, with equal probability. This also
  applies to `LLaMEA_MO` and `LLaMEA_GUIDE`; `LLaMEA_HPO` and `LLaMEA_BO` keep
  their own operators, and `adaptive_mutation=True` keeps only *refine*. To
  restore the old behaviour, pass
  `operators=["Refine the strategy of the selected solution to improve it."]`.
- **`LLaMEA_SAGE` is renamed to `LLaMEA_GUIDE`** (short name `"guide"`). The
  old names `LLaMEA_SAGE` and `get_variant("sage")` still work. `VARIANTS`
  only lists `"guide"`.

## 1.7.1 (2026-12-15)

### Fixed
- **`static_check="ruff"` on Windows**: the code was passed to ruff in the
  locale's encoding (cp1252 on Windows), so code with characters outside it,
  such as `⊂`, raised `UnicodeEncodeError` and the check was skipped. The
  code now goes to ruff as UTF-8. Found in BLADE's Windows CI.
- **`ExperimentLogger` on Windows**: `log_code` and `log_configspace` wrote
  generated code in the locale's encoding, which failed for the same
  characters; they now write UTF-8.

## 1.7.0 (2026-12-15)

### Added
- **Optional static check with LLM repair** (#171, #172, #174; thanks to
  @Aureusa). `LLaMEA(static_check=...)` checks each candidate's code before
  it is evaluated: `"basic"` compiles it, `"ruff"` also runs ruff's fatal
  pyflakes rules (undefined names and similar; needs the new `lint` extra,
  `pip install "llamea[lint]"`), and a callable `checker(code) -> str | None`
  plugs in your own check. A candidate that fails is sent back to the LLM
  with the error report, up to `static_check_repairs` times (default 2). One
  that still fails is not evaluated: it gets the worst fitness and the report
  as its error, also with `evaluate_population=True`. The default
  `static_check=None` changes nothing.
  - Each checked candidate records
    `metadata["static_check"] = {"repairs", "failures", "passed"}`; repair
    queries do not count against `budget`, and their running total is logged
    every generation.
  - An error raised by the checker itself (e.g. ruff crashing) is logged and
    the check is skipped, so the candidate is not penalised.
  - `StaticCheckError` is exported from `llamea`.

## 1.6.1 (2026-11-28)

### Fixed
- **Multi-objective mode accepts an evaluator's own fitness class** (#169).
  It only accepted `llamea.Fitness` and replaced any other fitness, such as
  BLADE's `iohblade.fitness.Fitness`, by the worst value on every objective,
  so `LLaMEA_MO` and `multi_objective=True` produced nothing inside BLADE.
  Any object with `keys()`, `to_vector()` and `to_dict()` now counts
  (`llamea.multi_objective_fitness.is_multi_objective_fitness`). LLaMEA
  learns the evaluator's class and creates its worst-value placeholders
  (failed generations) in that class, converting earlier ones, so all
  fitness values in a run compare with each other. `llamea.Fitness`
  comparisons also accept such objects.

## 1.6.0 (2026-11-27)

### Added
- **Ready-made variants** in `llamea.variants`, exported from `llamea`:
  `LLaMEA_HPO` (in-the-loop HPO, (5+5)), `LLaMEA_BO` (Bayesian optimisation
  algorithms; (4+16), crossover 0.6, budget 100 and a BO task prompt, as in
  the LLaMEA-BO paper), `LLaMEA_MO` (multi-objective, `objectives=[...]`)
  and `LLaMEA_SAGE` (feature-guided mutation). They only change defaults;
  every `LLaMEA` argument still overrides them. `get_variant(name)` and
  `VARIANTS` look them up by name.
- A one-time hint pointing to [BLADE](https://github.com/XAI-liacs/BLADE)
  for benchmarking when LLaMEA runs on its own (not inside BLADE). Set
  `LLAMEA_NO_BLADE_HINT=1` to hide it.
- `OpenAI_LLM(base_url=...)` for OpenAI-compatible endpoints (vLLM,
  OpenRouter, ...); `temperature=None` omits the temperature, for reasoning
  models that only accept the default.
- `DeepSeek_LLM` is exported from `llamea`.
- `LLM.extract_algorithm_name()`.

### Changed
- **New default models** (#165). Three of the old defaults no longer work:
  `gpt-4-turbo` was shut down on 2026-10-23, `gemini-2.0-flash` on
  2026-06-01, and DeepSeek discontinued `deepseek-chat` on 2026-07-24.

  | Class | Old default | New default |
  |---|---|---|
  | `OpenAI_LLM` | `gpt-4-turbo` | `gpt-6.2-sol` |
  | `Gemini_LLM` | `gemini-2.0-flash` | `gemini-3.8-flash` |
  | `DeepSeek_LLM` | `deepseek-chat` | `deepseek-flash` |
  | `Ollama_LLM` | `llama3.2` | `qwen2.5-coder:7b` |

  The defaults are module constants in `llamea.llm` (`DEFAULT_OPENAI_MODEL`,
  ...). The examples, notebooks and documentation use the new models; the
  MA-BBOB and mini-Bragg benchmarks note that their papers used
  `gemini-2.0-flash`.
- **`OpenAI_LLM` no longer sends a temperature by default** (was 0.8).
  OpenAI recommends omitting it for its current models, some of which
  reject other values. Pass `temperature=0.8` to keep the old behaviour with
  a model that accepts it. `DeepSeek_LLM` keeps 0.8.

### Fixed
- **`operator_weight_updater` had no effect**: the argument was ignored and
  `update_weight` was never called. Updaters (e.g. `DiscountedUCBState`)
  now receive a reward per offspring after every generation, and every
  operator's weight follows the updater's current score (so with
  `DiscountedUCBState` untried operators are tried first). Without an
  updater the configured weights stay fixed, as before. Sampling copes with
  UCB's infinite (untried) and negative scores.
- **`budget` is now a hard cap** on the number of evaluated candidates: the
  initial population and the last generation are trimmed to what is left
  (e.g. (5+5) with `budget=8` evaluated 10 candidates).
- **`adaptive_mutation=True` had no effect**: the mutation-rate prompt was
  built but never sent.
- **Evaluation timeouts crashed the run**: joblib raises a timeout while the
  results are consumed, outside the `try`. Finished results are now kept,
  and lost jobs are recorded as failed candidates (`TimeoutError`) that count
  towards the budget.
- Multi-objective runs crashed on `math.isnan(Fitness)` in the main loop.
- **Fitness sharing and clearing compounded** on parents that survived
  several generations (their fitness was divided again every generation).
  Niching now starts from the raw fitness (`metadata["raw_fitness"]`), and
  `best_so_far` is chosen and reported on the raw fitness.
- The log directory name kept `:` from model names such as `qwen2.5:14b`.
- The role prompt was glued to the task prompt without a separator.
- Algorithm names: `def` inside words (`# Undefined ...`) or a helper
  function before the class gave the wrong name; code without a class or
  function raised `IndexError` instead of `NoCodeException`.
- Code extraction returned prose when the reply had a ` ```bash ` (or
  ` ```py `) block before the code. Custom `desc_pattern`, `cs_pattern` and
  `name_pattern` were ignored, and an empty `# Description:` captured the
  next line.
- Pickling a `Solution` (joblib workers, deepcopy, warm start) turned its
  `ConfigurationSpace` into a dict, breaking HPO with the default `loky`
  backend. Old pickles are converted back.
- `OpenAI_LLM` retried permanent errors (wrong key, unknown model, bad
  parameter) for 150 s, crashed on a non-integer `Retry-After`, and returned
  `None` for refusals; `Gemini_LLM` likewise retried permanent errors and
  returned `None` for blocked replies.
- Diff mode: a repeated SEARCH text was dropped instead of applied to the
  next occurrence; only the first fenced block was used; a reply whose SEARCH
  blocks matched nothing silently re-evaluated the unchanged parent (now an
  error the LLM sees); a reply with complete code instead of SEARCH/REPLACE
  blocks was ignored, which also re-evaluated the parent (the code is now
  used).
- Error messages pointed to a line inside numpy/scipy instead of the
  candidate code.
- `prepare_namespace`: `import numpy.linalg` bound `numpy` to the
  submodule; relative and star imports crashed; version specifiers other
  than `>` were not stripped; `typing`, `functools`, `dataclasses`, `abc`,
  `bisect`, `enum`, `numbers` and `time` are now allowed.
- `ExperimentLogger.log_solution` crashed for multi-objective fitness and
  numpy output (including numpy values inside a `Fitness`).
- `feature_guided_mutation` with `multi_objective=True` now fails at
  construction instead of crashing the run.
- `llamea-lite` could not be imported: `pymoo`, `lizard` and `networkx` are
  now imported only by the features that need them.
- `examples/black-box-opt-with-HPO.py` and the MA-BBOB and mini-Bragg
  benchmarks passed `mutation_prompts=`, which raised a `TypeError`; they
  use `operators=`.
- `Solution(parent_ids=...)` no longer shares one default list;
  `Solution.copy()` deep-copies metadata; `empty_copy()` keeps the task
  prompt; `Fitness.to_dict()` returns a copy; `Operator == other` returns
  `NotImplemented` for non-operators; `MLX_LM_LLM` adds the generation prompt
  by default.

### Documentation
- README and documentation redesigned in the BLADE visual family (banner,
  badges, Furo theme with LLaMEA's teal accent, cards, captioned navigation).
- New pages: variants, LLM back-ends, benchmarking with BLADE, examples,
  publications (with awards and reproducibility records) and changelog.
- Quick start corrected (it used `best_solution.solution` and non-existent
  script names).

## 1.5.1 (2026-11-26)

### Changed
- **XGBoost is now an optional extra.** It is only used by
  `feature_guided_mutation` (off by default), but with its NVIDIA NCCL
  dependency it made up ~290 MB of the ~660 MB `llamea` install on Linux.
  Install it with `pip install "llamea[feature-guidance]"`. Enabling
  `feature_guided_mutation` without it now raises an `ImportError` with that
  command, instead of silently giving no guidance.

## 1.5.0 (2026-11-25)

### Changed
- **Dependency ranges widened to the current major versions**:
  `openai` <4 (locks 3.59.0), `google-genai` <4 (3.6.1), `xgboost` <4 (3.4.1;
  3.2.0 on Python 3.11). Dev: `isort` <10, `pytest-cov` <8, `ipykernel` <8,
  `ioh` <0.5. Docs: `sphinx` >=7.4.7,<10 (9.2.0; 9.0.4 on Python 3.11),
  `myst-parser` <6, `furo` and `sphinx-autobuild` uncapped,
  `sphinxext-opengraph` <0.14. Examples: `pandas` <4. LLM extras:
  `transformers` <6. Lower bounds are unchanged, so existing installs keep
  resolving.
- Lockfile refreshed with `uv lock --upgrade` (e.g. `anthropic` 2.14.0,
  `torch` 2.15.0, `transformers` 5.24.1, `pandas` 3.1.1). `fonttools` is held
  at 4.68.0 because 4.69.0 ships only cp311 wheels.
- `Gemini_LLM` now pins the Gemini `v1beta` API. google-genai 3 switched its
  default to `v1`, which lacks some models (e.g. the `*-latest` aliases);
  set `GOOGLE_GENAI_API_VERSION` to choose another version.
- `OpenAI_LLM` also silences the `httpx2` logger, the HTTP client of openai 3.
- **`iohinspector` 0.0.3 → 0.3.0** (`examples` group, now `>=0.3.0,<0.4`).
  0.0.3 no longer worked with current polars (`plot_ecdf` crashed). The MA-BBOB
  `GettingStarted.ipynb` now uses `iohinspector.plots.plot_ecdf(f_min=,
  f_max=)` (was `plot.plot_ecdf(y_min=, y_max=)`) and `get_aocc(by=...)`
  (was `group_cols=`). AOCC values shift by at most 2e-3 because 0.3.0
  integrates from evaluation 1, which matches LLaMEA's own `correct_aoc` more
  closely; rankings are unchanged. ECDF plots now honour `f_max=100` (0.0.3
  silently used 1e8).

- **`pymoosh` 3.2 → 4.0.1** (`examples` group, now `>=4.0.1,<5`). 3.2's
  `photo()` calls `np.trapz`, which numpy 2.4 removed, so the photovoltaic
  benchmark crashed on the locked numpy. The photonic benchmarks now import
  `coefficient_I` from `PyMoosh.alt_methods` (it returns `r, t, R, T`) and
  `photo` from `PyMoosh.photo`; `sophisticated_antireflection_design` aliases
  `np.trapz` to `np.trapezoid` because PyMoosh 4.0.1 still calls it. On 200
  fixed designs per problem, Bragg, mini-Bragg and photovoltaic costs match
  3.2 to 2e-15 (relative) and ellipsometry to 4e-8 (PyMoosh 4 refined its
  Gold model); rankings are identical.
- **`modcma`** is now `>=1.2.0,<2` and only installed on Python < 3.13. 1.2.0
  is the latest release; it has no cp313 wheel and its sdist cannot build,
  which made the `examples` group uninstallable on Python 3.13.

- **`nevergrad`** added to the `examples` group (`>=1.0.12,<2`); the
  mini-Bragg benchmark imports it. The unused `from nevergrad import
  benchmark` in `run_minibrag.py` was removed, because it needs nevergrad's
  heavy `benchmark` extra (OpenCV, TensorFlow, ...).
- **`pyGDM2`** (plasmonic photonics problem) is deliberately not in the
  `examples` group: it requires `numpy<=2.3`, which would hold back numpy for
  the whole lockfile. `photonics_benchmark.py` now imports the plasmonic
  problem lazily, so the other photonic problems load without pyGDM2; using it
  without pyGDM2 raises an `ImportError` explaining how to install it. The
  installation docs now describe it as an optional, separately installed
  dependency (`uv pip install pyGDM2`).

### Fixes
- **`Gemini_LLM.query` failed on multi-turn conversations.** Earlier messages
  were sent as plain-string parts, which google-genai rejects (1.x and 3.x),
  and the `assistant` role was not mapped to Gemini's `model`. History is now
  built as `{"role": "user"|"model", "parts": [{"text": ...}]}`, and `system`
  messages become the `system_instruction`. LLaMEA's own loop sends
  single-message sessions and was unaffected.
- The `apply_code_delta` docstring is now valid reStructuredText, so it no
  longer produces Sphinx errors.

## 1.4.3 (2026-11-22)

### Changed
- **Minimum Python is now 3.11.5** (was 3.11). `soupsieve` releases that fix
  its open advisories require 3.11.5, so the lockfile previously kept a
  vulnerable 2.x for Python 3.11.0–3.11.4.

### Security
- **Dependency upgrades for known vulnerabilities** in the lockfile:
  `black` 26.10.1, `filelock` 4.3.0, `jupyter-server` 2.21.1, `msgpack` 1.2.4,
  `nbconvert` 7.17.2, `opentelemetry-api` 1.45.2, `pyasn1` 0.6.5,
  `setuptools` 84.2.1, `soupsieve` 4.1.3, `tornado` 6.6.1.
- The `examples` group pinned `scikit-learn==1.3.0` (GHSA-jw8x-6495-233v); it
  now requires `scikit-learn>=1.5.0,<2` and locks 1.9.1.
- `polars` 1.44.0 was yanked upstream; locked 1.44.2 instead.
- `certifi` 2026.10.19, `jupyterlab` 4.6.4, `pillow` 13.0.0 (#153).

### Fixes
- **Crossover operators crashed with `parent_selection="random"`** (the
  default). `LLaMEA._select_parents` returned a NumPy object array for random
  selection, so `_select_parents(...) + [individual]` in `_evolve_solution`
  made NumPy add `Solution` objects element-wise (`TypeError: unsupported
  operand type(s) for +: 'Solution' and 'Solution'`). It now returns a plain
  `list`, like roulette and tournament selection, with the same sampling with
  replacement. Downstream workarounds that require `parent_selection:
  tournament` for crossover are no longer needed.
- **Crossover offspring recorded a non-existent parent id.** The selected
  individual's id was taken from its internal copy, which gets a fresh id and
  is never logged, so lineage in `parent_ids` (and `operator`) pointed nowhere.
  Crossover offspring now record the original individual's id, as mutation
  offspring already did.
- **Multi-objective selection was wrong when maximising** (#157, fixes #156).
  The minimisation fronts from `NonDominatedSorting` were reversed, which does
  not give the maximisation fronts, so a dominated solution could survive over
  a dominating one. Objectives are now negated instead, as `ParetoArchive`
  does. The new population also has `n_parents` members again, not
  `n_offspring`.
- **Multi-objective operator rewards** (#159, fixes #158). An offspring that
  neither dominates nor is dominated by its parent scored -1 when minimising
  and +1 when maximising; it now scores 0. Scalar fitness is unchanged.

## 1.4.2 (2026-10-23)

### Changed
- **`anthropic` upgraded to 2.x** (#154). LLaMEA now requires
  `anthropic>=2.1.0,<3`, which uses Claude API version `2026-10-21` and is built
  on `httpx2`.
- **`Anthropic_LLM` no longer sends `temperature`** (#154). API version
  `2026-10-21` rejects sampling parameters on every model. The argument is kept
  (default `None`) so existing code still runs; passing a value raises a
  `DeprecationWarning` and is ignored.

### Added
- `Anthropic_LLM(effort=...)` sets `output_config.effort` (`"low"` to `"max"`)
  (#154).
- `Anthropic_LLM(fallbacks=...)` enables server-side refusal fallbacks, e.g.
  `"default"`, so a refused request is retried on a fallback model (#154).

### Fixes
- A refused Claude response (`stop_reason == "refusal"`) now returns an empty
  string instead of partial text (#154).
- `Anthropic_LLM` instances pickled with 1.4.1 or earlier load correctly (#154).

## 1.4.1 (2026-10-22)

Bug-fix release.

### Fixes
- **Operator prompts were swapped with their names** (#151). `LLaMEA` built the
  default operator, and operators given as plain strings, with positional
  arguments in the wrong order, so the LLM received the literal word
  `"mutation"` instead of the mutation prompt. Operators are now built with
  keyword arguments.
- **A single operator is accepted** (#151). Passing one `str` or `Operator` as
  `operators` no longer splits a string into one operator per character.
- **`Solution.operator_id` is kept** (#151). It is now set in `__init__`,
  included in `to_dict()` and `copy()`, and survives pickling (older pickles
  default it).
- **Crossover example and docs** (#151). `examples/crossover.py` and
  `docs/crossover.rst` used the wrong `Operator` argument order, class name and
  had a syntax error.

### Added
- `Anthropic_LLM` wrapper for Claude models (#149).

### Dependencies
- `werkzeug` 3.1.8 → 3.1.9 (#150).
