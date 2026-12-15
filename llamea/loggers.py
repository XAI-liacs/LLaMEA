import math
import os
import warnings
from datetime import datetime
from typing import Any

import jsonlines
import numpy as np

from llamea.multi_objective_fitness import Fitness, is_multi_objective_fitness
from llamea.solution import Solution

try:
    from ConfigSpace.read_and_write import json as cs_json
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    cs_json = None


def convert_to_serializable(data):
    if isinstance(data, dict):
        return {key: convert_to_serializable(value) for key, value in data.items()}
    elif isinstance(data, (list, tuple)):
        return [convert_to_serializable(item) for item in data]
    elif isinstance(data, np.integer):
        return int(data)
    elif isinstance(data, np.bool_):
        return bool(data)
    elif isinstance(data, np.floating):
        return float(data)
    if isinstance(data, np.ndarray):
        return data.tolist()
    if is_multi_objective_fitness(data):
        return convert_to_serializable(dict(data.to_dict()))
    else:
        return data


class ExperimentLogger:
    def __init__(self, name=""):
        """
        Initializes an instance of the ExperimentLogger.
        Sets up a new logging directory named with the current date and time.

        Args:
            name (str): The name of the experiment.
        """
        self.working_date = datetime.today().strftime("%m-%d_%H%M%S")
        self.dirname = self.create_log_dir(name)
        self.attempt = 0

    def __getstate__(self):
        return self.__dict__

    def __setstate__(self, state):
        self.__dict__.update(state)

    def create_log_dir(self, name=""):
        """
        Creates a new directory for logging experiments based on the current date and time.
        Also creates subdirectories for IOH experimenter data and code files.

        Returns:
            str: The name of the created directory.
        """
        today = self.working_date
        dirname = f"exp-{today}-{name}"
        if dirname not in os.listdir(os.getcwd()):
            os.mkdir(dirname)
            os.mkdir(f"{dirname}/configspace")
            os.mkdir(f"{dirname}/code")
        return dirname

    def log_conversation(self, role, content):
        """
        Logs the given conversation content into a conversation log file.

        Args:
            role (str): Who (the llm or user) said the content.
            content (str): The conversation content to be logged.
        """
        conversation_object = {
            "role": role,
            "time": f"{datetime.now()}",
            "content": content,
        }
        with jsonlines.open(f"{self.dirname}/conversationlog.jsonl", "a") as file:
            file.write(conversation_object)

    def set_attempt(self, attempt):
        self.attempt = attempt

    def log_population(self, population):
        for p in population:
            self.log_code(self.attempt, p.name, p.code)
            if p.configspace != None:
                self.log_configspace(self.attempt, p.name, p.configspace)
            self.log_individual(p)
            self.attempt += 1

    def log_individual(self, individual):
        """
        Logs the given individual in a general logfile.

        Args:
            individual (Individual): potential solution to be logged.
        """
        ind_dict = individual.to_dict()
        with jsonlines.open(f"{self.dirname}/log.jsonl", "a") as file:
            file.write(convert_to_serializable(ind_dict))

    def log_code(self, attempt, algorithm_name, code):
        """
        Logs the provided code into a file, uniquely named based on the attempt number and algorithm name.

        Args:
            attempt (int): The attempt number of the code execution.
            algorithm_name (str): The name of the algorithm used.
            code (str): The source code to be logged.
        """
        with open(
            f"{self.dirname}/code/try-{attempt}-{algorithm_name}.py",
            "w",
            encoding="utf-8",
        ) as file:
            file.write(code)
        self.attempt = attempt

    def log_configspace(self, attempt, algorithm_name, config_space):
        """
        Logs the provided configuration space (str) into a file, uniquely named based on the attempt number and algorithm name.

        Args:
            attempt (int): The attempt number of the code execution.
            algorithm_name (str): The name of the algorithm used.
            config_space (ConfigSpace): The Config space to be logged.
        """
        if cs_json is None:  # pragma: no cover - optional dependency
            warnings.warn(
                "ConfigSpace is not installed; skipping config space logging.",
                stacklevel=2,
            )
            return
        with open(
            f"{self.dirname}/configspace/try-{attempt}-{algorithm_name}.py",
            "w",
            encoding="utf-8",
        ) as file:
            if config_space is not None:
                file.write(cs_json.write(config_space))
            else:
                file.write("Failed to extract config space")
        self.attempt = attempt

    def log_import_fails(self, import_fails: list[str]):
        """Logs import failures of LLM-generated code.

        These happen when the code imports libraries that are unavailable or
        not allowed.

        Args:
            import_fails (list[str]): The libraries the code tried to import.
        """

        with jsonlines.open(
            os.path.join(self.dirname, "import_failures.jsonl"), "a"
        ) as writer:
            writer.write({"import_misses": import_fails})

    def log_solution(self, solution: Solution, sol_data: Any):
        """Logs the output produced by running a generated program.

        Args:
            solution (Solution): The solution whose code produced the output.
            sol_data (Any): The output generated by executing ``solution.code``.
        """

        with jsonlines.open(
            os.path.join(self.dirname, "solutions.jsonl"), "a"
        ) as writer:
            fitness = solution.fitness
            if is_multi_objective_fitness(fitness):
                evaluated = all(not math.isnan(v) for v in fitness.to_vector())
            else:
                evaluated = not math.isnan(fitness)
            if solution.code and evaluated and sol_data is not None:
                writer.write(
                    convert_to_serializable(
                        {"id": solution.id, "fitness": fitness, "output": sol_data}
                    )
                )
