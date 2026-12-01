import os
from jutility import cli, util
from jutility.commands.command import Command
from jutility.commands.init.from_dict import init_from_dict

class Juml(Command):
    def run(
        self,
        force:          bool,
        project_name:   str | None,
    ):
        if project_name is None:
            project_name = os.path.basename(os.getcwd())

        path_contents_dict = {
            "src/$PROJECT_NAME$/models/INTERFACE.py":   MODEL_INTERFACE,
            "src/$PROJECT_NAME$/models/MODEL_1.py":     MODEL_CLASS,
            "src/$PROJECT_NAME$/models/__init__.py":    MODELS_INIT,
            "src/$PROJECT_NAME$/data/INTERFACE.py":     DATASET_INTERFACE,
            "src/$PROJECT_NAME$/data/DATASET_1.py":     DATASET_CLASS,
            "src/$PROJECT_NAME$/data/__init__.py":      DATASETS_INIT,
            "src/$PROJECT_NAME$/commands/COMMAND_1.py": COMMAND_CLASS,
            "src/$PROJECT_NAME$/commands/sweep.py":     SWEEP_CLASS,
            "src/$PROJECT_NAME$/commands/__init__.py":  COMMANDS_INIT,
            "src/$PROJECT_NAME$/framework.py":          FRAMEWORK_CLASS,
            "src/$PROJECT_NAME$/__init__.py":           SRC_INIT,
            "pyproject.toml":                           PYPROJECT_TOML,
            "install.md":                               INSTALL_INSTRUCTIONS,
        }
        path_contents_dict = {
            k.replace("$PROJECT_NAME$", project_name):
            v.replace("$PROJECT_NAME$", project_name)
            for k, v in path_contents_dict.items()
        }
        init_from_dict(path_contents_dict, force)

    @classmethod
    def get_cli_args(cls) -> list[cli.Arg]:
        return [
            cli.Arg("force",        action="store_true"),
            cli.Arg("project_name", type=str, default=None),
        ]

MODEL_INTERFACE = """import torch
import juml

class MODEL_INTERFACE(juml.models.Model):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError()

    def step(self, x: torch.Tensor, t: torch.Tensor) -> float:
        raise NotImplementedError()

    ...
"""

MODEL_CLASS = """import torch
import juml
from jutility import cli
from $PROJECT_NAME$.models.INTERFACE import MODEL_INTERFACE

class MODEL_1(MODEL_INTERFACE):
    def __init__(
        self,
        input_shape:    list[int],
        output_shape:   list[int],
        param_1:        int,
        param_2:        int,
    ):
        self._torch_module_init()
        ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = ...
        return y

    def step(self, x: torch.Tensor, t: torch.Tensor) -> float:
        loss = ...
        return loss

    ...

    @classmethod
    def get_cli_options(cls) -> list[cli.Arg]:
        return [
            cli.Arg("param_1",  type=int, default=37),
            cli.Arg("param_2",  type=int, default=42),
            ...
        ]
"""

MODELS_INIT = """from $PROJECT_NAME$.models.INTERFACE import MODEL_INTERFACE
from $PROJECT_NAME$.models.MODEL_1 import MODEL_1
from $PROJECT_NAME$.models.MODEL_2 import MODEL_2
...

def get_all_models() -> list[type[MODEL_INTERFACE]]:
    return [
        MODEL_1,
        MODEL_2,
        ...
    ]
"""

DATASET_INTERFACE = """import torch
import juml

class DATASET_INTERFACE(juml.data.Dataset):
    def get_input_shape(self) -> list[int]:
        raise NotImplementedError()

    def get_output_shape(self) -> list[int]:
        raise NotImplementedError()

    ...
"""

DATASET_CLASS = """import torch
import torch.utils.data
import juml
from jutility import cli
from $PROJECT_NAME$.data.INTERFACE import DATASET_INTERFACE

class DATASET_1(DATASET_INTERFACE):
    def __init__(
        self,
        param_1: int,
        param_2: int,
    ):
        ...

    def get_split(self, split: str) -> torch.utils.data.Dataset:
        split = ...
        return split

    def get_input_shape(self) -> list[int]:
        return [1, 28, 28]

    def get_output_shape(self) -> list[int]:
        return [10]

    ...

    @classmethod
    def get_cli_options(cls) -> list[cli.Arg]:
        return [
            cli.Arg("param_1",  type=int, default=37),
            cli.Arg("param_2",  type=int, default=42),
            ...
        ]
"""

DATASETS_INIT = """from $PROJECT_NAME$.data.INTERFACE import DATASET_INTERFACE
from $PROJECT_NAME$.data.DATASET_1 import DATASET_1
from $PROJECT_NAME$.data.DATASET_2 import DATASET_2
...

def get_all_datasets() -> list[type[DATASET_INTERFACE]]:
    return [
        DATASET_1,
        DATASET_2,
        ...
    ]
"""

COMMAND_CLASS = """import torch
import juml
from jutility import plotting, util, cli
from $PROJECT_NAME$.data import DATASET_INTERFACE, get_all_datasets
from $PROJECT_NAME$.models import MODEL_INTERFACE, get_all_models

class COMMAND_1(juml.commands.Command):
    def run(
        self,
        seed:       int,
        epochs:     int,
        batch_size: int,
    ):
        torch.manual_seed(seed)

        dataset = self.init_object("dataset")
        assert isinstance(dataset, DATASET_INTERFACE)

        model = self.init_object(
            "model",
            input_shape=dataset.get_input_shape(),
            output_shape=dataset.get_output_shape(),
        )
        assert isinstance(model, MODEL_INTERFACE)

        device_cfg = self.init_object("DeviceConfig")
        assert isinstance(device_cfg, juml.DeviceConfig)

        device_cfg.set_module_device(model)

        train_loader = dataset.get_data_loader("train", batch_size)
        test_loader  = dataset.get_data_loader("test",  batch_size)

        for e in range(epochs):
            for b, (x, t) in enumerate(train_loader):
                x, t = device_cfg.set_tensor_device(x, t)
                loss = model.step(x, t)
                ...

        self.save_args()
        self.save_metrics(
            final_train_loss=...,
            final_train_acc=...,
            final_test_acc=...,
            time=...,
        )

    @classmethod
    def get_cli_args(cls) -> list[cli.Arg]:
        return [
            cli.Arg("seed",         type=int,   default=0),
            cli.Arg("epochs",       type=int,   default=1),
            cli.Arg("batch_size",   type=int,   default=100),
            ...,
            juml.DeviceConfig.get_cli_arg(),
            cli.ObjectChoice(
                "dataset",
                *[
                    dataset_type.get_cli_arg()
                    for dataset_type in get_all_datasets()
                ],
                is_group=True,
            ),
            cli.ObjectChoice(
                "model",
                *[
                    model_type.get_cli_arg()
                    for model_type in get_all_models()
                ],
                is_group=True,
            ),
        ]
"""

SWEEP_CLASS = """import juml
from $PROJECT_NAME$.commands.COMMAND_1 import COMMAND_1
from $PROJECT_NAME$.commands.COMMAND_2 import COMMAND_2
...

class Sweep(juml.commands.Sweep):
    @classmethod
    def get_subcommands(cls) -> list[type[juml.commands.Command]]:
        return [
            COMMAND_1,
            COMMAND_2,
            ...
        ]
"""

COMMANDS_INIT = """import juml
from $PROJECT_NAME$.commands.COMMAND_1 import COMMAND_1
from $PROJECT_NAME$.commands.COMMAND_2 import COMMAND_2
...
from $PROJECT_NAME$.commands.sweep import Sweep

def get_all_commands() -> list[type[juml.commands.Command]]:
    return [
        COMMAND_1,
        COMMAND_2,
        ...,
        Sweep,
    ]
"""

FRAMEWORK_CLASS = """import juml
from $PROJECT_NAME$.commands import get_all_commands

class Framework(juml.Framework):
    @classmethod
    def get_commands(cls) -> list[type[juml.commands.Command]]:
        return get_all_commands()
"""

SRC_INIT = """from $PROJECT_NAME$ import (
    models,
    data,
    commands,
)
from $PROJECT_NAME$.framework import Framework
"""

PYPROJECT_TOML = """[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "$PROJECT_NAME$"
version = "0.0.1"

[project.scripts]
$PROJECT_NAME$ = "$PROJECT_NAME$.framework:Framework.run"
"""

INSTALL_INSTRUCTIONS = """## Installation

This package can be installed locally in "editable mode" with the following \
commands:

```
python -m pip install -U pip
python -m pip install -e .
```
"""
