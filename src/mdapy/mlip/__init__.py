# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Machine-learned potentials: descriptors such as SOAP, the predictions of
models against training sets, the coverage of descriptor space, the choice
of frames, perturbed structures, active learning and the validation of models."""

from mdapy.mlip._active import ActiveLearning
from mdapy.mlip._active_set import ActiveSet, Grades
from mdapy.mlip._coverage import QUESTS, entropy, information_gain
from mdapy.mlip._generation import GeneratedStructures, generate_structures
from mdapy.mlip._mirap_training import MIRAPTraining, train_mirap
from mdapy.mlip._selection import (
    PrincipalComponents,
    farthest_point_sampling,
    perturb,
    principal_components,
    structure_descriptors,
)
from mdapy.mlip._slurm import Slurm
from mdapy.mlip._soap import SOAP
from mdapy.mlip._training import (
    CommitteeResult,
    Predictions,
    check_frames,
    committee,
    novelty,
    predict,
    read_gpumd,
)
from mdapy.mlip._validation import Validation, ValidationResult

__all__ = [
    "QUESTS",
    "SOAP",
    "ActiveLearning",
    "ActiveSet",
    "Grades",
    "Slurm",
    "Validation",
    "ValidationResult",
    "CommitteeResult",
    "Predictions",
    "check_frames",
    "committee",
    "entropy",
    "information_gain",
    "novelty",
    "predict",
    "read_gpumd",
    "PrincipalComponents",
    "farthest_point_sampling",
    "GeneratedStructures",
    "generate_structures",
    "perturb",
    "principal_components",
    "structure_descriptors",
    "MIRAPTraining",
    "train_mirap",
]
