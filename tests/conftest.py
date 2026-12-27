from __future__ import annotations

import pytest
import torch

from interp_scratch import handbuilt
from interp_scratch.model import Transformer
from interp_scratch.tasks import InductionBatch, InductionTask

TASK = InductionTask()


@pytest.fixture(scope="session")
def hand() -> Transformer:
    return handbuilt.build(TASK)


@pytest.fixture(scope="session")
def batch() -> InductionBatch:
    return TASK.batch(48, torch.Generator().manual_seed(0))


@pytest.fixture(scope="session")
def corrupt(batch: InductionBatch) -> torch.Tensor:
    return TASK.corrupt(batch, torch.Generator().manual_seed(1))
