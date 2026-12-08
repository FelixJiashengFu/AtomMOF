"""SimpleMOFModule hooks that matter under DDP."""
from unittest import mock

import torch

from src.models.simplemof_module import SimpleMOFModule


def test_validation_outputs_are_freed_on_non_zero_ranks():
    module = SimpleMOFModule.__new__(SimpleMOFModule)
    torch.nn.Module.__init__(module)
    module.validation_step_outputs = [{"sampled_coords": torch.zeros(4, 3)} for _ in range(5)]
    with mock.patch.object(SimpleMOFModule, "global_rank", new_callable=mock.PropertyMock, return_value=1):
        module.on_validation_epoch_end()
    assert module.validation_step_outputs == []
