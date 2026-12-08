"""Loading helpers for prediction artifacts produced by this repo.

Prediction files (``predictions_*.pt``, ``collated_predictions.pt``) only ever
contain tensors, dicts, lists and plain scalars (see
``SimpleMOFModule.predict_step`` and ``collate_predictions.main``), so they are
loaded with ``weights_only=True``: a tampered ``.pt`` file then cannot execute
arbitrary code on load the way a plain pickle load would. Only ever run the
evaluation scripts on prediction files from your own predict runs.
"""

from pathlib import Path

import torch


def load_prediction_file(path):
    """Load a prediction ``.pt`` file with ``weights_only=True``.

    :raises FileNotFoundError: if ``path`` does not exist.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Could not find prediction file: {p}")
    return torch.load(p, map_location="cpu", weights_only=True)
