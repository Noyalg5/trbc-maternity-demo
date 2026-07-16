"""MaternityMLP: configurable multi-class MLP (architecture from
config.model), plus TemperatureScaler for post-hoc probability calibration.

Production note: this compact MLP is the demo stand-in for a deeper network
with an added RNN branch over longitudinal antenatal time-series. Swapping
that in means changing this module's architecture (and the feature contract
in model/artifact.py) — the training/eval/explainability harness around it
does not need to change.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar


class MaternityMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        hidden_layers: int,
        hidden_units: int,
        dropout: float,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for _ in range(hidden_layers):
            layers += [nn.Linear(in_dim, hidden_units), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = hidden_units
        layers.append(nn.Linear(in_dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw logits. Softmax is applied by the caller — via
        CrossEntropyLoss during training, or torch.softmax (optionally
        through TemperatureScaler first) at inference."""
        return self.net(x)


class TemperatureScaler(nn.Module):
    """Post-hoc calibration: divides logits by a single learned scalar
    temperature fit on held-out validation logits (Guo et al., "On
    Calibration of Modern Neural Networks", 2017). Does not change the
    model's predicted class (argmax is invariant to positive rescaling),
    only how confident its probabilities are — which matters here because
    probabilities are shown directly to clinicians and the chatbot.
    """

    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        """Fits temperature to minimize NLL on the given (validation)
        logits/labels via 1D bounded search in log-temperature space.

        Uses scipy's bounded scalar minimizer rather than LBFGS: for a
        single free parameter, LBFGS's step-size heuristics can walk away
        from the minimum and settle somewhere worse than the identity
        (T=1) — verified empirically on this model, where it converged to
        a temperature that *increased* Brier score. A direct 1D bounded
        search has no such failure mode for a single scalar.
        """
        logits = logits.detach()
        labels = labels.detach()
        nll = nn.CrossEntropyLoss()

        def objective(log_t: float) -> float:
            temperature = float(np.exp(log_t))
            with torch.no_grad():
                loss = nll(logits / temperature, labels)
            return loss.item()

        result = minimize_scalar(
            objective, bounds=(np.log(0.05), np.log(10.0)), method="bounded"
        )
        best_temperature = float(np.exp(result.x))
        with torch.no_grad():
            self.temperature.fill_(best_temperature)
