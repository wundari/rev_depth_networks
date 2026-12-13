import torch
import numpy as np
from dataclasses import dataclass, field
from dataclasses_json import dataclass_json


@dataclass_json
@dataclass
class ConfigBI:

    dnn_type: str = "BNN"
    if dnn_type == "BNN":
        target_layer_indices: list[int] = field(
            default_factory=lambda: list(range(3, 5))
        )
    else:
        target_layer_indices: list[int] = field(
            default_factory=lambda: list(range(19, 38))
        )

    amp_dtype: torch.dtype = torch.bfloat16
    early_exit: bool = True

    # params for lesion analysis
    lesion_layer_indices: list[int] = field(
        default_factory=lambda: list(range(19, 23))
    )  # layers to be ablated
    step: float = 0.005
    threshold_max: float = 0.1
    # thresholds: list[float] = field(
    #     default_factory=lambda: np.arange(0.0, threshold_max + step, step).tolist()
    # )  # threshold range for fourier power ratio

    # Initialize as an empty list (or None) so it can be overwritten safely
    thresholds: list[float] = field(
        default_factory=list
    )  # threshold range for fourier power ratio

    def __post_init__(self):
        # Calculate thresholds dynamically using the instance variables (self)
        if not self.thresholds:  # Only generate if a custom list wasn't passed in
            self.thresholds = np.arange(
                0.0, self.threshold_max + self.step, self.step
            ).tolist()
