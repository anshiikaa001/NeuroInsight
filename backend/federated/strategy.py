"""
Custom Federated Averaging strategy with differential privacy noise injection.
"""
import numpy as np
from typing import List, Tuple, Optional, Dict, Union

import flwr as fl
from flwr.common import (
    Parameters,
    FitRes,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy

from backend.config import FL_DP_NOISE_SCALE


class DPFedAvg(fl.server.strategy.FedAvg):
    """
    FedAvg with Gaussian differential privacy noise injection.
    After aggregating model updates, adds calibrated noise to the
    averaged weights before sending them back to clients.
    """

    def __init__(self, noise_scale=FL_DP_NOISE_SCALE, **kwargs):
        super().__init__(**kwargs)
        self.noise_scale = noise_scale

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        aggregated_params, metrics = super().aggregate_fit(
            server_round, results, failures
        )

        if aggregated_params is not None and self.noise_scale > 0:
            ndarrays = parameters_to_ndarrays(aggregated_params)
            noisy_arrays = []
            for arr in ndarrays:
                noise = np.random.normal(0, self.noise_scale, arr.shape).astype(arr.dtype)
                noisy_arrays.append(arr + noise)
            aggregated_params = ndarrays_to_parameters(noisy_arrays)
            print(f"  Round {server_round}: Applied DP noise (scale={self.noise_scale})")

        return aggregated_params, metrics