"""
Flower Federated Learning server.
Aggregates model updates from clinic clients without accessing their data.
"""
import flwr as fl

from backend.config import (
    FL_SERVER_ADDRESS, FL_NUM_ROUNDS,
    FL_MIN_CLIENTS, FL_FRACTION_FIT,
    FL_DP_NOISE_SCALE,
)
from backend.federated.strategy import DPFedAvg


def start_server(
    num_rounds=None,
    min_clients=None,
    server_address=None,
    noise_scale=None,
):
    num_rounds = num_rounds or FL_NUM_ROUNDS
    min_clients = min_clients or FL_MIN_CLIENTS
    server_address = server_address or FL_SERVER_ADDRESS
    noise_scale = noise_scale if noise_scale is not None else FL_DP_NOISE_SCALE

    strategy = DPFedAvg(
        noise_scale=noise_scale,
        fraction_fit=FL_FRACTION_FIT,
        fraction_evaluate=1.0,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
    )

    print(f"Starting FL server on {server_address}")
    print(f"  Rounds: {num_rounds}, Min clients: {min_clients}")
    print(f"  DP noise scale: {noise_scale}")

    fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )


if __name__ == "__main__":
    start_server()