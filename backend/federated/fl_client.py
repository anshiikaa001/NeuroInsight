"""
Flower Federated Learning client.
Wraps U-Net local training as a Flower NumPyClient.
Patient data never leaves the local machine.
"""
import os
import numpy as np
import torch
from collections import OrderedDict

import flwr as fl

from backend.config import (
    DEVICE, UNET_IN_CHANNELS, UNET_OUT_CHANNELS,
    LEARNING_RATE, BATCH_SIZE, WEIGHT_DECAY,
)
from backend.segmentation.unet import build_model
from backend.segmentation.train import BraTSDataset, CombinedLoss


class NeuroInsightClient(fl.client.NumPyClient):
    """Flower client that trains U-Net on local clinic data."""

    def __init__(self, data_dir, local_epochs=1):
        self.device = DEVICE
        self.model = build_model(UNET_IN_CHANNELS, UNET_OUT_CHANNELS, self.device)
        self.local_epochs = local_epochs

        dataset = BraTSDataset(data_dir)
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        self.train_set, self.val_set = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )

        self.train_loader = torch.utils.data.DataLoader(
            self.train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
        )
        self.val_loader = torch.utils.data.DataLoader(
            self.val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
        )

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict(
            {k: torch.tensor(v, dtype=torch.float32) for k, v in params_dict}
        )
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)

        criterion = CombinedLoss()
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )

        self.model.train()
        for epoch in range(self.local_epochs):
            for images, onehots, labels in self.train_loader:
                images = images.to(self.device)
                onehots = onehots.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, onehots, labels)
                loss.backward()
                optimizer.step()

        return self.get_parameters(config={}), len(self.train_set), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)

        criterion = CombinedLoss()
        self.model.eval()
        total_loss = 0.0
        total_samples = 0

        with torch.no_grad():
            for images, onehots, labels in self.val_loader:
                images = images.to(self.device)
                onehots = onehots.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss = criterion(outputs, onehots, labels)
                total_loss += loss.item() * images.size(0)
                total_samples += images.size(0)

        avg_loss = total_loss / max(total_samples, 1)
        return float(avg_loss), len(self.val_set), {"loss": float(avg_loss)}


def start_client(data_dir, server_address="127.0.0.1:8080"):
    print(f"Starting FL client, connecting to {server_address}")
    print(f"  Local data: {data_dir}")

    client = NeuroInsightClient(data_dir)
    fl.client.start_numpy_client(server_address=server_address, client=client)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--server", default="127.0.0.1:8080")
    args = parser.parse_args()
    start_client(args.data_dir, args.server)