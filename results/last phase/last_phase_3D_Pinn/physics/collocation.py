import os
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
os.environ["HSA_ENABLE_SDMA"] = "0"
os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import pandas as pd
import torch


class CollocationSampler:
    def __init__(self, L=20.0, fuel_bounds=(2, 18)):
        self.L = L
        self.fuel_min, self.fuel_max = fuel_bounds

    def sample_uniform(self, n_points):
        x = np.random.uniform(0, self.L, n_points)
        y = np.random.uniform(0, self.L, n_points)
        z = np.random.uniform(0, self.L, n_points)
        return x, y, z

    def sample_fuel_interior(self, n_points):
        x = np.random.uniform(self.fuel_min, self.fuel_max, n_points)
        y = np.random.uniform(self.fuel_min, self.fuel_max, n_points)
        z = np.random.uniform(self.fuel_min, self.fuel_max, n_points)
        return x, y, z

    def sample_reflector(self, n_points):
        points = []
        while len(points) < n_points:
            x = np.random.uniform(0, self.L)
            y = np.random.uniform(0, self.L)
            z = np.random.uniform(0, self.L)
            if not (self.fuel_min <= x <= self.fuel_max and
                    self.fuel_min <= y <= self.fuel_max and
                    self.fuel_min <= z <= self.fuel_max):
                points.append([x, y, z])
        points = np.array(points)
        return points[:, 0], points[:, 1], points[:, 2]

    def sample_interface(self, n_points, eps=0.01):
        x = np.random.uniform(self.fuel_min - eps, self.fuel_max + eps, n_points)
        y = np.random.uniform(self.fuel_min - eps, self.fuel_max + eps, n_points)
        z = np.random.uniform(self.fuel_min - eps, self.fuel_max + eps, n_points)
        return x, y, z

    def sample_boundary_adjacent(self, n_points, delta=0.5):
        x = np.random.uniform(0, self.L, n_points)
        y = np.random.uniform(0, self.L, n_points)
        z = np.random.uniform(0, self.L, n_points)
        mask = (
            (x < delta) | (x > self.L - delta) |
            (y < delta) | (y > self.L - delta) |
            (z < delta) | (z > self.L - delta)
        )
        while mask.sum() < n_points:
            x = np.random.uniform(0, self.L, n_points)
            y = np.random.uniform(0, self.L, n_points)
            z = np.random.uniform(0, self.L, n_points)
            mask = (
                (x < delta) | (x > self.L - delta) |
                (y < delta) | (y > self.L - delta) |
                (z < delta) | (z > self.L - delta)
            )
        return x[mask][:n_points], y[mask][:n_points], z[mask][:n_points]

    def collocation_batch(self, n_total=2048):
        n_fuel = int(0.40 * n_total)
        n_reflector = int(0.20 * n_total)
        n_interface = int(0.25 * n_total)
        n_boundary = int(0.10 * n_total)
        n_adaptive = int(0.05 * n_total)

        x_list, y_list, z_list, label_list = [], [], [], []

        x, y, z = self.sample_fuel_interior(n_fuel)
        x_list.extend(x); y_list.extend(y); z_list.extend(z); label_list.extend(['fuel'] * n_fuel)

        x, y, z = self.sample_reflector(n_reflector)
        x_list.extend(x); y_list.extend(y); z_list.extend(z); label_list.extend(['reflector'] * n_reflector)

        x, y, z = self.sample_interface(n_interface)
        x_list.extend(x); y_list.extend(y); z_list.extend(z); label_list.extend(['interface'] * n_interface)

        x, y, z = self.sample_boundary_adjacent(n_boundary)
        x_list.extend(x); y_list.extend(y); z_list.extend(z); label_list.extend(['boundary'] * n_boundary)

        x, y, z = self.sample_uniform(n_adaptive)
        x_list.extend(x); y_list.extend(y); z_list.extend(z); label_list.extend(['adaptive'] * n_adaptive)

        return np.array(x_list), np.array(y_list), np.array(z_list), np.array(label_list)

    def load_collocation_csv(self, csv_path):
        df = pd.read_csv(csv_path)
        x = df['x'].values
        y = df['y'].values
        z = df['z'].values
        labels = df['label'].values if 'label' in df.columns else None
        return x, y, z, labels