import torch
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
import os
import pandas as pd
import numpy as np
import pickle

class MyDataset(Dataset):
    def __init__(self, df, col = "coo_format_data", transform=None):
        self.X = df[col].tolist()
        self.Y = df['up_molvec'].tolist()

    def __getitem__(self, index):
        feature = self.X[index]

        t1 = feature.todense()
        t1 = t1.astype(np.float32)
        t1 = torch.from_numpy(t1)

        label = self.Y[index]
        label = np.array(label, dtype=np.float32)  # label.astype(np.float32)
        label = torch.from_numpy(label)

        return t1, label

    def __len__(self):
        return (len(self.X))
