import datetime as dt

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

import torch
from torch.utils.data import Dataset, DataLoader

#bonds for the semi major axe
LOWER_SMA =  6500
UPPER_SMA = 7500


def read_file(path):

    temp = pd.read_excel(path)

    #little script to detect the header row
    it = 0
    while 'EPOCH' not in temp.iloc[it].values:
        it += 1

    header = temp.iloc[it].values

    assert(set(['Inc', 'Ecc', 'SMa']).issubset(header))
    
    #re-loading now with the header
    dirty_dataset = pd.read_excel(path, names=header, skiprows=np.arange(0,it+1))

    #filtering the values when the type is not valid : converting to the right type if possible (int to float), replacing with Nan if not
    
    for key in header:
        if dirty_dataset[key].dtype == int or dirty_dataset[key].dtype == float:
            dirty_dataset[key] = pd.to_numeric(dirty_dataset[key], errors='coerce')

    #and getting rid of the non-existent data
    dataset = dirty_dataset.dropna(
        axis=0,
        how='any',
        subset=None,
        inplace=False,
        ignore_index=False,
    )

    #deleting the rows with physically  inconsistent
    consistent_dataset = dataset[dataset['Inc'].between(0, 180)]
    consistent_dataset = consistent_dataset[consistent_dataset['Ecc'].between(0,1)]
    consistent_dataset = consistent_dataset[consistent_dataset['SMa'].between(LOWER_SMA, UPPER_SMA)]

    return consistent_dataset

def meal_prep(dataset):
    #we have to convert the time in the dataset to make it feedable to the neural network
    dataset["EPOCH"] = pd.to_datetime(dataset["EPOCH"])
    origin_t = dataset["EPOCH"].min()
    #we'll used elapsed time from the first measurement instead of the datetime
    dataset["time_elapsed"] = (dataset["EPOCH"] - origin_t).dt.total_seconds()
    dataset = dataset.sort_values(by=["time_elapsed"])

    arr = dataset.drop(["NORAD_CAT_ID", "SATNAME", "EPOCH"], axis=1).to_numpy()

    scaler = StandardScaler()
    prep_arr = scaler.fit_transform(arr)
    prep_tensor = torch.tensor(prep_arr, dtype=torch.float32)
    return prep_tensor, scaler

def cook_entries(tensor, window_size=10):
    #here we create arrays to build pairs (context, next step)
    X, y = [], []
    for i in range(len(tensor) - window_size):
        X.append(tensor[i : i + window_size])
        y.append(tensor[i + window_size])

    return np.array(X), np.array(y)

class EntriesDataset(Dataset):
    def __init__(self, last_pos, target_pos, transform=None, target_transform=None):
        self.X = last_pos
        self.y = target_pos
        self.transform = transform
        self.target_transform = target_transform
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        Xi = self.X[idx]
        yi = self.y[idx]
        if self.transform:
            Xi = self.transform(Xi)
        if self.target_transform:
            yi = self.target_transform(yi) 
        return Xi, yi

dataloader = DataLoader()