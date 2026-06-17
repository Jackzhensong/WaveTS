import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, Subset
import torch.nn.functional as F
import torch.utils.data as utils
from utils.tools import get_network
import os
import scipy.io
from sklearn.model_selection import StratifiedKFold

class StandardScaler:
    """
    Standard the input
    """
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


def split_dataset(dataset, train_ratio = 0.7, val_ratio = 0.1):
    num_graphs = len(dataset)
    train_length = int(num_graphs*train_ratio)
    val_length = int(num_graphs*val_ratio)
    test_length = num_graphs-train_length-val_length
    data_index = np.arange(num_graphs)
    np.random.shuffle(data_index)

    train_index = data_index[:train_length]
    valid_index = data_index[train_length: train_length + val_length]
    test_index = data_index[train_length + val_length:]

    return train_index, valid_index, test_index


class ABIDE(Dataset):
    def __init__(self, args):
        super().__init__()
        self.root = args.data_root
        data = np.load(self.root + "abide.npy", allow_pickle=True).item()
        # del data["site"]
        time_series = data["timeseires"]
        label = data["label"]
        feature_matrix = data["corr"]
        site = data["site"]
        scaler = StandardScaler(mean=np.mean(time_series), std=np.std(time_series))
        time_series = scaler.transform(time_series)

        time_series, feature_matrix = [torch.from_numpy(x).float() for x in (time_series, feature_matrix)]
        label = torch.from_numpy(label).long()
        self.time_series, self.feature_matrix, self.label, self.site = time_series, feature_matrix, label, site

    def __getitem__(self, idx):
        return self.time_series[idx], self.feature_matrix[idx], self.label[idx], self.site[idx]
    
    def __len__(self):
        return self.feature_matrix.shape[0]


class HCP(Dataset):
    def __init__(self, args, fold, mode="train"):
        super().__init__()
        self.root = args.data_root + "hcp/"
        ts, label, adj = np.load(self.root+f"{mode}_data_{fold}.npy"), np.load(self.root+f"{mode}_label_{fold}.npy"), np.load(self.root+f"adj_matrix.npy")
        ts = ts.squeeze(1).squeeze(-1)
        ts, label, adj = [torch.from_numpy(x).float() for x in (ts, label, adj)]
        feat = get_network(ts)
        ts = ts.permute(0,2,1)
        # assert 1==2, print(ts.shape)
        data = (ts, label, feat, adj)
        # data = map(lambda x: torch.from_numpy(x), data)
        self.time_series, self.label, self.feature_matrix, self.adjacency = data

    def __getitem__(self, idx):
        return self.time_series[idx].float(), self.feature_matrix[idx].float(), self.label[idx].long(), self.adjacency.float()

    def __len__(self):
        return self.feature_matrix.shape[0]


class Parkinson_Dataset(Dataset):
    """
    Args:
        data_type: Choose from [TS: raw time series, FC: functional connectivity]
        protocol: ROI (region of interest) number, 'schaefer100' for 100, 'AAL116' for 116, 'harvard48' for 48, 'ward100' for 100, 'kmeans100' for 100
        Length of this dataset is T=137
        Total 41 samples.
    Return:
        time_series:   [N, T, ROI]
        feature_matrix:[N, ROI, ROI]
        label:         [N]
    """
    def __init__(self, args, protocol="AAL116"):
        self.source_dir = args.data_root + args.dataset.lower()
        self.protocol = protocol
        self.label_map = {'control': 0, 'patient': 1}

        self.time_series_list = []
        self.feature_matrix_list = []
        self.label_list = []

        self.load_data()
        self.time_series = torch.stack(self.time_series_list, dim=0)       # [N, T, ROI]
        self.time_series = self.time_series.permute(0,2,1)
        self.feature_matrix = torch.stack(self.feature_matrix_list, dim=0) # [N, ROI, ROI]
        self.label = torch.tensor(self.label_list, dtype=torch.long)       # [N]

    def load_data(self):
        if not os.path.isdir(self.source_dir):
            raise FileNotFoundError(f"directory not found: {self.source_dir}")

        ts_filename = f"{self.protocol}_features_timeseries.mat"
        fc_filename = f"{self.protocol}_correlation_matrix.mat"

        for subject_name in sorted(os.listdir(self.source_dir)):
            subject_dir = os.path.join(self.source_dir, subject_name)

            if not os.path.isdir(subject_dir) or not subject_name.startswith('sub-'):
                continue
            # label
            if subject_name.startswith('sub-control'):
                label = self.label_map['control']
            elif subject_name.startswith('sub-patient'):
                label = self.label_map['patient']
            else:
                continue

            ts_path, fc_path = None, None

            for root, _, files in os.walk(subject_dir):
                for file_name in files:
                    if file_name.endswith(ts_filename):
                        ts_path = os.path.join(root, file_name)
                    elif file_name.endswith(fc_filename):
                        fc_path = os.path.join(root, file_name)

            # 必须两个都存在才加入
            if ts_path is not None and fc_path is not None:
                ts_data = scipy.io.loadmat(ts_path)['data']  # [T, ROI]
                fc_data = scipy.io.loadmat(fc_path)['data']  # [ROI, ROI]

                self.time_series_list.append(torch.tensor(ts_data, dtype=torch.float32))
                self.feature_matrix_list.append(torch.tensor(fc_data, dtype=torch.float32))
                self.label_list.append(label)

        if len(self.time_series_list) == 0:
            raise FileNotFoundError("No valid TS + FC pairs found.")

    def __len__(self):
        return self.feature_matrix.shape[0]

    def __getitem__(self, idx):
        return self.time_series[idx], self.feature_matrix[idx], self.label[idx]
   


def init_dataloader(args, fold):
    if args.dataset == 'ABIDE':
        dataset = ABIDE(args)
        final_timeseires, final_pearson, labels = dataset.time_series, dataset.feature_matrix, dataset.label
        site = dataset.site
        _, _, timeseries = final_timeseires.shape
        _, node_size, node_feature_size = final_pearson.shape
        num_classes = torch.unique(labels).shape[0]

        # stratified = site
        labels = F.one_hot(labels.to(torch.int64))

        sample_indices = torch.arange(final_pearson.shape[0], dtype=torch.long)
        dataset = utils.TensorDataset(final_timeseires, final_pearson, labels, sample_indices)
        train_index, valid_index, test_index = split_dataset(dataset)
        train_dataset = Subset(dataset, train_index)
        val_dataset = Subset(dataset, valid_index)
        test_dataset = Subset(dataset, test_index)
        val_dataloader = utils.DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)

    elif args.dataset == 'HCP':
        dataset = HCP(args, fold+1, "train")
        final_timeseires = dataset.time_series
        final_pearson = dataset.feature_matrix
        labels = dataset.label
        _, _, timeseries = final_timeseires.shape
        _, node_size, node_feature_size = final_pearson.shape
        num_classes = torch.unique(labels).shape[0]
        train_indices = torch.arange(final_pearson.shape[0], dtype=torch.long)
        train_dataset = utils.TensorDataset(final_timeseires, final_pearson, labels, train_indices)

        datatest = HCP(args, fold+1, "test")
        test_timeseires = datatest.time_series
        test_pearson = datatest.feature_matrix
        test_labels = datatest.label
        test_indices = torch.arange(test_pearson.shape[0], dtype=torch.long)
        test_dataset = utils.TensorDataset(test_timeseires, test_pearson, test_labels, test_indices)
        val_dataloader = None


    train_dataloader = utils.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)

    test_dataloader = utils.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)

    return (train_dataloader, val_dataloader, test_dataloader), node_size, node_feature_size, num_classes, timeseries



def data_provider(args, fold):
    dataset = Parkinson_Dataset(args)
    kf = StratifiedKFold(n_splits=args.kfold, shuffle=True, random_state=args.seed)

    final_timeseires = dataset.time_series
    final_pearson = dataset.feature_matrix
    labels = dataset.label
    
    num_classes = torch.unique(labels).shape[0]
    _, node_size, node_feature_size = final_pearson.shape
    _, _, timeseries = final_timeseires.shape
    drop_last=False

    sample_indices = torch.arange(final_pearson.shape[0], dtype=torch.long)
    dataset = utils.TensorDataset(final_timeseires, final_pearson, labels, sample_indices)

    indices = np.arange(len(dataset))

    KFolds = list(kf.split(indices, labels))
    train_idx, val_idx = KFolds[fold]
    # num_train = train_idx.size
    # num_test= val_idx.size
    train_data = Subset(dataset, train_idx)
    val_data = Subset(dataset, val_idx)

    train_loader = DataLoader(train_data, batch_size=args.batch_size, drop_last=True, shuffle=True,)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, drop_last=drop_last, shuffle=False,)

    val_dataloader = None

    return (train_loader, val_dataloader, val_loader), node_size, node_feature_size, num_classes, timeseries
