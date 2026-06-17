import numpy as np
import torch
import random
import os
from sklearn.metrics import roc_auc_score



def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def set_seed(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)


def cal_accuracy(pred, label, tensor=False):
    if not isinstance(pred, torch.Tensor):
        pred = torch.from_numpy(pred)
    if not isinstance(label, torch.Tensor):
        label = torch.from_numpy(label)
    return pred.eq(label.reshape(-1)).float().mean().item() * 100


def cal_specificity_sensitivity(prediction, label):
    tn = torch.sum((prediction == 0) & (label == 0)).item()
    fp = torch.sum((prediction == 1) & (label == 0)).item()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    tp = torch.sum((prediction == 1) & (label == 1)).item()
    fn = torch.sum((prediction == 0) & (label == 1)).item()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    return sensitivity, specificity


def cal_metrics(prediction, label):
    prediction, label = prediction.detach().cpu().numpy(), label.detach().cpu().numpy()
    probability = prediction[:, 1]
    prediction = np.argmax(prediction, axis=1)

    acc = (prediction == label).astype(np.int32).sum() / len(label)
    auc = roc_auc_score(label, probability)

    tn = np.sum((prediction == 0) & (label == 0))
    fp = np.sum((prediction == 1) & (label == 0))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    tp = np.sum((prediction == 1) & (label == 1))
    fn = np.sum((prediction == 0) & (label == 1))
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    return acc, auc, sensitivity, specificity


def add_self_loop_cheb(adj, fill_value: float = 1.):
    """
    add self loop to matrix A
    :param adj: (N,V,V) matrix
    :param fill_value: value of diagonal
    :return: self loop added matrix A
    """
    num_node = adj.shape[1]
    if isinstance(adj, torch.Tensor):
        x = torch.arange(0, num_node)
    else:
        x = np.arange(0, num_node)
    adj[:, x, x] = fill_value
    return adj


def laplacian_norm_adj(A):
    """
    return norm adj matrix
    A` = D'^(-0.5) * A * D'^(-0.5)
    :param A: (N, V, V)
    :return: norm matrix
    """
    A = remove_self_loop(A)
    adj = graph_norm(A)
    return adj


def remove_self_loop(adj):
    """
    remove self loop
    :param adj: (N, V, V)
    :return: (N, V, V)
    """
    num_node = adj.shape[1]
    if isinstance(adj, torch.Tensor):
        x = torch.arange(0, num_node)
    else:
        x = np.arange(0, num_node)
    adj = adj.unsqueeze(0) if int(adj.ndim) == 2 else adj
    adj[:, x, x] = 0
    return adj

def graph_norm(A):
    D = A.sum(dim=-1).clamp(min=1).pow(-0.5)
    adj = D.unsqueeze(-1) * A * D.unsqueeze(-2)
    return adj