import random
import torch
import os
import numpy as np
# from nilearn import connectome
from nilearn.connectome import ConnectivityMeasure


def seed_everything(seed):
    random.seed(seed)
    # os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.enabled = False
    # torch.backends.cudnn.benchmark = False


def torch_corrcoef(sub_region_series, eps=1e-6):
    """PyTorch version of np.corrcoef(np.transpose(sub_region_series))."""
    x = sub_region_series.float()
    x = x - x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True, unbiased=True).clamp_min(eps)
    x = x / std
    corr = x.transpose(0, 1) @ x / max(x.shape[0] - 1, 1)
    return torch.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)


def get_network(x, kind="correlation", multi_scale=1, eps=1e-6):
    if x.dim() == 2:
        x = x.unsqueeze(0)

    x = x.float()
    x = x - x.mean(dim=1, keepdim=True)
    denom = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(eps)
    x = x / denom

    time_steps = x.shape[1]
    connectivity = torch.matmul(x.transpose(1, 2), x) / max(time_steps, 1)
    connectivity = connectivity.clamp(min=-1 + eps, max=1 - eps)
    connectivity = torch.atanh(connectivity)
    connectivity = torch.nan_to_num(connectivity, nan=0.0, posinf=0.0, neginf=0.0)
    return connectivity


def get_Pearson_fc(batch_fc_adj, threshold):
    fc_adj_list = []
    for subj_fc_adj in batch_fc_adj:
        mask = torch.triu(torch.ones_like(subj_fc_adj), diagonal=1).bool()
        upper_vals = subj_fc_adj[mask]
        edge_num = upper_vals.numel()

        keep_edge_num = int(threshold * edge_num)
        keep_edge_num = max(1, min(keep_edge_num, edge_num))

        # Keep the strongest edges by absolute correlation while preserving
        # the original signed edge weights.
        abs_upper_vals = upper_vals.abs()
        topk_indices = torch.topk(
            abs_upper_vals,
            k=keep_edge_num,
            largest=True,
            sorted=False
        ).indices

        filtered_upper = torch.zeros_like(upper_vals)
        filtered_upper[topk_indices] = upper_vals[topk_indices]

        fc_adj = torch.zeros_like(subj_fc_adj)
        fc_adj[mask] = filtered_upper
        fc_adj = fc_adj + fc_adj.T
        fc_adj_list.append(fc_adj)
    fc_adj_t = torch.stack(fc_adj_list, dim=0)
    return fc_adj_t


def threshold_adjacency_matrices(orig_connection, ratio, only_positive=False):
    """
    Function to threshold adjacency matrices based on the given ratio.
    It keeps the edges with absolute weights in the top specified ratio and zeros out the rest.
    
    Parameters:
    - X (torch.Tensor): The input batch of weighted adjacency matrices of shape (batch_size, num_nodes, num_nodes).
    - ratio (float): The ratio of edges to keep based on their absolute weight.
    - only_positive (boolean): consider only positive correlation?
    Returns:
    - torch.Tensor: The thresholded adjacency matrices with the same shape as X.
    """

    X = orig_connection.clone()
    batch_size, num_nodes, _ = X.size()

    # print('only positive correlations')
    if only_positive:
        X[X<0]=0

    if ratio == 1:
        for i in range(batch_size):
            X[i].fill_diagonal_(1)
        return X
    if ratio == 0:    # keep self-loop
        thresholded_X = torch.zeros_like(X)
        for i in range(batch_size):
            thresholded_X[i].fill_diagonal_(1)
        return thresholded_X
    
    # Create a tensor to store the thresholded adjacency matrices
    thresholded_X = torch.zeros_like(X)
    
    for i in range(batch_size):
        if only_positive:
            # Flatten the upper triangular part of the matrix to avoid duplicating symmetric edges
            upper_triangular_flat = X[i].triu(diagonal=1).flatten()   # diagnoal = 1, no diagonal
            upper_num_positive = torch.sum(upper_triangular_flat>0)

            # Number of edges to keep per adjacency matrix
            num_edges_to_keep = int(ratio * upper_num_positive)
        else:
            # upper_triangular_flat = X[i].triu().flatten()
            # num_edges_to_keep = int(ratio * num_nodes * (num_nodes + 1) / 2)  # Divide by 2 because the matrices are symmetric
            upper_triangular_flat = X[i].triu(diagonal=1).flatten()
            num_edges_to_keep = int(ratio * num_nodes * (num_nodes - 1) / 2)  # Divide by 2 because the matrices are symmetric

        # Get the absolute values and sort them to find the threshold
        values, indices = torch.abs(upper_triangular_flat).sort(descending=True)
        threshold = values[num_edges_to_keep]
        
        # Apply thresholding
        mask = torch.abs(X[i]) >= threshold
        # Apply the symmetrical mask and update the thresholded adjacency matrix
        thresholded_X[i] = X[i] * mask
    
    for i in range(batch_size):
        thresholded_X[i].fill_diagonal_(1) # keep self-loop
        
    return thresholded_X



def get_adj_fc(batch_fc_adj, threshold):
    fc_adj_list = []
    for subj_fc_adj in batch_fc_adj:
        mask = torch.triu(torch.ones_like(subj_fc_adj), diagonal=1).bool()
        subj_fc_adj_list = subj_fc_adj[mask]

        thindex = int(threshold * subj_fc_adj_list.numel())
        thindex = min(thindex, subj_fc_adj_list.numel() - 1)  # 防止越界

        sorted_vals, _ = torch.sort(subj_fc_adj_list)
        thremax = sorted_vals[-thindex-1]

        fc_adj = (subj_fc_adj > thremax).float()
        fc_adj = torch.triu(fc_adj,1)
        fc_adj = fc_adj + fc_adj.T
        fc_adj_list.append(fc_adj)
    fc_adj_t = torch.stack(fc_adj_list, dim=0)
    return fc_adj_t