import torch
import torch.nn as nn
from utils.tools import get_network, get_Pearson_fc
import numpy as np
from cwt_processor import CWT_Processor
from layer import SelfAttentionPooling
from chebynet import GNN


class Attention(nn.Module):
    def __init__(self, in_size, hidden_size=16):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(in_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False)
        )

    def forward(self, z):
        weight = self.project(z)
        beta = torch.softmax(weight, dim=1)
        return (beta * z).sum(dim=1), beta


class BrainWT(nn.Module):
    def __init__(self, args, feat_dim, num_classes):
        super(BrainWT, self).__init__()
        self.threshold = args.threshold
        self.dropout = args.dropout
        self.wavelet = args.wavelet
        self.m = args.m
        self.scale_num = self.m
        self.k = args.k
        self.tr = args.tr
        self.hidden = args.hidden

        self.band = np.linspace(0.01, 0.1, self.m)
        self.cwt = CWT_Processor(self.band, self.tr, self.wavelet)

        self.graph_encoder = GNN(
            feat_dim,
            self.hidden,
            feat_dim,
            dropout=self.dropout
        )
        self.scale_graph_encoder = GNN(
            feat_dim * self.scale_num,
            self.hidden,
            feat_dim * self.scale_num,
            dropout=self.dropout
        )
        self.encoder_dropout = nn.Dropout(self.dropout)
        self.pool = SelfAttentionPooling(feat_dim, self.k)
        self.scale_pool = SelfAttentionPooling(feat_dim * self.scale_num, self.k)

        self.attention = Attention(2 * feat_dim)
        self.scale_proj = nn.Linear(2 * feat_dim * self.scale_num, 2 * feat_dim)
        self.bn = nn.BatchNorm1d(num_classes)
        self.fc = nn.Sequential(
            nn.Linear(2 * feat_dim, feat_dim),
            nn.LeakyReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(feat_dim, num_classes)
        )
        # self.reset_parameters()

    def reset_parameters(self):
        self.bn.reset_parameters()
        # self.lin.reset_parameters()
        # for fc in self.fcs:
        #     fc.reset_parameters()
        

    def forward(self, ts, x):
        all_ts = self.cwt(ts) # [band, bz, N, T]
        emb_list = []


        for i in range(1+self.m):
            if i == 0:
                feat = x
                adj = get_Pearson_fc(x, self.threshold)
            else:
                ts_tmp = all_ts[i-1]
                ts_tmp = ts_tmp.permute(0, 2, 1)
                feat = get_network(ts_tmp)
                adj = get_Pearson_fc(feat, self.threshold)

            encoded_feat = self.graph_encoder(feat, adj)
            encoded_feat = feat + self.encoder_dropout(encoded_feat)
            pool = self.pool(adj, encoded_feat)
            # pool = encoded_feat

            mean_pool = torch.mean(pool, dim=1)
            max_pool = torch.max(pool, dim=1)[0]
            global_pool = torch.cat([mean_pool, max_pool], dim=1)
            emb_list.append(global_pool)

        # Merge all bands along the node dimension.
        band, bz, N, T = all_ts.shape
        scale_ts = all_ts.permute(1, 2, 0, 3).contiguous().reshape(bz, N * band, T)
        scale_feat = get_network(scale_ts.permute(0, 2, 1))
        scale_adj = get_Pearson_fc(scale_feat, self.threshold)

        scale_encoded_feat = self.scale_graph_encoder(scale_feat, scale_adj)
        scale_encoded_feat = scale_feat + self.encoder_dropout(scale_encoded_feat)
        scale_pool = self.scale_pool(scale_adj, scale_encoded_feat)
        # scale_pool = scale_encoded_feat

        scale_mean_pool = torch.mean(scale_pool, dim=1)
        scale_max_pool = torch.max(scale_pool, dim=1)[0]
        scale_global_pool = torch.cat([scale_mean_pool, scale_max_pool], dim=1)
        scale_global_pool = self.scale_proj(scale_global_pool)
        emb_list.append(scale_global_pool)

        embs = torch.stack(emb_list, dim=1) # [bz, 1 + band + 1, 2*d]
        emb, att = self.attention(embs)     # [bz, 2*d]
        # emb = embs.mean(dim=1)

        z = self.fc(emb)
        return z
