import torch
import torch.nn as nn
from torch.autograd import Function
from torch_geometric.nn.conv import GATv2Conv, GCNConv, SAGEConv

act_l = nn.ReLU()

class ReverseLayerF(Function):

    @staticmethod
    def forward(ctx, x, alpha=1):
        ctx.alpha = alpha

        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha

        return output, None


class GATv2Model(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=1):
        super(GATv2Model, self).__init__()
        self.conv1 = GATv2Conv(in_channels, hidden_channels, heads=heads)
        self.conv2 = GATv2Conv(hidden_channels * heads, out_channels, heads=1)
        self.l1 = nn.Linear(out_channels, out_channels)
        self.act = act_l

    def forward(self, x, edge_index, if_ln=True):
        x = self.conv1(x, edge_index)
        x = self.act(x)
        x, att = self.conv2(x, edge_index, return_attention_weights=True)
        if if_ln:
            x = self.act(x)
            x = self.l1(x)
        return x


class GCNModel(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GCNModel, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels,)
        self.l1 = nn.Linear(out_channels, out_channels)
        self.act = act_l

    def forward(self, x, edge_index, if_ln=True):
        x = self.conv1(x, edge_index)
        x = self.act(x)
        x = self.conv2(x, edge_index)
        if if_ln:
            x = self.act(x)
            x = self.l1(x)
        return x


class SAGEModel(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(SAGEModel, self).__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.l1 = nn.Linear(out_channels, out_channels)
        self.act = act_l

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.act(x)
        x = self.conv2(x, edge_index)
        x = self.act(x)
        x = self.l1(x)
        return x


class Decoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(Decoder, self).__init__()

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.act = act_l


    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


class Classifier(nn.Module):
    def __init__(self, input_dim, hidden_dim1, hidden_dim2, output_dim):
        super(Classifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.bn1 = nn.BatchNorm1d(hidden_dim1)
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.bn2 = nn.BatchNorm1d(hidden_dim2)
        self.fc3 = nn.Linear(hidden_dim2, output_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.act(x)
        x = self.fc3(x)
        return x


class PredictionModel(nn.Module):
    def __init__(self, latent_dims, hidden_dims, celltype_dims, dropout=0.8):
        super(PredictionModel, self).__init__()
        self.pred = nn.Sequential(
            nn.Linear(latent_dims, hidden_dims),
            nn.LeakyReLU(),
            nn.LayerNorm(hidden_dims),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims, celltype_dims),
        )
        nn.init.kaiming_normal_(self.pred[0].weight)
        nn.init.xavier_uniform_(self.pred[4].weight)

    def forward(self, x):
        return self.pred(x)


class DualChannelSAGEEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, mask, use_gcn='gcn', ratio_times=1.0, h_out=False):
        """
        双通道SAGE编码器：高覆盖基因用MLP，低覆盖基因用SAGE。
        两通道分别编码为 d_high 和 d_low 维（d_high + d_low = out_channels），
        拼接后通过一个线性层进行最终融合映射。

        参数:
        - in_channels: 输入特征总维度（x.shape[1]）
        - hidden_channels: SAGE 中间层维度（用于低覆盖通道）
        - out_channels: 最终节点嵌入维度
        - mask: [in_channels] 的 bool tensor，True 表示高覆盖基因
        """
        super(DualChannelSAGEEncoder, self).__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels

        if mask.shape[0] != in_channels:
            raise ValueError("mask 长度必须等于 in_channels")
        self.register_buffer('mask', mask)

        high_dim = mask.sum().item()
        low_dim = (~mask).sum().item()

        self.high_dim = high_dim
        self.low_dim = low_dim

        dim_ratio = high_dim / (high_dim + low_dim)
        dim_ratio = ratio_times * dim_ratio
        if h_out:
            self.d_high = h_out
        else:
            self.d_high = int(out_channels * dim_ratio)
        self.d_low = out_channels - self.d_high

        mlp_mid = 64
        self.high_coverage_mlp = nn.Sequential(
            nn.Linear(self.high_dim, mlp_mid),
            act_l,
            nn.Linear(mlp_mid, self.d_high),
            act_l
        )
        if use_gcn == 'gcn':
            self.low_coverage_sage = nn.ModuleList([
                GCNConv(self.low_dim, self.hidden_channels),
                GCNConv(self.hidden_channels, self.d_low)
            ])
        elif use_gcn == 'sage':
            self.low_coverage_sage = nn.ModuleList([
                SAGEConv(self.low_dim, self.hidden_channels),
                SAGEConv(self.hidden_channels, self.d_low)
            ])

        self.fusion_linear = nn.Linear(out_channels, out_channels)

    def forward(self, x, edge_index):
        mask = self.mask

        high_features = x[:, mask]      # [N, high_dim]
        low_features = x[:, ~mask]      # [N, low_dim]

        high_emb = self.high_coverage_mlp(high_features)  # [N, d_high]

        low_emb = act_l(self.low_coverage_sage[0](low_features, edge_index))
        low_emb = act_l(self.low_coverage_sage[1](low_emb, edge_index))  # [N, d_low]

        combined = torch.cat([high_emb, low_emb], dim=1)  # [N, out_channels]

        output = self.fusion_linear(combined)  # [N, out_channels]

        return output
