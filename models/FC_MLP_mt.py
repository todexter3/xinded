#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time : 2023/4/12 13:20
# @Author : hjh
# @File : MLP.py
# @Software: PyCharm

import torch
import torch.nn as nn
import torch.nn.functional as F
# from layers.Autoformer_EncDec import series_decomp
from torch import Tensor
class RMSNorm(nn.Module):
  def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(hidden_size))
  
  def _norm(self, hidden_states: Tensor) -> Tensor:
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    return hidden_states * torch.rsqrt(variance + self.eps)
  
  def forward(self, hidden_states: Tensor) -> Tensor:
    return self.weight * self._norm(hidden_states.float()).type_as(hidden_states)

class Model(nn.Module):
    def __init__(self, configs):
        """
        individual: Bool, whether shared model among different variates.
        """
        super(Model, self).__init__()
        self.inputs_dim = configs.enc_in
        self.hidden_dim = configs.MLP_hidden
        self.outputs_dim = configs.pred_len
        self.activation_name = configs.activation
        # self.feature_group = [[0],[1],[2],[3],[4],[5],[6],[7],[8]]
        if configs.data_path == '/data/stock_daily_2005_2021.feather':
            self.feature_group = [[0],[1,2,3,4,5],[6],[7],[8]] # 1,5,1,1,1
        else:
            self.feature_group = [[0],[1],[2,3,4,5,6],[7],[8]] # 1,1,5,1,1分组
        # self.feature_group = [[0,1,2,3,4,5,6,7,8]]
        self.fea_fusion = nn.ModuleList()
        for i in range(len(self.feature_group)):
            mlp = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.GELU())
        # for i in range(len(self.feature_group)):
        #     mlp = nn.Sequential(nn.Flatten(-2),  # 展平
        #         nn.Linear(len(self.feature_group[i]) * self.hidden_dim, self.hidden_dim//2),
        #         nn.GELU(),
        #         nn.Linear(self.hidden_dim//2, self.hidden_dim//4),
        #         nn.GELU())
            self.fea_fusion.append(mlp)
        self.mlp_block = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim*2),
                nn.GELU(),
                nn.Linear(self.hidden_dim*2, self.hidden_dim*4),
                nn.GELU(),
                nn.Linear(self.hidden_dim*4, self.hidden_dim*2),
                nn.GELU(),
                nn.Linear(self.hidden_dim*2, self.hidden_dim),
                nn.GELU())
        self.down = nn.Linear(self.hidden_dim*2, self.hidden_dim)
        self.mlp_block2 = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim*2),
            nn.GELU(),
            nn.Linear(self.hidden_dim*2, self.hidden_dim),
            nn.GELU()
        )

        # self.projection = nn.Linear(self.hidden_dim//4*len(self.feature_group), int(configs.pred_len))
        self.projection = nn.Linear(configs.enc_in*self.hidden_dim, int(configs.pred_len))
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.weight_std = configs.weight_std
        if self.task_name == 'classification' or self.task_name == 'anomaly_detection' or self.task_name == 'imputation':
            self.pred_len = configs.seq_len
        else:
            self.pred_len = configs.pred_len

        self.norm = RMSNorm(self.hidden_dim)
        self.Linear_1 = nn.Linear(self.seq_len, self.hidden_dim)
        self.flatten = nn.Flatten(start_dim=-2)
        self._select_activation(self.activation_name)

        if self.task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                configs.enc_in * configs.seq_len, configs.num_class)

        if self.task_name == 'multiple_regression':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            # self.out_ = nn.Linear(
            #     self.hidden_dim[-1], configs.output_channels)
    def _select_activation(self, _select_activation):
        if _select_activation == "relu":
            self.activation = nn.ReLU(inplace=True)
        elif _select_activation == 'tanh':
            self.activation = nn.Tanh()
        elif _select_activation == 'elu':
            self.activation = nn.ELU()
        elif _select_activation == 'leaky_relu':
            self.activation = nn.LeakyReLU()
        elif _select_activation == 'gelu':
            self.activation = nn.GELU()
        elif _select_activation == 'prelu':
            self.activation = nn.PReLU()
        else:
            self.activation = nn.Sigmoid()

    # def regression(self, x_enc):
    #     x = x_enc.permute(0,2,1)
    #     x = self.Linear_1(x)
    #     x_out = None
    #     for index in range(len(self.fea_fusion)):
    #         if index == 0:
    #             x_out = self.fea_fusion[index](x[:,self.feature_group[index],:])
    #         else:
    #             x_out = torch.hstack([x_out, self.fea_fusion[index](x[:,self.feature_group[index],:])])
    #     # output = self.flatten(x_out)
    #     output = self.projection(x_out)
    #     # output = self.out_(output)
    #     # output = output.unsqueeze(-1)
    #     return output
    
    def regression(self, x_enc):
        x = x_enc.permute(0,2,1)
        x = self.Linear_1(x)
        x_out = None
        for index in range(len(self.fea_fusion)):
            if index == 0:
                x_out = self.fea_fusion[index](x[:,self.feature_group[index],:])
            else:
                x_out = torch.hstack([x_out, self.fea_fusion[index](x[:,self.feature_group[index],:])])

        output1 = self.mlp_block(x_out)
        target1 = self.flatten(output1)
        target1 = self.projection(target1)

        x_out = self.norm(x_out)
        output1 = self.norm(output1)
        input2 = torch.cat([x_out, output1], dim=-1)

        output2 = self.down(input2)
        output2 = self.mlp_block(output2)

        target2 = self.flatten(output2)
        target2 = self.projection(target2)

        return target1, target2

    def forward(self, x_enc, mask=None):
        if self.task_name == 'multiple_regression':
            dec_out1, dec_out2 = self.regression(x_enc)
            return dec_out1, dec_out2
        return None
