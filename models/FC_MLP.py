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
            # self.feature_group = [[0],[1,2,3,4,5],[6]] # 1,5,1分组
        self.MLP_layers = configs.MLP_layers
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.weight_std = configs.weight_std
        self.Linear_1 = nn.Linear(self.seq_len, self.hidden_dim)
        self.alpha = torch.nn.Parameter(torch.tensor(configs.tau_hat_init))  # 可学习的tau_hat参数

        self.fea_fusion = nn.ModuleList()
        if self.MLP_layers == 3:
            for i in range(len(self.feature_group)):
                mlp = nn.Sequential(nn.Flatten(-2),  # 展平
                    nn.Linear(len(self.feature_group[i]) * self.hidden_dim, self.hidden_dim*2),
                    nn.GELU(),)
                self.fea_fusion.append(mlp)
            self.projection = nn.Linear(self.hidden_dim*2*len(self.feature_group), int(configs.pred_len))
        elif self.MLP_layers == 4:
            for i in range(len(self.feature_group)):
                mlp = nn.Sequential(nn.Flatten(-2),  # 展平
                    nn.Linear(len(self.feature_group[i]) * self.hidden_dim, self.hidden_dim*2),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim*2, self.hidden_dim),
                    nn.GELU(),)
                self.fea_fusion.append(mlp)
            self.projection = nn.Linear(self.hidden_dim*len(self.feature_group), int(configs.pred_len))
            self.projection1 = nn.Linear(self.hidden_dim*len(self.feature_group), int(configs.pred_len))
            self.projection2 = nn.Linear(self.hidden_dim*len(self.feature_group), 2)
        elif self.MLP_layers == 5:
            for i in range(len(self.feature_group)):
                mlp = nn.Sequential(nn.Flatten(-2),  # 展平
                    nn.Linear(len(self.feature_group[i]) * self.hidden_dim, self.hidden_dim*2),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim*2, self.hidden_dim*4),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim*4, self.hidden_dim*2),
                    nn.GELU(),)
                self.fea_fusion.append(mlp)
            self.projection = nn.Linear(self.hidden_dim*2*len(self.feature_group), int(configs.pred_len))
        elif self.MLP_layers == 6:
            for i in range(len(self.feature_group)):
                mlp = nn.Sequential(nn.Flatten(-2),  # 展平
                    nn.Linear(len(self.feature_group[i]) * self.hidden_dim, self.hidden_dim*2),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim*2, self.hidden_dim*4),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim*4, self.hidden_dim*4),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim*4, self.hidden_dim*2),
                    nn.GELU(),)
                self.fea_fusion.append(mlp)
            self.projection = nn.Linear(self.hidden_dim*2*len(self.feature_group), int(configs.pred_len))
        elif self.MLP_layers == 7:
            for i in range(len(self.feature_group)):
                mlp = nn.Sequential(nn.Flatten(-2),  # 展平
                    nn.Linear(len(self.feature_group[i]) * self.hidden_dim, self.hidden_dim*2),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim*2, self.hidden_dim*4),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim*4, self.hidden_dim*4),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim*4, self.hidden_dim*2),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim*2, self.hidden_dim),
                    nn.GELU())
                self.fea_fusion.append(mlp)
            self.projection = nn.Linear(self.hidden_dim*len(self.feature_group), int(configs.pred_len))

        if self.task_name == 'classification' or self.task_name == 'anomaly_detection' or self.task_name == 'imputation':
            self.pred_len = configs.seq_len
        else:
            self.pred_len = configs.pred_len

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

    def regression(self, x_enc):
        x = x_enc.permute(0,2,1)
        x = self.Linear_1(x)
        x_out = None
        for index in range(len(self.fea_fusion)):
            if index == 0:
                x_out = self.fea_fusion[index](x[:,self.feature_group[index],:])
            else:
                x_out = torch.hstack([x_out, self.fea_fusion[index](x[:,self.feature_group[index],:])])

        output = self.projection(x_out)
        return output

    def forward(self, x_enc, mask=None):
        if self.task_name == 'Long_term_forecasting':
            dec_out = self.regression(x_enc)
            return dec_out  # [B, N]
        if self.task_name == 'multiple_regression':
            dec_out = self.regression(x_enc)
            return dec_out  # [B, N]
        return None
