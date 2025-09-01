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
        self.configs = configs
        self.task_name = configs.task_name
        self.MLP_layers = configs.MLP_layers
        self.fea_fusion = nn.ModuleList()
        self.Linear_1 = nn.Linear(configs.seq_len, self.hidden_dim)

        # self.flatten = nn.Flatten(-2)
        self.lstms = nn.ModuleList([
            nn.LSTM(
                input_size=len(self.feature_group[i]),
                hidden_size=self.hidden_dim,
                num_layers=self.MLP_layers,
                batch_first=True
            ) for i in range(len(self.feature_group))
        ])
        self.projection = nn.Linear(self.hidden_dim * len(self.feature_group) , self.outputs_dim) # * configs.seq_len
        self.dropout = nn.Dropout(configs.dropout)

    def regression(self, x_enc):
        # 确保输入形状为 (batch, seq_len, channels)
        if x_enc.size(1) != self.configs.seq_len:
            x_enc = x_enc.permute(0, 2, 1)
        group_outputs = []
        for i, group in enumerate(self.feature_group):
            group_x = x_enc[:, :, group]  # (batch, seq, C)
            lstm_out, _ = self.lstms[i](group_x)  # (batch, seq, dim)
            last_step = lstm_out[:, -1, :]  # (batch, dim)
            group_outputs.append(last_step)
            # group_outputs.append(lstm_out)
        
        # 拼接所有组的输出
        combined = torch.cat(group_outputs, dim=-1)  # (batch, dim*5)
        
        # 应用Dropout和投影
        # combined = self.flatten(combined)
        combined = self.dropout(combined)
        output = self.projection(combined)
        return output

    def forward(self, x_enc):
        if self.task_name == 'multiple_regression':
            dec_out = self.regression(x_enc)
            return dec_out  # [B, N]
        return None
