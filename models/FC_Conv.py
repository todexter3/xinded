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
        self.layers = configs.MLP_layers
        self.hidden_dim = 32 * (2**(self.layers-1))
        self.outputs_dim = configs.pred_len
        self.activation_name = configs.activation
        # self.feature_group = [[0],[1],[2],[3],[4],[5],[6],[7],[8]]

        if configs.data_path == '/data/stock_daily_2005_2021.feather':
            self.feature_group = [[0],[1,2,3,4,5],[6],[7],[8]] # 1,5,1,1,1
        else:
            self.feature_group = [[0],[1],[2,3,4,5,6],[7],[8]] # 1,1,5,1,1分组

        # self.feature_group = [[0,1,2,3,4,5,6,7,8]]
        self.kernel_size = configs.kernel_size
        self.max_depth = configs.MLP_layers
        self.padding = (self.kernel_size - 1) // 2
        self.Conv1 = nn.Conv1d(in_channels=1, out_channels=configs.d_model,kernel_size=self.kernel_size, stride=1,padding=self.padding)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2, padding=0)
        self.fea_fusion = nn.ModuleList()
        for i in range(len(self.feature_group)):
            layers = []
            in_channels = len(self.feature_group[i]) * configs.d_model  # 输入通道数
            out_channels = configs.d_model // 2  # 第一层的输出通道数
            for i in range(self.max_depth):
                # 每层的卷积层和池化层
                layers.append(nn.Conv1d(in_channels=in_channels,
                                        out_channels=out_channels,
                                        kernel_size=self.kernel_size,
                                        stride=1,
                                        padding=self.padding))
                layers.append(nn.Dropout(configs.dropout))
                layers.append(nn.MaxPool1d(kernel_size=2, stride=2, padding=0))
                layers.append(nn.GELU())
                # 更新输入通道数和输出通道数，输出通道数逐层减半
                in_channels = out_channels
                out_channels = out_channels // 2  # 每层的输出通道数减半
            mlp = nn.Sequential(*layers)
            self.fea_fusion.append(mlp)
        self.projection = nn.Conv2d(in_channels=1,out_channels=1,kernel_size=self.kernel_size, stride=1,padding=self.padding)

        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.weight_std = configs.weight_std
        if self.task_name == 'classification' or self.task_name == 'anomaly_detection' or self.task_name == 'imputation':
            self.pred_len = configs.seq_len
        else:
            self.pred_len = configs.pred_len

        self.out_ = nn.Linear(self.seq_len//2**(self.max_depth+1)*configs.d_model//(2**self.max_depth)*len(self.feature_group), self.pred_len)
        self._select_activation(self.activation_name)

        if self.task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                configs.enc_in * configs.seq_len, configs.num_class)

        if self.task_name == 'multiple_regression' or self.task_name == 'predict_feature':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.out_ = nn.Linear(
                self.seq_len // 2 ** (self.max_depth + 1) * configs.d_model // (2 ** self.max_depth) * len(
                    self.feature_group), self.pred_len)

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
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev
        x = x_enc.permute(0,2,1)
        conv_outputs = []
        batch_size, num_features, seq_length = x.size()
        # 对每个维度进行卷积
        for i in range(num_features):
            # 取出第i维度的数据，并添加一个维度使其成为 (batch_size, 1, seq_length)
            feature = x[:, i:i + 1, :]  # shape: (batch_size, 1, seq_length)
            conv_out = self.Conv1(feature)  # 进行卷积
            out = self.pool1(conv_out)
            out = self.activation(out)
            conv_outputs.append(out)  # 保存卷积输出

        # 将所有维度的输出拼接起来，形状为 (batch_size, num_features * output_channels, seq_length)
        conv_outputs = torch.stack(conv_outputs, dim=1)  # shape: (batch_size, 16 * num_features, seq_length)
        x_out = None
        for index in range(len(self.fea_fusion)):
            input = conv_outputs[:,self.feature_group[index],:]
            input = input.reshape(batch_size,-1,conv_outputs.shape[-1])
            if index == 0:
                x_out = self.fea_fusion[index](input)
            else:
                x_out = torch.hstack([x_out, self.fea_fusion[index](input)])
        x_out = x_out.unsqueeze(-1)
        x_out = x_out.permute(0,3,1,2)
        output = self.projection(x_out)
        output = output.reshape(batch_size,-1)
        output = self.out_(output)
        return output

    def forward(self, x_enc, mask=None):
        if self.task_name == 'multiple_regression' or self.task_name == 'predict_feature':
            # label_scale = label_scale.float().to(x_enc.device)
            dec_out = self.regression(x_enc)
            # means = label_scale.mean(1, keepdim=True).detach()
            # stdev = torch.sqrt(
            #     torch.var(label_scale, dim=1, keepdim=True, unbiased=False) + 1e-5)
            # dec_out = dec_out * \
            #           (stdev.repeat(1, dec_out.size(1), 1))
            # dec_out = dec_out + \
            #           (means.repeat(1, dec_out.size(1), 1))
            return dec_out  # [B, N]
        return None
