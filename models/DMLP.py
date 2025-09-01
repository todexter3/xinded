#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time : 2023/4/12 13:20
# @Author : hjh
# @File : MLP.py
# @Software: PyCharm

import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Autoformer_EncDec import series_decomp


class Model(nn.Module):
    def __init__(self, configs, individual=True):
        """
        individual: Bool, whether shared model among different variates.
        """
        super(Model, self).__init__()
        self.inputs_dim = configs.enc_in
        self.hidden_dim = configs.MLP_hidden
        self.outputs_dim = configs.pred_len
        self.seq_len = configs.seq_len
        self.weight_std = configs.weight_std
        self.channels = configs.enc_in
        self.individual= individual

        self.activation_name = configs.activation
        self.task_name = configs.task_name

        if self.task_name == 'classification' or self.task_name == 'anomaly_detection' or self.task_name == 'imputation':
            self.pred_len = configs.seq_len
        else:
            self.pred_len = configs.pred_len

        # different Seasonal, Trend
        self.decompsition = series_decomp(configs.moving_avg)  # default:25
        self.Linear_Seasonal = nn.ModuleList()
        self.Linear_Trend = nn.ModuleList()

        for i in range(self.inputs_dim):  # 7
            self.Linear_Seasonal.append(
                nn.Linear(self.seq_len, self.pred_len))
            self.Linear_Trend.append(
                nn.Linear(self.seq_len, self.pred_len))

        self.Linear_ = nn.ModuleList()
        for i in range(len(self.hidden_dim)):
            if i == 0:
                self.Linear_.append(nn.Linear(self.inputs_dim, self.hidden_dim[i]))
            else:
                self.Linear_.append(nn.Linear(self.hidden_dim[i - 1], self.hidden_dim[i]))
        self.out_ = nn.Linear(self.hidden_dim[-1], self.pred_len)
        self._select_activation(self.activation_name)

        if self.task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                configs.enc_in * configs.seq_len, configs.num_class)

        if self.task_name == 'multiple_regression':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                configs.enc_in * configs.seq_len, 1)
        self.apply(self.__init_normal_)

    def __init_normal_(self, m):
        if isinstance(m, nn.LSTM):
            nn.init.xavier_normal_(m.weight_ih_l0)
            nn.init.orthogonal_(m.weight_hh_l0)
            nn.init.constant_(m.bias_ih_l0, 0)
            nn.init.constant_(m.bias_hh_l0, 0)
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.constant_(m.bias, 0)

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

    def encoder(self, x):
        temp = torch.zeros([x.size(0), x.size(1), x.size(2)], dtype=x.dtype).to(x.device)
        if self.individual:
            for i in range(self.channels):
                temp[:, :, i] = self.Linear_Seasonal[i](
                    x[:, :, i])
        else:
            temp = self.Linear_Seasonal(x)
        return temp

    def forecast(self, x_enc):
        return self.encoder(x_enc)

    def imputation(self, x_enc):
        return self.encoder(x_enc)

    def anomaly_detection(self, x_enc):
        return self.encoder(x_enc)

    def classification(self, x_enc):
        enc_out = self.encoder(x_enc)
        # Output
        # (batch_size, seq_length * d_model)
        output = enc_out.reshape(enc_out.shape[0], -1)
        output = self.projection(output)  # (batch_size, num_classes)
        return output

    def regression(self, x_enc):
        x_enc = self.encoder(x_enc)
        for layer in self.Linear_:
            x_enc = layer(x_enc)
            x_enc = self.activation(x_enc)
        output = self.out_(x_enc)
        return output

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':  # or self.task_name == 'multiple_regression':
            dec_out = self.forecast(x_enc)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        if self.task_name == 'imputation':
            dec_out = self.imputation(x_enc)
            return dec_out  # [B, L, D]
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc)
            return dec_out  # [B, L, D]
        if self.task_name == 'classification':
            dec_out = self.classification(x_enc)
            return dec_out  # [B, N]
        if self.task_name == 'multiple_regression':
            dec_out = self.regression(x_enc)
            return dec_out  # [B, N]
        return None




