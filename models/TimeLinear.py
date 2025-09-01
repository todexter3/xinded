
import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Autoformer_EncDec import series_decomp
from layers.Embed import DataEmbedding_wo_pos, DataEmbedding
from layers.StandardNorm import Normalize


class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channel_independence = configs.channel_independence
        self.enc_in = configs.enc_in

        # self.enc_embedding = DataEmbedding(configs.enc_in, configs.d_model, configs.embed, configs.freq,
        #                                               configs.dropout)
        # self.enc_embedding_no_pos = DataEmbedding_wo_pos(configs.enc_in, configs.d_model, configs.embed, configs.freq,
        #                                               configs.dropout)
        self.linear1 = nn.Linear(configs.enc_in, configs.d_model)
        self.layer = configs.e_layers
        
        if self.task_name == 'multiple_regression':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                configs.d_model * configs.seq_len, configs.output_channels)

    def regression(self, x_enc, x_mark_enc):

        # embedding
        # enc_out = self.enc_embedding(x_enc, None)  # [B,T,C]
        enc_out = self.linear1(x_enc)

        # Output
        output = self.act(enc_out)
        output = self.dropout(output) # (batch_size, seq_length ,d_model)
        # zero-out padding embeddings
        output = output.reshape(output.shape[0], -1) # (batch_size, seq_length*d_model)
        output = self.projection(output)  
        return output # (batch_size, num_classes)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'multiple_regression':
            # dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            dec_out = self.regression(x_enc, None)
            return dec_out        
        else:
            raise ValueError('Other tasks implemented yet')
