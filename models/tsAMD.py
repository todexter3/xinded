import torch
import torch.nn as nn

from models.common import RevIN
from models.common import DDI
from models.common import MDM
from models.tsmoe import AMS


class Model(nn.Module):
    """Implementation of AMD."""

    def __init__(self, configs):
        super(Model, self).__init__()
        input_shape = (configs.seq_len, configs.enc_in)
        pred_len = configs.pred_len
        dropout = configs.dropout
        n_block = configs.n_block
        patch = configs.patch_len
        k = configs.mix_layer_num
        c  = configs.mix_layer_scale
        alpha = configs.alpha
        self.target_slice = slice(0, None)
        self.enc_in = configs.enc_in
        self.norm = True
        layernorm = True

        if self.norm:
            self.rev_norm = RevIN(input_shape[-1])

        self.pastmixing = MDM(input_shape, k=k, c=c, layernorm=layernorm)

        self.fc_blocks = nn.ModuleList([DDI(input_shape, dropout=dropout, patch=patch, alpha=alpha, layernorm=layernorm)
                                        for _ in range(n_block)])

        self.moe = AMS(input_shape, pred_len, ff_dim=1024, dropout=dropout, num_experts=8, top_k=2)

        self.flatten = nn.Flatten(start_dim=-2)
        self.dropout = nn.Dropout(configs.dropout)
        self.projection = nn.Linear(
            configs.pred_len * configs.enc_in, configs.pred_len)

    def forward(self, x):
        # [batch_size, seq_len, feature_num]

        # layer norm
        if self.norm:
            x = self.rev_norm(x, 'norm')
        # [batch_size, seq_len, feature_num]

        # [batch_size, seq_len, feature_num]
        x = torch.transpose(x, 1, 2)
        # [batch_size, feature_num, seq_len]

        time_embedding = self.pastmixing(x)

        for fc_block in self.fc_blocks:
            x = fc_block(x)

        # MOE
        x, moe_loss = self.moe(x, time_embedding)  #输入两个部分一个是做完ddi（patch）的数据，一个是多尺度融合后的数据 seq_len -> pred_len

        # [batch_size, feature_num, pred_len]
        x = torch.transpose(x, 1, 2)
        # [batch_size, pred_len, feature_num]

        if self.norm:
            x = self.rev_norm(x, 'denorm', self.target_slice)
        # [batch_size, pred_len, feature_num]

        # if self.target_slice:
            x = x[:, :, self.target_slice]
        output = self.flatten(x)
        output = self.dropout(output)
        output = output.reshape(output.shape[0], -1)
        output = self.projection(output)  # (batch_size, 1)

        return output, moe_loss