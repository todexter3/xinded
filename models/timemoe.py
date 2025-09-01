import torch
from transformers import AutoModelForCausalLM
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


class Model(nn.Module):
    """
    Autoformer is the first method to achieve the series-wise connection,
    with inherent O(LlogL) complexity
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        self.model = AutoModelForCausalLM.from_pretrained(
            '/home/dmz-ai/liruoling/heiyi/layers/Maple728/TimeMoE-200M',
            device_map="cuda",  # use "cpu" for CPU inference, and "cuda" for GPU inference.
            trust_remote_code=True,
        )
        self.flatten = nn.Flatten(-2)
        self.dropout = nn.Dropout(configs.dropout)
        self.fc = nn.Linear(configs.enc_in, self.pred_len)

    def forward(self, x):
        B,S,C = x.size()

        means = x.mean(1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(
            torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x /= stdev

        x = x.reshape(B*C, S)
        output = self.model.generate(x, max_new_tokens=self.pred_len)
        output = output[:, -self.pred_len:]
        output = output.reshape(B,-1,C)
        output = self.flatten(output)
        output = self.dropout(output)
        output = self.fc(output)
        return output

