import os
import torch
from models import FC_MLP_layer,PatchTST_C_group, DLinear, PatchTST, MLP, FITS, FC_Conv, FC_MLP, TimeMixer, multi_target_PatchTST as MTPatchTST, FC_MLP_mt as MTMLP, LSTM, GRU, tsAMD as AMD, PathFormer as Path, \
    multi_head_PatchTST as MHPatchTST, cls_PatchTST as cls_PatchTST, TimeMixerPP, duet_model as DUET, PDF, wpmixer, timemoe, PatchMLP, iTransformer, ModernTCN

class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'DLinear': DLinear,
            'PatchTST': PatchTST,
            'PatchTST_C_group': PatchTST_C_group,
            'MLP': MLP,
            'FC_MLP': FC_MLP,
            'FC_MLP_layer': FC_MLP_layer,
            'FC_Conv': FC_Conv,
            'FITS': FITS,
            'TimeMixer': TimeMixer,
            'MTPatchTST': MTPatchTST,
            'MTMLP': MTMLP,
            'LSTM': LSTM,
            'GRU': GRU,
            'AMD': AMD,
            'Path': Path,
            'MHPatchTST': MHPatchTST,
            'cls_PatchTST': cls_PatchTST,
            'TimeMixerPP': TimeMixerPP,
            'DUET': DUET,
            'PDF':PDF,
            'wpmixer':wpmixer,
            'timemoe':timemoe,
            'PatchMLP':PatchMLP,
            'iTransformer':iTransformer,
            'ModernTCN':ModernTCN
        }

        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        pass
        # if self.args.use_gpu:
        #     # os.environ["CUDA_VISIBLE_DEVICES"] = str(
        #     #     self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
        #     device = torch.device('cuda')
        #     print('Use GPU: cuda:{}'.format(self.args.gpu))
        # else:
        #     device = torch.device('cpu')
        #     print('Use CPU')
        # return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
