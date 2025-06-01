from functools import partial

import torch.nn as nn

from models import spk_cifar_resnet_local, spk_cifar_vgg_local
from spk_neuron.neuron import LIFNode
from surrogate_gradient import TriangleSurroGrad
from tools.utils import reset_states
import torch


class SpkModel(nn.Module):
    def __init__(self, args=None):
        super(SpkModel, self).__init__()
        self.time_window = args.time_window
        self.dataset = args.dataset
        spiking_neuron = partial(LIFNode,
                                 decay_factor=args.decay,
                                 v_threshold=args.threshold,
                                 surrogate_function=TriangleSurroGrad.apply,
                                 hard_reset=args.hard_reset,
                                 detach_reset=args.detach_reset,
                                 detach_mem=args.detach_mem,
                                 pos_bn=args.pos_bn)
        self.local_learning = True
        self.encoder = eval(args.arch + '.' + args.net) \
            (spiking_neuron=spiking_neuron,
             class_num=args.num_classes,
             local_module_num=args.local_module_num,
             aux_net_config=args.aux_net_config,
             aux_net_config_aux_loss=args.aux_net_config_aux_loss,
             aux_net_widen=args.aux_net_widen,
             aux_net_widen_aux_loss=args.aux_net_widen_aux_loss,
             aux_net_feature_dim=args.aux_net_feature_dim,
             hidden_dim=args.hidden_dim,
             hidden_dim_aux_loss=args.hidden_dim_aux_loss,
             rule=args.rule,
             aux_net_depth=args.aux_net_depth,
             image_size=args.image_size,
             args=args
             )


    def forward(self, img, target=None):
        reset_states(model=self.encoder)
        if self.dataset in ['gaitday', 'gaitnight']:
            img = img.permute(1, 0, 2, 3, 4).contiguous()
            assert img.size(0) == self.time_window

        for t in range(self.time_window):
            if self.dataset in ['cifar10dvs', 'hardvs', 'gaitday', 'gaitnight'] :
                logits = self.encoder(img[t], target)
            else:
                logits = self.encoder(img, target)
            if t == 0:
                output = logits.detach()
            else:
                output = output + logits.detach()
        return output


