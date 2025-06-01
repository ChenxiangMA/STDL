import logging
import torch.nn as nn

from .configs import network_config, aux_network_config


cfg = {
    # 'vgg11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'vgg11': [128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'vgg13': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512],
    'vgg16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512],
    'vgg19': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512],
}

class AuxClassifier_VGG(nn.Module):
    def __init__(self, layer_index=0, aux_net_index_dict=None, ds_scale=None,
                 net_dim=None, spiking_neuron=None, class_num=10, net_config='mem', args=None):
        super(AuxClassifier_VGG, self).__init__()
        self.args = args
        self.criterion = nn.CrossEntropyLoss()

        if net_config == 'mem':
            aux_layer_index = aux_net_index_dict[layer_index]
            aux_net = []
            prev_index = layer_index
            for index_i in aux_layer_index:
                num_pool = ds_scale[index_i] - ds_scale[prev_index]
                if num_pool >= 1:
                    aux_net.append(nn.AvgPool2d(2**(num_pool), 2**(num_pool)))
                aux_net.extend([nn.Conv2d(net_dim[prev_index], net_dim[index_i], kernel_size=3, padding=1),
                                nn.BatchNorm2d(net_dim[index_i]),
                                spiking_neuron(),
                                ])

                prev_index = index_i

            aux_net.extend([nn.AdaptiveAvgPool2d((1, 1)),
                            nn.Flatten(),
                            nn.Linear(net_dim[prev_index], class_num)
                            ])
            self.head = nn.Sequential(*aux_net)

        if net_config == 'ELL':
            logging.info("CIFAR10DVS VGG11**************************************")
            from tools import get_pool_layer
            avg_pool, dim_in_decoder = get_pool_layer(net_dim[layer_index], int(128 // 2**(ds_scale[layer_index]-1)), 512)
            self.head = nn.Sequential(
                avg_pool,
                nn.Flatten(),
                nn.Linear(dim_in_decoder, class_num)
            )
        if net_config == 'DECOLLE':
            logging.info("CIFAR10DVS VGG11**************************************")
            from tools import get_pool_layer
            avg_pool, dim_in_decoder = get_pool_layer(net_dim[layer_index], int(128 // 2**(ds_scale[layer_index]-1)), 512)
            linear_layer = nn.Linear(dim_in_decoder, class_num)
            logging.info("Disable gradients of local aux head")
            linear_layer.weight.requires_grad = False
            linear_layer.bias.requires_grad = False
            self.head = nn.Sequential(
                avg_pool,
                nn.Flatten(),
                linear_layer
            )

    def forward(self, x, target=None):
        x = self.head(x)
        loss = self.criterion(x, target)
        return loss

class LocalVGG(nn.Module):
    def __init__(self, arch, class_num=10,
                 spiking_neuron=None,
                 local_module_num=1,
                 aux_net_config='0c1f',
                 rule='ell',
                 image_size=32,
                 args=None,
                 **kwargs,
                 ):
        super(LocalVGG, self).__init__()
        self.args = args
        self.local_module_num = local_module_num
        self.rule = rule
        self.depth_of_net = len(cfg[arch])
        self.features = self._make_layers(cfg[arch], spiking_neuron)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, class_num)
        self.criterion_ce = nn.CrossEntropyLoss()
        if local_module_num == 1:
            self.net_config = []
            aux_net_index_dict = []
        else:
            self.net_config = network_config[arch][rule]
            assert len(self.net_config) + 1 == local_module_num
            aux_net_index_dict = aux_network_config[arch][rule]
            logging.info(f"net_config: {self.net_config}")
            logging.info(f"aux_net_index_list: {aux_net_index_dict}")
        net_dim = network_config[arch]['net_dim']
        ds_scale = network_config[arch]['ds_scale']

        for item in self.net_config:
            layer_num, layer_index = item
            exec('self.aux_classifier_' + str(layer_num) +
                 '= AuxClassifier_VGG(layer_index=layer_index, aux_net_index_dict=aux_net_index_dict, ds_scale=ds_scale,'
                  'net_dim=net_dim, spiking_neuron=spiking_neuron, class_num=class_num, net_config=aux_net_config, args=args)')



    def forward(self, img, target=None):
        local_module_i = 0
        x = img
        for layer_i in range(self.depth_of_net):
            x = self.features[layer_i](x)
            if local_module_i <= self.local_module_num - 2 and self.net_config[local_module_i][0] == layer_i:
                local_loss = eval('self.aux_classifier_' + str(layer_i))(
                    x, target)
                if self.training:
                    local_loss.backward()
                del local_loss
                x = x.detach()
                local_module_i += 1
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        loss = self.criterion_ce(x, target)
        if self.training:
            loss.backward()
        return x



    def _make_layers(self, cfg, spiking_neuron):
        layers = []
        if self.args.dataset in ['cifar10dvs', 'dvsgesture']:
            in_channels = 2
        else:
            in_channels = 3
        for x in cfg:
            if x == 'M':
                layers += [nn.AvgPool2d(kernel_size=2, stride=2)]
            else:
                layers += [BasicLayer(in_channels, x, spiking_neuron)]
                in_channels = x
        return nn.ModuleList(layers)

class BasicLayer(nn.Module):

    def __init__(self, in_channels, out_channels, spiking_neuron):
        super(BasicLayer, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.spk = spiking_neuron()


    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.spk(out)
        return out



def spk_vgg11(**kwargs):
    return LocalVGG(arch='vgg11', **kwargs)

def spk_vgg13(**kwargs):
    return LocalVGG(arch='vgg13', **kwargs)

def spk_vgg16(**kwargs):
    return LocalVGG(arch='vgg16', **kwargs)

def spk_vgg19(**kwargs):
    return LocalVGG(arch='vgg19', **kwargs)