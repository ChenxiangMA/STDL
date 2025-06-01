import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

from .configs import network_config, aux_network_config


def conv3x3(in_planes, out_planes, stride=1):
    " 3x3 convolution with padding "
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, dropout_rate=0, spiking_neuron=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.spk1 = spiking_neuron(bn=self.bn1)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.spk2 = spiking_neuron(bn=self.bn2)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.spk1(out)
        out = self.conv2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.spk2(out)
        return out


class SEW_BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, dropout_rate=0, spiking_neuron=None):
        super(SEW_BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.spk1 = spiking_neuron(bn=self.bn1)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.spk2 = spiking_neuron(bn=self.bn2)
        self.downsample = downsample
        if self.downsample is not None:
            self.downsample_spk = spiking_neuron()
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.spk1(out)

        out = self.conv2(out)
        out = self.spk2(out)
        if self.downsample is not None:
            residual = self.downsample_spk(self.downsample(x))

        out = residual + out
        return out


class AuxNetwork(nn.Module):
    def __init__(self, inplanes, net_config='1c2f', aux_net_index_dict=None, class_num=10, widen=1, feature_dim=128, hidden_dim=1024,
                 layer_index=0, aux_net_depth=3, net_dim=None, image_size=32, spiking_neuron=None, arch=None, block=None, dropout_rate=0.0):
        super(AuxNetwork, self).__init__()
        self.criterion = nn.CrossEntropyLoss()
        self.fc_out_channels = class_num
        if net_config == 'ELL':
            from tools import get_pool_layer
            if arch == 'resnet34':
                self.head = nn.Sequential(
                    nn.Flatten(),
                    nn.AdaptiveAvgPool1d(hidden_dim),
                    nn.Linear(hidden_dim, self.fc_out_channels)
                )
            elif arch == 'resnet19':
                avg_pool, dim_in_decoder = get_pool_layer(inplanes, int(image_size // int(inplanes // 128)), hidden_dim)
                self.head = nn.Sequential(
                    avg_pool,
                    nn.Flatten(),
                    nn.Linear(dim_in_decoder, self.fc_out_channels)
                )
            elif arch == 'resnet18':
                avg_pool, dim_in_decoder = get_pool_layer(inplanes, int(image_size // int(inplanes // 64)), hidden_dim)
                self.head = nn.Sequential(
                    avg_pool,
                    nn.Flatten(),
                    nn.Linear(dim_in_decoder, self.fc_out_channels)
                )
            else:
                print(f"arch: {arch}")
                raise NotImplementedError
        if net_config == 'DECOLLE':
            from tools import get_pool_layer
            if arch == 'resnet34':
                linear_layer = nn.Linear(hidden_dim, self.fc_out_channels)
                logging.info("Disable gradients of local aux head")
                linear_layer.weight.requires_grad = False
                linear_layer.bias.requires_grad = False
                self.head = nn.Sequential(
                    nn.Flatten(),
                    nn.AdaptiveAvgPool1d(hidden_dim),
                    linear_layer
                )
            elif arch == 'resnet19':
                avg_pool, dim_in_decoder = get_pool_layer(inplanes, int(image_size // int(inplanes // 128)), hidden_dim)
                linear_layer = nn.Linear(dim_in_decoder, self.fc_out_channels)
                logging.info("Disable gradients of local aux head")
                linear_layer.weight.requires_grad = False
                linear_layer.bias.requires_grad = False
                self.head = nn.Sequential(
                    avg_pool,
                    nn.Flatten(),
                    linear_layer
                )
            elif arch =='resnet18':
                avg_pool, dim_in_decoder = get_pool_layer(inplanes, int(image_size // int(inplanes // 64)), hidden_dim)
                linear_layer = nn.Linear(dim_in_decoder, self.fc_out_channels)
                logging.info("Disable gradients of local aux head")
                linear_layer.weight.requires_grad = False
                linear_layer.bias.requires_grad = False
                self.head = nn.Sequential(
                    avg_pool,
                    nn.Flatten(),
                    linear_layer
                )
            else:
                print(f"arch: {arch}")
                raise NotImplementedError
        if net_config == 'mem':
            aux_layer_index = aux_net_index_dict[layer_index]
            aux_net = []
            for index_i in aux_layer_index:
                assert net_dim[index_i] >= inplanes

                num_pool = int(torch.log2(torch.tensor(int(net_dim[index_i] // inplanes))))
                if num_pool > 1:
                    stride = 2
                    aux_net.append(nn.AvgPool2d(2**(num_pool-1), 2**(num_pool-1)))
                elif num_pool == 1:
                    stride = 2
                else:
                    stride = 1
                aux_net.append(self._make_layer(inplanes, net_dim[index_i], stride=stride,
                                                spiking_neuron=spiking_neuron, block=block, dropout_rate=dropout_rate))
                inplanes = net_dim[index_i]

            aux_net.extend([nn.AdaptiveAvgPool2d((1, 1)),
                            nn.Flatten(),
                            nn.Linear(inplanes, self.fc_out_channels)
                            ])
            self.head = nn.Sequential(*aux_net)

        if net_config == '0c1f':
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(int(net_dim[layer_index + 1] * widen), self.fc_out_channels),
            )

    def _make_layer(self, inplanes, planes, stride=1, spiking_neuron=None, block=None, dropout_rate=0.0):
        # block = SEW_BasicBlock
        # block = BasicBlock
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion)
            )

        return block(inplanes, planes, stride, downsample, spiking_neuron=spiking_neuron, dropout_rate=dropout_rate)

    def forward(self, x, target=None):
        x = self.head(x)
        loss = self.criterion(x, target)
        return loss



class LocalResNet_imagenet(nn.Module):
    def __init__(self, block, layers, class_num=10,
                 wide_list=(16, 16, 32, 64), dropout_rate=0, spiking_neuron=None,
                 arch='resnet18', local_module_num=1,
                 aux_net_config='0c1f',
                 aux_net_config_aux_loss='2c',
                 aux_net_widen=1,
                 aux_net_widen_aux_loss=1,
                 aux_net_feature_dim=128,
                 hidden_dim=1024,
                 hidden_dim_aux_loss=1024,
                 rule='ell',
                 aux_net_depth=1,
                 image_size=32,
                 args=None,
                 ):
        super(LocalResNet_imagenet, self).__init__()
        assert arch in ['resnet34']
        self.args = args
        self.inplanes = wide_list[0]
        self.dropout_rate = dropout_rate
        self.feature_num = wide_list[-1]
        self.class_num = class_num
        self.local_module_num = local_module_num
        assert len(layers) in [3, 4]
        self.all_layers = [1] + layers
        self.rule = rule
        logging.info(f"net_config: {aux_net_config}")
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.inplanes)
        self.spk1 = spiking_neuron(bn=self.bn1)
        self.maxpool = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, wide_list[1], layers[0], spiking_neuron=spiking_neuron)
        self.layer2 = self._make_layer(block, wide_list[2], layers[1], stride=2, spiking_neuron=spiking_neuron)
        self.layer3 = self._make_layer(block, wide_list[3], layers[2], stride=2, spiking_neuron=spiking_neuron)
        if len(layers) == 4:
            self.layer4 = self._make_layer(block, wide_list[4], layers[3], stride=2, spiking_neuron=spiking_neuron)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)),
                                        nn.Flatten(),
                                        nn.Linear(self.feature_num, self.class_num))

        self.criterion_ce = nn.CrossEntropyLoss()
        if local_module_num == 1:
            self.net_config = []
            self.aux_net_index_dict = []
        else:
            self.net_config = network_config[arch][rule]
            assert  len(self.net_config) + 1 == local_module_num
            self.aux_net_index_dict = aux_network_config[arch][rule]
            logging.info(f"net_config: {self.net_config}")
            logging.info(f"aux_net_index_list: {self.aux_net_index_dict}")

        self.net_dim = network_config[arch]['net_dim']

        for item in self.net_config:
            module_index, layer_index, layer_num = item
            exec('self.aux_classifier_' + str(module_index) + '_' + str(layer_index) +
                 '= AuxNetwork(wide_list[module_index], net_config=aux_net_config, '
                 'aux_net_index_dict=self.aux_net_index_dict, class_num=class_num, '
                 'widen=aux_net_widen, feature_dim=aux_net_feature_dim, hidden_dim=hidden_dim, layer_index=layer_num, '
                 'aux_net_depth=aux_net_depth, net_dim=self.net_dim, image_size=image_size, spiking_neuron=spiking_neuron, arch=arch, block=block)')


    def _make_layer(self, block, planes, blocks, stride=1, spiking_neuron=None):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion)
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, dropout_rate=self.dropout_rate,
                            spiking_neuron=spiking_neuron))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, dropout_rate=self.dropout_rate, spiking_neuron=spiking_neuron))

        return nn.Sequential(*layers)

    def forward(self, img, target):
        x = self.conv1(img)
        x = self.spk1(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        if self.training:
            local_loss = self.aux_classifier_1_2(x, target)
            local_loss.backward()
            x = x.detach()
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.classifier(x)

        loss = self.criterion_ce(x, target)
        if self.training:
            loss.backward()
        return x




class LocalResNet(nn.Module):
    def __init__(self, block, layers, class_num=10,
                 wide_list=(16, 16, 32, 64), dropout_rate=0, spiking_neuron=None,
                 arch='resnet18', local_module_num=1,
                 aux_net_config='0c1f',
                 aux_net_config_aux_loss='2c',
                 aux_net_widen=1,
                 aux_net_widen_aux_loss=1,
                 aux_net_feature_dim=128,
                 hidden_dim=1024,
                 hidden_dim_aux_loss=1024,
                 rule='ell',
                 aux_net_depth=1,
                 image_size=32,
                 args=None,
                 ):
        super(LocalResNet, self).__init__()
        assert arch in ['resnet18', 'resnet19', 'resnet34']
        self.args = args
        self.dropout_rate = dropout_rate
        self.inplanes = wide_list[0]
        self.feature_num = wide_list[-1]
        self.class_num = class_num
        self.local_module_num = local_module_num
        assert len(layers) in [3, 4]
        self.all_layers = [1] + layers
        self.rule = rule
        logging.info(f"net_config: {aux_net_config}")
        self.aux_net_config = aux_net_config
        if args.dataset in ['cifar10dvs', 'hardvs', 'gaitday', 'dvsgesture', 'gaitnight']:
            data_num_channels = 2
        else:
            data_num_channels = 3
        self.conv1 = nn.Conv2d(data_num_channels, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.inplanes)
        self.spk1 = spiking_neuron(bn=self.bn1)
        if args.dataset == 'hardvs':
            self.maxpool = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        else:
            self.maxpool = None
        self.layer1 = self._make_layer(block, wide_list[1], layers[0], spiking_neuron=spiking_neuron)
        self.layer2 = self._make_layer(block, wide_list[2], layers[1], stride=2, spiking_neuron=spiking_neuron)
        self.layer3 = self._make_layer(block, wide_list[3], layers[2], stride=2, spiking_neuron=spiking_neuron)
        if len(layers) == 4:
            self.layer4 = self._make_layer(block, wide_list[4], layers[3], stride=2, spiking_neuron=spiking_neuron)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.feature_num, self.class_num)
        self.criterion_ce = nn.CrossEntropyLoss()
        if local_module_num == 1:
            self.net_config = []
            self.aux_net_index_dict = []
        else:
            self.net_config = network_config[arch][rule]
            assert  len(self.net_config) + 1 == local_module_num
            self.aux_net_index_dict = aux_network_config[arch][rule]
            logging.info(f"net_config: {self.net_config}")
            logging.info(f"aux_net_index_list: {self.aux_net_index_dict}")

        self.net_dim = network_config[arch]['net_dim']

        for item in self.net_config:
            module_index, layer_index, layer_num = item

            exec('self.aux_classifier_' + str(module_index) + '_' + str(layer_index) +
                 '= AuxNetwork(wide_list[module_index], net_config=aux_net_config, '
                 'aux_net_index_dict=self.aux_net_index_dict, class_num=class_num, '
                 'widen=aux_net_widen, feature_dim=aux_net_feature_dim, hidden_dim=hidden_dim, layer_index=layer_num, '
                 'aux_net_depth=aux_net_depth, net_dim=self.net_dim, image_size=image_size, spiking_neuron=spiking_neuron, arch=arch, block=block, dropout_rate=self.dropout_rate)')

        # for m in self.modules():
        #     if isinstance(m, nn.Conv2d):
        #         n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
        #         m.weight.data.normal_(0, math.sqrt(2. / n))
        #     elif isinstance(m, nn.BatchNorm2d):
        #         m.weight.data.fill_(1)
        #         m.bias.data.zero_()


    def _make_layer(self, block, planes, blocks, stride=1, spiking_neuron=None):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion)
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample,
                            spiking_neuron=spiking_neuron))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, spiking_neuron=spiking_neuron))

        return nn.Sequential(*layers)


    def forward(self, img, target):
        local_module_i = 0

        for stage_i in range(len(self.all_layers)):
            for layer_i in range(self.all_layers[stage_i]):
                if stage_i == 0:
                    assert layer_i == 0
                    x = self.conv1(img)
                    x = self.spk1(x)
                    if self.maxpool is not None:
                        x = self.maxpool(x)
                else:
                    x = eval('self.layer' + str(stage_i))[layer_i](x)

                if local_module_i <= self.local_module_num - 2:
                    if self.net_config[local_module_i][0] == stage_i and self.net_config[local_module_i][1] == layer_i:
                        local_loss = eval('self.aux_classifier_' + str(stage_i) + '_' + str(layer_i))(
                            x, target)
                        if self.training:
                            local_loss.backward()
                        x = x.detach()
                        local_module_i += 1

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        loss = self.criterion_ce(x, target)
        if self.training:
            loss.backward()

        return x


def spk_resnet18(**kwargs):
    model = LocalResNet(BasicBlock, [2, 2, 2, 2], wide_list=(64, 64, 128, 256, 512), arch='resnet18', **kwargs)
    return model

def spk_resnet19(**kwargs):
    model = LocalResNet(BasicBlock, [3, 3, 2], wide_list=(128, 128, 256, 512), arch='resnet19', **kwargs)
    return model

def spk_resnet34(**kwargs):
    model = LocalResNet_imagenet(SEW_BasicBlock, [3, 4, 6, 3], wide_list=(64, 64, 128, 256, 512), arch='resnet34', **kwargs)
    return model
