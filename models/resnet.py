import os, sys, pdb
import kornia
import torch
import torch.nn as nn
import torch.utils.model_zoo as model_zoo
from torch.nn import functional as F
from torchvision import transforms
import numpy as np

__all__ = ['ResNet', 'HCF', 'hcf']


model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
}


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = conv1x1(inplanes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = conv1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=False) 
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class MultiResolutionFusion(nn.Module):
    def __init__(self, channels_list, fusion_type='concat'):
        super(MultiResolutionFusion, self).__init__()
        self.channels_list = channels_list
        self.num_branches = len(channels_list)
        self.fusion_type = fusion_type
        
        self.concat_align_layers = nn.ModuleList()
        for i in range(self.num_branches):
            align_layer = nn.ModuleList()
            for j in range(self.num_branches):
                if i == j:
                    align_layer.append(None)
                elif i < j:  # 上采样
                    align_layer.append(nn.Upsample(scale_factor=2**(j-i), mode='bilinear', align_corners=False))
                else:  # 下采样
                    conv_layers = []
                    for k in range(i-j):
                        conv_layers.append(nn.Sequential(
                            nn.Conv2d(channels_list[j], channels_list[j], 3, 2, 1, bias=False),
                            nn.BatchNorm2d(channels_list[j]),
                            nn.ReLU(inplace=False)
                        ))
                    align_layer.append(nn.Sequential(*conv_layers))
            self.concat_align_layers.append(align_layer)
        
        # 1x1卷积信息交融和通道调整
        self.concat_fusion_conv = nn.ModuleList()
        for i in range(self.num_branches):
            total_channels = sum(channels_list)  
            self.concat_fusion_conv.append(nn.Sequential(
                nn.Conv2d(total_channels, channels_list[i], 1, bias=False),
                nn.BatchNorm2d(channels_list[i]),
                nn.ReLU(inplace=False)  
            ))
        
        self.relu = nn.ReLU(inplace=False)  
    
    def forward(self, x_list):
        if len(x_list) == 1:
            return x_list
        
        return self._concat_fusion(x_list)
    
    def _concat_fusion(self, x_list):
        out = []
        
        for i in range(self.num_branches):
            # 对齐 
            aligned_features = []
            for j in range(self.num_branches):
                if i == j:
                    aligned_features.append(x_list[j])
                else:
                    # 第j个分支对齐到第i个分支的分辨率
                    aligned = self.concat_align_layers[i][j](x_list[j])
                    aligned_features.append(aligned)
            
            # 拼接
            concatenated = torch.cat(aligned_features, dim=1)
            
            # 1x1卷积融合
            fused = self.concat_fusion_conv[i](concatenated)
            
            # 残差连接 + 激活
            output = self.relu(fused + x_list[i])
            out.append(output)
            
        return out


class HCFBlock(nn.Module):

    def __init__(self, block_type, channels_list, layers_list):
        super(HCFBlock, self).__init__()
        self.num_branches = len(channels_list)
        self.block_type = block_type
        
        # 为每个分辨率分支创建ResNet层
        self.branches = nn.ModuleList()
        for i in range(self.num_branches):
            inplanes = channels_list[i]
            branch_layers = []
            for j in range(layers_list[i]):
                if j == 0:
                    stride = 1
                else:
                    stride = 1
                planes = channels_list[i] // block_type.expansion
                
                downsample = None
                if stride != 1 or inplanes != planes * block_type.expansion:
                    downsample = nn.Sequential(
                        conv1x1(inplanes, planes * block_type.expansion, stride),
                        nn.BatchNorm2d(planes * block_type.expansion),
                    )
                
                branch_layers.append(block_type(inplanes, planes, stride, downsample))
                inplanes = planes * block_type.expansion
            
            self.branches.append(nn.Sequential(*branch_layers))
        
        # 多分辨率融合
        self.fuse_layers = MultiResolutionFusion(channels_list, 'concat')
    
    def forward(self, x_list):
        out_list = []
        for i in range(self.num_branches):
            out_list.append(self.branches[i](x_list[i]))
        
        # 多分辨率融合
        out_list = self.fuse_layers(out_list)
        
        return out_list


class HCF(nn.Module):

    
    def __init__(self, block, layers, num_classes=2, zero_init_residual=False):
        super(HCF, self).__init__()
        
        self.unfoldSize = 2
        self.unfoldIndex = 0
        assert self.unfoldSize > 1
        assert -1 < self.unfoldIndex and self.unfoldIndex < self.unfoldSize*self.unfoldSize
        
        # 初始特征提取
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=False) 
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Stage 1: 单分辨率（高分辨率）
        self.inplanes = 64
        self.stage1 = self._make_layer(block, 64, layers[0])
        
        # Stage 2: 双分辨率并行
        self.transition1 = self._make_transition_layer([256], [64, 128])
        self.stage2 = HCFBlock(block, [64, 128], [2, 2])
        
        # Stage 3: 三分辨率并行  
        self.transition2 = self._make_transition_layer([64, 128], [64, 128, 256])
        self.stage3 = HCFBlock(block, [64, 128, 256], [2, 2, 2])
        
        # 最终融合
        self.final_conv = nn.Conv2d(64 + 128 + 256, 512, 1, bias=False)
        self.final_bn = nn.BatchNorm2d(512)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512, num_classes)
        
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)
    
    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )
        
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        
        return nn.Sequential(*layers)
    
    def _make_transition_layer(self, num_channels_pre_layer, num_channels_cur_layer):
        num_branches_cur = len(num_channels_cur_layer)
        num_branches_pre = len(num_channels_pre_layer)
        
        transition_layers = []
        for i in range(num_branches_cur):
            if i < num_branches_pre:
                if num_channels_cur_layer[i] != num_channels_pre_layer[i]:
                    transition_layers.append(nn.Sequential(
                        nn.Conv2d(num_channels_pre_layer[i], num_channels_cur_layer[i], 3, 1, 1, bias=False),
                        nn.BatchNorm2d(num_channels_cur_layer[i]),
                        nn.ReLU(inplace=False) 
                    ))
                else:
                    transition_layers.append(None)
            else:
                conv3x3s = []
                for j in range(i+1-num_branches_pre):
                    inchannels = num_channels_pre_layer[-1]
                    outchannels = num_channels_cur_layer[i] if j == i-num_branches_pre else inchannels
                    conv3x3s.append(nn.Sequential(
                        nn.Conv2d(inchannels, outchannels, 3, 2, 1, bias=False),
                        nn.BatchNorm2d(outchannels),
                        nn.ReLU(inplace=False) 
                    ))
                transition_layers.append(nn.Sequential(*conv3x3s))
        
        return nn.ModuleList(transition_layers)
    
    def _preprocess_dwt(self, x, mode='symmetric', wave='bior1.3'):
        '''
        pip install pywavelets pytorch_wavelets
        '''
        from pytorch_wavelets import DWTForward, DWTInverse
        DWT_filter = DWTForward(J=1, mode=mode, wave=wave).to(x.device)
        Yl, Yh = DWT_filter(x)
        return transforms.Resize([x.shape[-2], x.shape[-1]])(Yh[0][:, :, 2, :, :])
    
    def forward(self, x):
        x = 1 * self._preprocess_dwt(x)
        
        # 初始特征提取
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # Stage 1: 单分辨率
        x = self.stage1(x)
        
        # Stage 2: 转换到双分辨率
        x_list = []
        for i in range(2):
            if self.transition1[i] is not None:
                x_list.append(self.transition1[i](x))
            else:
                x_list.append(x)
        x_list = self.stage2(x_list)
        
        # Stage 3: 转换到三分辨率
        y_list = []
        for i in range(3):
            if self.transition2[i] is not None:
                if i < 2:
                    y_list.append(self.transition2[i](x_list[i]))
                else:
                    y_list.append(self.transition2[i](x_list[-1]))
            else:
                y_list.append(x_list[i])
        y_list = self.stage3(y_list)
        
        # 最终融合
        final_features = [y_list[0]] 
        for i in range(1, len(y_list)):
            upsampled = F.interpolate(y_list[i], size=y_list[0].shape[2:], mode='bilinear', align_corners=False)
            final_features.append(upsampled)
        fused = torch.cat(final_features, dim=1)
        fused = self.final_conv(fused)
        fused = self.final_bn(fused)
        fused = self.relu(fused)
        
        fused = self.avgpool(fused)
        features = fused.view(fused.size(0), -1)
        features_norm = F.normalize(features, p=2, dim=1)
        x = self.fc1(features)
        
        return x, features_norm


class ResNet(nn.Module):

    def __init__(self, block, layers, num_classes=2, zero_init_residual=False):
        super(ResNet, self).__init__()

        self.unfoldSize = 2
        self.unfoldIndex = 0
        assert self.unfoldSize > 1
        assert -1 < self.unfoldIndex and self.unfoldIndex < self.unfoldSize*self.unfoldSize
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=False) 
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64 , layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def _preprocess_dwt(self, x, mode='symmetric', wave='bior1.3'):
        '''
        pip install pywavelets pytorch_wavelets
        '''
        from pytorch_wavelets import DWTForward, DWTInverse
        DWT_filter = DWTForward(J=1, mode=mode, wave=wave).to(x.device)
        Yl, Yh = DWT_filter(x)
        return transforms.Resize([x.shape[-2], x.shape[-1]])(Yh[0][:, :, 2, :, :])

    def forward(self, x):

        x = 1 * self._preprocess_dwt(x)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)

        x = self.avgpool(x)
        features = x.view(x.size(0), -1)
        features_norm = F.normalize(features, p=2, dim=1)
        x = self.fc1(features)
        return x, features_norm


def hcf(pretrained=False, **kwargs):
    model = HCF(Bottleneck, [3, 4, 6, 3], **kwargs)
    return model
