# -*- coding: utf-8 -*-
"""
DeepLabV3+ 实现 - SAR农作物分类
经典的语义分割网络，使用Atrous Spatial Pyramid Pooling (ASPP)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ASPPConv(nn.Module):
    """ASPP中的卷积模块"""
    
    def __init__(self, in_channels, out_channels, dilation):
        super(ASPPConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=dilation, 
                             dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return self.relu(x)


class ASPPPooling(nn.Module):
    """ASPP中的全局平均池化模块"""
    
    def __init__(self, in_channels, out_channels):
        super(ASPPPooling, self).__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        size = x.shape[-2:]
        x = self.gap(x)
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling"""
    
    def __init__(self, in_channels, atrous_rates, out_channels=256):
        super(ASPP, self).__init__()
        modules = []
        
        # 1x1卷积
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ))
        
        # 不同膨胀率的3x3卷积
        for rate in atrous_rates:
            modules.append(ASPPConv(in_channels, out_channels, rate))
        
        # 全局平均池化
        modules.append(ASPPPooling(in_channels, out_channels))
        
        self.convs = nn.ModuleList(modules)
        
        # 融合卷积
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
        
    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        res = torch.cat(res, dim=1)
        return self.project(res)


class ResNetBlock(nn.Module):
    """ResNet基础块"""
    
    def __init__(self, in_channels, out_channels, stride=1, dilation=1):
        super(ResNetBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, 
                              padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=dilation, 
                              dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # 下采样层
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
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


class ResNetEncoder(nn.Module):
    """ResNet编码器"""
    
    def __init__(self, in_channels=24):
        super(ResNetEncoder, self).__init__()
        
        # 初始卷积层
        self.conv1 = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        
        # ResNet层
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=1, dilation=2)  # 使用膨胀卷积
        
    def _make_layer(self, in_channels, out_channels, blocks, stride=1, dilation=1):
        layers = []
        layers.append(ResNetBlock(in_channels, out_channels, stride, dilation))
        for _ in range(1, blocks):
            layers.append(ResNetBlock(out_channels, out_channels, 1, dilation))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        # 保存低级特征用于跳跃连接
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        low_level_feat = x  # 1/2分辨率，64通道
        
        x = self.maxpool(x)
        x = self.layer1(x)  # 1/4分辨率，64通道
        x = self.layer2(x)  # 1/8分辨率，128通道
        x = self.layer3(x)  # 1/16分辨率，256通道
        x = self.layer4(x)  # 1/16分辨率，512通道
        
        return x, low_level_feat


class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ 网络
    
    Args:
        n_channels: 输入通道数 (默认24，SAR VV/VH 12时相)
        n_classes: 输出类别数 (默认9，背景+8种农作物)
        atrous_rates: ASPP中的膨胀率 (默认[6, 12, 18])
    """
    
    def __init__(self, n_channels=24, n_classes=9, atrous_rates=[6, 12, 18]):
        super(DeepLabV3Plus, self).__init__()
        
        self.n_channels = n_channels
        self.n_classes = n_classes
        
        # 编码器 (ResNet骨干网络)
        self.encoder = ResNetEncoder(n_channels)
        
        # ASPP模块
        self.aspp = ASPP(512, atrous_rates)
        
        # 低级特征处理
        self.low_level_conv = nn.Sequential(
            nn.Conv2d(64, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
        
        # 解码器
        self.decoder = nn.Sequential(
            nn.Conv2d(256 + 48, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )
        
        # 分类器
        self.classifier = nn.Conv2d(256, n_classes, 1)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        input_size = x.shape[-2:]
        
        # 编码器
        high_level_feat, low_level_feat = self.encoder(x)
        
        # ASPP
        high_level_feat = self.aspp(high_level_feat)
        
        # 上采样高级特征到1/4分辨率
        high_level_feat = F.interpolate(high_level_feat, size=low_level_feat.shape[-2:], 
                                       mode='bilinear', align_corners=False)
        
        # 处理低级特征
        low_level_feat = self.low_level_conv(low_level_feat)
        
        # 特征融合
        x = torch.cat([high_level_feat, low_level_feat], dim=1)
        
        # 解码器
        x = self.decoder(x)
        
        # 分类器
        x = self.classifier(x)
        
        # 上采样到原始分辨率
        x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=False)
        
        return x
    
    def get_model_info(self):
        """获取模型信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'model_name': 'DeepLabV3+ for SAR Crop Classification',
            'input_channels': self.n_channels,
            'output_classes': self.n_classes,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_size_mb': total_params * 4 / 1024 / 1024  # 假设float32
        }


def test_model():
    """测试模型"""
    print("测试 DeepLabV3+ 模型...")
    
    # 创建模型
    model = DeepLabV3Plus(n_channels=24, n_classes=9)
    
    # 打印模型信息
    info = model.get_model_info()
    print(f"模型信息: {info}")
    
    # 测试前向传播
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    
    # 创建测试输入
    batch_size = 2
    test_input = torch.randn(batch_size, 24, 128, 128).to(device)
    
    print(f"输入形状: {test_input.shape}")
    print(f"使用设备: {device}")
    
    # 前向传播
    model.eval()
    with torch.no_grad():
        output = model(test_input)
    
    print(f"输出形状: {output.shape}")
    print(f"输出数据类型: {output.dtype}")
    
    # 检查输出
    assert output.shape == (batch_size, 9, 128, 128), f"输出形状错误: {output.shape}"
    print("✓ 模型测试通过！")
    
    return model


if __name__ == '__main__':
    test_model()