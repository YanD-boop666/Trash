# -*- coding: utf-8 -*-
"""
model.py
====================================================================
功能：
    定义本项目的全部网络结构。
      - 目标模型 GBNet18：以 ResNet18 为基础，做了 3 处改动
            (1) Stem 替换：7x7 大卷积 -> 两个 3x3 卷积，减少小目标信息损失
            (2) 注意力：每个残差阶段后接入 CBAM（通道 + 空间注意力）
            (3) 池化：全局平均池化 -> GeM（可学习的广义平均池化）
      - 对比模型：AlexNet、VGG11-BN、ResNet18（torchvision 官方实现）、
                  MobileNetV2，用于第 9 步的对比实验
    所有模型都支持通过参数切换“激活函数”，以支撑调优实验 T6。

为什么这样改（写进文档的动机）：
    * 垃圾分类的判别信息主要是“材质纹理 + 物体形状”。原 ResNet18 的 7x7/s2
      stem 直接 4 倍下采样，对塑料瓶盖、易拉罐拉环这类小结构不友好；换成
      3x3 stem 后第一个特征图保留更多细节。
    * 六类之间（如纸板 vs 纸张、玻璃 vs 塑料）常常“形状相似、纹理相近”，
      需要模型自己找到“该看哪里”。CBAM 先做通道注意力（哪些通道有用），
      再做空间注意力（哪些位置有用），正好对症。
    * GeM 用可学习参数 p 在“平均池化(p=1)”和“最大池化(p→∞)”之间插值，
      对小目标和稀疏纹理更稳。

依赖：torch / torchvision（不加载任何预训练权重，全部从零训练）
====================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ==================================================================
# 一、基础组件
# ==================================================================
def get_activation(name: str, inplace: bool = True) -> nn.Module:
    """按名字返回激活函数模块。

    Parameters
    ----------
    name    : "relu" | "gelu" | "silu" | "leaky"
    inplace : 是否原地操作（GELU 不支持 inplace）
    """
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=inplace)
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU(inplace=inplace)
    if name == "leaky":
        return nn.LeakyReLU(0.1, inplace=inplace)
    raise ValueError(f"不支持的激活函数：{name}")


class ChannelAttention(nn.Module):
    """CBAM 的通道注意力分支。

    做法：对特征图分别做全局平均池化和全局最大池化，各得到一个 C 维向量；
    两者分别过同一个两层 MLP（用 1x1 卷积实现，中间维度 C/r 降维）后相加，
    经 sigmoid 得到 0~1 的通道权重，再乘回原特征图。

    Parameters
    ----------
    channels  : 输入通道数 C
    reduction : 降维比例 r，默认 16
    """

    def __init__(self, channels: int, reduction: int = 16, identity_init: bool = True):
        """初始化通道注意力。

        Parameters
        ----------
        identity_init : 是否把注意力初始化为“接近恒等映射”。
            这是本项目一个重要修正（见第 5.4 节）：
            注意力分支最后一层若用 bias=False + Kaiming 初始化，其输出≈0，
            经 sigmoid 后约 0.5，即初始时刻就把特征整体缩小一半；
            若在 4 个阶段各接一个，特征会被连乘到 1/16，严重拖累训练。
            改为：最后一层加偏置并置为 +3.0（sigmoid≈0.95），权重零初始化，
            于是网络从“基本不改变特征”出发，自己学习该抑制哪些通道。
        """
        super().__init__()
        hidden = max(4, channels // reduction)          # 保证中间层至少 4 维
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=identity_init),
        )
        if identity_init:
            # 最后一层：权重置零、偏置取 +3.0 → 初始注意力权重 ≈ 0.95（接近 1）
            nn.init.zeros_(self.mlp[2].weight)
            nn.init.constant_(self.mlp[2].bias, 3.0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))
        return x * w


class SpatialAttention(nn.Module):
    """CBAM 的空间注意力分支。

    做法：沿通道维分别取平均值和最大值，拼成 2 通道特征图，用 7x7 卷积
    融合成 1 通道，sigmoid 后得到每个位置的权重。

    Parameters
    ----------
    kernel_size : 卷积核大小，论文默认 7
    """

    def __init__(self, kernel_size: int = 7, identity_init: bool = True):
        """初始化空间注意力。

        identity_init 的作用与通道注意力相同：把偏置初始化为 +3.0，
        使初始注意力权重≈0.95（接近“不改变特征”），避免一上来就整体压暗。
        """
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=identity_init)
        if identity_init:
            nn.init.zeros_(self.conv.weight)
            nn.init.constant_(self.conv.bias, 3.0)
        self.sigmoid = nn.Sigmoid()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        w = self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * w


class CBAM(nn.Module):
    """CBAM（Convolutional Block Attention Module）：先通道、后空间。"""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7,
                 identity_init: bool = True):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction, identity_init)
        self.sa = SpatialAttention(kernel_size, identity_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sa(self.ca(x))



def attn_identity_init(module: nn.Module, bias: float = 3.0) -> None:
    """把模块内所有 CBAM 的注意力分支重设为“接近恒等映射”。

    为什么需要单独再调一次：模型的 _init_weights() 会对所有 Conv2d 统一做
    Kaiming 初始化，会把注意力最后一层刚设好的“零权重 + 正偏置”再次打乱。
    因此必须在整体初始化之后，再把注意力权重恢复成 sigmoid(3.0)≈0.95。
    """
    for m in module.modules():
        if isinstance(m, CBAM):
            nn.init.zeros_(m.ca.mlp[2].weight)
            nn.init.constant_(m.ca.mlp[2].bias, bias)
            nn.init.zeros_(m.sa.conv.weight)
            nn.init.constant_(m.sa.conv.bias, bias)


class GeM(nn.Module):
    """广义平均池化（Generalized Mean Pooling）。

    GeM(x) = ( (1/|X|) * Σ x^p )^(1/p)
      p = 1  时退化为全局平均池化
      p -> ∞ 时趋近全局最大池化
    这里 p 是**可学习参数**，初始值 3.0，由网络自己决定该多“看重”显著区域。

    Parameters
    ----------
    p        : 初始 p 值
    eps      : 数值稳定项，避免 x^p 出现 0 或负数
    learnable: 是否让 p 参与梯度更新
    """

    def __init__(self, p: float = 3.0, eps: float = 1e-6, learnable: bool = True):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p, requires_grad=learnable)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 用 clamp 保证 p>0，用 clamp(min=eps) 保证 x^p 有定义
        p = self.p.clamp(min=1e-3)
        x = x.clamp(min=self.eps).pow(p)
        x = F.adaptive_avg_pool2d(x, 1).pow(1.0 / p)
        return x.flatten(1)

    def extra_repr(self) -> str:
        return f"p={self.p.item():.3f}"


class BasicBlock(nn.Module):
    """ResNet18 使用的基本残差块：两个 3x3 卷积 + 恒等/投影捷径。

    结构：   x -> conv3x3 -> BN -> act -> conv3x3 -> BN -> (+捷径) -> act -> [CBAM]
    当输入输出通道数或空间尺寸改变时，捷径分支用一个 1x1 卷积做投影对齐。

    Parameters
    ----------
    in_ch, out_ch : 输入/输出通道数
    stride        : 第一个卷积的步长（>1 时特征图尺寸减半）
    act_name      : 激活函数名
    use_cbam      : 是否在本块输出后接 CBAM
    """

    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1,
                 act_name: str = "relu", use_cbam: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act1 = get_activation(act_name)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act2 = get_activation(act_name)

        # 捷径分支：形状不一致时用 1x1 卷积投影
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        self.cbam = CBAM(out_ch) if use_cbam else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.cbam is not None:
            # 修正后：注意力作用在“残差分支”上、且在相加之前。
            # 这样恒等通路不受缩放影响，避免整体信号被连乘衰减。
            out = self.cbam(out)
        return self.act2(out + identity)


# ==================================================================
# 二、目标模型：GBNet18
# ==================================================================
class GBNet18(nn.Module):
    """改进的垃圾图像分类网络（Garbage-Bin Net, 18 层版本）。

    整体结构（以输入 160x160 为例）：
        Stem       : conv3x3(3->32,s2) + BN + act + conv3x3(32->32) + BN + act
                     + maxpool3x3(s2)                      160 -> 80 -> 40
        Stage1     : 2 x BasicBlock(32->64,  s=1) + CBAM        40x40
        Stage2     : 2 x BasicBlock(64->128, s=2) + CBAM        20x20
        Stage3     : 2 x BasicBlock(128->256,s=2) + CBAM        10x10
        Stage4     : 2 x BasicBlock(256->512,s=2) + CBAM         5x5
        Head       : GeM -> Dropout -> Linear(512 -> num_classes)

    Parameters
    ----------
    num_classes : 类别数（本项目为 6）
    act_name    : 激活函数，用于调优实验 T6
    use_cbam    : 是否启用 CBAM，用于消融实验
    stem        : "v2" 用两个 3x3 卷积（改进后）；"v1" 用单个 7x7 卷积（改进前）
    pool        : "gem"（改进后）或 "avg"（改进前）
    dropout     : 分类头前的 Dropout 概率
    width       : 各阶段通道数，默认 ResNet18 的 (64,128,256,512)
    """

    def __init__(self, num_classes: int = 6, act_name: str = "relu",
                 use_cbam: bool = True, stem: str = "v2", pool: str = "gem",
                 dropout: float = 0.2, width=(64, 128, 256, 512)):
        super().__init__()
        w1, w2, w3, w4 = width

        # ---------------- Stem：两种实现 ----------------
        if stem == "v2":
            # 改进版：两个 3x3 卷积，感受野 5x5，下采样倍数由 stride/pool 共同决定
            self.stem = nn.Sequential(
                nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), get_activation(act_name),
                nn.Conv2d(32, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), get_activation(act_name),
                nn.MaxPool2d(3, 2, 1),
            )
        elif stem == "v1":
            # 原版 ResNet 的 stem：7x7/s2 + maxpool，一次性降 4 倍
            self.stem = nn.Sequential(
                nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), get_activation(act_name),
                nn.MaxPool2d(3, 2, 1),
            )
            w1 = 64
        else:
            raise ValueError(f"不支持的 stem 类型：{stem}")

        in_ch = 32 if stem == "v2" else 64
        # ---------------- 四个残差阶段 ----------------
        self.layer1 = self._make_layer(in_ch, w1, 2, stride=1, act_name=act_name, use_cbam=use_cbam)
        self.layer2 = self._make_layer(w1, w2, 2, stride=2, act_name=act_name, use_cbam=use_cbam)
        self.layer3 = self._make_layer(w2, w3, 2, stride=2, act_name=act_name, use_cbam=use_cbam)
        self.layer4 = self._make_layer(w3, w4, 2, stride=2, act_name=act_name, use_cbam=use_cbam)

        # ---------------- 分类头 ----------------
        self.pool_type = pool
        self.pool = GeM() if pool == "gem" else nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(w4, num_classes)

        # 权重初始化：Kaiming 正态（适合 ReLU 族），BN 的 gamma 置 1
        self._init_weights()
        # 再把 CBAM 的注意力分支重置为“接近恒等”（不能被上面的统一初始化覆盖）
        attn_identity_init(self)

    @staticmethod
    def _make_layer(in_ch: int, out_ch: int, n_blocks: int, stride: int,
                    act_name: str, use_cbam: bool) -> nn.Sequential:
        """堆叠 n_blocks 个 BasicBlock，第一个块负责下采样。"""
        blocks = [BasicBlock(in_ch, out_ch, stride, act_name, use_cbam)]
        for _ in range(n_blocks - 1):
            blocks.append(BasicBlock(out_ch, out_ch, 1, act_name, use_cbam))
        return nn.Sequential(*blocks)

    def _init_weights(self) -> None:
        """Kaiming 初始化：从零训练时对收敛速度影响很大。"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        feat = self.pool(x)                      # GBNet 的全局特征
        if self.pool_type != "gem":
            feat = feat.flatten(1)
        return self.fc(self.dropout(feat))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """只跑到池化层，返回全局特征（Grad-CAM / 特征可视化时用）。"""
        x = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return x


# ==================================================================
# 三、对比模型与预训练权重
# ==================================================================
# 骨干网 -> torchvision 官方 ImageNet 权重枚举
#   统一用 IMAGENET1K_V1（ResNet50/MobileNetV3 也提供 V2，但 V1 与本项目
#   其余模型口径一致，且下载体积更小）。
_WEIGHTS = {
    "resnet18": "ResNet18_Weights",
    "resnet50": "ResNet50_Weights",
    "alexnet": "AlexNet_Weights",
    "vgg16_bn": "VGG16_BN_Weights",
    "mobilenet_v3_large": "MobileNet_V3_Large_Weights",
}

# 各骨干网最后一个 stage 的输出通道数（给 CBAM 与分类头用）
_BACKBONE_OUT_CH = {
    "resnet18": 512,
    "resnet50": 2048,
}


def _get_weights(backbone: str, pretrained: bool):
    """返回 torchvision 的预训练权重枚举；pretrained=False 时返回 None。

    说明：torchvision≥0.13 用 `weights=` 参数（旧的 `pretrained=True` 已废弃）。
    首次调用会自动下载权重到 TORCH_HOME（本项目指到了 _torch_cache 目录），
    之后从本地缓存读取，不会重复下载。
    """
    if not pretrained:
        return None
    enum_name = _WEIGHTS.get(backbone)
    if enum_name is None:
        raise ValueError(f"{backbone} 没有配置预训练权重")
    enum_cls = getattr(models, enum_name)
    # V2 权重仅部分模型提供，这里统一取 V1
    return enum_cls.IMAGENET1K_V1


def _replace_head(model: nn.Module, backbone: str, num_classes: int) -> nn.Module:
    """把官方模型的 1000 类分类头换成 num_classes 类。

    为什么必须这样做：torchvision 在传 `weights=` 时会强制 num_classes=1000
    （传别的值会直接报错），所以标准做法是先用预训练权重建好模型，
    再把最后一层全连接替换成自己的类别数——被替换的这层是随机初始化的。
    """
    if backbone in ("resnet18", "resnet50"):
        in_f = model.fc.in_features
        model.fc = nn.Linear(in_f, num_classes)
    elif backbone == "alexnet":
        in_f = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_f, num_classes)
    elif backbone == "vgg16_bn":
        in_f = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_f, num_classes)
    elif backbone == "mobilenet_v3_large":
        in_f = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_f, num_classes)
    else:
        raise ValueError(f"{backbone} 没有配置分类头替换规则")
    return model


def build_torchvision(name: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    """构建 torchvision 官方模型（可加载 ImageNet 预训练权重）。

    Parameters
    ----------
    name        : "resnet18" | "resnet50" | "alexnet" | "vgg16_bn" | "mobilenet_v3_large"
    num_classes : 输出类别数（预训练权重只加载主干，分类头按类别数重建并随机初始化）
    pretrained  : 是否加载 ImageNet 预训练权重
    """
    name = name.lower()
    w = _get_weights(name, pretrained)
    if name == "resnet18":
        m = models.resnet18(weights=w)
    elif name == "resnet50":
        m = models.resnet50(weights=w)
    elif name == "alexnet":
        m = models.alexnet(weights=w)
    elif name == "vgg16_bn":
        m = models.vgg16_bn(weights=w)
    elif name == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=w)
    else:
        raise ValueError(f"不支持的对比模型：{name}")
    return _replace_head(m, name, num_classes)


class PretrainedAttnNet(nn.Module):
    """目标模型的「预训练版」：ImageNet 预训练主干 + CBAM 注意力 + GeM 池化。

    为什么这样设计（与从零训练版的区别）：
        从零训练版（GBNet18）把 7×7 stem 换成了两个 3×3 卷积。但一旦要加载
        ImageNet 预训练权重，stem 的结构就必须与官方一致，否则权重对不上。
        因此预训练版**保留官方 stem**，把改进集中在两处不影响权重加载的地方：
          ① 每个阶段（layer1~layer4）之后接 CBAM（新增模块，随机初始化）
          ② 全局平均池化换成可学习的 GeM
        这样既完整用上了 ImageNet 特征，又保留了自己的结构改进，
        而且 CBAM/GeM 的消融实验依然可以严谨地做。

    结构：
        stem(conv1+bn+relu+maxpool) -> layer1 -> CBAM1 -> layer2 -> CBAM2
          -> layer3 -> CBAM3 -> layer4 -> CBAM4 -> GeM/avg -> Dropout -> FC

    Parameters
    ----------
    backbone    : "resnet18" | "resnet50"
    num_classes : 类别数
    pretrained  : 是否加载 ImageNet 权重
    use_cbam    : 是否启用 CBAM（消融用）
    pool        : "gem" | "avg"
    dropout     : 分类头前的 Dropout
    """

    def __init__(self, backbone: str = "resnet18", num_classes: int = 6,
                 pretrained: bool = True, use_cbam: bool = True,
                 pool: str = "gem", dropout: float = 0.2):
        super().__init__()
        bb = build_torchvision(backbone, num_classes, pretrained=pretrained)
        if backbone not in _BACKBONE_OUT_CH:
            raise ValueError(f"PretrainedAttnNet 不支持 {backbone}")

        # 拆出骨架的各个阶段（保留权重，不复制）
        self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
        self.layer1, self.layer2 = bb.layer1, bb.layer2
        self.layer3, self.layer4 = bb.layer3, bb.layer4

        # 每个阶段后的 CBAM：输入通道数逐级翻倍
        chs = [64, 128, 256, _BACKBONE_OUT_CH[backbone]] if backbone == "resnet18" \
            else [256, 512, 1024, _BACKBONE_OUT_CH[backbone]]
        self.use_cbam = use_cbam
        if use_cbam:
            self.cbam1, self.cbam2, self.cbam3, self.cbam4 = (CBAM(c) for c in chs)
        else:
            self.cbam1 = self.cbam2 = self.cbam3 = self.cbam4 = nn.Identity()

        self.pool_type = pool
        self.pool = GeM() if pool == "gem" else nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(_BACKBONE_OUT_CH[backbone], num_classes)

        # 新增模块（CBAM/GeM/FC）做初始化；主干保持预训练权重不动
        for m in [self.fc] + ([self.cbam1, self.cbam2, self.cbam3, self.cbam4] if use_cbam else []):
            for sub in m.modules():
                if isinstance(sub, nn.Conv2d):
                    nn.init.kaiming_normal_(sub.weight, mode="fan_out", nonlinearity="relu")
                elif isinstance(sub, nn.Linear):
                    nn.init.normal_(sub.weight, 0, 0.01)
                    nn.init.zeros_(sub.bias)
        # 新增模块统一初始化后，把注意力重置为“接近恒等”（sigmoid(3)≈0.95）
        attn_identity_init(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.cbam1(self.layer1(x))
        x = self.cbam2(self.layer2(x))
        x = self.cbam3(self.layer3(x))
        x = self.cbam4(self.layer4(x))
        feat = self.pool(x)
        if self.pool_type != "gem":
            feat = feat.flatten(1)
        return self.fc(self.dropout(feat))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """返回 CBAM4 之后的特征图（Grad-CAM 用）。"""
        x = self.stem(x)
        x = self.cbam1(self.layer1(x))
        x = self.cbam2(self.layer2(x))
        x = self.cbam3(self.layer3(x))
        return self.cbam4(self.layer4(x))

    def backbone_parameters(self):
        """返回主干参数（用于"先冻结主干训练头部"的两阶段微调）。"""
        return list(self.stem.parameters()) + list(self.layer1.parameters()) + \
            list(self.layer2.parameters()) + list(self.layer3.parameters()) + \
            list(self.layer4.parameters())


# ==================================================================
# 四、统一模型工厂
# ==================================================================
def build_model(name: str, num_classes: int = 6, **kw) -> nn.Module:
    """统一模型工厂：训练脚本只需要传一个模型名。

    name 取值（r 前缀表示“从零训练”，p 前缀表示“加载 ImageNet 预训练权重”）：
        从零训练：
            "gbnet18"     目标模型 GBNet18（改进 stem + CBAM + GeM）
            "resnet18"/"alexnet"/"vgg11_bn"/"mobilenet_v2"   对比模型
        预训练：
            "gbnet18p"    目标模型预训练版（ResNet18 权重 + CBAM + GeM）
            "gbnet50p"    目标模型预训练版（ResNet50 权重 + CBAM + GeM）
            "resnet18p"/"resnet50p"/"alexnetp"/"vgg16_bnp"/"mobilenetv3p"
                          纯 torchvision 预训练模型（不加 CBAM/GeM，作为对比基线）

    kw 可覆盖：act_name（仅从零版有效）、use_cbam、stem（仅从零版）、
               pool、dropout
    """
    name = name.lower()
    dropout = kw.get("dropout", 0.2)
    use_cbam = kw.get("use_cbam", True)
    pool = kw.get("pool", "gem")

    # ---------------- 预训练版 ----------------
    if name == "gbnet18p":
        return PretrainedAttnNet("resnet18", num_classes, True, use_cbam, pool, dropout)
    if name == "gbnet50p":
        return PretrainedAttnNet("resnet50", num_classes, True, use_cbam, pool, dropout)
    pretrained_plain = {
        "resnet18p": "resnet18", "resnet50p": "resnet50", "alexnetp": "alexnet",
        "vgg16_bnp": "vgg16_bn", "mobilenetv3p": "mobilenet_v3_large",
        "vgg11_bnp": "vgg11_bn",
    }
    if name in pretrained_plain:
        return build_torchvision(pretrained_plain[name], num_classes, pretrained=True)

    # ---------------- 从零训练版 ----------------
    if name == "gbnet18":
        return GBNet18(num_classes=num_classes,
                       act_name=kw.get("act_name", "relu"),
                       use_cbam=use_cbam,
                       stem=kw.get("stem", "v2"),
                       pool=pool,
                       dropout=dropout)
    if name in ("resnet18", "alexnet", "vgg11_bn", "mobilenet_v2"):
        return build_torchvision(name, num_classes, pretrained=False)

    raise ValueError(f"未知模型名：{name}（可选：gbnet18/gbnet18p/gbnet50p/"
                     f"resnet18/resnet18p/resnet50p/alexnet/alexnetp/"
                     f"vgg11_bn/vgg16_bnp/mobilenet_v2/mobilenetv3p）")


# ==================================================================
# 四、模型概览工具（不用 torchsummary，避免版本兼容问题）
# ==================================================================
def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """统计参数量。"""
    ps = model.parameters()
    return sum(p.numel() for p in ps if (p.requires_grad or not trainable_only))


@torch.no_grad()
def model_summary(model: nn.Module, input_size=(1, 3, 160, 160), device="cpu",
                  max_items: int = 200) -> str:
    """用前向 hook 打印“逐模块输出形状 + 参数量”的表格。

    这是自己写的轻量版 torchsummary：只统计带参数的叶子模块，
    输出形如
        layer1.0.conv1     Conv2d       3x160x160   -> 32x80x80     9,216
    """
    model = model.to(device).eval()
    rows = []
    hooks = []

    def make_hook(mod, name):
        def hook(m, inp, out):
            if not isinstance(out, torch.Tensor):
                return
            rows.append({
                "name": name,
                "type": m.__class__.__name__,
                "in": tuple(inp[0].shape[1:]) if isinstance(inp[0], torch.Tensor) else "-",
                "out": tuple(out.shape[1:]),
                "params": sum(p.numel() for p in m.parameters(recurse=False)),
            })
        return hook

    for name, m in model.named_modules():
        # 只挂“有参数且没有子模块”的模块，避免重复统计
        if len(list(m.children())) == 0 and sum(p.numel() for p in m.parameters(recurse=False)) > 0:
            hooks.append(m.register_forward_hook(make_hook(m, name)))

    x = torch.randn(*input_size, device=device)
    model(x)
    for h in hooks:
        h.remove()

    lines = [f"{'层名':<34s}{'类型':<16s}{'输入':<18s}{'输出':<18s}{'参数量':>10s}"]
    lines.append("-" * 96)
    for r in rows[:max_items]:
        lines.append(f"{r['name']:<34s}{r['type']:<16s}"
                     f"{str(r['in']):<18s}{str(r['out']):<18s}{r['params']:>10,d}")
    total = count_parameters(model)
    lines.append("-" * 96)
    lines.append(f"可训练参数总量：{total:,d}  ({total/1e6:.2f} M)")
    return "\n".join(lines)
