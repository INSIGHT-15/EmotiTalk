import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class FaceCNN(nn.Module):
    """
    保持原项目中的 FaceCNN 类名不变，内部结构改为 ResNet18。

    兼容：
    1. 原 EmotionPredictor 传入的单通道人脸张量；
    2. 自动缩放到训练时使用的 96×96；
    3. improved_fer_train.py 保存的 best_model.pt；
    4. 其他代码继续使用 FaceCNN()，无需修改调用名称。
    """

    def __init__(self):
        super().__init__()

        backbone = models.resnet18(weights=None)

        # 直接使用 ResNet18 的标准层名称，
        # 保证权重键与训练脚本保存的 state_dict 一致。
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.avgpool = backbone.avgpool
        self.fc = nn.Linear(
            backbone.fc.in_features,
            7
        )

        self.image_size = 96

    def _prepare_input(self, x):
        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"FaceCNN 输入必须是 torch.Tensor，实际为：{type(x)}"
            )

        if x.ndim != 4:
            raise ValueError(
                "FaceCNN 输入形状必须是 [N, C, H, W]，"
                f"实际形状为：{tuple(x.shape)}"
            )

        channels = x.shape[1]

        if channels == 1:
            x = x.repeat(1, 3, 1, 1)
        elif channels != 3:
            raise ValueError(
                "ResNet18 只支持 1 通道或 3 通道输入，"
                f"当前通道数为：{channels}"
            )

        if x.shape[-2:] != (
            self.image_size,
            self.image_size
        ):
            x = F.interpolate(
                x,
                size=(
                    self.image_size,
                    self.image_size
                ),
                mode="bilinear",
                align_corners=False
            )

        # 训练脚本中的验证预处理：
        # ToTensor() + Normalize(mean=[0.5]*3, std=[0.5]*3)
        # 原预测器只做 /255，所以在模型内部补上归一化。
        x = (x - 0.5) / 0.5

        return x

    def forward(self, x):
        x = self._prepare_input(x)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

    def load_state_dict(
        self,
        state_dict,
        strict=True,
        assign=False
    ):
        """
        兼容：
        1. 纯 state_dict
        2. {"state_dict": ...}
        3. {"model_state_dict": ...}
        """
        if isinstance(state_dict, dict):
            if "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            elif "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]

        if isinstance(state_dict, dict):
            state_dict = {
                (
                    key[7:]
                    if key.startswith("module.")
                    else key
                ): value
                for key, value in state_dict.items()
            }

        try:
            return super().load_state_dict(
                state_dict,
                strict=strict,
                assign=assign
            )
        except TypeError:
            return super().load_state_dict(
                state_dict,
                strict=strict
            )