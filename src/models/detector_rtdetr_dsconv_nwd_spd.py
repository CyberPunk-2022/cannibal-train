"""RT-DETR + DSConv + DySample + BiFPN-Sum + SPD + NWD."""

import logging

from .detector_rtdetr_dsconv_nwd import RTDETRDSConvNWDDetector
from .modules.spd_conv import SPDConv

logger = logging.getLogger(__name__)


class RTDETRDSConvNWDSPDDetector(RTDETRDSConvNWDDetector):
    def __init__(self, *args, spd_layers=(23, 27), spd_kernel=3, **kwargs):

        self.spd_layers = tuple(int(i) for i in spd_layers)
        self.spd_kernel = int(spd_kernel)

        if len(set(self.spd_layers)) != len(self.spd_layers):
            raise ValueError("Duplicate SPD layers")

        if not set(self.spd_layers).issubset({23, 27}):
            raise ValueError("Supported SPD layers are 23 and 27")

        if self.spd_kernel != 3:
            raise ValueError("This experiment requires a 3x3 kernel")

        super().__init__(*args, **kwargs)

        logger.info(
            "SPD final model: layers=%s, kernel=%d, params=%d",
            self.spd_layers,
            self.spd_kernel,
            sum(p.numel() for p in self.parameters()),
        )

    def _create_model(self, pretrained):

        # 复用现有模型构建、预训练迁移、
        # DySample、BiFPN-Sum 和 DSConv 插入流程
        fresh = super()._create_model(pretrained)

        for idx in self.spd_layers:
            old = fresh.model[idx]

            expected_from = {
                23: 22,
                27: 26,
            }[idx]

            # 防止错误替换网络层
            if type(old).__name__ != "Conv":
                raise RuntimeError(f"Layer {idx} is not Conv")

            if old.f != expected_from:
                raise RuntimeError(f"Unexpected input route at layer {idx}: {old.f}")

            old_conv = old.conv

            if (
                old_conv.in_channels != 256
                or old_conv.out_channels != 256
                or old_conv.stride != (2, 2)
                or old_conv.kernel_size != (3, 3)
                or old_conv.groups != 1
            ):
                raise RuntimeError(f"Unexpected Conv structure at layer {idx}")

            new = SPDConv(c1=256, c2=256, kernel_size=self.spd_kernel, scale=2)

            # 保留 Ultralytics 网络路由信息
            for attr in ("i", "f", "save"):
                if hasattr(old, attr):
                    setattr(new, attr, getattr(old, attr))

            new.type = "SPDConv"

            new.np = sum(p.numel() for p in new.parameters())

            old_params = sum(p.numel() for p in old.parameters())

            # 原位置替换，不增加网络层索引
            fresh.model[idx] = new

            logger.info(
                "Inserted SPDConv at layer %d: 256 -> 1024 -> 256 channels; params %d -> %d",
                idx,
                old_params,
                new.np,
            )

        return fresh
