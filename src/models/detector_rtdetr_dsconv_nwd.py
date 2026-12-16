"""DSConv + DySample + BiFPN-Sum + NWD, optionally Backbone EMA [3,5,7]."""

import logging
import math
import inspect
from ultralytics.models.utils.loss import RTDETRDetectionLoss
from .detector_rtdetr_bifpn_sum_ema import RTDETRBiFPNSumEMADetector
from .modules.dsconv import DSConvResidual, LayerWithDSConv
from .modules.nwd import nwd_regression_loss

logger = logging.getLogger(__name__)


class RTDETRNWDDetectionLoss(RTDETRDetectionLoss):
    """Keep classification and Hungarian matching unchanged.
    Add NWD to the existing bbox key so native auxiliary and denoising
    loss aggregation retains the term instead of discarding a new key.
    """

    def __init__(self, nc, image_size, nwd_weight, nwd_constant):
        super().__init__(nc=nc, use_vfl=True)
        params = inspect.signature(super()._get_loss_bbox).parameters
        if tuple(params) != ("pred_bboxes", "gt_bboxes", "postfix"):
            raise RuntimeError(f"Unsupported RTDETR bbox loss API: {tuple(params)}")
        self.image_size = tuple(image_size)
        self.nwd_weight = float(nwd_weight)
        self.nwd_constant = float(nwd_constant)
        self.nwd_nonempty_calls = 0

    def _get_loss_bbox(self, pred_bboxes, gt_bboxes, postfix=""):
        result = super()._get_loss_bbox(pred_bboxes, gt_bboxes, postfix=postfix)
        if self.nwd_weight > 0 and gt_bboxes.numel() > 0:
            key = f"loss_bbox{postfix}"
            nwd = nwd_regression_loss(pred_bboxes, gt_bboxes, self.image_size, self.nwd_constant)
            if self.nwd_nonempty_calls == 0:
                logger.info(
                    "NWD ACTIVE: first matched-box loss=%.6f; weight=%.3f; C=%.3f; image_size=%s",
                    nwd.detach().item(),
                    self.nwd_weight,
                    self.nwd_constant,
                    self.image_size,
                )
            self.nwd_nonempty_calls += 1
            result[key] = result[key] + self.nwd_weight * nwd
        return result


class RTDETRDSConvNWDDetector(RTDETRBiFPNSumEMADetector):
    def __init__(
        self,
        *args,
        dsconv_enabled=True,
        dsconv_layer=10,
        dsconv_channels=64,
        dsconv_kernel=9,
        dsconv_scope=1.0,
        dsconv_residual_init=0.1,
        nwd_weight=0.5,
        nwd_constant=33.0,
        **kwargs,
    ):
        self.dsconv_enabled = bool(dsconv_enabled)
        self.dsconv_layer = int(dsconv_layer)
        self.dsconv_channels = int(dsconv_channels)
        self.dsconv_kernel = int(dsconv_kernel)
        self.dsconv_scope = float(dsconv_scope)
        self.dsconv_residual_init = float(dsconv_residual_init)
        self.nwd_weight = float(nwd_weight)
        self.nwd_constant = float(nwd_constant)
        if not math.isfinite(self.nwd_weight) or self.nwd_weight < 0:
            raise ValueError("Invalid NWD weight")
        if not math.isfinite(self.nwd_constant) or self.nwd_constant <= 0:
            raise ValueError("Invalid NWD constant")
        # Parent creates the model and transfers backbone weights before
        # injecting EMA. DSConv is added during _create_model, before EMA,
        # so its initialization is identical for the two variants.
        super().__init__(*args, **kwargs)
        logger.info(
            "Final model: DSConv=%s, EMA=%s, NWD weight=%s, C=%s, params=%d",
            self.dsconv_enabled,
            self.ema_layers,
            self.nwd_weight,
            self.nwd_constant,
            sum(p.numel() for p in self.parameters()),
        )

    def _create_model(self, pretrained):
        fresh = super()._create_model(pretrained)
        if self.dsconv_enabled:
            i = self.dsconv_layer
            if i != 10:
                raise ValueError("This patch targets the P3 projection at layer 10")
            old = fresh.model[i]
            if (
                type(old).__name__ != "Conv"
                or old.f != 3
                or old.conv.in_channels != 512
                or old.conv.out_channels != 256
            ):
                raise RuntimeError("Unexpected P3 projection topology; check source version")
            block = DSConvResidual(
                256,
                self.dsconv_channels,
                self.dsconv_kernel,
                self.dsconv_scope,
                self.dsconv_residual_init,
            )
            fresh.model[i] = LayerWithDSConv(old, block)
            logger.info("Inserted residual DSConv after P3 projection layer %d, channels=256", i)
        return fresh

    def _compute_loss(self, images, targets):
        criterion = getattr(self._model, "criterion", None)
        if criterion is None:
            criterion = RTDETRNWDDetectionLoss(
                self.num_classes, images.shape[-2:], self.nwd_weight, self.nwd_constant
            )
            self._model.criterion = criterion
        if not isinstance(criterion, RTDETRNWDDetectionLoss):
            raise RuntimeError("Unexpected criterion; NWD must not be silently bypassed")
        criterion.image_size = tuple(images.shape[-2:])
        return super()._compute_loss(images, targets)
