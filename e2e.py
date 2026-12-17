"""Shared pieces of the end-to-end small VLA (train_e2e.py): the image encoder is trained with the action head,
on 128 px frames (scripts/prep_frames.py) with a fresh random crop every step.

Frames are stored at 128 px. A crop of side `frac` x 128 px is resampled back to 128 px (roi_align, bilinear);
evaluation uses the centre crop. Simulator frames (256 px) are first reduced to 128 px the same way as the stored
frames, so that training and evaluation see the same resampling (`prep_sim`).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import torchvision
from torchvision.ops import roi_align

RES = 128
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def make_encoder(pretrained=True, arch="resnet18"):
    """ImageNet ResNet trunk: (n, 3, 128, 128) normalised -> (n, 512, 4, 4). For resnet18 the same layout as
    scripts.cache_feats.image_encoder, so the state dicts are interchangeable."""
    net = getattr(torchvision.models, arch)(weights="IMAGENET1K_V1" if pretrained else None)
    return nn.Sequential(*list(net.children())[:-2])


def freeze_bn(m):
    """BatchNorm keeps its ImageNet statistics (batches of correlated robot frames make poor statistics)."""
    for x in m.modules():
        if isinstance(x, nn.BatchNorm2d):
            x.eval()


def crop_resize(x, frac, rng=None):
    """x: float (n, 3, RES, RES). A square crop of side frac * RES (random position if rng, else centred),
    resampled to RES x RES."""
    if frac >= 1.0:
        return x
    n, s = len(x), frac * x.shape[-1]
    res = x.shape[-1]
    room = x.shape[-1] - s
    if rng is None:
        o = torch.full((n, 2), room / 2)
    else:
        o = torch.from_numpy(rng.random((n, 2)) * room).float()
    o = o.to(x.device)
    boxes = torch.cat([torch.arange(n, device=x.device)[:, None].float(), o, o + s], 1)
    return roi_align(x, boxes, output_size=res, spatial_scale=1.0, sampling_ratio=2, aligned=True)


def normalise(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def prep_sim(x, frac, res=RES):
    """Simulator frames, float (n, 3, 256, 256) in [0, 1] -> encoder input, like the stored frames then a centre crop."""
    x = Fn.interpolate(x, size=(res, res), mode="bilinear", antialias=True, align_corners=False)
    x = (x * 255).round() / 255                                            # the stored frames are uint8
    return normalise(crop_resize(x, frac))
