"""Throughput of candidate frozen image encoders on this CPU (images/s, batch 32)."""
import sys, time
import torch, torchvision
from transformers import AutoModel

torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 4)


def bench(name, f, res, n=3, bs=32):
    x = torch.rand(bs, 3, res, res)
    with torch.inference_mode():
        out = f(x)
        t0 = time.time()
        for _ in range(n):
            out = f(x)
    dt = (time.time() - t0) / n
    print(f"{name:28s} {res}px  {bs / dt:7.1f} img/s  out {tuple(out.shape)}", flush=True)


r18 = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval()
trunk = torch.nn.Sequential(*list(r18.children())[:-2])
bench("resnet18 (4x4x512)", trunk, 128)
dino = AutoModel.from_pretrained("facebook/dinov2-small").eval()
bench("dinov2-small (16x16x384)", lambda x: dino(pixel_values=x).last_hidden_state, 224)
sig = AutoModel.from_pretrained("google/siglip-base-patch16-224").vision_model.eval()
bench("siglip-base (14x14x768)", lambda x: sig(pixel_values=x).last_hidden_state, 224)
