import time, torch
from pyunwrap.models.ambiguity_net import AmbiguityNet

dev = "cuda"
model = AmbiguityNet(pretrained=False, k_max=10.0).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

for bs in (4, 8, 16, 32):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        x = torch.randn(bs, 3, 256, 256, device=dev)
        for i in range(6):
            if i == 1:                      # skip warmup step
                torch.cuda.synchronize(); t0 = time.time()
            out = model(x)
            loss = out.k_continuous.mean() + out.phi_hat.mean()
            opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize()
        step = (time.time() - t0) / 5
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"batch {bs:2d}: {step*1000:6.0f} ms/step, peak {peak:.2f} GB")
    except torch.cuda.OutOfMemoryError:
        print(f"batch {bs:2d}: out of memory at fp32")
        break