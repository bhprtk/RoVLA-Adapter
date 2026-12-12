"""Compare a fine-tuned checkpoint folder with the original VLA-Adapter checkpoint."""
import json, sys, torch
from safetensors.torch import load_file

A = "outputs/LIBERO-Goal"                                   # original
B = sys.argv[1] if len(sys.argv) > 1 else "outputs/rovla-smoke"


def strip(sd):
    return {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).abs().mean() / (a.abs().mean() + 1e-12)).item()


import glob
for name in ["action_head", "proprio_projector"]:
    fa = glob.glob(f"{A}/{name}--*checkpoint.pt")[0]
    fb = glob.glob(f"{B}/{name}--*checkpoint.pt")
    print(f"\n== {name}: {fa} vs {fb}")
    sa, sb = strip(torch.load(fa, map_location="cpu")), strip(torch.load(fb[0], map_location="cpu"))
    print("  same keys:", set(sa) == set(sb))
    d = sorted(((rel(sa[k], sb[k]), k) for k in sa if k in sb), reverse=True)
    print("  mean relative change:", sum(x for x, _ in d) / len(d))
    print("  largest:", [(round(x, 4), k) for x, k in d[:3]])

print("\n== VLM weights (model.safetensors)")
ma, mb = load_file(f"{A}/model.safetensors"), load_file(f"{B}/model.safetensors")
print("  only in original:", sorted(set(ma) - set(mb))[:5])
print("  only in fine-tuned:", sorted(set(mb) - set(ma))[:5])
d = sorted(((rel(ma[k], mb[k]), k) for k in ma if k in mb and ma[k].shape == mb[k].shape), reverse=True)
print("  shape mismatches:", [k for k in ma if k in mb and ma[k].shape != mb[k].shape][:5])
print("  mean relative change:", sum(x for x, _ in d) / len(d))
print("  largest:", [(round(x, 4), k) for x, k in d[:5]])

print("\n== config.json differences (top-level keys)")
ca, cb = json.load(open(f"{A}/config.json")), json.load(open(f"{B}/config.json"))
for k in sorted(set(ca) | set(cb)):
    if k == "norm_stats":
        print("  norm_stats keys:", sorted(ca.get(k, {}))[:6], "vs", sorted(cb.get(k, {}))[:6])
    elif ca.get(k) != cb.get(k) and k != "text_config":
        print(f"  {k}: {str(ca.get(k))[:80]}  ->  {str(cb.get(k))[:80]}")
ta, tb = ca.get("text_config", {}), cb.get("text_config", {})
for k in sorted(set(ta) | set(tb)):
    if ta.get(k) != tb.get(k):
        print(f"  text_config.{k}: {ta.get(k)} -> {tb.get(k)}")
