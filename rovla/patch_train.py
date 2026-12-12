"""[RoVLA] Let finetune.py start from a finished VLA-Adapter checkpoint.

With --use_minivlm True (needed so Qwen action tokens are built correctly), the original
script builds the model from the *base* VLM. If ROVLA_INIT=<checkpoint dir> is set, this
patch instead loads the full trained VLA weights (model.safetensors) from that folder, and
uses them as the base for merging LoRA when saving. Without ROVLA_INIT nothing changes.
"""
import sys

p = (sys.argv[1] if len(sys.argv) > 1 else "/workspace/VLA-Adapter") + "/vla-scripts/finetune.py"
s = open(p).read()
if "[RoVLA]" in s:
    print("already patched")
    raise SystemExit
old = "    if cfg.use_minivlm:\n        hf_token = ''\n"
new = (
    "    if cfg.use_minivlm and os.environ.get(\"ROVLA_INIT\"):  # [RoVLA]\n"
    "        from safetensors.torch import load_file\n"
    "        config = AutoConfig.from_pretrained(\"pretrained_models/configs/config.json\")\n"
    "        vla = AutoModelForVision2Seq.from_config(config, torch_dtype=torch.bfloat16).to(device_id)\n"
    "        RAW_STATE_DICT = load_file(os.path.join(os.environ[\"ROVLA_INIT\"], \"model.safetensors\"))\n"
    "        missing_keys, unexpected_keys = vla.load_state_dict(RAW_STATE_DICT, strict=False)\n"
    "        print(f\"[RoVLA] init from {os.environ['ROVLA_INIT']} | missing keys: {len(missing_keys)} | unexpected keys: {len(unexpected_keys)}\")\n"
    "        if missing_keys: print('[RoVLA] missing:', missing_keys[:10])\n"
    "    elif cfg.use_minivlm:\n"
    "        hf_token = ''\n"
)
assert s.count(old) == 1, "anchor not found"
s = s.replace(old, new)
open(p, "w").write(s)
print("patched:", "ROVLA_INIT" in s)
