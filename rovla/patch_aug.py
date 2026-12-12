"""Wire RoVLA augmentation into VLA-Adapter (only active when ROVLA_AUG=1)."""
import shutil, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/workspace/VLA-Adapter"
RLDS = f"{ROOT}/prismatic/vla/datasets/rlds"
shutil.copy("/workspace/rovla_aug.py" if len(sys.argv) < 3 else sys.argv[2], f"{RLDS}/rovla_aug.py")

# 1) obs_transforms.py: run rovla_augment after the default dlimp augmentation
p = f"{RLDS}/obs_transforms.py"
s = open(p).read()
if "[RoVLA]" not in s:
    s = s.replace(
        "from absl import logging\n",
        "from absl import logging\n\n"
        "import os  # [RoVLA]\n"
        "if os.environ.get(\"ROVLA_AUG\") == \"1\":\n"
        "    from prismatic.vla.datasets.rlds.rovla_aug import rovla_augment as _rovla\n"
        "else:\n"
        "    _rovla = lambda x: x\n", 1)
    old = ("            lambda: dl.transforms.augment_image(\n"
           "                obs[f\"image_{name}\"],\n"
           "                **kwargs,\n"
           "                seed=seed + i,  # augment each image differently\n"
           "            ),\n")
    new = ("            lambda: _rovla(dl.transforms.augment_image(\n"
           "                obs[f\"image_{name}\"],\n"
           "                **kwargs,\n"
           "                seed=seed + i,  # augment each image differently\n"
           "            )),\n")
    assert old in s, "obs_transforms anchor not found"
    s = s.replace(old, new)
    open(p, "w").write(s)

# 2) datasets.py: stronger crop / colour settings for the default augmentation
p = f"{ROOT}/prismatic/vla/datasets/datasets.py"
s = open(p).read()
if "[RoVLA]" not in s:
    old = "        # fmt: on\n\n        # Initialize RLDS Dataset\n"
    new = ("        # fmt: on\n"
           "        import os  # [RoVLA]\n"
           "        if image_aug and os.environ.get(\"ROVLA_AUG\") == \"1\":\n"
           "            from prismatic.vla.datasets.rlds.rovla_aug import ROVLA_DLIMP_KWARGS\n"
           "            rlds_config[\"frame_transform_kwargs\"][\"image_augment_kwargs\"] = dict(ROVLA_DLIMP_KWARGS)\n"
           "            print(\"[RoVLA] targeted augmentation ON\")\n\n"
           "        # Initialize RLDS Dataset\n")
    assert old in s, "datasets.py anchor not found"
    s = s.replace(old, new)
    open(p, "w").write(s)

a = open(f"{RLDS}/obs_transforms.py").read()
b = open(p).read()
print("patched:", "_rovla(dl.transforms" in a and "ROVLA_DLIMP_KWARGS" in b)
