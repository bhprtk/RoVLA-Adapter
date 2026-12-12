"""Save a grid: original LIBERO frames vs. default aug vs. RoVLA aug."""
import glob, random
import imageio.v2 as imageio
import numpy as np
import tensorflow as tf
import dlimp as dl
from PIL import Image
import sys
sys.path.insert(0, "/workspace/VLA-Adapter")
from prismatic.vla.datasets.rlds.rovla_aug import rovla_augment, ROVLA_DLIMP_KWARGS

DEFAULT = dict(random_resized_crop=dict(scale=[0.9, 0.9], ratio=[1.0, 1.0]), random_brightness=[0.2],
               random_contrast=[0.8, 1.2], random_saturation=[0.8, 1.2], random_hue=[0.05],
               augment_order=["random_resized_crop", "random_brightness", "random_contrast",
                              "random_saturation", "random_hue"])

import re
vids = sorted(glob.glob("/workspace/VLA-Adapter/rollouts/vla-adapter/*/*--success=True--*.mp4"))
vids = [v for v in vids if not re.search(r"\d", v.split("task=")[-1][:-4])]  # clean Step-1 videos only
random.seed(0)
frames = []
for v in random.sample(vids, 4):
    r = imageio.get_reader(v)
    n = r.count_frames()
    frames.append(r.get_data(n // 3))
frames = [np.array(Image.fromarray(f).resize((224, 224))) for f in frames]

rows = []
for f in frames:
    x = tf.constant(f)
    row = [f, dl.transforms.augment_image(x, seed=tf.constant([1, 2]), **DEFAULT).numpy()]
    for k in range(4):
        seed = tf.constant([k + 10, k + 20])
        y = rovla_augment(dl.transforms.augment_image(x, seed=seed, **ROVLA_DLIMP_KWARGS))
        row.append(y.numpy())
    rows.append(np.concatenate(row, 1))
grid = np.concatenate(rows, 0)
Image.fromarray(grid).save("/workspace/aug_preview.png")
print("saved /workspace/aug_preview.png  | columns: original, default aug, 4x RoVLA aug")
