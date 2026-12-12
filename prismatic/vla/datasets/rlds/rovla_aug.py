"""
rovla_aug.py  --  RoVLA-Adapter targeted image augmentation.

Extra augmentations applied AFTER VLA-Adapter's default dlimp augmentation
(crop + colour jitter), only when the environment variable ROVLA_AUG=1.
Each op targets one LIBERO-Plus visual perturbation family:

  camera      -> small random rotation + translation (on top of a wider random crop)
  light       -> random gamma + per-channel colour tint
  sensor noise-> ONE of: gaussian blur / motion blur / fog / pixel noise (p = 0.5)

No flips and no large rotations: actions are not transformed, so the image
must stay consistent with the recorded robot motion.

Works on uint8 or float images of shape [..., H, W, C].

Strength choices ("train on severity 1-3, test on LIBERO-Plus levels 1-5"):
  - Blur / noise / brightness / contrast ranges follow ImageNet-C severities 1-3.
  - Shift range follows DrQ's random shift (+-4 px on 84 px images).
  - Rotation, gamma, tint, fog and the 0.5 probabilities are design choices (kept mild).

References:
  [1] D. Hendrycks, T. Dietterich. Benchmarking Neural Network Robustness to Common
      Corruptions and Perturbations (ImageNet-C). ICLR 2019.
  [2] I. Kostrikov, D. Yarats, R. Fergus. Image Augmentation Is All You Need:
      Regularizing Deep Reinforcement Learning from Pixels (DrQ). ICLR 2021.
  [3] S. Fei et al. LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action
      Models. arXiv:2510.13626, 2025.  (perturbation categories targeted; no data used)
  [4] VLA-Adapter (OpenHelix-Team/VLA-Adapter): default augmentation this file extends.
"""

import math

import tensorflow as tf

# ----------------------------- settings ---------------------------------------
P_GEOM = 0.5          # prob. of rotation/translation
MAX_ROT_DEG = 5.0     # +- degrees
MAX_SHIFT = 0.05      # +- fraction of image size (DrQ: +-4 px on 84 px ~ 4.8%)
P_PHOTO = 0.5         # prob. of gamma + tint
GAMMA = (0.7, 1.4)
TINT = (0.85, 1.15)   # per-channel gain
P_CORRUPT = 0.5       # prob. of applying one corruption
GBLUR_SIGMA = (0.5, 3.0)   # ImageNet-C gaussian_blur severity 1-3: sigma 1, 2, 3
MBLUR_LEN = (5, 15)   # odd kernel length, px; ImageNet-C motion_blur sev 1-3 radius 10-15
FOG_ALPHA = (0.1, 0.45)   # simplified uniform haze (ImageNet-C fog uses a plasma fractal)
NOISE_STD = (0.02, 0.12)  # ImageNet-C gaussian_noise severity 1-2; capped because LIBERO-Plus "noise" is mainly blur/fog


def _u(lo, hi):
    return tf.random.uniform([], lo, hi)


def _coin(p):
    return tf.random.uniform([]) < p


# ----------------------------- camera -----------------------------------------
def _rotate_shift(img):
    """img: [N,H,W,C] float32 in [0,1]."""
    h = tf.cast(tf.shape(img)[1], tf.float32)
    w = tf.cast(tf.shape(img)[2], tf.float32)
    ang = _u(-MAX_ROT_DEG, MAX_ROT_DEG) * math.pi / 180.0
    tx = _u(-MAX_SHIFT, MAX_SHIFT) * w
    ty = _u(-MAX_SHIFT, MAX_SHIFT) * h
    c, s = tf.cos(ang), tf.sin(ang)
    cx, cy = (w - 1.0) / 2.0, (h - 1.0) / 2.0
    # inverse map: output pixel -> input pixel (rotation about centre, then shift)
    a0, a1 = c, s
    b0, b1 = -s, c
    a2 = cx - a0 * cx - a1 * cy - tx
    b2 = cy - b0 * cx - b1 * cy - ty
    t = tf.stack([a0, a1, a2, b0, b1, b2, 0.0, 0.0])
    t = tf.tile(t[None], [tf.shape(img)[0], 1])
    return tf.raw_ops.ImageProjectiveTransformV3(
        images=img, transforms=t, output_shape=tf.shape(img)[1:3],
        interpolation="BILINEAR", fill_mode="REFLECT", fill_value=0.0)


# ----------------------------- light ------------------------------------------
def _gamma_tint(img):
    g = _u(*GAMMA)
    gains = tf.random.uniform([3], TINT[0], TINT[1])
    img = tf.pow(tf.clip_by_value(img, 1e-6, 1.0), g)
    return img * gains


# ----------------------------- sensor noise -----------------------------------
def _depthwise(img, k2d):
    """Convolve [N,H,W,3] with a 2-D kernel, reflect padding."""
    kh, kw = tf.shape(k2d)[0], tf.shape(k2d)[1]
    ph, pw = kh // 2, kw // 2
    x = tf.pad(img, [[0, 0], [ph, ph], [pw, pw], [0, 0]], mode="REFLECT")
    k = tf.tile(k2d[:, :, None, None], [1, 1, 3, 1])
    return tf.nn.depthwise_conv2d(x, k, strides=[1, 1, 1, 1], padding="VALID")


def _gaussian_blur(img):
    sigma = _u(*GBLUR_SIGMA)
    r = tf.cast(tf.math.ceil(2.0 * sigma), tf.int32)
    x = tf.cast(tf.range(-r, r + 1), tf.float32)
    k1 = tf.exp(-(x ** 2) / (2.0 * sigma ** 2))
    k1 = k1 / tf.reduce_sum(k1)
    return _depthwise(img, k1[:, None] * k1[None, :])


def _motion_blur(img):
    n = tf.random.uniform([], MBLUR_LEN[0] // 2, MBLUR_LEN[1] // 2 + 1, dtype=tf.int32) * 2 + 1
    eye = tf.eye(n)
    horiz = tf.tensor_scatter_nd_update(tf.zeros([n, n]), tf.stack([tf.fill([n], n // 2), tf.range(n)], 1), tf.ones([n]))
    vert = tf.transpose(horiz)
    diag = eye
    anti = tf.reverse(eye, [1])
    k = tf.switch_case(tf.random.uniform([], 0, 4, dtype=tf.int32),
                       [lambda: horiz, lambda: vert, lambda: diag, lambda: anti])
    k = k / tf.cast(n, tf.float32)
    return _depthwise(img, k)


def _fog(img):
    a = _u(*FOG_ALPHA)
    haze = _u(0.7, 0.95)                      # light grey/white haze colour
    mean = tf.reduce_mean(img, axis=[1, 2, 3], keepdims=True)
    img = (img - mean) * (1.0 - 0.5 * a) + mean   # lower contrast
    return img * (1.0 - a) + haze * a


def _pixel_noise(img):
    return img + tf.random.normal(tf.shape(img), 0.0, _u(*NOISE_STD))


def _corrupt(img):
    i = tf.random.uniform([], 0, 4, dtype=tf.int32)
    return tf.switch_case(i, [lambda: _gaussian_blur(img), lambda: _motion_blur(img),
                              lambda: _fog(img), lambda: _pixel_noise(img)])


# ----------------------------- entry point ------------------------------------
def rovla_augment(image):
    """image: [..., H, W, C] uint8 or float in [0,1]. Returns same dtype/shape."""
    in_dtype = image.dtype
    shape = tf.shape(image)
    img = tf.image.convert_image_dtype(image, tf.float32)
    img = tf.reshape(img, tf.concat([[-1], shape[-3:]], 0))

    img = tf.cond(_coin(P_GEOM), lambda: _rotate_shift(img), lambda: img)
    img = tf.cond(_coin(P_PHOTO), lambda: _gamma_tint(img), lambda: img)
    img = tf.cond(_coin(P_CORRUPT), lambda: _corrupt(img), lambda: img)

    img = tf.clip_by_value(img, 0.0, 1.0)
    img = tf.reshape(img, shape)
    return tf.image.convert_image_dtype(img, in_dtype, saturate=True)


# Stronger settings for VLA-Adapter's own (dlimp) augmentation when ROVLA_AUG=1
ROVLA_DLIMP_KWARGS = dict(
    random_resized_crop=dict(scale=[0.75, 0.95], ratio=[0.9, 1.1]),
    random_brightness=[0.3],      # = ImageNet-C brightness severity 1-3 (+0.1..0.3)
    random_contrast=[0.4, 1.4],   # lower bound = ImageNet-C contrast severity 1
    random_saturation=[0.6, 1.4],
    random_hue=[0.1],
    augment_order=[
        "random_resized_crop",
        "random_brightness",
        "random_contrast",
        "random_saturation",
        "random_hue",
    ],
)
