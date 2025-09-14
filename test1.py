# cam_chexpert.py
# Usage: python3 cam_chexpert.py /path/to/cxr.png  --topk 3
# Outputs: cam_outputs/*.png + predictions.json + topk_cam_outputs.json

import os, json, argparse
import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn.functional as F
import torchvision
import torchxrayvision as xrv
from torchcam.methods import GradCAM


# --------------------------- CONFIG DEFAULTS --------------------------- #
DEFAULT_TOPK = 3
SAVE_DIR = "cam_outputs"
ALPHA = 0.45       # overlay strength for the red heatmap
BBOX_THR = 0.6     # weak bbox threshold on CAM (0..1)
# ---------------------------------------------------------------------- #


def load_model():
    """Load TorchXRayVision DenseNet-121 with CheXpert weights."""
    model = xrv.models.DenseNet(weights="densenet121-res224-chex").eval()
    return model


def preprocess_to_224_tensor(img_path: str) -> torch.Tensor:
    """Load CXR -> grayscale -> numpy -> normalize -> (C,H,W) -> XRV crop+resize -> torch tensor (1,1,224,224)."""
    pil = Image.open(img_path).convert("L")
    arr = np.array(pil)                              # H x W, uint8
    arr = xrv.datasets.normalize(arr, 255.0)         # -> [0,1] float32

    if arr.ndim == 2:
        arr = arr[None, :, :]                        # 1 x H x W

    tfm = torchvision.transforms.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(224),
    ])
    ten = tfm(arr)                                   # -> torch.FloatTensor (1,224,224)
    ten = torch.as_tensor(ten).float().unsqueeze(0)  # -> (1,1,224,224)
    return ten


def last_conv_layer(model):
    """Return a stable last conv layer for DenseNet-121 (CheXpert)."""
    # This exists in TorchXRayVision DenseNet-121
    return model.features.denseblock4.denselayer16.conv2


def tensor_to_base_rgb(t1: torch.Tensor) -> Image.Image:
    """Create a 3-channel 8-bit base image (224x224) from normalized tensor (1,1,224,224)."""
    g = t1[0, 0].detach().cpu().numpy()
    g = np.clip(g, 0, 1)
    img = (np.stack([g, g, g], axis=-1) * 255).astype(np.uint8)
    return Image.fromarray(img)


def resize_cam_to_input(cam_np: np.ndarray, hw):
    """Resize a (h,w) CAM to (H,W) using bilinear, light-smooth, then normalize to [0,1]."""
    H, W = hw
    t = torch.from_numpy(cam_np).float()[None, None, ...]     # (1,1,h,w)
    t = F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)
    t = F.avg_pool2d(t, 5, stride=1, padding=2)               # denoise a bit
    cam = t.squeeze().cpu().numpy()                           # (H,W)
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def weak_bbox(cam_norm: np.ndarray, thr=BBOX_THR):
    """Compute a weak bbox from a normalized [0,1] CAM."""
    ys, xs = np.where(cam_norm >= thr)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def overlay_red(base_pil: Image.Image, cam_norm: np.ndarray, alpha=ALPHA,
                label=None, score=None, draw_bbox=True, out_png="out.png"):
    """Overlay a red heatmap on base image, optionally draw weak bbox & label text, then save."""
    base = np.asarray(base_pil).astype(np.float32)            # (H,W,3)
    heat = np.zeros_like(base)
    heat[..., 0] = cam_norm * 255.0                           # red channel only
    blended = (alpha * heat + (1 - alpha) * base).clip(0, 255).astype(np.uint8)
    out = Image.fromarray(blended)

    if draw_bbox:
        bb = weak_bbox(cam_norm)
        if bb is not None:
            draw = ImageDraw.Draw(out)
            draw.rectangle(bb, outline="red", width=3)

    if label is not None and score is not None:
        draw = ImageDraw.Draw(out)
        text = f"{label}: {score:.3f}"
        w = 8 * len(text) + 12
        draw.rectangle([5, 5, 5 + w, 28], fill="black")
        draw.text((10, 8), text, fill="white")

    out.save(out_png)


def run_cam_on_topk(img_path: str, topk: int = DEFAULT_TOPK):
    os.makedirs(SAVE_DIR, exist_ok=True)

    model = load_model()
    x = preprocess_to_224_tensor(img_path)              # (1,1,224,224)
    base = tensor_to_base_rgb(x)

    # Hook BEFORE forward; do NOT use torch.no_grad() for GradCAM
    target_layer = last_conv_layer(model)
    cam_extractor = GradCAM(model, target_layer=target_layer)

    # One forward, then multiple CAMs → keep the graph for all but last class
    logits = model(x)                                   # (1, num_labels)
    scores = logits[0].detach().cpu().numpy()
    labels = model.pathologies

    # pick top-K
    topk_idx = np.argsort(-scores)[:topk]
    H, W = x.shape[-2], x.shape[-1]

    results = []
    for i, idx in enumerate(topk_idx):
        lab = labels[int(idx)]
        # If you kept `scores` from logits.detach(), recompute class score from fresh logits to print:
        sc = float(logits[0, int(idx)].item())

        # For multiple classes with one forward: retain graph (True for all but the last)
        retain = (i < len(topk_idx) - 1)
        cams = cam_extractor(class_idx=int(idx), scores=logits, retain_graph=retain)
        cam = cams[-1].squeeze().detach().cpu().numpy()       # often 7x7
        cam = resize_cam_to_input(cam, (H, W))                # -> 224x224 in [0,1]

        out_png = os.path.join(SAVE_DIR, f"cam_{i+1}_{lab.replace(' ', '_')}.png")
        overlay_red(base, cam, label=lab, score=sc, draw_bbox=True, out_png=out_png)

        results.append({"rank": i + 1, "label": lab, "score": sc, "cam_png": out_png})

    # Save JSONs
    with open(os.path.join(SAVE_DIR, "predictions.json"), "w") as f:
        json.dump({lab: float(logits[0, j].item()) for j, lab in enumerate(labels)}, f, indent=2)
    with open(os.path.join(SAVE_DIR, "topk_cam_outputs.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("Saved overlays:")
    for r in results:
        print(f"  {r['cam_png']}  ({r['label']}: {r['score']:.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="Path to chest X-ray image (PNG/JPG).")
    ap.add_argument("--topk", type=int, default=DEFAULT_TOPK, help="Number of top classes to visualize.")
    args = ap.parse_args()

    run_cam_on_topk(args.image, topk=args.topk)


if __name__ == "__main__":
    main()
