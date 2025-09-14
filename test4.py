# cam_all_labels.py
# Usage:
#   python3 cam_all_labels.py /path/to/cxr.png --out out_all --min_prob 0.10 --thr 0.5
#
# It will:
#   • run DenseNet-121 (CheXpert weights) on the image
#   • compute a Grad-CAM for EVERY label (or only those with prob >= --min_prob)
#   • save a red CAM overlay per label in out_all/
#   • write predictions to out_all/predictions.json

import os, json, argparse, re
import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn.functional as F
import torchvision
import torchxrayvision as xrv
from torchcam.methods import GradCAM

# ---------- helpers ----------
def load_model():
    # CheXpert-pretrained DenseNet-121
    return xrv.models.DenseNet(weights="densenet121-res224-chex").eval()

def preprocess_224(pil_img: Image.Image) -> torch.Tensor:
    # grayscale -> numpy -> normalize -> center-crop -> resize -> tensor (1,1,224,224)
    arr = np.array(pil_img.convert("L"))
    arr = xrv.datasets.normalize(arr, 255.0)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    tfm = torchvision.transforms.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(224),
    ])
    ten = tfm(arr)                                   # torch.FloatTensor (1,224,224)
    return torch.as_tensor(ten).float().unsqueeze(0) # (1,1,224,224)

def last_conv_layer(model):
    # Stable last conv for DenseNet-121
    return model.features.denseblock4.denselayer16.conv2

def to_base_rgb(t1: torch.Tensor, H0: int, W0: int) -> Image.Image:
    # Create 3-channel base image at original size from normalized 224×224 tensor
    g224 = t1[0,0].detach().cpu().numpy()
    g224 = np.clip(g224, 0, 1)
    gray224 = (g224 * 255).astype(np.uint8)
    # upscale to original (bilinear)
    t = torch.from_numpy(gray224).float()[None,None]
    up = F.interpolate(t, size=(H0, W0), mode="bilinear", align_corners=False).squeeze().byte().numpy()
    return Image.merge("RGB", (Image.fromarray(up),)*3)

def resize_cam_to(cam_small: np.ndarray, H: int, W: int) -> np.ndarray:
    t = torch.from_numpy(cam_small).float()[None, None, ...]         # (1,1,h,w)
    t = F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)
    t = F.avg_pool2d(t, 5, stride=1, padding=2)                      # light smoothing
    cam = t.squeeze().cpu().numpy()
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam  # [0,1]

def overlay_red(base_pil: Image.Image, cam01: np.ndarray, label: str, prob: float,
                alpha: float = 0.45) -> Image.Image:
    base = np.asarray(base_pil).astype(np.float32)
    heat = np.zeros_like(base); heat[..., 0] = cam01 * 255.0         # red only
    blended = (alpha*heat + (1-alpha)*base).clip(0,255).astype(np.uint8)
    out = Image.fromarray(blended)
    # draw title
    title = f"{label}: {prob:.3f}"
    draw = ImageDraw.Draw(out)
    w = 8*len(title) + 12
    draw.rectangle([5,5,5+w,28], fill="black")
    draw.text((10,8), title, fill="white")
    return out

def slug(s: str) -> str:
    s = s.strip()
    s = s if s else "no_label"
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:60]

# ---------- main ----------
def run(image_path: str, out_dir: str, min_prob: float, thr_mask: float, all_labels: bool):
    os.makedirs(out_dir, exist_ok=True)
    assert os.path.exists(image_path), f"Image not found: {image_path}"

    # Load image (keep original size for nice overlays)
    img0 = Image.open(image_path).convert("L")
    H0, W0 = img0.height, img0.width

    # Model + CAM hooks
    model = load_model()
    labels = model.pathologies
    target_layer = last_conv_layer(model)
    cam_extractor = GradCAM(model, target_layer=target_layer)

    # Preprocess + forward (no torch.no_grad(); we need gradients for GradCAM)
    x = preprocess_224(img0)               # (1,1,224,224)
    logits = model(x)                      # (1, num_labels)
    probs = torch.sigmoid(logits)[0].detach().cpu().numpy()

    # base image at original size
    base = to_base_rgb(x, H0, W0)

    # Which indices to visualize?
    if all_labels:
        idxs = list(range(len(labels)))
    else:
        # Only those labels meeting the probability cutoff
        idxs = [i for i,p in enumerate(probs) if p >= min_prob]
        # If none meet the threshold, fall back to top-1
        if not idxs:
            idxs = [int(np.argmax(probs))]

    # We’ll do one forward (already done) and backprop per class
    # Use retain_graph=True for all but the last to avoid autograd error
    results = []
    for k, i in enumerate(idxs):
        retain = (k < len(idxs) - 1)
        cams = cam_extractor(class_idx=int(i), scores=logits, retain_graph=retain)
        cam_small = cams[-1].squeeze().detach().cpu().numpy()        # often 7×7
        cam = resize_cam_to(cam_small, H0, W0)                       # -> H0×W0 in [0,1]

        lab = labels[i] if labels[i] else "NoLabel"
        p = float(probs[i])

        out_png = os.path.join(out_dir, f"{os.path.basename(image_path)}.__{slug(lab)}.png")
        overlay_red(base, cam, lab, p).save(out_png)

        # Optionally also save a binary mask from CAM (for debugging / later eval)
        mask = (cam >= thr_mask).astype(np.uint8) * 255
        mask_png = os.path.join(out_dir, f"{os.path.basename(image_path)}.__{slug(lab)}.mask.png")
        Image.fromarray(mask).save(mask_png)

        results.append({"label": lab, "prob": p, "cam_png": out_png, "mask_png": mask_png})

    # Save predictions for ALL labels (sorted hi→lo)
    order = np.argsort(-probs)
    pred_map = [{ "label": labels[i] if labels[i] else "NoLabel",
                  "prob": float(probs[i]) } for i in order]
    with open(os.path.join(out_dir, "predictions.json"), "w") as f:
        json.dump(pred_map, f, indent=2)

    print(f"Saved {len(results)} CAMs to {out_dir}")
    for r in results:
        print(f"  {r['cam_png']}  ({r['label']}: {r['prob']:.3f})")
    print(f"All label probabilities -> {os.path.join(out_dir, 'predictions.json')}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="Path to a chest X-ray (PNG/JPG).")
    ap.add_argument("--out", default="out_all", help="Output directory.")
    ap.add_argument("--min_prob", type=float, default=0.0,
                    help="Only render labels with probability >= this (set 0.0 to render ALL).")
    ap.add_argument("--thr", type=float, default=0.5,
                    help="Threshold for saving a binary CAM mask image.")
    ap.add_argument("--all_labels", action="store_true",
                    help="Force rendering for ALL labels regardless of probability.")
    args = ap.parse_args()
    run(args.image, args.out, args.min_prob, args.thr, args.all_labels)


