# test_chexlocalize_chexseg_all_labels.py
# Run: python3 test_chexlocalize_chexseg_all_labels.py
# Requires: torch, torchvision, torchcam, torchxrayvision, Pillow, numpy
#
# Change log:
# - FIX: Use retain_graph=True for all but the last class when calling GradCAM,
#        so we can backprop multiple times through the same graph.
# - Removed cam_extractor.clear_hooks() since some TorchCAM versions don't have it.

import os, json, csv
import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn.functional as F
import torchvision
import torchxrayvision as xrv
from torchcam.methods import GradCAM

# ========= HARD-CODED PATHS / OPTIONS =========
IMG_PATH = "covid-19-pneumonia-58-prior.jpg"  # <-- set this (single image)
OUT_DIR  = "all_labels_out"

# Optional supervision (per-label). Leave as None if not available.
# If set, loader will look for files named exactly "<label>.png" inside the dir.
GT_MASKS_DIR        = None  # e.g., "chexlocalize_masks/<image_id>/" with files like 'Edema.png'
CHEXSEG_MASKS_DIR   = None  # e.g., "chexseg_preds/<image_id>/" with files like 'Edema.png'
POINTS_MAP_JSON     = None  # JSON: {"Edema":[x,y], "Consolidation":[x,y], ...}

# Legacy single targets (fallbacks if maps/dirs not provided)
GT_MASK_PATH_SINGLE   = None   # single GT mask (not label-specific)
POINT_XY_SINGLE       = None   # single point (not label-specific)
CHEXSEG_MASK_SINGLE   = None   # single CheXseg mask (not label-specific)

# Visualization / evaluation knobs
ALPHA       = 0.45   # overlay strength for red CAM
BBOX_THR    = 0.6    # weak bbox threshold on normalized CAM
IMG_SIZE    = 224    # model input size
CAM_BIN_THR = 0.5    # threshold to binarize CAM (for Dice/IoU)
# ===================================================


def load_model():
    model = xrv.models.DenseNet(weights="densenet121-res224-chex").eval()
    return model

def preprocess_224(img_pil: Image.Image) -> torch.Tensor:
    arr = np.array(img_pil.convert("L"))           # HxW uint8
    arr = xrv.datasets.normalize(arr, 255.0)       # -> [0,1]
    if arr.ndim == 2:
        arr = arr[None, :, :]
    tfm = torchvision.transforms.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(IMG_SIZE),
    ])
    ten = tfm(arr)                                  # (1,224,224) torch.float32
    return torch.as_tensor(ten).float().unsqueeze(0)  # (1,1,224,224)

def last_conv_layer(model):
    # Stable last conv for DenseNet-121; fallback to model.features if needed
    try:
        return model.features.denseblock4.denselayer16.conv2
    except Exception:
        return model.features

def resize_to(img_np_bool_or_float, out_hw, is_mask=False):
    """Resize mask or CAM to (H,W). Masks: nearest-neighbor; CAMs: bilinear + light smoothing + [0,1] norm."""
    H, W = out_hw
    t = torch.from_numpy(img_np_bool_or_float).float()
    if t.ndim == 2:
        t = t[None, None, ...]
    elif t.ndim == 3:
        t = t.permute(2, 0, 1)[None]  # (1,C,H,W)
    if is_mask:
        t = F.interpolate(t, size=(H, W), mode="nearest")
        out = t.squeeze().cpu().numpy().astype(bool)
        return out
    else:
        t = F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)
        t = F.avg_pool2d(t, 5, stride=1, padding=2)  # denoise a bit
        out = t.squeeze().cpu().numpy()
        out = out - out.min()
        if out.max() > 0:
            out = out / out.max()
        return out

def overlay_red(base_pil: Image.Image, cam01: np.ndarray, text=None):
    base = np.asarray(base_pil).astype(np.float32)        # (H,W,3)
    heat = np.zeros_like(base); heat[..., 0] = cam01 * 255.0
    blended = (ALPHA*heat + (1-ALPHA)*base).clip(0,255).astype(np.uint8)
    out = Image.fromarray(blended)
    if text:
        draw = ImageDraw.Draw(out)
        w = 8*len(text) + 12
        draw.rectangle([5,5,5+w,28], fill="black")
        draw.text((10,8), text, fill="white")
    return out

def weak_bbox(cam01: np.ndarray, thr=BBOX_THR):
    ys, xs = np.where(cam01 >= thr)
    if len(xs)==0 or len(ys)==0: return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

def load_mask_bool(path, target_hw=None):
    if not path or not os.path.exists(path):
        return None
    m = Image.open(path).convert("L")
    m = np.array(m) > 0
    if target_hw is not None and (m.shape[0] != target_hw[0] or m.shape[1] != target_hw[1]):
        m = resize_to(m.astype(float), target_hw, is_mask=True)
    return m

def dice_iou(pred_bool, gt_bool):
    if gt_bool is None or pred_bool is None: return None, None
    inter = np.logical_and(pred_bool, gt_bool).sum()
    p_sum = pred_bool.sum(); g_sum = gt_bool.sum()
    dice = (2*inter)/(p_sum + g_sum + 1e-8)
    union = np.logical_or(pred_bool, gt_bool).sum()
    iou = inter/(union + 1e-8)
    return float(dice), float(iou)

def pointing_game(cam01, point_xy, mask_bool=None):
    if point_xy is None: return None, None
    yy, xx = np.unravel_index(np.argmax(cam01), cam01.shape)
    px, py = int(point_xy[0]), int(point_xy[1])
    hit_point = int((xx == px) and (yy == py))  # exact pixel
    hit_mask = None
    if mask_bool is not None:
        hit_mask = int(mask_bool[yy, xx])
    return hit_point, hit_mask

def sanitize_label(lbl: str) -> str:
    return "".join(c if c.isalnum() or c in ("-","_") else "_" for c in lbl)

def mask_for_label(dir_path, label, target_hw):
    if dir_path is None: return None
    candidate = os.path.join(dir_path, f"{label}.png")
    if not os.path.exists(candidate):
        return None
    return load_mask_bool(candidate, target_hw)

def point_for_label(points_map, label):
    if points_map is None: return None
    v = points_map.get(label)
    if v is None: return None
    if isinstance(v, (list, tuple)) and len(v)==2:
        return (int(v[0]), int(v[1]))
    return None

def main():
    torch.set_grad_enabled(True)  # ensure gradients are on
    os.makedirs(OUT_DIR, exist_ok=True)
    assert os.path.exists(IMG_PATH), f"Image not found: {IMG_PATH}"

    # Load image and model
    img0 = Image.open(IMG_PATH).convert("L")
    H0, W0 = img0.height, img0.width
    base_rgb = Image.merge("RGB", (img0, img0, img0))
    model = load_model()
    labels = list(model.pathologies)
    num_labels = len(labels)

    # Optional per-label points map
    points_map = None
    if POINTS_MAP_JSON and os.path.exists(POINTS_MAP_JSON):
        with open(POINTS_MAP_JSON, "r") as f:
            points_map = json.load(f)

    # Prepare CAM extractor BEFORE forward
    target_layer = last_conv_layer(model)
    cam_extractor = GradCAM(model, target_layer=target_layer)

    # Forward ONCE to build the autograd graph
    x = preprocess_224(img0)     # (1,1,224,224)
    logits = model(x)            # (1, num_labels)
    probs = torch.sigmoid(logits)[0].detach().cpu().numpy()

    # Preload any legacy single targets (resized)
    gt_mask_single    = load_mask_bool(GT_MASK_PATH_SINGLE, target_hw=(H0, W0)) if GT_MASK_PATH_SINGLE else None
    chexseg_single    = load_mask_bool(CHEXSEG_MASK_SINGLE,  target_hw=(H0, W0)) if CHEXSEG_MASK_SINGLE else None
    point_xy_single   = POINT_XY_SINGLE

    all_metrics = []

    for cls_idx, label in enumerate(labels):
        label_safe = sanitize_label(label)
        score_prob = float(probs[cls_idx])

        # Keep the autograd graph for all but the last class
        retain = (cls_idx < num_labels - 1)

        # (optional) avoid grad accumulation on params
        model.zero_grad(set_to_none=True)

        # Grad-CAM for this class (retain_graph fix)
        cams = cam_extractor(
            class_idx=int(cls_idx),
            scores=logits,
            retain_graph=retain
        )
        cam_small = cams[-1].squeeze().detach().cpu().numpy()
        cam01 = resize_to(cam_small, (H0, W0), is_mask=False)   # normalized [0,1] at original size

        # Save CAM overlay + weak bbox
        out_cam_png = os.path.join(OUT_DIR, f"{os.path.basename(IMG_PATH)}.__{label_safe}.cam.png")
        vis = overlay_red(base_rgb, cam01, text=f"{label}: {score_prob:.3f}")
        bb = weak_bbox(cam01, BBOX_THR)
        if bb is not None:
            draw = ImageDraw.Draw(vis); draw.rectangle(bb, outline="red", width=3)
        vis.save(out_cam_png)

        # Resolve per-label GT / CheXseg / point (fall back to single)
        gt_mask = mask_for_label(GT_MASKS_DIR, label, (H0, W0)) or gt_mask_single
        chexseg_mask = mask_for_label(CHEXSEG_MASKS_DIR, label, (H0, W0)) or chexseg_single
        p_xy = point_for_label(points_map, label) or point_xy_single

        # Evaluate CAM vs GT
        cam_bin = (cam01 >= CAM_BIN_THR)
        dice_cam, iou_cam = dice_iou(cam_bin, gt_mask)

        # Pointing game
        hit_point, hit_in_mask = pointing_game(cam01, p_xy, gt_mask)

        # CheXseg vs GT (optional)
        chexseg_dice, chexseg_iou = (None, None)
        if (chexseg_mask is not None) and (gt_mask is not None):
            chexseg_dice, chexseg_iou = dice_iou(chexseg_mask, gt_mask)

        # Optional: save overlays for GT (green) and CheXseg (blue)
        if gt_mask is not None:
            m = np.where(gt_mask, 160, 0).astype(np.uint8)
            base = np.array(base_rgb).astype(np.float32)
            heat = np.zeros_like(base); heat[...,1] = m               # green = GT
            blended = (0.35*heat + 0.65*base).clip(0,255).astype(np.uint8)
            Image.fromarray(blended).save(os.path.join(OUT_DIR, f"{os.path.basename(IMG_PATH)}.__{label_safe}.gtmask.png"))
        if chexseg_mask is not None:
            m = np.where(chexseg_mask, 160, 0).astype(np.uint8)
            base = np.array(base_rgb).astype(np.float32)
            heat = np.zeros_like(base); heat[...,2] = m               # blue = CheXseg pred
            blended = (0.35*heat + 0.65*base).clip(0,255).astype(np.uint8)
            Image.fromarray(blended).save(os.path.join(OUT_DIR, f"{os.path.basename(IMG_PATH)}.__{label_safe}.chexseg.png"))

        # Collect metrics
        all_metrics.append({
            "image": IMG_PATH,
            "label": label,
            "probability": score_prob,
            "cam_png": out_cam_png,
            "dice_cam_vs_gt": dice_cam,
            "iou_cam_vs_gt": iou_cam,
            "point_hit_exact": hit_point,
            "point_hit_in_gt_mask": hit_in_mask,
            "chexseg_dice_vs_gt": chexseg_dice,
            "chexseg_iou_vs_gt": chexseg_iou,
        })

    # Save all metrics
    with open(os.path.join(OUT_DIR, "metrics_all.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Also a light CSV for quick scanning
    csv_path = os.path.join(OUT_DIR, "metrics_all.csv")
    cols = ["image","label","probability","cam_png","dice_cam_vs_gt","iou_cam_vs_gt",
            "point_hit_exact","point_hit_in_gt_mask","chexseg_dice_vs_gt","chexseg_iou_vs_gt"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in all_metrics:
            w.writerow({k: row.get(k, None) for k in cols})

    # Pretty print top few by probability
    topk = sorted(all_metrics, key=lambda d: d["probability"], reverse=True)[:5]
    print("Top-5 labels by probability:")
    for r in topk:
        print(f"  {r['label']:>20s} : {r['probability']:.3f}  -> {os.path.basename(r['cam_png'])}")

    print("\nSaved outputs in:", os.path.abspath(OUT_DIR))
    print("  - PNG overlays: one per label")
    print("  - metrics_all.json")
    print("  - metrics_all.csv")


if __name__ == "__main__":
    main()
