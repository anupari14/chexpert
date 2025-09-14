# test_chexlocalize_chexseg_single.py
# Run: python3 test_chexlocalize_chexseg_single.py

import os, json
import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn.functional as F
import torchvision
import torchxrayvision as xrv
from torchcam.methods import GradCAM


# ========= HARD-CODED PATHS FOR QUICK TEST =========
IMG_PATH = "covid-19-pneumonia-58-prior.jpg"      # <-- set this
LABEL    = "Edema"                  # any from model.pathologies; or set to None to auto top-1
GT_MASK_PATH = None                       # e.g., "path/to/gt_mask.png" (CheXlocalize). Leave None to skip
POINT_XY = None                           # e.g., (742, 512) if you have a CheXlocalize point; else None
CHEXSEG_MASK_PATH = None                  # e.g., "path/to/chexseg_pred_mask.png" to evaluate CheXseg; else None
OUT_DIR = "single_out"
# ===================================================

ALPHA = 0.45     # overlay strength for red CAM
BBOX_THR = 0.6   # weak bbox threshold on normalized CAM
IMG_SIZE = 224   # model input size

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

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    assert os.path.exists(IMG_PATH), f"Image not found: {IMG_PATH}"

    # Load image and model
    img0 = Image.open(IMG_PATH).convert("L")
    H0, W0 = img0.height, img0.width
    base_rgb = Image.merge("RGB", (img0, img0, img0))
    model = load_model()
    labels = model.pathologies

    # Prepare CAM extractor BEFORE forward
    target_layer = last_conv_layer(model)
    cam_extractor = GradCAM(model, target_layer=target_layer)

    # Forward once
    x = preprocess_224(img0)     # (1,1,224,224)
    logits = model(x)            # (1, num_labels)
    probs = torch.sigmoid(logits)[0].detach().cpu().numpy()

    # Choose class index
    if LABEL and LABEL in labels:
        cls_idx = int(labels.index(LABEL))
        chosen_label = LABEL
    else:
        cls_idx = int(np.argmax(probs))
        chosen_label = labels[cls_idx]

    score_prob = float(probs[cls_idx])

    # CAM for chosen class (single class → no retain_graph needed)
    cams = cam_extractor(class_idx=int(cls_idx), scores=logits)
    cam_small = cams[-1].squeeze().detach().cpu().numpy()
    cam01 = resize_to(cam_small, (H0, W0), is_mask=False)   # normalized [0,1] at original size

    # Save CAM overlay + weak bbox
    out_cam_png = os.path.join(OUT_DIR, f"{os.path.basename(IMG_PATH)}.__{chosen_label}.cam.png")
    vis = overlay_red(base_rgb, cam01, text=f"{chosen_label}: {score_prob:.3f}")
    bb = weak_bbox(cam01, BBOX_THR)
    if bb is not None:
        draw = ImageDraw.Draw(vis); draw.rectangle(bb, outline="red", width=3)
    vis.save(out_cam_png)

    # Evaluate vs CheXlocalize GT mask/point (if provided)
    gt_mask = load_mask_bool(GT_MASK_PATH, target_hw=(H0, W0)) if GT_MASK_PATH else None
    cam_bin = (cam01 >= 0.5)  # simple threshold for a binary mask
    dice_cam, iou_cam = dice_iou(cam_bin, gt_mask)
    hit_point, hit_in_mask = pointing_game(cam01, POINT_XY, gt_mask)

    # Optional: evaluate CheXseg predicted mask (if provided)
    chexseg_mask = load_mask_bool(CHEXSEG_MASK_PATH, target_hw=(H0, W0)) if CHEXSEG_MASK_PATH else None
    chexseg_dice, chexseg_iou = dice_iou(chexseg_mask, gt_mask) if (chexseg_mask is not None and gt_mask is not None) else (None, None)

    # Optional: save overlays for GT and CheXseg masks
    if gt_mask is not None:
        m = np.where(gt_mask, 160, 0).astype(np.uint8)
        base = np.array(base_rgb).astype(np.float32)
        heat = np.zeros_like(base); heat[...,1] = m               # green = GT
        blended = (0.35*heat + 0.65*base).clip(0,255).astype(np.uint8)
        Image.fromarray(blended).save(os.path.join(OUT_DIR, f"{os.path.basename(IMG_PATH)}.__{chosen_label}.gtmask.png"))
    if chexseg_mask is not None:
        m = np.where(chexseg_mask, 160, 0).astype(np.uint8)
        base = np.array(base_rgb).astype(np.float32)
        heat = np.zeros_like(base); heat[...,2] = m               # blue = CheXseg pred
        blended = (0.35*heat + 0.65*base).clip(0,255).astype(np.uint8)
        Image.fromarray(blended).save(os.path.join(OUT_DIR, f"{os.path.basename(IMG_PATH)}.__{chosen_label}.chexseg.png"))

    # Save metrics
    metrics = {
        "image": IMG_PATH,
        "label": chosen_label,
        "probability": score_prob,
        "cam_png": out_cam_png,
        "dice_cam_vs_gt": dice_cam,
        "iou_cam_vs_gt": iou_cam,
        "point_hit_exact": hit_point,
        "point_hit_in_gt_mask": hit_in_mask,
        "chexseg_dice_vs_gt": chexseg_dice,
        "chexseg_iou_vs_gt": chexseg_iou,
    }
    with open(os.path.join(OUT_DIR, "metrics_single.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("Saved:")
    print(" ", out_cam_png)
    if GT_MASK_PATH: print(" ", os.path.join(OUT_DIR, f"{os.path.basename(IMG_PATH)}.__{chosen_label}.gtmask.png"))
    if CHEXSEG_MASK_PATH: print(" ", os.path.join(OUT_DIR, f"{os.path.basename(IMG_PATH)}.__{chosen_label}.chexseg.png"))
    print(" ", os.path.join(OUT_DIR, "metrics_single.json"))
    print("\nMetrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
