import os, json, numpy as np
from PIL import Image, ImageDraw
import torch, torchvision, torchxrayvision as xrv
from torchcam.methods import SmoothGradCAMpp  # or GradCAM
from torchcam.utils import overlay_mask

TOPK = 3
SAVE_DIR = "cam_outputs"
HEATMAP_ALPHA = 0.45
BBOX_THRESHOLD = 0.6
DRAW_WEAK_BBOX = True
METHOD = "smooth"  # "smooth" or "gradcam"

def load_model():
    m = xrv.models.DenseNet(weights="densenet121-res224-chex").eval()
    return m

def preprocess_to_224_tensor(img_path):
    pil = Image.open(img_path).convert("L")
    arr = np.array(pil)
    arr = xrv.datasets.normalize(arr, 255.0)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    tfm = torchvision.transforms.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(224),
    ])
    ten = tfm(arr)                      # (1,224,224) torch float
    ten = torch.as_tensor(ten).float().unsqueeze(0)  # (1,1,224,224)
    return ten

def get_target_layer(model):
    # Prefer the last conv; fallback to the whole 'features' block if needed
    return getattr(getattr(getattr(model.features, 'denseblock4').denselayer16, 'conv2', None), '__self__', None) \
           or model.features

def to_base_rgb(t1):
    base = t1[0,0].detach().cpu().numpy()
    base = np.clip(base, 0, 1)
    base_rgb = (np.stack([base, base, base], -1) * 255).astype(np.uint8)
    return Image.fromarray(base_rgb)

def weak_bbox_from_cam(cam_np, thr_frac=BBOX_THRESHOLD):
    cam = cam_np - cam_np.min()
    vmax = cam.max() + 1e-8
    cam_norm = cam / vmax
    ys, xs = np.where(cam_norm >= thr_frac)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

def get_cam_extractor(model, target_layer):
    if METHOD.lower() == "smooth":
        return SmoothGradCAMpp(model, target_layer=target_layer)
    else:
        from torchcam.methods import GradCAM
        return GradCAM(model, target_layer=target_layer)

def save_overlay_and_box(base_img_pil, cam_np, out_png, label=None, score=None):
    cam = cam_np - cam_np.min()
    if cam.max() > 0: cam = cam / cam.max()
    cam_uint8 = (cam * 255).astype(np.uint8)
    cam_pil = Image.fromarray(cam_uint8, mode="L")
    blended = overlay_mask(base_img_pil, cam_pil, alpha=HEATMAP_ALPHA)

    if DRAW_WEAK_BBOX:
        bb = weak_bbox_from_cam(cam_np)
        if bb is not None:
            draw = ImageDraw.Draw(blended)
            draw.rectangle(bb, outline="red", width=3)

    if label is not None and score is not None:
        draw = ImageDraw.Draw(blended)
        text = f"{label}: {score:.3f}"
        w = 8 * len(text) + 10
        draw.rectangle([5, 5, 5 + w, 28], fill="black")
        draw.text((10, 8), text, fill="white")

    blended.save(out_png)

def run_cam_on_topk(img_path):
    os.makedirs(SAVE_DIR, exist_ok=True)
    model = load_model()
    x = preprocess_to_224_tensor(img_path)
    base_pil = to_base_rgb(x)

    # ---- Hook BEFORE forward, and DO NOT use torch.no_grad() for gradient CAMs ----
    target_layer = get_target_layer(model)
    cam_extractor = get_cam_extractor(model, target_layer)
    logits = model(x)  # forward AFTER hooks are in place

    logits_np = logits[0].detach().cpu().numpy()
    labels = model.pathologies
    topk_idx = np.argsort(-logits_np)[:TOPK]
    topk = [(labels[i], float(logits_np[i]), int(i)) for i in topk_idx]

    results = []
    for rank, (lab, score, idx) in enumerate(topk, 1):
        cams = cam_extractor(class_idx=idx, scores=logits)  # grabs the hooked features
        cam = cams[-1].squeeze().detach().cpu().numpy()     # (224,224)
        out_png = os.path.join(SAVE_DIR, f"cam_{rank}_{lab.replace(' ', '_')}.png")
        save_overlay_and_box(base_pil, cam, out_png, label=lab, score=score)
        results.append({"rank": rank, "label": lab, "score": score, "cam_png": out_png})

    with open(os.path.join(SAVE_DIR, "predictions.json"), "w") as f:
        json.dump({lab: float(s) for lab, s in zip(labels, logits_np)}, f, indent=2)
    with open(os.path.join(SAVE_DIR, "topk_cam_outputs.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("Saved:")
    for r in results:
        print(f"  {r['cam_png']}  ({r['label']}: {r['score']:.3f})")

if __name__ == "__main__":
    run_cam_on_topk("covid-19-pneumonia-58-prior.jpg")  # <-- your image
