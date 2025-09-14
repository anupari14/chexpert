import torch
import torchxrayvision as xrv
import torchvision
import numpy as np
from PIL import Image

# Load model (CheXpert weights)
model = xrv.models.DenseNet(weights="densenet121-res224-chex").eval()

# Load image and convert to NumPy
img_path = "/Users/vijay/chexpert/covid-19-pneumonia-58-prior.jpg"
pil = Image.open(img_path).convert("L")
img = np.array(pil)

# Normalize [0,1]
img = xrv.datasets.normalize(img, 255)

# Add channel dim (C,H,W)
if img.ndim == 2:
    img = img[None, :, :]

# TorchXRayVision transforms
transform = torchvision.transforms.Compose([
    xrv.datasets.XRayCenterCrop(),
    xrv.datasets.XRayResizer(224),
])

# Apply transforms
img_t = transform(img)                  # should be torch tensor (1,224,224)
img_t = torch.as_tensor(img_t).float()  # ensure tensor
img_t = img_t.unsqueeze(0)              # (1,1,224,224)

# Inference
with torch.no_grad():
    preds = model(img_t)

# Map predictions to pathologies
probs = preds[0].cpu().numpy().tolist()
result = dict(zip(model.pathologies, probs))
for k, v in sorted(result.items(), key=lambda kv: -kv[1])[:10]:
    print(f"{k:20s}: {v:.3f}")
