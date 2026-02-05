import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.models.resnet import ResNet, BasicBlock

import foolbox as fb
import eagerpy as ep
import tensorflow as tf

# ============================================================
# CONFIG
# ============================================================
MODEL_PATH = "resnet19_gtsrb.pth"
ROOT_GTSRB = "gtsrb_torchvision"
SAVE_DIR = "adv_pytorch_resnet_fgsm"
TRAIN_TEST = "test"

QUANT_MODEL_PATH = "resnet18_gtsrb_quant.tflite"

SUBSET_N = 100000
ATTACK_NAME = "pdg"          # options: "pgd", "fgsm", "cw"
EPSILON = 8/256               # L∞ radius in [0,1] space

os.makedirs(SAVE_DIR, exist_ok=True)

# ============================================================
# MODEL DEFINITION
# ============================================================
class GTSRBTrojanResNet18(nn.Module):
    def __init__(self, num_classes=43):
        super().__init__()
        self.features = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)
        self.features.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.features.maxpool = nn.Identity()
        self.classifier = nn.Identity()

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ============================================================
# LOAD PYTORCH CHECKPOINT
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = GTSRBTrojanResNet18(num_classes=43)
state_dict = torch.load(MODEL_PATH, map_location="cpu")

new_state_dict = {}
for k, v in state_dict.items():
    if k.startswith("classifier.fc"):
        new_k = k.replace("classifier.", "features.")
    else:
        new_k = k
    new_state_dict[new_k] = v
model.load_state_dict(new_state_dict, strict=True)
model.eval().to(device)


# ============================================================
# LOAD GTSRB FROM TORCHVISION
# ============================================================
mean=[0.3403, 0.3121, 0.3214]
std=[0.2724, 0.2608, 0.2669]

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

train_set = datasets.GTSRB(root=ROOT_GTSRB, split=TRAIN_TEST,
                           download=True, transform=transform)

train_loader = DataLoader(train_set, batch_size=len(train_set),
                          shuffle=False)
x_train_t, y_train_t = next(iter(train_loader))

# keep CPU copy for saving
x_train_np = x_train_t.permute(0, 2, 3, 1).numpy().astype(np.float32)   # (N,32,32,3)
y_train_np = y_train_t.numpy().astype(np.int64)                         # (N,)

# move tensors to device for attack
x_train_t = x_train_t.to(device)
y_train_t = y_train_t.to(device)

N = x_train_t.size(0)
print(f"Train data: {N} samples")


# ============================================================
# FOOLBOX WRAPPER
# ============================================================
N = x_train_t.size(0)
if SUBSET_N < N:
    idx = torch.randperm(N)[:SUBSET_N]
else:
    idx = torch.arange(N)

images = ep.astensor(x_train_t[idx])    # (N,3,32,32) in [0,1]
labels = ep.astensor(y_train_t[idx])

# calculate bounds
mean = np.array([0.3403, 0.3121, 0.3214], dtype=np.float32)
std  = np.array([0.2724, 0.2608, 0.2669], dtype=np.float32)

lb = (0 - mean) / std
ub = (1 - mean) / std

bounds = (float(lb.min()), float(ub.max()))
print("Normalized bounds:", bounds)
bounds = (float(lb.min()), float(ub.max()))

fmodel = fb.PyTorchModel(model, bounds=bounds)

clean_acc = fb.utils.accuracy(fmodel, images, labels)
print(f"Clean accuracy (PyTorch/Foolbox): {clean_acc:.4f}")


# ============================================================
# SELECT ATTACK
# ============================================================
attack_map = {
    "pgd": fb.attacks.LinfPGD,
    "fgsm": fb.attacks.FGSM,
    "cw": fb.attacks.L2CarliniWagnerAttack,
}

if ATTACK_NAME not in attack_map:
    raise ValueError(f"Unknown ATTACK_NAME '{ATTACK_NAME}'. "
                     f"Use one of {list(attack_map.keys())}")

attack = attack_map[ATTACK_NAME]() # set optional parameters here

print(f"Running attack: {ATTACK_NAME} with eps={EPSILON}")
aw, adv, is_adv = attack(fmodel, images, labels, epsilons=EPSILON)

robust_acc = 1.0 - is_adv.float32().mean()
print(f"Robust accuracy (PyTorch, {ATTACK_NAME}): {robust_acc:.4f}")


# ============================================================
# SAVE CLEAN + ADVERSARIAL + LABELS
# ============================================================
adv_np = np.array(adv.raw)                   # (N,3,32,32)
adv_np = np.transpose(adv_np, (0, 2, 3, 1))  # (N,32,32,3)

np.save(os.path.join(SAVE_DIR, f"{TRAIN_TEST}_clean_images.npy"), x_train_np)
np.save(os.path.join(SAVE_DIR, f"{TRAIN_TEST}_adv_images.npy"), adv_np)
np.save(os.path.join(SAVE_DIR, f"{TRAIN_TEST}_labels.npy"), y_train_np)

print("Saved float clean/adv/labels in", SAVE_DIR)


# ============================================================
# LOAD QUANTIZED TFLITE MODEL
# ============================================================
interpreter_q = tf.lite.Interpreter(model_path=QUANT_MODEL_PATH)
interpreter_q.allocate_tensors()

input_details = interpreter_q.get_input_details()
output_details = interpreter_q.get_output_details()

in_idx = input_details[0]["index"]
out_idx = output_details[0]["index"]

scale_in, zp_in = input_details[0]["quantization"]
scale_out, zp_out = output_details[0]["quantization"]

input_shape = input_details[0]["shape"]
if len(input_shape) != 4:
    raise RuntimeError(f"Unexpected TFLite input shape: {input_shape}")
_, H, W, C = input_shape
print("Quant model input shape:", input_shape)
print("Quant input quantization: scale =", scale_in, "zero_point =", zp_in)


# ============================================================
# PREPARE FLOAT IMAGES FOR QUANT MODEL
# ============================================================
clean_float = x_train_np
adv_float = adv_np

if C == 1:
    clean_float = clean_float.mean(axis=-1, keepdims=True)
    adv_float = adv_float.mean(axis=-1, keepdims=True)
elif C == 3:
    pass
else:
    raise RuntimeError(f"Unsupported channel count C={C} in quant model")


# ============================================================
# QUANTIZE CLEAN + ADV IMAGES
# ============================================================
def quantize(x: np.ndarray, scale: float, zp: int) -> np.ndarray:
    q = np.round(x / scale + zp)
    q = np.clip(q, 0, 255).astype(np.uint8)
    return q


clean_q = quantize(clean_float, scale_in, zp_in)[idx]  # (N,H,W,C), uint8
adv_q = quantize(adv_float, scale_in, zp_in)      # (N,H,W,C), uint8

labels_q = y_train_np.copy().astype(np.int64)[idx]


# ============================================================
# EVALUATE QUANT MODEL ON CLEAN + ADV
# ============================================================
def eval_tflite(interpreter, in_idx, out_idx, x_q, y):
    n = x_q.shape[0]
    preds = np.empty(n, dtype=np.int64)

    input_shape = interpreter.get_input_details()[0]["shape"]

    for i in range(n):
        interpreter.set_tensor(in_idx, x_q[i:i+1])
        interpreter.invoke()
        out = interpreter.get_tensor(out_idx)[0]
        preds[i] = np.argmax(out)

    acc = (preds == y).mean()
    return acc

clean_acc_q = eval_tflite(interpreter_q, in_idx, out_idx, clean_q, labels_q)
print(f"Quantized model accuracy on CLEAN (train): {clean_acc_q:.4f}")

adv_acc_q = eval_tflite(interpreter_q, in_idx, out_idx, adv_q, labels_q)
print(f"Quantized model accuracy on ADV (train): {adv_acc_q:.4f}")


# ============================================================
# SAVE QUANTIZED CLEAN + ADV + LABELS
# ============================================================
np.save(os.path.join(SAVE_DIR, f"{TRAIN_TEST}_clean_images_quant.npy"), clean_q)
np.save(os.path.join(SAVE_DIR, f"{TRAIN_TEST}_adv_images_quant.npy"), adv_q)
np.save(os.path.join(SAVE_DIR, f"{TRAIN_TEST}_labels_quant.npy"), labels_q)

print("Saved quantized clean/adv/labels in", SAVE_DIR)

