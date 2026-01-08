from data import DETRData
from model import DETR
import torch
from torch import load
from torch.utils.data import DataLoader 
from matplotlib import pyplot as plt 
from utils.boxes import rescale_bboxes
from utils.setup import get_classes
from utils.logger import get_logger
from utils.rich_handlers import TestHandler, DetectionHandler

# Initialize loggers and handlers
logger = get_logger("test")
test_handler = TestHandler()
detection_handler = DetectionHandler()

logger.print_banner()

# Device configuration
if torch.backends.mps.is_available():
    device = torch.device("mps")
    logger.info("Using Apple Silicon GPU (MPS)")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    logger.info("Using NVIDIA GPU (CUDA)")
else:
    device = torch.device("cpu")
    logger.info("Using CPU")

# OLD: 3 classes (hello, iloveyou, thankyou)
# num_classes = 3

# NEW: 7 classes (hello, iloveyou, thankyou, eat, help, no, yes)
num_classes = 7

test_dataset = DETRData('data/test', train=False) 
test_dataloader = DataLoader(test_dataset, shuffle=True, batch_size=4, drop_last=True) 

model = DETR(num_classes=num_classes)

# OLD: Load pretrained model with 3 classes from HuggingFace
# model.load_pretrained_from_hf('MagicAyyub/signdetr-pretrained', '4426_model.pt', device=device)

# NEW: Load latest checkpoint from training
checkpoint_path = 'checkpoints/99_model.pt'  # Change this to the epoch you want to test
logger.info(f"Loading checkpoint: {checkpoint_path}")
model.load_state_dict(load(checkpoint_path, map_location=device, weights_only=False))

model.to(device)
model.eval()

X, y = next(iter(test_dataloader))
X = X.to(device)

logger.test("Running inference on test batch...")

import time
start_time = time.time()
result = model(X) 
inference_time = (time.time() - start_time) * 1000  # Convert to ms

probabilities = result['pred_logits'].softmax(-1)[:,:,:-1] 
max_probs, max_classes = probabilities.max(-1)
keep_mask = max_probs > 0.95
batch_indices, query_indices = torch.where(keep_mask) 

bboxes = rescale_bboxes(result['pred_boxes'][batch_indices, query_indices,:], (224,224))
classes = max_classes[batch_indices, query_indices]
probas = max_probs[batch_indices, query_indices]

# Log inference timing
detection_handler.log_inference_time(inference_time)

# Prepare detection results for logging
detections = []
for i in range(len(classes)):
    detections.append({
        'class': get_classes()[classes[i].item()],
        'confidence': probas[i].item(),
        'bbox': bboxes[i].detach().cpu().numpy().tolist()
    })

# Log detection results
detection_handler.log_detections(detections) 

CLASSES = get_classes()

fig, ax = plt.subplots(2,2) 
axs = ax.flatten()
for idx, (img, ax) in enumerate(zip(X, axs)): 
    ax.imshow(img.cpu().permute(1,2,0))
    for batch_idx, box_class, box_prob, bbox in zip(batch_indices, classes, probas, bboxes): 
        if batch_idx == idx: 
            xmin, ymin, xmax, ymax = bbox.detach().cpu().numpy()
            print(xmin, ymin, xmax, ymax) 
            ax.add_patch(plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fill=False, color=(0.000, 0.447, 0.741), linewidth=3))
            text = f'{CLASSES[box_class]}: {box_prob:0.2f}'
            ax.text(xmin, ymin, text, fontsize=15, bbox=dict(facecolor='yellow', alpha=0.5))

fig.tight_layout() 
plt.show()     