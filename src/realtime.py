import cv2
import torch
from torch import load
from model import DETR
import albumentations as A
from utils.boxes import rescale_bboxes
from utils.setup import get_classes, get_colors
from utils.logger import get_logger
from utils.rich_handlers import DetectionHandler, create_detection_live_display
import sys
import time
import argparse
import os
import glob


# Parse command line arguments
parser = argparse.ArgumentParser(description='Real-time sign language detection')
parser.add_argument('--pretrained', type=int, default=1, choices=[0, 1],
                    help='0: Use pretrained 3-class model, 1: Use latest 7-class checkpoint (default: 1)')
args = parser.parse_args()

# Initialize logger and handlers
logger = get_logger("realtime")
detection_handler = DetectionHandler()

# logger.print_banner()
logger.realtime("Initializing real-time sign language detection...")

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

transforms = A.Compose(
        [   
            A.Resize(224,224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            A.ToTensorV2()
        ]
    )

# Configure model based on arguments
if args.pretrained == 0:
    # Use pretrained 3-class model
    num_classes = 3
    model = DETR(num_classes=num_classes)
    model.load_pretrained_from_hf('MagicAyyub/signdetr-pretrained', '4426_model.pt', device=device)
else:
    # Use latest checkpoint for 7-class model
    num_classes = 7
    model = DETR(num_classes=num_classes)
    
    # Find the latest checkpoint locally
    checkpoint_files = glob.glob('checkpoints/*_model.pt')
    
    if checkpoint_files:
        # Extract epoch numbers and find the maximum
        epochs = [int(os.path.basename(f).split('_')[0]) for f in checkpoint_files]
        latest_epoch = max(epochs)
        checkpoint_path = f'checkpoints/{latest_epoch}_model.pt'
        logger.info(f"Loading checkpoint: {checkpoint_path} (epoch {latest_epoch})")
        model.load_state_dict(load(checkpoint_path, map_location=device, weights_only=False))
    else:
        # No local checkpoint, download from HF
        logger.info("No local checkpoint found, downloading from Hugging Face...")
        model.load_pretrained_from_hf('MagicAyyub/signdetr-7classes', '1560_model.pt', device=device)



model.to(device)
model.eval()

CLASSES = get_classes() 
COLORS = get_colors() 

logger.realtime("Starting camera capture...")
cap = cv2.VideoCapture(0)

# Initialize performance tracking
frame_count = 0
fps_start_time = time.time()

while cap.isOpened(): 
    ret, frame = cap.read()
    if not ret:
        logger.error("Failed to read frame from camera")
        break
        
    # Time the inference
    inference_start = time.time()
    transformed = transforms(image=frame)
    input_tensor = torch.unsqueeze(transformed['image'], dim=0).to(device)
    result = model(input_tensor)
    inference_time = (time.time() - inference_start) * 1000  # Convert to ms

    probabilities = result['pred_logits'].softmax(-1)[:,:,:-1] 
    max_probs, max_classes = probabilities.max(-1)
    
    # OLD: Higher confidence threshold (0.8)
    # keep_mask = max_probs > 0.8
    
    # NEW: Lower confidence threshold for newly trained model (adjust as needed)
    keep_mask = max_probs > 0.5  # Try 0.5, 0.6, or 0.7 depending on your model's performance

    batch_indices, query_indices = torch.where(keep_mask) 

    bboxes = rescale_bboxes(result['pred_boxes'][batch_indices, query_indices,:], (1920,1080))
    classes = max_classes[batch_indices, query_indices]
    probas = max_probs[batch_indices, query_indices]

    # Prepare detection results for logging
    detections = []
    for bclass, bprob, bbox in zip(classes, probas, bboxes): 
        bclass_idx = bclass.detach().cpu().numpy()
        bprob_val = bprob.detach().cpu().numpy() 
        x1,y1,x2,y2 = bbox.detach().cpu().numpy()
        
        detections.append({
            'class': CLASSES[bclass_idx],
            'confidence': float(bprob_val),
            'bbox': [float(x1), float(y1), float(x2), float(y2)]
        })
        
        # Draw bounding boxes on frame
        frame = cv2.rectangle(frame, (int(x1),int(y1)), (int(x2),int(y2)), COLORS[bclass_idx], 10)
        frame_text = f"{CLASSES[bclass_idx]} - {round(float(bprob_val),4)}"
        frame = cv2.rectangle(frame, (int(x1),int(y1)-100), (int(x1)+700,int(y1)), COLORS[bclass_idx], -1)
        frame = cv2.putText(frame, frame_text, (int(x1),int(y1)), cv2.FONT_HERSHEY_DUPLEX, 2, (255,255,255), 4, cv2.LINE_AA)

    # Calculate FPS
    frame_count += 1
    
    # Add FPS and detection count to frame
    fps_text = f"Detections: {len(detections)}"
    cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
    
    if frame_count % 30 == 0:  # Log every 30 frames
        elapsed_time = time.time() - fps_start_time
        fps = 30 / elapsed_time
        
        # Log detection results and performance
        if detections:
            detection_handler.log_detections(detections, frame_id=frame_count)
        detection_handler.log_inference_time(inference_time, fps)
        
        # Reset FPS counter
        fps_start_time = time.time()

    cv2.imshow('Frame', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'): 
        logger.realtime("Stopping real-time detection...")
        break

cap.release() 
cv2.destroyAllWindows() 
