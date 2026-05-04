import torch
import numpy as np
import cv2
import os
from PIL import Image
import torchvision.ops as ops

# Hugging Face imports
from transformers import Owlv2Processor, Owlv2ForObjectDetection
from transformers import CLIPProcessor, CLIPModel

# Original SAM imports
from segment_anything import sam_model_registry, SamPredictor

# ==========================================
# GLOBAL MODEL REGISTRY (Lazy Loading)
# ==========================================
MODELS = {
    "owl_processor": None,
    "owl_model": None,
    "clip_processor": None,
    "clip_model": None,
    "sam_predictor": None,
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

def load_models_if_needed():
    """Loads models into memory only once."""
    device = MODELS["device"]
    
    if MODELS["owl_model"] is None:
        print(f"--- Loading OWL-v2 to {device} ---")
        MODELS["owl_processor"] = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
        MODELS["owl_model"] = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").to(device)

    if MODELS["clip_model"] is None:
        print(f"--- Loading CLIP to {device} ---")
        MODELS["clip_processor"] = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        MODELS["clip_model"] = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)

    if MODELS["sam_predictor"] is None:
        print(f"--- Loading SAM to {device} ---")
        # Ensure the weight file is in the same directory or root
        sam_checkpoint = os.path.abspath("sam_vit_h_4b8939.pth")
        if not os.path.exists(sam_checkpoint):
            # Try looking one level up (if running from src/)
            sam_checkpoint = os.path.join("..", "sam_vit_h_4b8939.pth")
            
        if not os.path.exists(sam_checkpoint):
            raise FileNotFoundError(f"SAM checkpoint '{sam_checkpoint}' not found. Please place it in the project root.")
            
        sam = sam_model_registry["vit_h"](checkpoint=sam_checkpoint)
        sam.to(device=device)
        MODELS["sam_predictor"] = SamPredictor(sam)

def apply_nms(boxes, scores, iou_threshold=0.3):
    if len(boxes) == 0:
        return []
    keep_indices = ops.nms(
        torch.tensor(boxes, dtype=torch.float32),
        torch.tensor(scores, dtype=torch.float32),
        iou_threshold
    )
    return keep_indices.numpy()


def segmentByText(image, textQuery):
    """
    Given a PIL Image and a text query, returns a binary segmentation mask.
    Dynamically switches between 'Find All' and 'Find Specific' modes.
    Includes Advanced 2D Spatial Heuristics and CLIP semantic tie-breaking.
    """
    
    load_models_if_needed()

    owl_processor = MODELS["owl_processor"]
    owl_model = MODELS["owl_model"]
    clip_processor = MODELS["clip_processor"]
    clip_model = MODELS["clip_model"]
    sam_predictor = MODELS["sam_predictor"]
    device = MODELS["device"]

    image = image.convert("RGB")
    width, height = image.size
    
    query_words = textQuery.strip().split()
    is_specific_query = len(query_words) > 1
    query_lower = textQuery.lower()
    
    # ---------------------------------------------------------
    # STEP 1: Detection with OWL-v2
    # ---------------------------------------------------------
    owl_inputs = owl_processor(text=[[textQuery]], images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        owl_outputs = owl_model(**owl_inputs)
        
    target_sizes = torch.Tensor([[height, width]])
    
    try:
        results = owl_processor.post_process_grounded_object_detection(
            owl_outputs, threshold=0.05, target_sizes=target_sizes
        )[0]
    except AttributeError:
        results = owl_processor.image_processor.post_process_object_detection(
            owl_outputs, threshold=0.05, target_sizes=target_sizes
        )[0]
    
    boxes = results["boxes"].cpu().numpy()
    scores = results["scores"].cpu().numpy()
    
    keep_idx = apply_nms(boxes, scores, iou_threshold=0.25)
    nms_boxes = boxes[keep_idx]
    nms_scores = scores[keep_idx]
    
    if len(nms_boxes) == 0:
        return np.zeros((height, width), dtype=np.uint8)

    final_boxes = []

    # ---------------------------------------------------------
    # STEP 2: Dual-Mode Filtering Logic
    # ---------------------------------------------------------
    if is_specific_query:
        # MODE A: SPECIFIC QUERY 
        max_score = np.max(nms_scores)
        
        # 1. Lower threshold to keep more candidates alive for evaluation
        candidate_indices = np.where(nms_scores >= max_score * 0.3)[0]
        candidate_boxes = nms_boxes[candidate_indices]
        
        # --- ADVANCED SPATIAL HEURISTICS ---
        centers_x = (candidate_boxes[:, 0] + candidate_boxes[:, 2]) / 2
        centers_y = (candidate_boxes[:, 1] + candidate_boxes[:, 3]) / 2
        
        target_x = None
        target_y = None
        
        # Evaluate X-Axis
        if "left" in query_lower: target_x = 0
        elif "right" in query_lower: target_x = width
            
        # Evaluate Y-Axis
        if "top" in query_lower or "upper" in query_lower: target_y = 0
        elif "bottom" in query_lower or "lower" in query_lower: target_y = height
            
        # Evaluate Center
        if "center" in query_lower or "middle" in query_lower:
            if target_x is None: target_x = width / 2
            if target_y is None: target_y = height / 2

        # 2. If any spatial words were found, use 2D Euclidean Distance
        if target_x is not None or target_y is not None:
            dist_x = np.abs(centers_x - target_x) if target_x is not None else np.zeros_like(centers_x)
            dist_y = np.abs(centers_y - target_y) if target_y is not None else np.zeros_like(centers_y)
            
            distances = np.sqrt(dist_x**2 + dist_y**2)
            best_idx = np.argmin(distances)
            final_boxes.append(candidate_boxes[best_idx])
            
        # 3. If NO spatial words, use CLIP to semantically rank the candidates
        else:
            if len(candidate_boxes) > 1:
                clip_scores = []
                for box in candidate_boxes:
                    # Safely extract crop
                    crop_box = [max(0, int(box[0])), max(0, int(box[1])), min(width, int(box[2])), min(height, int(box[3]))]
                    if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
                        clip_scores.append(-float('inf'))
                        continue
                        
                    crop = image.crop(crop_box)
                    clip_inputs = clip_processor(text=[textQuery], images=crop, return_tensors="pt", padding=True).to(device)
                    
                    with torch.no_grad():
                        clip_outputs = clip_model(**clip_inputs)
                        score = clip_outputs.logits_per_image.item()
                    clip_scores.append(score)
                    
                # Pick the box CLIP thinks best matches the descriptive text
                best_idx = np.argmax(clip_scores)
                final_boxes.append(candidate_boxes[best_idx])
            else:
                final_boxes.append(candidate_boxes[0])
            
    else:
        # MODE B: GENERAL QUERY (Retained exactly as before)
        clip_texts = [f"a photo of a {textQuery}", "a photo of a background or scenery"]
        
        for box in nms_boxes:
            crop_box = [max(0, int(box[0])), max(0, int(box[1])), min(width, int(box[2])), min(height, int(box[3]))]
            if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]: continue
                
            crop = image.crop(crop_box)
            
            clip_inputs = clip_processor(text=clip_texts, images=crop, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                clip_outputs = clip_model(**clip_inputs)
                probs = clip_outputs.logits_per_image.softmax(dim=1)[0]
                
            if probs[0] > probs[1]:
                final_boxes.append(box)

    if len(final_boxes) == 0:
        return np.zeros((height, width), dtype=np.uint8)

    # ---------------------------------------------------------
    # STEP 3: Precise Segmentation with SAM (Original)
    # ---------------------------------------------------------
    sam_predictor.set_image(np.array(image))
    final_mask = np.zeros((height, width), dtype=bool)
    
    for box in final_boxes:
        sam_box = np.array(box)[None, :]
        masks, _, _ = sam_predictor.predict(box=sam_box, multimask_output=False)
        final_mask = final_mask | masks[0]
        
    return (final_mask.astype(np.uint8) * 255)