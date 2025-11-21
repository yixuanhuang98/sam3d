import torch

import sys
sys.path.insert(0, "/home/yixuan/Downloads/sam3")
#################################### For Image ####################################
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
# Load the model
model = build_sam3_image_model()
processor = Sam3Processor(model)
# Load an image
image = Image.open("notebook/images/shutterstock_stylish_kidsroom_1640806567/image.png")
inference_state = processor.set_image(image)
# Prompt the model with text
output = processor.set_text_prompt(state=inference_state, prompt="toys")

# Get the masks, bounding boxes, and scores
masks, boxes, scores = output["masks"], output["boxes"], output["scores"]

import pdb; pdb.set_trace()

import numpy as np
from PIL import Image

# Convert mask to numpy
mask = masks[0]
if isinstance(mask, torch.Tensor):
    mask = mask.cpu().numpy().squeeze()

# Create an RGBA overlay
overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
overlay[mask > 0] = [255, 0, 0, 128]  # Red color with transparency

# Convert to PIL and save
overlay_img = Image.fromarray(overlay, mode='RGBA')
overlay_img.save("mask_overlay.png")

# Or blend with original image
image_rgba = image.convert('RGBA')
overlay_pil = Image.fromarray(overlay, mode='RGBA')
combined = Image.alpha_composite(image_rgba, overlay_pil)
combined.save("mask_on_image.png")