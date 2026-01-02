#!/usr/bin/env python3
"""EfficientLoFTR demo script - match two images and visualize results"""
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from copy import deepcopy
from src.loftr import LoFTR, full_default_cfg, reparameter

def make_matching_figure(img0, img1, mkpts0, mkpts1, color, text=[]):
    """Create a figure showing matched keypoints between two images"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    axes[0].imshow(img0, cmap='gray')
    axes[0].scatter(mkpts0[:, 0], mkpts0[:, 1], c=color, s=2)
    axes[0].axis('off')
    axes[0].set_title(text[0] if text else 'Image 0')
    
    axes[1].imshow(img1, cmap='gray')
    axes[1].scatter(mkpts1[:, 0], mkpts1[:, 1], c=color, s=2)
    axes[1].axis('off')
    axes[1].set_title(f'Matches: {len(mkpts0)}' if len(text) > 1 else 'Image 1')
    
    plt.tight_layout()
    return fig

# Initialize model
print("Loading EfficientLoFTR model...")
_default_cfg = deepcopy(full_default_cfg)
matcher = LoFTR(config=_default_cfg)
matcher.load_state_dict(torch.load("weights/eloftr_outdoor.ckpt", weights_only=False)['state_dict'])
matcher = reparameter(matcher)
matcher = matcher.eval().cuda()
print("✓ Model loaded successfully")

# Load sample images
img0_path = "assets/phototourism_sample_images/united_states_capitol_98169888_3347710852.jpg"
img1_path = "assets/phototourism_sample_images/united_states_capitol_26757027_6717084061.jpg"

print(f"Loading images:\n  - {img0_path}\n  - {img1_path}")
img0_raw = cv2.imread(img0_path, cv2.IMREAD_GRAYSCALE)
img1_raw = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)

# Resize to be divisible by 32
img0_raw = cv2.resize(img0_raw, (img0_raw.shape[1]//32*32, img0_raw.shape[0]//32*32))
img1_raw = cv2.resize(img1_raw, (img1_raw.shape[1]//32*32, img1_raw.shape[0]//32*32))
print(f"Image sizes: {img0_raw.shape}, {img1_raw.shape}")

# Convert to tensors
img0 = torch.from_numpy(img0_raw)[None][None].cuda() / 255.
img1 = torch.from_numpy(img1_raw)[None][None].cuda() / 255.
batch = {'image0': img0, 'image1': img1}

# Run inference
print("Running inference...")
with torch.no_grad():
    matcher(batch)
    mkpts0 = batch['mkpts0_f'].cpu().numpy()
    mkpts1 = batch['mkpts1_f'].cpu().numpy()
    mconf = batch['mconf'].cpu().numpy()

print(f"✓ Found {len(mkpts0)} matches")
print(f"  Confidence range: {mconf.min():.3f} - {mconf.max():.3f}")

# Save visualization
import matplotlib.cm as cm
color = cm.jet(mconf)[:, :3]
fig = make_matching_figure(img0_raw, img1_raw, mkpts0, mkpts1, color, 
                           text=['EfficientLoFTR', f'Matches: {len(mkpts0)}'])
output_path = "demo_matching_result.png"
fig.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"✓ Result saved to: {output_path}")
plt.close()
