"""
projects/b1-openvla-mini/src/vision_encoder.py — DINOv2 wrapper.
"""

import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModel


class DINOv2Encoder(nn.Module):
    """Frozen DINOv2 vision encoder."""

    def __init__(self, model_id="facebook/dinov2-base"):
        super().__init__()
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id)

        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False

        self.model.eval()

    @property
    def output_dim(self):
        return self.model.config.hidden_size  # 768 for base

    @property
    def n_patches(self):
        # 224/14 = 16 patches per side → 16*16 = 256
        return 256

    @torch.no_grad()
    def encode(self, images):
        """
        images: [batch, 3, 224, 224] — RGB images
        Returns: [batch, 256, 768] — patch embeddings
        """
        outputs = self.model(images, output_hidden_states=True)
        # Last hidden state: [batch, 257, 768] (includes CLS token)
        hidden = outputs.last_hidden_state
        return hidden[:, 1:, :]  # Remove CLS token: [batch, 256, 768]

    def preprocess(self, images):
        """
        images: list of PIL images or numpy arrays
        Returns: [batch, 3, 224, 224] tensor
        """
        inputs = self.processor(images=images, return_tensors="pt")
        return inputs["pixel_values"]
