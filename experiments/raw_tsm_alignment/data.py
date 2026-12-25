"""Observed RGB only; augmentation is consistent across all 15 frames."""
import numpy as np
import torch
from experiments.raw_tsm_e2e.data import RawObservedJAAD


class StudyJAAD(RawObservedJAAD):
    def __init__(self, cfg, options, split, seed=0, no_rgb=False, intervention='real'):
        self.noise_training = 'N' in options['recipe']
        self.training_variant = options['variant']
        if self.training_variant in ('gray', 'static'):
            intervention = self.training_variant
        super().__init__(cfg, options, split, seed, no_rgb, intervention)

    def pixels(self, index):
        pixels = super().pixels(index)
        if not self.noise_training or self.split != 'train':
            return pixels
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(self.epoch), index, 73991]))
        array = pixels.numpy().astype(np.float32)
        # One contrast/color transform for the whole clip, not framewise jitter.
        array = (array-127.5)*rng.uniform(.8, 1.2)+127.5
        array *= rng.uniform(.9, 1.1, (1, 1, 3, 1, 1))
        if rng.random() < .1:
            gray = (array*np.asarray([.299, .587, .114], dtype=np.float32)[None, None, :, None, None]).sum(2, keepdims=True)
            array = np.repeat(gray, 3, axis=2)
        if rng.random() < .25:
            # Small context-only occlusion, constant through time. Never move
            # the ROI or boxes, and do not erase the central pedestrian region.
            size = int(rng.integers(8, 17))
            y = 0 if rng.random() < .5 else self.size-size
            x = int(rng.integers(0, self.size-size+1))
            array[:, 1, :, y:y+size, x:x+size] = 127.
        return torch.from_numpy(np.clip(array, 0, 255).astype(np.uint8))
