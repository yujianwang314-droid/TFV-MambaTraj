"""Preserve AN data/augmentation; add a retrained wrong-video control."""
from experiments.raw_tsm_alignment.data import StudyJAAD


class ANGainJAAD(StudyJAAD):
    def __init__(self, cfg, options, split, seed=0, no_rgb=False, intervention='real'):
        if options['variant'] == 'shuffled':
            intervention = 'shuffle'
        super().__init__(cfg, options, split, seed, no_rgb, intervention)
        self.provenance['input_control'] = options['variant']
        self.provenance['gray_definition'] = 'constant 127 blank, NOT grayscale'
