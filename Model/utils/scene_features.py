"""Native channels of global-scene and pedestrian-local descriptors."""

SCENE_FEATURE_CHANNELS = {
    'resnet18': (512, 256),
    'mobilenet_v3_small': (576, 48),
    'mobilenet_v3_small_crop': (576, 576),
    # Learned projection widths only; no pretrained image backbone.
    'raw_recurrent': (576, 48),
}


def scene_feature_channels(backbone):
    if backbone not in SCENE_FEATURE_CHANNELS:
        raise ValueError(f'Unsupported RGB backbone: {backbone}')
    return SCENE_FEATURE_CHANNELS[backbone]
