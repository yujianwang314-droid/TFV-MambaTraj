import os

import json
import pickle as pkl
import numpy as np
from PIL import Image
import torch
from torch.utils import data
from Model.structures.trajectory_ops import * 
from datasets.JAAD_origin import JAAD
from . import transforms as T
from Model.utils.dataset_utils import bbox_to_goal_map
from Model.utils.scene_features import scene_feature_channels
import copy
import glob
import time
import pdb

class JAADDataset(data.Dataset):
    def __init__(self, cfg, split):
        self.split = split
        self.root = cfg.DATASET.ROOT
        self.cfg = cfg
        self.visualization_image_root = getattr(
            cfg.DATASET, 'VISUALIZATION_IMAGE_ROOT', ''
        )
        self.rgb_image_root = getattr(cfg.DATASET, 'RGB_IMAGE_ROOT', '')
        self.rgb_feature_cache_dir = getattr(cfg.DATASET, 'RGB_FEATURE_CACHE_DIR', '')
        self.rgb_pixel_cache_dir = getattr(cfg.DATASET, 'RGB_PIXEL_CACHE_DIR', '')
        self.rgb_prefix_cache_dir = getattr(cfg.DATASET, 'RGB_PREFIX_CACHE_DIR', '')
        self.with_rgb = getattr(cfg.MODEL, 'WITH_RGB', False)
        self.rgb_image_size = getattr(cfg.MODEL, 'RGB_IMAGE_SIZE', 224)
        self.rgb_temporal_steps = int(getattr(cfg.MODEL, 'RGB_TEMPORAL_STEPS', 1))
        self.rgb_frame_indices = list(getattr(cfg.MODEL, 'RGB_FRAME_INDICES', []))
        self.with_attributes = bool(getattr(cfg.MODEL, 'WITH_ATTRIBUTES', False))
        self.paper_multimodal = getattr(cfg.MODEL, 'SCENE_FUSION', '') == 'paper_reliability'
        if getattr(cfg.MODEL, 'RAW_RGB_ENCODER', 'none') != 'none':
            if (cfg.MODEL.RGB_BACKBONE != 'raw_recurrent' or not self.with_rgb
                    or self.rgb_feature_cache_dir or self.rgb_prefix_cache_dir
                    or getattr(cfg.DATASET, 'RGB_SPATIAL_CACHE_DIR', '')):
                raise ValueError('Direct RGB recurrence cannot use CNN descriptor/map caches.')
        if self.with_rgb and not self.rgb_image_root:
            raise ValueError('WITH_RGB=True requires DATASET.RGB_IMAGE_ROOT.')
        data_opts = {'fstride': 1,
                 'sample_type': 'all',
                 'height_rng': [0, float('inf')],
                 'squarify_ratio': 0,
                 'data_split_type': 'default',  # kfold, random, default
                 'seq_type': 'trajectory',
                 'min_track_size': 61,
                 'random_params': {'ratios': None,
                                 'val_data': True,
                                 'regen_data': True},
                 'kfold_params': {'num_folds': 5, 'fold': 1}}
        traj_model_opts = {'normalize_bbox': True,
                       'track_overlap': 0.5,
                       'observe_length': 15,
                       'predict_length': 45,
                       'enc_input_type': ['bbox'],
                       'dec_input_type': [], #['intention_prob', 'obd_speed'],
                       'prediction_type': ['bbox'] 
                       }
        self.downsample_step = int(30/self.cfg.DATASET.FPS)
        imdb = JAAD(data_path=self.root)
        beh_seq = imdb.generate_data_trajectory_sequence(self.split, **data_opts)
        self.data = self.get_data(beh_seq, **traj_model_opts)
        self.ped_attributes = self.scene_attributes = self.attribute_masks = None
        self.behavior_sequences = None
        if self.with_attributes:
            self._load_attributes()
        self.joint_rgb_cache = None
        if self.with_rgb and cfg.MODEL.SCENE_FUSION == 'joint_rgb_convmamba':
            if (self.rgb_feature_cache_dir or self.rgb_pixel_cache_dir or self.rgb_prefix_cache_dir
                    or cfg.DATASET.RGB_SPATIAL_CACHE_DIR or cfg.MODEL.RAW_RGB_ENCODER != 'none'
                    or cfg.DATASET.NORMALIZE != 'zero-one' or cfg.DATASET.BBOX_TYPE != 'cxcywh'):
                raise ValueError('Joint RGB requires only its source-resolution observed-crop cache.')
            from Model.utils.joint_rgb_cache import load_joint_cache
            self.joint_rgb_cache = load_joint_cache(self, cfg.DATASET.RGB_JOINT_CACHE_DIR)
        self.rgb_pixel_cache = self.rgb_pixel_indices = None
        if self.with_rgb and self.rgb_pixel_cache_dir:
            sampled = [[self._resolve_image_root(images[j], self.rgb_image_root)
                        for j in self._rgb_indices(len(images))]
                       for images in self.data['obs_image']]
            unique_paths = sorted({path for sequence in sampled for path in sequence})
            path_index = {path: i for i, path in enumerate(unique_paths)}
            self.rgb_pixel_indices = np.asarray(
                [[path_index[path] for path in sequence] for sequence in sampled],
                dtype=np.int32)
            cache_file = os.path.join(self.rgb_pixel_cache_dir, f'{split}.npy')
            if not os.path.isfile(cache_file):
                raise FileNotFoundError(f'RGB pixel cache missing: {cache_file}. '
                                        'Run tools/cache_jaad_rgb_pixels.py first.')
            self.rgb_pixel_cache = np.load(cache_file, mmap_mode='r')
            expected = (len(unique_paths), self.rgb_image_size, self.rgb_image_size, 3)
            if self.rgb_pixel_cache.shape != expected or self.rgb_pixel_cache.dtype != np.uint8:
                raise ValueError(f'RGB pixel cache shape/dtype mismatch: '
                                 f'{self.rgb_pixel_cache.shape}/{self.rgb_pixel_cache.dtype}; '
                                 f'expected {expected}/uint8')
        self.rgb_prefix = self.rgb_prefix_indices = None
        self.rgb_prefix_reference = None
        if self.with_rgb and self.rgb_prefix_cache_dir:
            from Model.utils.prefix_cache import prefix_frame_index
            if self.rgb_feature_cache_dir or self.rgb_pixel_cache_dir or cfg.MODEL.RGB_TAIL_START != 8:
                raise ValueError('Prefix maps require tail8 and no pooled/pixel cache.')
            paths, indices, digest = prefix_frame_index(self)
            root = self.rgb_prefix_cache_dir
            with open(os.path.join(root, f'{split}.json'), encoding='utf-8') as stream:
                metadata = json.load(stream)
            if (metadata['sample_frame_sha256'] != digest or metadata['prefix_end'] != 8
                    or metadata['paths'] != paths or metadata['image_size'] != self.rgb_image_size):
                raise ValueError('Prefix cache is not aligned to the observed samples.')
            self.rgb_prefix = np.load(os.path.join(root, f'{split}.npy'), mmap_mode='r')
            if self.rgb_prefix.shape != (len(paths), 48, 14, 14) or self.rgb_prefix.dtype != np.float32:
                raise ValueError('Expected exact float32 prefix cache [unique_frames,48,14,14].')
            self.rgb_prefix_indices = indices
        prefix_reference = getattr(cfg.DATASET, 'RGB_PREFIX_REFERENCE_PATH', '')
        if prefix_reference:
            # Data intervention only: keep every CNN/fusion/decoder parameter.
            # The same TRAIN-derived maps are used for every individual sample.
            import hashlib
            from pathlib import Path
            if self.rgb_prefix is None:
                raise ValueError('Prefix reference requires the validated prefix cache.')
            reference_path = Path(prefix_reference)
            reference = np.load(reference_path, allow_pickle=False)
            with reference_path.with_suffix('.json').open(encoding='utf-8') as stream:
                provenance = json.load(stream)
            with open(os.path.join(self.rgb_prefix_cache_dir, 'train.json'), encoding='utf-8') as stream:
                train_metadata = json.load(stream)
            if (reference.shape != (self.rgb_temporal_steps, 48, 14, 14)
                    or reference.dtype != np.float32 or not np.isfinite(reference).all()
                    or provenance.get('split') != 'train'
                    or provenance.get('train_sample_frame_sha256') != train_metadata['sample_frame_sha256']
                    or provenance.get('prefix_sha256') != train_metadata['prefix_sha256']
                    or provenance.get('array_sha256') != hashlib.sha256(reference_path.read_bytes()).hexdigest()):
                raise ValueError('Invalid TRAIN-only prefix reference or provenance.')
            self.rgb_prefix_reference = reference
        self.rgb_features = None
        self.rgb_cache_provenance = None
        if self.with_rgb and self.rgb_feature_cache_dir:
            cache_root = self.rgb_feature_cache_dir
            if not os.path.isabs(cache_root):
                cache_root = os.path.join(os.path.dirname(__file__), '..', cache_root)
            cache_file = os.path.join(cache_root, f'{self.split}.npy')
            if not os.path.isfile(cache_file):
                raise FileNotFoundError(f'RGB feature cache not found: {cache_file}')
            self.rgb_features = np.load(cache_file, mmap_mode='r')
            if len(self.rgb_features) != len(self):
                raise ValueError(f'RGB cache length mismatch for {self.split}: '
                                 f'{len(self.rgb_features)} != {len(self)}')
            expected_ndim = 3 if self.rgb_temporal_steps > 1 else 2
            feature_dim = sum(scene_feature_channels(getattr(cfg.MODEL, 'RGB_BACKBONE', 'resnet18')))
            if self.rgb_features.ndim != expected_ndim or self.rgb_features.shape[-1] != feature_dim:
                raise ValueError(
                    f'RGB cache {cache_file} has shape {self.rgb_features.shape}; expected '
                    f'[N,{self.rgb_temporal_steps},{feature_dim}] for temporal fusion. Rebuild it with '
                    'tools/cache_jaad_rgb_features.py using the new config.'
                )
            if self.rgb_temporal_steps > 1 and self.rgb_features.shape[1] != self.rgb_temporal_steps:
                raise ValueError(f'RGB cache temporal length mismatch: {self.rgb_features.shape[1]} != '
                                 f'{self.rgb_temporal_steps}')
            from Model.utils.scene_cache_audit import audit_scene_cache
            self.rgb_cache_provenance = audit_scene_cache(
                self, cache_file, strict=getattr(cfg.SOLVER, 'REPRO_MODE', 'legacy') == 'strict')

        self.rgb_spatial = self.rgb_spatial_indices = None
        spatial_root = getattr(cfg.DATASET, 'RGB_SPATIAL_CACHE_DIR', '')
        if spatial_root:
            from Model.utils.prefix_cache import prefix_frame_index
            if (self.rgb_features is None or self.rgb_prefix is not None
                    or cfg.MODEL.RGB_BACKBONE != 'mobilenet_v3_small'
                    or cfg.MODEL.SCENE_SPATIAL_ADAPTER == 'none'):
                raise ValueError('Spatial adapter needs original pooled MobileNet descriptors plus map cache.')
            paths, indices, digest = prefix_frame_index(self)
            with open(os.path.join(spatial_root, f'{split}.json'), encoding='utf-8') as stream:
                metadata = json.load(stream)
            if (metadata['sample_frame_sha256'] != digest or metadata['paths'] != paths
                    or metadata['prefix_end'] != 8 or metadata['image_size'] != 224):
                raise ValueError('Spatial maps do not match the observed sample frames.')
            self.rgb_spatial = np.load(os.path.join(spatial_root, f'{split}.npy'), mmap_mode='r')
            if self.rgb_spatial.shape != (len(paths), 48, 14, 14) or self.rgb_spatial.dtype != np.float32:
                raise ValueError('Expected frozen float32 MobileNet prefix maps48x14x14.')
            self.rgb_spatial_indices = indices

        self.rgb_pooled_reference = self.rgb_spatial_reference = None
        pooled_reference_path = getattr(cfg.DATASET, 'RGB_POOLED_REFERENCE_PATH', '')
        spatial_reference_path = getattr(cfg.DATASET, 'RGB_SPATIAL_REFERENCE_PATH', '')
        if pooled_reference_path or spatial_reference_path:
            from Model.utils.visual_reference import (load_visual_reference,
                pooled_cache_token, spatial_cache_token)
            if pooled_reference_path:
                if self.rgb_features is None:
                    raise ValueError('Pooled mean-image control requires the original descriptor cache.')
                self.rgb_pooled_reference = load_visual_reference(pooled_reference_path,
                    (self.rgb_temporal_steps, 624), pooled_cache_token(self.rgb_feature_cache_dir))
            if spatial_reference_path:
                if self.rgb_spatial is None or not pooled_reference_path:
                    raise ValueError('Spatial mean control must replace both pooled descriptors and maps.')
                self.rgb_spatial_reference = load_visual_reference(spatial_reference_path,
                    (self.rgb_temporal_steps, 48, 14, 14), spatial_cache_token(spatial_root))

    def _rgb_indices(self, sequence_length):
        if self.rgb_frame_indices:
            indices = np.asarray(self.rgb_frame_indices, dtype=np.int64)
            if (len(indices) != self.rgb_temporal_steps or np.any(indices < 0)
                    or np.any(indices >= sequence_length) or np.any(np.diff(indices) <= 0)):
                raise ValueError('Explicit RGB indices must match frame count and be sorted unique OBSERVED positions.')
            return indices
        if self.rgb_temporal_steps > sequence_length:
            raise ValueError('RGB_TEMPORAL_STEPS cannot exceed observed trajectory length.')
        return np.linspace(0, sequence_length - 1, self.rgb_temporal_steps, dtype=np.int64)

    def __getitem__(self, index):
        obs_bbox = torch.FloatTensor(self.data['obs_bbox'][index])
        pred_bbox = torch.FloatTensor(self.data['pred_bbox'][index])
        cur_image_file = self._resolve_visualization_image(
            self.data['obs_image'][index][-1]
        )
        pred_resolution = torch.FloatTensor(self.data['pred_resolution'][index])
        flow_input = torch.FloatTensor(self.data['flow_input'][index])

        ret = {'input_x':obs_bbox, 'flow_input':flow_input, 
               'target_y':pred_bbox, 'cur_image_file':cur_image_file, 'pred_resolution':pred_resolution}
        if self.rgb_spatial is not None:
            ret['scene_spatial_feature'] = torch.from_numpy(np.array(
                self.rgb_spatial[self.rgb_spatial_indices[index]] if self.rgb_spatial_reference is None
                else self.rgb_spatial_reference, dtype=np.float32, copy=True))
        if self.joint_rgb_cache is not None:
            global_pixels, roi_pixels, global_ids, roi_ids = self.joint_rgb_cache
            ret['scene_rgb'] = torch.from_numpy(np.array(global_pixels[global_ids[index]], copy=True)).permute(0, 3, 1, 2).float()/255
            ret['scene_roi_rgb'] = torch.from_numpy(np.array(roi_pixels[roi_ids[index]], copy=True)).permute(0, 3, 1, 2).float()/255
        elif self.rgb_prefix is not None:
            ret['scene_feature'] = torch.from_numpy(np.array(
                self.rgb_prefix[self.rgb_prefix_indices[index]] if self.rgb_prefix_reference is None
                else self.rgb_prefix_reference, dtype=np.float32, copy=True))
        elif self.rgb_features is not None:
            ret['scene_feature'] = torch.from_numpy(np.array(
                self.rgb_features[index] if self.rgb_pooled_reference is None else self.rgb_pooled_reference,
                dtype=np.float32, copy=True))
        elif self.with_rgb:
            frames = []
            if self.rgb_pixel_cache is not None:
                for cache_index in self.rgb_pixel_indices[index]:
                    frame = np.array(self.rgb_pixel_cache[cache_index], copy=True)
                    frames.append(torch.from_numpy(frame).permute(2, 0, 1).float().div_(255.0))
            else:
                rgb_indices = self._rgb_indices(len(self.data['obs_image'][index]))
                for image_index in rgb_indices:
                    rgb_path = self._resolve_image_root(
                        self.data['obs_image'][index][image_index], self.rgb_image_root
                    )
                    with Image.open(rgb_path) as image:
                        image = image.convert('RGB').resize((self.rgb_image_size, self.rgb_image_size), Image.BILINEAR)
                        frames.append(torch.from_numpy(
                            np.asarray(image, dtype=np.float32).copy() / 255.0
                        ).permute(2, 0, 1))
            scene_rgb = torch.stack(frames)
            # Preserve the legacy direct-RGB shape for one-frame configs.
            ret['scene_rgb'] = scene_rgb[0] if self.rgb_temporal_steps == 1 else scene_rgb
        ret['timestep'] = int(os.path.splitext(os.path.basename(cur_image_file))[0])
        if self.with_attributes:
            ret['ped_attribute'] = torch.from_numpy(self.ped_attributes[index].copy())
            ret['scene_attribute'] = torch.from_numpy(self.scene_attributes[index].copy())
            ret['attribute_mask'] = torch.from_numpy(self.attribute_masks[index].copy())
            if self.behavior_sequences is not None:
                ret['behavior_sequence'] = torch.from_numpy(self.behavior_sequences[index].copy())
        
        return ret

    def _load_attributes(self):
        """Align only static PIEnet attributes; exclude future intention labels."""
        pkl_path = getattr(self.cfg.DATASET, 'ATTRIBUTES_PATH',
                           os.path.join(self.root, 'data_cache', 'jaad_database.pkl'))
        if not os.path.isfile(pkl_path):
            raise FileNotFoundError(f'JAAD attribute cache not found: {pkl_path}')
        with open(pkl_path, 'rb') as f:
            database = pkl.load(f)
        ped = np.zeros((len(self), 3), dtype=np.float32)
        scene = np.zeros((len(self), 10), dtype=np.float32)
        masks = np.zeros((len(self), 2), dtype=np.float32)
        behavior = np.zeros((len(self), 15, 4), dtype=np.float32) if self.paper_multimodal else None
        scales = np.asarray([3., 2., 6., 1., 2., 1., 1., 1., 1., 3.], dtype=np.float32)
        for i, images in enumerate(self.data['obs_image']):
            parts = images[-1].replace('\\', '/').rstrip('/').split('/')
            vid = parts[-2]
            pids = self.data['obs_pid'][i][-1]
            pid = pids[0] if isinstance(pids, (list, tuple)) else pids
            entry = database.get(vid, {})
            pa = entry.get('ped_annotations', {}).get(str(pid), {}).get('attributes', {})
            if behavior is not None:
                annotation = entry.get('ped_annotations', {}).get(str(pid), {})
                frame_to_index = {int(f): j for j, f in enumerate(annotation.get('frames', []))}
                observed_behavior = annotation.get('behavior', {})
                for t, image_path in enumerate(images):
                    frame_id = int(os.path.splitext(os.path.basename(image_path))[0])
                    position = frame_to_index.get(frame_id)
                    if position is None:
                        continue
                    # Only observed, frame-local annotations.  No future crossing
                    # intention, crossing point or decision point is included.
                    for channel, key in enumerate(('action', 'look', 'hand_gesture', 'nod')):
                        values = observed_behavior.get(key, [])
                        if position < len(values) and values[position] is not None:
                            behavior[i, t, channel] = max(0.0, float(values[position]))
            vals = [pa.get('age', -1), pa.get('gender', -1), pa.get('group_size', -1)]
            if pa and all(v is not None and float(v) >= 0 for v in vals):
                ped[i] = np.asarray(vals, dtype=np.float32) / scales[:3]
                masks[i, 0] = 1.
            ta = entry.get('traffic_annotations', {})
            frame = int(os.path.splitext(os.path.basename(images[-1]))[0])
            keys = [k for k in ta.keys() if isinstance(k, int)]
            if keys:
                tv = ta[min(keys, key=lambda k: abs(k - frame))]
                vals = [pa.get('designated', 0), pa.get('motion_direction', 0),
                        pa.get('num_lanes', 0), pa.get('signalized', 0),
                        pa.get('traffic_direction', 0), tv.get('ped_crossing', 0),
                        tv.get('ped_sign', 0), tv.get('stop_sign', 0),
                        tv.get('traffic_light', 0), ta.get('road_type', 0)]
                scene[i] = np.asarray(vals, dtype=np.float32) / scales
                masks[i, 1] = 1.
        self.ped_attributes, self.scene_attributes, self.attribute_masks = ped, scene, masks
        self.behavior_sequences = behavior

    def _resolve_visualization_image(self, cached_image_path):
        """Map cache paths to the actual JAAD frame tree for visualization.

        Trajectory annotations can be shared independently from raw frames, so
        their serialized absolute prefix is not portable.  JAAD filenames are
        uniquely represented by their final ``video_xxxx/frame.png`` pair.
        """
        if not self.visualization_image_root:
            return cached_image_path
        return self._resolve_image_root(cached_image_path, self.visualization_image_root)

    @staticmethod
    def _resolve_image_root(cached_image_path, image_root):
        normalized = cached_image_path.replace('\\', '/')
        parts = normalized.rstrip('/').split('/')
        if len(parts) < 2:
            return cached_image_path
        return os.path.join(image_root, parts[-2], parts[-1])

    def __len__(self):
        return len(self.data[list(self.data.keys())[0]])
        
    def get_tracks(self, dataset, data_types, observe_length, predict_length, overlap, normalize):
        """
        Generates tracks by sampling from pedestrian sequences
        :param dataset: The raw data passed to the method
        :param data_types: Specification of types of data for encoder and decoder. Data types depend on datasets. e.g.
        JAAD has 'bbox', 'ceneter' and PIE in addition has 'obd_speed', 'heading_angle', etc.
        :param observe_length: The length of the observation (i.e. time steps of the encoder)
        :param predict_length: The length of the prediction (i.e. time steps of the decoder)
        :param overlap: How much the sampled tracks should overlap. A value between [0,1) should be selected
        :param normalize: Whether to normalize center/bounding box coordinates, i.e. convert to velocities. NOTE: when
        the tracks are normalized, observation length becomes 1 step shorter, i.e. first step is removed.
        :return: A dictinary containing sampled tracks for each data modality
        """
        #  Calculates the overlap in terms of number of frames
        seq_length = observe_length + predict_length
        overlap_stride = observe_length if overlap == 0 else \
            int((1 - overlap) * observe_length)
        overlap_stride = 1 if overlap_stride < 1 else overlap_stride

        #  Check the validity of keys selected by user as data type
        d = {}
        for dt in data_types:
            try:
                d[dt] = dataset[dt]
            except:
                raise KeyError('Wrong data type is selected %s' % dt)

        d['image'] = dataset['image']
        d['pid'] = dataset['pid']
        d['resolution'] = dataset['resolution']
        d['flow'] = []
        
        # NOTE: TODO: GET FLOWS, need to change it to database generating process. 
        # The original repository always loaded precomputed optical-flow
        # pickles, even when WITH_FLOW=False.  BiTraP's bbox-only JAAD
        # configurations never consume this tensor, so avoid making a
        # trajectory-only reproduction depend on unavailable flow files.
        if self.cfg.MODEL.WITH_FLOW:
            traj_root = os.path.join(self.root, 'trajectories')
            for images, pids in zip(d['image'], d['pid']):
                # JAAD_origin constructs platform-native paths. Normalize
                # before extracting the video directory on Windows.
                vid = images[0].replace('\\', '/').split('/')[-2]
                pid = pids[0][0]
                traj_name = vid + '_' + pid
                traj_path = os.path.join(traj_root, traj_name+'.pkl')
                with open(traj_path, 'rb') as stream:
                    traj = pkl.load(stream)
                if len(traj['flow']) != len(images):
                    raise ValueError(
                        'Optical-flow length does not match the JAAD track: {}'.format(traj_path)
                    )
                d['flow'].append(traj['flow'])
        else:
            # Keep collate shapes valid although flow is not passed to the
            # model in the official bbox-only configuration.
            d['flow'] = [np.zeros((len(images), 2), dtype=np.float32) for images in d['image']]

        #  Sample tracks from sequneces
        for k in d.keys():
            tracks = []
            for track in d[k]:
                tracks.extend([track[i:i + seq_length] for i in
                            range(0, len(track) - seq_length + 1, overlap_stride)])
            d[k] = tracks

        #  Normalize tracks using FOL paper method, 
        d['bbox'] = self.convert_normalize_bboxes(d['bbox'], d['resolution'], 
                                                  self.cfg.DATASET.NORMALIZE, self.cfg.DATASET.BBOX_TYPE)
        return d

    def convert_normalize_bboxes(self, all_bboxes, all_resolutions, normalize, bbox_type):
        '''input box type is x1y1x2y2 in original resolution'''
        for i in range(len(all_bboxes)):
            if len(all_bboxes[i]) == 0:
                continue
            bbox = np.array(all_bboxes[i])
            # NOTE ltrb to cxcywh
            if bbox_type == 'cxcywh':
                bbox[..., [2, 3]] = bbox[..., [2, 3]] - bbox[..., [0, 1]]
                bbox[..., [0, 1]] += bbox[..., [2, 3]]/2
            # NOTE Normalize bbox
            if normalize == 'zero-one':
                # W, H  = all_resolutions[i][0]
                _min = np.array(self.cfg.DATASET.MIN_BBOX)[None, :]
                _max = np.array(self.cfg.DATASET.MAX_BBOX)[None, :]
                bbox = (bbox - _min) / (_max - _min)
            elif normalize == 'plus-minus-one':
                # W, H  = all_resolutions[i][0]
                _min = np.array(self.cfg.DATASET.MIN_BBOX)[None, :]
                _max = np.array(self.cfg.DATASET.MAX_BBOX)[None, :]
                bbox = (2 * (bbox - _min) / (_max - _min)) - 1
            elif normalize == 'none':
                pass
            else:
                raise ValueError(normalize)
            all_bboxes[i] = bbox
        return all_bboxes

    def get_data_helper(self, data, data_type):
        """
        A helper function for data generation that combines different data types into a single representation
        :param data: A dictionary of different data types
        :param data_type: The data types defined for encoder and decoder input/output
        :return: A unified data representation as a list
        """
        if not data_type:
            return []
        d = []
        for dt in data_type:
            if dt == 'image':
                continue
            d.append(np.array(data[dt]))
            

        #  Concatenate different data points into a single representation
        if len(d) > 1:
            return np.concatenate(d, axis=2)
        elif len(d) == 1:
            return d[0]
        else:
            return d

    def get_data(self, data, **model_opts):
        """
        Main data generation function for training/testing
        :param data: The raw data
        :param model_opts: Control parameters for data generation characteristics (see below for default values)
        :return: A dictionary containing training and testing data
        """
        
        opts = {
            'normalize_bbox': True,
            'track_overlap': 0.5,
            'observe_length': 15,
            'predict_length': 45,
            'enc_input_type': ['bbox'],
            'dec_input_type': [],
            'prediction_type': ['bbox']
        }
        for key, value in model_opts.items():
            assert key in opts.keys(), 'wrong data parameter %s' % key
            opts[key] = value

        observe_length = opts['observe_length']
        data_types = set(opts['enc_input_type'] + opts['dec_input_type'] + opts['prediction_type'])
        data_tracks = self.get_tracks(data, data_types, observe_length,
                                      opts['predict_length'], opts['track_overlap'],
                                      opts['normalize_bbox'])

        obs_slices = {}
        pred_slices = {}

        #  Generate observation/prediction sequences from the tracks
        for k in data_tracks.keys():

            obs_slices[k] = []
            pred_slices[k] = []
            # NOTE: Add downsample function
            down = self.downsample_step
            obs_slices[k].extend([d[down-1:observe_length:down] for d in data_tracks[k]])
            pred_slices[k].extend([d[observe_length+down-1::down] for d in data_tracks[k]])

        ret =  {'obs_image': obs_slices['image'],
                'obs_pid': obs_slices['pid'],
                'obs_resolution': obs_slices['resolution'],
                'pred_image': pred_slices['image'],
                'pred_pid': pred_slices['pid'],
                'pred_resolution': pred_slices['resolution'],
                'obs_bbox': np.array(obs_slices['bbox']),
                'flow_input': obs_slices['flow'],
                'pred_bbox': np.array(pred_slices['bbox']), 
                'model_opts': opts}
        
        return ret

    def get_path(self,
                 file_name='',
                 save_folder='models',
                 dataset='pie',
                 model_type='trajectory',
                 save_root_folder='data/'):
        """
        A path generator method for saving model and config data. It create directories if needed.
        :param file_name: The actual save file name , e.g. 'model.h5'
        :param save_folder: The name of folder containing the saved files
        :param dataset: The name of the dataset used
        :param save_root_folder: The root folder
        :return: The full path for the model name and the path to the final folder
        """
        save_path = os.path.join(save_root_folder, dataset, model_type, save_folder)
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        return os.path.join(save_path, file_name), save_path

