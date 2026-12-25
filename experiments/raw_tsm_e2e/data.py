"""Observed RGB pixels, optionally losslessly packed; no learned features."""
import hashlib
import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from datasets.JAAD import JAADDataset


class RawObservedJAAD(Dataset):
    def __init__(self, cfg, options, split, seed=0, no_rgb=False, intervention='real'):
        annotation_cfg = cfg.clone()
        annotation_cfg.MODEL.WITH_ATTRIBUTES = False
        self.base = JAADDataset(annotation_cfg, split)
        self.split, self.seed, self.no_rgb = split, seed, no_rgb
        self.reader_threads = options.get('reader_threads', 1)
        self._reader_pool = None
        self.frames = np.asarray(options['frames'], dtype=np.int64)
        if len(self.frames) < 2 or np.any(np.diff(self.frames) <= 0) or self.frames[0] < 0 or self.frames[-1] >= 15:
            raise ValueError('RGB positions must be distinct ordered observed indices within [0,14].')
        self.root, self.size = Path(options['image_root']), options['image_size']
        self.expansions = (options['pedestrian_expansion'], options['context_expansion'])
        self.scale = np.asarray(cfg.DATASET.MAX_BBOX, dtype=np.float32)
        if cfg.DATASET.NORMALIZE != 'zero-one' or cfg.DATASET.BBOX_TYPE != 'cxcywh':
            raise ValueError('Explicit normalized cxcywh coordinate contract required.')
        if any(getattr(cfg.DATASET, k) for k in cfg.DATASET if k.startswith('RGB_') and 'CACHE' in k):
            raise ValueError('Raw experiment forbids legacy image/feature caches.')
        self.intervention = intervention
        self.epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.paths = []
        self.video_ids = []
        for images in self.base.data['obs_image']:
            paths = [self.root.joinpath(*str(images[j]).replace('\\', '/').split('/')[-2:]) for j in self.frames]
            self.paths.append(paths)
            self.video_ids.append(paths[0].parent.name)
        self.video_ids = np.asarray(self.video_ids)
        with open(cfg.DATASET.ATTRIBUTES_PATH, 'rb') as stream:
            database = pickle.load(stream)
        self.ped = np.zeros((len(self), 3), dtype=np.float32)
        self.context = np.zeros((len(self), 10), dtype=np.float32)
        self.mask = np.zeros((len(self), 2), dtype=np.float32)
        for i, paths in enumerate(self.paths):
            entry = database.get(paths[-1].parent.name, {})
            pid = self.base.data['obs_pid'][i][-1]
            pid = pid[0] if isinstance(pid, (list, tuple)) else pid
            pa = entry.get('ped_annotations', {}).get(str(pid), {}).get('attributes', {})
            values = [pa.get(k, -1) for k in ('age', 'gender', 'group_size')]
            if all(v is not None and float(v) >= 0 for v in values):
                self.ped[i] = np.asarray(values)/np.asarray([3., 2., 6.])
                self.mask[i, 0] = 1
            traffic = entry.get('traffic_annotations', {})
            observed_end = int(Path(self.base.data['obs_image'][i][-1]).stem)
            valid = [k for k in traffic if isinstance(k, int) and k <= observed_end]
            if valid:
                tv = traffic[max(valid)]
                # Omit track-level motion_direction: its annotation time is
                # not established. No nearest-FUTURE traffic annotation.
                self.context[i] = np.asarray([0., 0., pa.get('num_lanes', 0),
                    pa.get('signalized', 0), pa.get('traffic_direction', 0),
                    tv.get('ped_crossing', 0), tv.get('ped_sign', 0),
                    tv.get('stop_sign', 0), tv.get('traffic_light', 0), traffic.get('road_type', 0)]) / np.asarray([1.,1.,6.,1.,2.,1.,1.,1.,1.,3.])
                self.mask[i, 1] = 1
        # Audit only observed paths and boxes. Future labels never enter a crop.
        unique_paths = sorted(set(p for paths in self.paths for p in paths))
        missing = [str(p) for p in unique_paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} observed RGB frames missing; first: {missing[:3]}')
        digest = hashlib.sha256()
        for paths in self.paths:
            digest.update(('\n'.join(map(str, paths))+'\n').encode())
        digest.update(np.asarray(self.base.data['obs_bbox'][:, self.frames], dtype='<f4').tobytes())
        self.provenance = {'split': split, 'samples': len(self), 'unique_images': len(unique_paths),
                           'observed_positions': self.frames.tolist(), 'source_root': str(self.root),
                           'observed_paths_boxes_sha256': digest.hexdigest(),
                           'feature_cache': False, 'pixel_cache': False, 'pretrained': False}
        rng = np.random.default_rng(982451653)
        # Wrong-image control always uses a different video; paired crops stay together.
        self.wrong_images = np.asarray([rng.choice(np.flatnonzero(self.video_ids != video))
                                       for video in self.video_ids])
        # Worker processes only need compact numeric arrays and observed paths,
        # not the large original annotation database or future image names.
        self.observed = np.asarray(self.base.data['obs_bbox'], dtype=np.float32)
        self.targets = np.asarray(self.base.data['pred_bbox'], dtype=np.float32)
        self.resolutions = np.asarray(self.base.data['obs_resolution'], dtype=np.int32)
        self.sample_count = len(self.base)
        self.base = None
        self.pixel_pack = None
        store = options.get('raw_pixel_store', '')
        if store and not no_rgb:
            manifest = Path(store)/f'{split}.json'
            if manifest.is_file():
                record = json.loads(manifest.read_text(encoding='utf-8'))
                expected = (len(self), len(self.frames), 2, self.size, self.size, 3)
                if (record['observed_paths_boxes_sha256'] != digest.hexdigest()
                        or record['expansions'] != list(self.expansions)
                        or record['shape'] != list(expected) or record['kind'] != 'raw_rgb_uint8'):
                    raise ValueError('RGB pixel pack does not match these observed boxes/crops.')
                self.pixel_pack = np.load(Path(store)/f'{split}.npy', mmap_mode='r', allow_pickle=False)
                if self.pixel_pack.shape != expected or self.pixel_pack.dtype != np.uint8:
                    raise ValueError('Pixel pack shape/dtype mismatch.')
                self.provenance.update(pixel_cache=True, pixel_store=str(store),
                                       pixel_store_sha256=record['sha256'])

    def __len__(self):
        return self.sample_count if self.base is None else len(self.base)

    def __getitems__(self, indices):
        # Batch-aware fetch: PIL decoding releases the GIL. Threads avoid
        # spawning additional CUDA/PyTorch runtimes on Windows. map preserves
        # sample order; augmentations use per-sample RNG, not thread scheduling.
        if self.no_rgb or self.reader_threads <= 1:
            return [self[index] for index in indices]
        if self._reader_pool is None:
            self._reader_pool = ThreadPoolExecutor(max_workers=self.reader_threads)
        return list(self._reader_pool.map(self.__getitem__, indices))

    def crop_views(self, image, box):
        cx, cy, bw, bh = box
        if not np.isfinite(box).all() or bw <= 0 or bh <= 0:
            raise ValueError(f'Invalid observed box: {box}.')
        crops = []
        for view, expansion in enumerate(self.expansions):
            w, h = ((bw*expansion, bh*expansion) if view == 0
                    else (max(bw, bh)*expansion, max(bw, bh)*expansion))
            bounds = (int(np.floor(cx-w/2)), int(np.floor(cy-h/2)),
                      int(np.ceil(cx+w/2)), int(np.ceil(cy+h/2)))
            crop = ImageOps.pad(image.crop(bounds), (self.size, self.size),
                               method=Image.Resampling.BILINEAR, color=(127, 127, 127))
            crops.append(np.asarray(crop, dtype=np.uint8).copy())
        return np.stack(crops)

    def raw_pixels(self, index):
        result = []
        boxes = self.observed[index] * self.scale
        for frame, path in zip(self.frames, self.paths[index]):
            with Image.open(path) as image:
                image = image.convert('RGB')
                annotated = tuple(self.resolutions[index][frame])
                if image.size != annotated:
                    raise ValueError(f'Native image size {image.size} != annotations {annotated}: {path}')
                result.append(self.crop_views(image, boxes[frame]))
        return np.stack(result)

    def pixels(self, index):
        pixels = np.array(self.pixel_pack[index], copy=True) if self.pixel_pack is not None else self.raw_pixels(index)
        if self.split == 'train':
            # One brightness factor for the ENTIRE clip and both views. No
            # geometric transform without a corresponding box transformation.
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(self.epoch), index]))
            pixels = np.clip(pixels.astype(np.float32)*rng.uniform(.9, 1.1), 0, 255).astype(np.uint8)
        return torch.from_numpy(pixels).permute(0, 1, 4, 2, 3).contiguous()

    def __getitem__(self, index):
        # Explicit input whitelist: no future frame names, intention, action,
        # crossing_point or decision_point are passed to the model.
        batch = {'input_x': torch.from_numpy(self.observed[index].copy()),
                 'target_y': torch.from_numpy(self.targets[index].copy())}
        batch.update(ped_attribute=torch.from_numpy(self.ped[index].copy()),
                     scene_attribute=torch.from_numpy(self.context[index].copy()),
                     attribute_mask=torch.from_numpy(self.mask[index].copy()))
        if self.no_rgb:
            pixels = torch.zeros(len(self.frames), 2, 3, self.size, self.size, dtype=torch.uint8)
        else:
            pixels = self.pixels(int(self.wrong_images[index]) if self.intervention == 'shuffle' else index)
            if self.intervention == 'static':
                pixels = pixels[-1:].expand_as(pixels).clone()
            elif self.intervention == 'gray':
                pixels.fill_(127)
        batch['scene_rgb'], batch['sample_index'] = pixels, index
        return batch
