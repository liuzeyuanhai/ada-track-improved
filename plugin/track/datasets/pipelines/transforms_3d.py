# ------------------------------------------------------------------------
# ADA-Track
# Copyright (c) 2024 Shuxiao Ding. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from MUTR3D (https://github.com/a1600012888/MUTR3D)
# Copyright (c) 2022 MARS Lab. All Rights Reserved.
# ------------------------------------------------------------------------

import numpy as np
import mmcv
from mmcv import is_tuple_of
from mmcv.utils import build_from_cfg
import os
from os import path as osp

from mmdet3d.core import VoxelGenerator
from mmdet3d.core.bbox import box_np_ops
from mmdet.datasets.builder import PIPELINES
from mmdet.datasets.pipelines import RandomFlip

import torch
from PIL import Image

@PIPELINES.register_module()
class LoadMultiViewImageFromFilesCustom(object):
    """Load multi channel images from a list of separate channel files.

    Expects results['img_filename'] to be a list of filenames.

    Args:
        to_float32 (bool): Whether to convert the img to float32.
            Defaults to False.
        color_type (str): Color type of the file. Defaults to 'unchanged'.
    """

    def __init__(self, to_float32=False, color_type='unchanged'):
        self.to_float32 = to_float32
        self.color_type = color_type
        self._warning_count = 0  # Counter to limit warning messages
        self._max_warnings = 10  # Maximum number of warnings to print

    def __call__(self, results):
        """Call function to load multi-view image from files.

        Args:
            results (dict): Result dict containing multi-view image filenames.

        Returns:
            dict: The result dict containing the multi-view image data. \
                Added keys and values are described below.

                - filename (str): Multi-view image filenames.
                - img (np.ndarray): Multi-view image arrays.
                - img_shape (tuple[int]): Shape of multi-view image arrays.
                - ori_shape (tuple[int]): Shape of original image arrays.
                - pad_shape (tuple[int]): Shape of padded image arrays.
                - scale_factor (float): Scale factor.
                - img_norm_cfg (dict): Normalization configuration of images.
        """
        filename = results['img_filename']
        img = []
        reference_shapes = []  # Store shape for each image position
        
        # First pass: try to load all images and record their shapes
        for name in filename:
            if osp.exists(name) and osp.isfile(name):
                try:
                    img_data = mmcv.imread(name, self.color_type)
                    img.append(img_data)
                    reference_shapes.append(img_data.shape)
                except Exception as e:
                    # If image file exists but cannot be read
                    if self._warning_count < self._max_warnings:
                        print(f"Warning: Cannot read image {name}: {e}. Will use placeholder.")
                        self._warning_count += 1
                    elif self._warning_count == self._max_warnings:
                        print(f"Warning: Suppressing further image loading warnings (showing first {self._max_warnings} warnings only).")
                        self._warning_count += 1
                    img.append(None)  # Mark as missing
                    reference_shapes.append(None)
            else:
                # File does not exist
                if self._warning_count < self._max_warnings:
                    print(f"Warning: Image file does not exist: {name}. Will use placeholder.")
                    self._warning_count += 1
                elif self._warning_count == self._max_warnings:
                    print(f"Warning: Suppressing further image loading warnings (showing first {self._max_warnings} warnings only).")
                    self._warning_count += 1
                img.append(None)  # Mark as missing
                reference_shapes.append(None)
        
        # Find reference shape from valid images
        reference_shape = None
        for shape in reference_shapes:
            if shape is not None:
                reference_shape = shape
                break
        
        # If no valid image found, try to infer from other images in the same batch
        # or use a reasonable default based on typical camera image sizes
        if reference_shape is None:
            # Try to find shape from img_metas if available
            if 'img_shape' in results and len(results['img_shape']) > 0:
                # img_shape format: [(h, w, c), ...]
                first_shape = results['img_shape'][0]
                if isinstance(first_shape, (list, tuple)) and len(first_shape) >= 2:
                    h, w = first_shape[0], first_shape[1]
                    c = first_shape[2] if len(first_shape) > 2 else 3
                    reference_shape = (h, w, c) if c > 1 else (h, w)
                else:
                    # Default shape: 2176 (height) x 3840 (width) x 3 (channels)
                    reference_shape = (2176, 3840, 3) if self.color_type != 'grayscale' else (2176, 3840)
            else:
                # Default shape: 2176 (height) x 3840 (width) x 3 (channels)
                reference_shape = (2176, 3840, 3) if self.color_type != 'grayscale' else (2176, 3840)
            if self._warning_count < self._max_warnings:
                print(f"Warning: No valid images found, using placeholder shape: {reference_shape}")
                self._warning_count += 1
        
        # Second pass: replace None with placeholders
        # If all images are missing, use a unified default shape to avoid dimension mismatch
        all_missing = all(x is None for x in img)
        
        for i, img_data in enumerate(img):
            if img_data is None:
                # If all images are missing, use a unified default shape
                if all_missing:
                    # Use the correct default shape: 2176 (height) x 3840 (width) x 3 (channels)
                    placeholder_shape = (2176, 3840, 3) if self.color_type != 'grayscale' else (2176, 3840)
                else:
                    # Some images are valid, use reference shape from valid images
                    shape_to_use = reference_shape
                    if shape_to_use is None:
                        # Fallback to default shape
                        placeholder_shape = (2176, 3840, 3) if self.color_type != 'grayscale' else (2176, 3840)
                    else:
                        placeholder_shape = shape_to_use
                
                # Create a black placeholder image with the correct shape
                if len(placeholder_shape) == 3:
                    placeholder = np.zeros(placeholder_shape, dtype=np.uint8)
                elif len(placeholder_shape) == 2:
                    placeholder = np.zeros(placeholder_shape, dtype=np.uint8)
                else:
                    # Fallback to default shape
                    placeholder = np.zeros((2176, 3840, 3), dtype=np.uint8)
                img[i] = placeholder
        
        if self.to_float32:
            img = [i.astype(np.float32) for i in img]
        results['filename'] = filename
        results['img'] = img
        results['img_shape'] = [i.shape for i in img]
        results['ori_shape'] = [i.shape for i in img]
        # Set initial values for default meta_keys
        results['pad_shape'] = [i.shape for i in img]
        results['scale_factor'] = 1.0
        num_channels = 1 if len(img[0].shape) < 3 else img[0].shape[2]
        results['img_norm_cfg'] = dict(
            mean=np.zeros(num_channels, dtype=np.float32),
            std=np.ones(num_channels, dtype=np.float32),
            to_rgb=False)
        results['img_fields'] = ['img']
        return results

    def __repr__(self):
        """str: Return a string that describes the module."""
        return f'{self.__class__.__name__} (to_float32={self.to_float32}, '\
            f"color_type='{self.color_type}')"


@PIPELINES.register_module()
class Normalize3D(object):
    """Normalize the image.
    Added key is "img_norm_cfg".
    Args:
        mean (sequence): Mean values of 3 channels.
        std (sequence): Std values of 3 channels.
        to_rgb (bool): Whether to convert the image from BGR to RGB,
            default is true.
    """

    def __init__(self, mean, std, to_rgb=True):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.to_rgb = to_rgb

    def __call__(self, results):
        """Call function to normalize images.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Normalized results, 'img_norm_cfg' key is added into
                result dict.
        """
        for key in results.get('img_fields', ['img']):
            results[key] = [mmcv.imnormalize(
                img, self.mean, self.std, self.to_rgb) for img in results[key]]
        results['img_norm_cfg'] = dict(
            mean=self.mean, std=self.std, to_rgb=self.to_rgb)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})'
        return repr_str


@PIPELINES.register_module()
class Pad3D(object):
    """Pad the image & mask.
    There are two padding modes: (1) pad to a fixed size and (2) pad to the
    minimum size that is divisible by some number.
    Added keys are "pad_shape", "pad_fixed_size", "pad_size_divisor",
    Args:
        size (tuple, optional): Fixed padding size.
        size_divisor (int, optional): The divisor of padded size.
        pad_val (float, optional): Padding value, 0 by default.
    """

    def __init__(self, size=None, size_divisor=None, pad_val=0):
        self.size = size
        self.size_divisor = size_divisor
        self.pad_val = pad_val
        # only one of size and size_divisor should be valid
        assert size is not None or size_divisor is not None
        assert size is None or size_divisor is None

    def _pad_img(self, results):
        """Pad images according to ``self.size``."""
        for key in results.get('img_fields', ['img']):
            if self.size is not None:
                padded_img = mmcv.impad(
                    results[key], shape=self.size, pad_val=self.pad_val)
            elif self.size_divisor is not None:
                padded_img = [mmcv.impad_to_multiple(
                    img, self.size_divisor, pad_val=self.pad_val) for img in results[key]]
            results[key] = padded_img
        results['img_shape'] = [img.shape for img in padded_img]
        results['img_fixed_size'] = self.size
        results['img_size_divisor'] = self.size_divisor

    def _pad_masks(self, results):
        """Pad masks according to ``results['pad_shape']``."""
        pad_shape = results['pad_shape'][:2]
        for key in results.get('mask_fields', []):
            results[key] = results[key].pad(pad_shape, pad_val=self.pad_val)

    def _pad_seg(self, results):
        """Pad semantic segmentation map according to
        ``results['pad_shape']``."""
        for key in results.get('seg_fields', []):
            results[key] = mmcv.impad(
                results[key], shape=results['pad_shape'][:2])

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        self._pad_img(results)
        self._pad_masks(results)
        self._pad_seg(results)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.size}, '
        repr_str += f'size_divisor={self.size_divisor}, '
        repr_str += f'pad_val={self.pad_val})'
        return repr_str