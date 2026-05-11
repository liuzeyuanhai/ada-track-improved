# ------------------------------------------------------------------------
# ADA-Track
# Copyright (c) 2024 Shuxiao Ding. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from MUTR3D (https://github.com/a1600012888/MUTR3D)
# Copyright (c) 2022 MARS Lab. All Rights Reserved.
# ------------------------------------------------------------------------

import argparse
import mmcv
import os
import torch
import warnings
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)

from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_detector
from mmdet.apis import multi_gpu_test, set_random_seed
from mmdet.datasets import replace_ImageToTensor


def parse_args():
    parser = argparse.ArgumentParser(
        description='MMDet test (and eval) a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--out', help='output result file in pickle format')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn, this will slightly increase'
        'the inference speed')
    parser.add_argument(
        '--format-only',
        action='store_true',
        help='Format the output results without perform evaluation. It is'
        'useful when you want to format the result to a specific format and '
        'submit it to the test server')
    parser.add_argument(
        '--eval',
        type=str,
        nargs='+',
        help='evaluation metrics, which depends on the dataset, e.g., "bbox",'
        ' "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC')
    parser.add_argument('--show', action='store_true', help='show results')
    parser.add_argument(
        '--show-dir', help='directory where results will be saved')
    parser.add_argument(
        '--gpu-collect',
        action='store_true',
        help='whether to use gpu to collect results.')
    parser.add_argument(
        '--tmpdir',
        help='tmp directory used for collecting results from multiple '
        'workers, available when gpu-collect is not specified')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function (deprecate), '
        'change to --eval-options instead.')
    parser.add_argument(
        '--eval-options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if args.options and args.eval_options:
        raise ValueError(
            '--options and --eval-options cannot be both specified, '
            '--options is deprecated in favor of --eval-options')
    if args.options:
        warnings.warn('--options is deprecated in favor of --eval-options')
        args.eval_options = args.options
    return args


def main():
    args = parse_args()

    assert args.out or args.eval or args.format_only or args.show \
        or args.show_dir, \
        ('Please specify at least one operation (save/eval/format/show the '
         'results / save the results) with the argument "--out", "--eval"'
         ', "--format-only", "--show" or "--show-dir"')

    if args.eval and args.format_only:
        raise ValueError('--eval and --format_only cannot be both specified')

    # if args.out is not None and not args.out.endswith(('.pkl', '.pickle')):
    #     raise ValueError('The output file must be a pkl file.')

    # Load config with a workaround for model loading issue
    # First, try to load model directly from file before using Config.fromfile
    model_from_file = None
    try:
        import importlib.util
        config_path = os.path.abspath(args.config)
        spec = importlib.util.spec_from_file_location("config_temp", config_path)
        temp_module = importlib.util.module_from_spec(spec)
        # Add necessary built-ins
        import builtins
        temp_module.__builtins__ = builtins
        spec.loader.exec_module(temp_module)
        if hasattr(temp_module, 'model'):
            model_from_file = temp_module.model
            print("Pre-loaded model from config file")
    except Exception as e:
        print(f"Warning: Could not pre-load model: {e}")
    
    cfg = Config.fromfile(args.config)
    
    # Restore model if it was pre-loaded
    if model_from_file is not None and 'model' not in cfg:
        cfg.model = model_from_file
        print("Restored pre-loaded model to cfg")
    
    # Debug: Check if model exists after loading
    print(f"Debug: After Config.fromfile - 'model' in cfg: {'model' in cfg}")
    if 'model' not in cfg:
        print("Warning: model not found in config after loading!")
        # Try multiple ways to access model
        if hasattr(cfg, '_cfg_dict') and 'model' in cfg._cfg_dict:
            print("Found model in _cfg_dict, restoring...")
            cfg.model = cfg._cfg_dict['model']
        elif hasattr(cfg, 'model'):
            # Model exists as attribute but not in dict
            print("Model exists as attribute")
        else:
            # Re-parse config to get model
            print("Trying to re-parse config to get model...")
            model_found = False
            try:
                temp_cfg = Config.fromfile(args.config)
                if 'model' in temp_cfg:
                    cfg.model = temp_cfg.model
                    print("Restored model from re-parsed config")
                    model_found = True
                else:
                    print("ERROR: model not found even after re-parsing!")
                    # Last resort: try to read from file directly using import
                    print("Trying to read model from config file directly...")
                    try:
                        import sys
                        import importlib.util
                        # Load config file as a module
                        config_path = os.path.abspath(args.config)
                        spec = importlib.util.spec_from_file_location("config_module", config_path)
                        config_module = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(config_module)
                        
                        if hasattr(config_module, 'model'):
                            cfg.model = config_module.model
                            print("Restored model from config module")
                            model_found = True
                        else:
                            print("ERROR: model not found in config module!")
                    except Exception as e2:
                        print(f"Failed to restore from config module: {e2}")
                        import traceback
                        traceback.print_exc()
            except Exception as e:
                print(f"Failed to re-parse config: {e}")
            
            if not model_found:
                # Last resort: try to load model from config file using importlib
                print("Last resort: trying to load model using importlib...")
                try:
                    import importlib.util
                    import sys
                    config_path = os.path.abspath(args.config)
                    spec = importlib.util.spec_from_file_location("temp_config", config_path)
                    temp_module = importlib.util.module_from_spec(spec)
                    # Add necessary imports to the module namespace
                    temp_module.dict = dict
                    spec.loader.exec_module(temp_module)
                    
                    if hasattr(temp_module, 'model'):
                        cfg.model = temp_module.model
                        print("Successfully loaded model from config file")
                        model_found = True
                except Exception as e3:
                    print(f"Failed to load model using importlib: {e3}")
                    import traceback
                    traceback.print_exc()
            
            if not model_found:
                print("ERROR: Could not find model in config file. This is unusual.")
                print("Please check if the config file has a 'model' definition.")
                raise AttributeError('Config must have a "model" attribute. Please check your config file.')
    
    # Import plugin modules BEFORE merging config (so registry is updated)
    # import modules from string list.
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])

    # import modules from plguin/xx, registry will be updated
    plugin_imported = False
    print(f"Debug: cfg.plugin = {getattr(cfg, 'plugin', 'NOT FOUND')}")
    print(f"Debug: hasattr(cfg, 'plugin') = {hasattr(cfg, 'plugin')}")
    if hasattr(cfg, 'plugin') and cfg.plugin:
        import importlib
        if hasattr(cfg, 'plugin_dir'):
            plugin_dir = cfg.plugin_dir
            # Convert plugin_dir to module path (e.g., 'plugin/track/' -> 'plugin.track')
            _module_path = plugin_dir.rstrip('/').replace('/', '.')
            print(f"Importing plugin module: {_module_path}")
            try:
                plg_lib = importlib.import_module(_module_path)
                plugin_imported = True
                print(f"Successfully imported plugin module: {_module_path}")
            except Exception as e:
                print(f"Warning: Failed to import plugin module {_module_path}: {e}")
        else:
            # import dir is the dirpath for the config file
            _module_dir = os.path.dirname(args.config)
            _module_dir = _module_dir.split('/')
            _module_path = _module_dir[0]
            for m in _module_dir[1:]:
                _module_path = _module_path + '.' + m
            print(f"Importing plugin module from config path: {_module_path}")
            try:
                plg_lib = importlib.import_module(_module_path)
                plugin_imported = True
                print(f"Successfully imported plugin module: {_module_path}")
            except Exception as e:
                print(f"Warning: Failed to import plugin module {_module_path}: {e}")
    
    # Verify that NuScenesTrackDataset is registered, and import if not
    try:
        from mmdet.datasets import DATASETS
        if 'NuScenesTrackDataset' not in DATASETS:
            print("Warning: NuScenesTrackDataset is NOT in DATASETS registry, trying to import...")
            # Try to explicitly import it
            try:
                # Try importing from plugin.track
                import plugin.track
                print("Imported plugin.track module")
            except Exception as e:
                print(f"Failed to import plugin.track: {e}")
            
            # Check again
            if 'NuScenesTrackDataset' not in DATASETS:
                try:
                    from plugin.track.datasets.nusc_track_dataset import NuScenesTrackDataset
                    print("Explicitly imported NuScenesTrackDataset")
                except Exception as e:
                    print(f"Failed to explicitly import NuScenesTrackDataset: {e}")
            else:
                print("NuScenesTrackDataset is now registered in DATASETS registry")
        else:
            print("NuScenesTrackDataset is registered in DATASETS registry")
    except Exception as e:
        print(f"Warning: Failed to check DATASETS registry: {e}")
    
    # Save dataset_type, model, and test config before merging
    dataset_type_value = None
    try:
        if 'dataset_type' in cfg:
            dataset_type_value = cfg['dataset_type']
        elif hasattr(cfg, 'dataset_type'):
            dataset_type_value = getattr(cfg, 'dataset_type', None)
    except:
        pass
    
    # Save model config before merging
    original_model_config = None
    try:
        if 'model' in cfg:
            import copy
            original_model_config = copy.deepcopy(cfg.model)
            print(f"Saved model config before merge: {type(original_model_config)}")
    except Exception as e:
        print(f"Warning: Failed to save model config: {e}")
    
    original_test_config = None
    try:
        if 'data' in cfg and 'test' in cfg.data:
            if isinstance(cfg.data.test, dict):
                import copy
                original_test_config = copy.deepcopy(cfg.data.test)
    except:
        pass
    
    if args.cfg_options is not None:
        print(f"Debug: Before merge - 'model' in cfg: {'model' in cfg}")
        # Instead of using merge_from_dict which might overwrite everything,
        # manually update only the specific fields we need
        if 'data' in args.cfg_options and 'test' in args.cfg_options['data']:
            # Only update specific fields in data.test, don't replace the whole dict
            test_updates = args.cfg_options['data']['test']
            if 'data' in cfg and 'test' in cfg.data:
                for key, value in test_updates.items():
                    cfg.data.test[key] = value
                print(f"Updated data.test fields: {list(test_updates.keys())}")
            else:
                # If test doesn't exist, create it with the updates
                if 'data' not in cfg:
                    cfg.data = dict()
                cfg.data.test = test_updates
                print("Created data.test with provided values")
            
            # Remove data.test from cfg_options to avoid double processing
            remaining_options = dict(args.cfg_options)
            if 'data' in remaining_options:
                remaining_options['data'] = dict(remaining_options['data'])
                if 'test' in remaining_options['data']:
                    del remaining_options['data']['test']
                if not remaining_options['data']:
                    del remaining_options['data']
            if remaining_options:
                cfg.merge_from_dict(remaining_options)
        else:
            # For other options, use normal merge
            cfg.merge_from_dict(args.cfg_options)
        
        print(f"Debug: After merge - 'model' in cfg: {'model' in cfg}")
        
        # Restore model if it was lost during merge
        if 'model' not in cfg:
            if original_model_config is not None:
                cfg.model = original_model_config
                print("Restored model config after merge from saved copy")
            else:
                # Try to re-parse config
                print("Warning: model lost and no saved copy, trying to re-parse config...")
                try:
                    temp_cfg = Config.fromfile(args.config)
                    if 'model' in temp_cfg:
                        cfg.model = temp_cfg.model
                        print("Restored model from re-parsed config")
                except Exception as e:
                    print(f"Failed to restore model from re-parsed config: {e}")
        
        # Restore important fields if they were lost during merge
        if 'data' in cfg and 'test' in cfg.data:
            if isinstance(cfg.data.test, dict):
                # Restore type if missing
                if 'type' not in cfg.data.test:
                    if original_test_config is not None and 'type' in original_test_config:
                        cfg.data.test['type'] = original_test_config['type']
                    elif 'val' in cfg.data and isinstance(cfg.data.val, dict) and 'type' in cfg.data.val:
                        cfg.data.test['type'] = cfg.data.val['type']
                    elif dataset_type_value is not None:
                        cfg.data.test['type'] = dataset_type_value
                    else:
                        # Try to re-parse config to get dataset_type
                        try:
                            temp_cfg = Config.fromfile(args.config)
                            if 'dataset_type' in temp_cfg:
                                cfg.data.test['type'] = temp_cfg['dataset_type']
                            elif hasattr(temp_cfg, 'dataset_type'):
                                cfg.data.test['type'] = getattr(temp_cfg, 'dataset_type')
                        except:
                            pass
                
                # Restore other important fields
                if original_test_config is not None:
                    for key in ['pipeline_single', 'pipeline_post', 'classes', 'modality', 'num_frames_per_sample']:
                        if key not in cfg.data.test and key in original_test_config:
                            cfg.data.test[key] = original_test_config[key]
    # import modules from string list.
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])

    # import modules from plguin/xx, registry will be updated
    if hasattr(cfg, 'plugin') and cfg.plugin:
        import importlib
        if hasattr(cfg, 'plugin_dir'):
            plugin_dir = cfg.plugin_dir
            _module_dir = os.path.dirname(plugin_dir)
            _module_dir = _module_dir.split('/')
            _module_path = _module_dir[0]

            for m in _module_dir[1:]:
                _module_path = _module_path + '.' + m
            print(_module_path)
            plg_lib = importlib.import_module(_module_path)
        else:
            # import dir is the dirpath for the config file
            _module_dir = os.path.dirname(args.config)
            _module_dir = _module_dir.split('/')
            _module_path = _module_dir[0]
            for m in _module_dir[1:]:
                _module_path = _module_path + '.' + m
            print(_module_path)
            plg_lib = importlib.import_module(_module_path)

    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    # Set pretrained to None if model exists
    if 'model' in cfg and cfg.model is not None:
        cfg.model.pretrained = None
    # in case the test dataset is concatenated
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop('samples_per_gpu', 1)
        if samples_per_gpu > 1:
            # Replace 'ImageToTensor' to 'DefaultFormatBundle'
            cfg.data.test.pipeline = replace_ImageToTensor(
                cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max(
            [ds_cfg.pop('samples_per_gpu', 1) for ds_cfg in cfg.data.test])
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)

    # set random seeds
    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    # Ensure test dataset has type field before building
    if 'data' in cfg and 'test' in cfg.data:
        if isinstance(cfg.data.test, dict) and 'type' not in cfg.data.test:
            # Try to restore type from various sources
            restored = False
            # Try from val dataset
            if 'val' in cfg.data and isinstance(cfg.data.val, dict) and 'type' in cfg.data.val:
                cfg.data.test['type'] = cfg.data.val['type']
                restored = True
            # Try from train dataset
            elif 'train' in cfg.data and isinstance(cfg.data.train, dict) and 'type' in cfg.data.train:
                cfg.data.test['type'] = cfg.data.train['type']
                restored = True
            # Try to read dataset_type directly from config file
            if not restored:
                try:
                    import re
                    with open(args.config, 'r', encoding='utf-8') as f:
                        config_content = f.read()
                    # Look for dataset_type = '...' or dataset_type = "..."
                    match = re.search(r"dataset_type\s*=\s*['\"]([^'\"]+)['\"]", config_content)
                    if match:
                        cfg.data.test['type'] = match.group(1)
                        restored = True
                        print(f"Restored type from config file: {match.group(1)}")
                except Exception as e:
                    print(f"Warning: Failed to read dataset_type from config file: {e}")
            
            # Last resort: use default value
            if not restored:
                # Default to NuScenesTrackDataset for drone config
                if 'drone' in args.config.lower():
                    cfg.data.test['type'] = 'NuScenesTrackDataset'
                    print("Using default type: NuScenesTrackDataset")
                    restored = True
            
            if not restored:
                raise KeyError('cfg.data.test must have a "type" field. Please check your config file.')

    # build the dataloader
    dataset = build_dataset(cfg.data.test)
    workers_per_gpu = cfg.data.get('workers_per_gpu', 4)  # Default to 4 if not specified
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=workers_per_gpu,
        dist=distributed,
        shuffle=False)

    # build the model and load checkpoint
    if 'model' not in cfg:
        # Try to re-parse config to get model
        print("Warning: model not found in cfg, trying to re-parse config...")
        try:
            temp_cfg = Config.fromfile(args.config)
            if 'model' in temp_cfg:
                cfg.model = temp_cfg.model
                print("Restored model from config file")
            else:
                raise AttributeError('Config must have a "model" attribute')
        except Exception as e:
            print(f"Failed to restore model from config: {e}")
            raise AttributeError('Config must have a "model" attribute. Please check your config file.')
    
    cfg.model.train_cfg = None
    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    print('Loading from {}'.format(args.checkpoint))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)
    # old versions did not save class info in checkpoints, this walkaround is
    # for backward compatibility
    if 'CLASSES' in checkpoint.get('meta', {}):
        model.CLASSES = checkpoint['meta']['CLASSES']
    else:
        model.CLASSES = dataset.CLASSES

    if not distributed:
        model = MMDataParallel(model, device_ids=[0])
        outputs = single_gpu_test(model, data_loader, args.show, args.show_dir)
    else:
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False)
        outputs = multi_gpu_test(model, data_loader, args.tmpdir,
                                 args.gpu_collect)

    rank, _ = get_dist_info()
    if rank == 0:
        kwargs = {} if args.eval_options is None else args.eval_options
        if args.out:
            print(f'\nwriting results to {args.out}')
            pkl_filename = os.path.join(args.out, 'results.pkl')
            mmcv.dump(outputs, pkl_filename)
            kwargs.update({'jsonfile_prefix': args.out})
        if args.format_only:
            dataset.format_results(outputs, **kwargs)
        if args.eval:
            eval_kwargs = cfg.get('evaluation', {}).copy()
            # hard-code way to remove EvalHook args
            for key in [
                    'interval', 'tmpdir', 'start', 'gpu_collect', 'save_best',
                    'rule'
            ]:
                eval_kwargs.pop(key, None)
            eval_kwargs.update(dict(metric=args.eval, **kwargs))

            eval_res = dataset.evaluate(outputs, **eval_kwargs)
            eval_res_filtered = {}
            for k, v in eval_res.items():
                if "plot" in k:
                    # TODO refactor identification of plots
                    continue
                eval_res_filtered[k] = v
            print(eval_res_filtered)


if __name__ == '__main__':
    main()
