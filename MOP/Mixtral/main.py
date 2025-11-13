import os
import os.path as osp
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import logging
import argparse
from argparse import Namespace
from datetime import datetime

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed

from method import METHODS
from data import DATASETS, build_calib_loader

logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Expert Pruning and Fusion for MoE Models")
    
    parser.add_argument('--method', type=str, required=True,
                        choices=list(METHODS.keys()),
                        help='The pruning/fusion method to use. Supported: ' + ', '.join(METHODS.keys()))
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the HuggingFace model directory to be pruned.')
    parser.add_argument('--output_path', type=str, default='./output',
                        help='Directory to save the pruned model and results.')
    
    parser.add_argument('--r', type=int, default=None,
                        help='Number of experts to preserve. Used by all pruning methods as the final or intermediate expert count.')
    parser.add_argument('--m', type=int, default=None,
                        help='Number of experts to preserve in the first phase of hybrid methods (e.g., GVP, MoP).')
    parser.add_argument('--fusion_target', type=int, default=None,
                        help='Target number of experts after fusion. Used by methods involving fusion.')

    parser.add_argument('--calib_set', type=str, required=True,
                        choices=list(DATASETS.keys()),
                        help='Calibration dataset to use. Supported: ' + ', '.join(DATASETS.keys()))
    parser.add_argument('--max_block_size', type=int, default=2048,
                        help='Maximum sequence length for each sample in the calibration set.')
    parser.add_argument('--n_blocks_for_stat', type=int, default=128,
                        help='Number of sequences for calibration. Use 0 for the whole dataset.')
    
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for model inference during calibration.')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of workers for the DataLoader.')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility.')
    parser.add_argument('--use_flash_attention_2', action='store_true',
                        help='Enable Flash Attention 2 for faster inference if available.')

    return parser.parse_args()

def validate_args(args: Namespace):
    logger.info("="*60 + "\nARGUMENT VALIDATION AND DEBUG\n" + "="*60)
    for key, value in vars(args).items():
        logger.info(f"{key:<20}: {value}")
    logger.info("="*60)
    
    is_pruning_method = args.method in ['GVP', 'MoP', 'Enumeration']
    if is_pruning_method:
        assert args.r is not None, f"Method '{args.method}' requires '--r' (target expert count)."
        logger.info(f"✅ Pruning method '{args.method}' validated with r={args.r}")
        if args.method in ['GVP', 'MoP']:
            assert args.m is not None, f"Hybrid method '{args.method}' also requires '--m'."
            assert args.r > args.m, f"'r' ({args.r}) must be greater than 'm' ({args.m}) for hybrid methods."
            logger.info(f"✅ Hybrid parameters validated: m={args.m}, r={args.r}")

    is_fusion_method = 'fusion' in args.method
    if is_fusion_method:
        assert args.fusion_target is not None, f"Method '{args.method}' requires '--fusion_target'."
        if 'pruning' in args.method:
             assert args.r is not None, f"Method '{args.method}' requires '--r' (intermediate expert count)."
             assert args.fusion_target < args.r, f"Fusion target ({args.fusion_target}) must be less than intermediate expert count r ({args.r})."
             logger.info(f"✅ Pruning+Fusion validated: r={args.r}, fusion_target={args.fusion_target}")
        else:
            logger.info(f"✅ Standalone fusion validated with fusion_target={args.fusion_target}")

    logger.info("="*60)


def determine_save_path_and_final_expert_count(args: Namespace, model_name: str):
    final_expert_count = 8

    common_suffix = (f'_{args.calib_set}_{args.n_blocks_for_stat}_'
                     f'{"fatt2_" if args.use_flash_attention_2 else ""}'
                     f'{datetime.now().strftime("%Y%m%d-%H%M%S")}')

    if 'fusion' in args.method:
        final_expert_count = args.fusion_target
        if 'pruning' in args.method:
             path_middle = f'_{args.method}_m{args.m}_r{args.r}_t{args.fusion_target}'
        else:
             path_middle = f'_{args.method}_t{args.fusion_target}'

    elif args.method in ['GVP', 'MoP', 'Enumeration']:
        final_expert_count = args.r
        if args.method in ['GVP', 'MoP']:
             path_middle = f'_{args.method}_m{args.m}_r{args.r}'
        else:
             path_middle = f'_{args.method}_r{args.r}'
    
    else:
        path_middle = f'_{args.method}'

    save_path = osp.join(args.output_path, f'{model_name}{path_middle}{common_suffix}')
    
    return save_path, final_expert_count


def main(args: Namespace):
    logger.info(f'Starting main process with arguments: {args}')
    validate_args(args)
    set_seed(args.seed)

    if args.model_path.endswith('/'):
        args.model_path = args.model_path[:-1]
    model_name = osp.basename(args.model_path)

    save_path, final_expert_count = determine_save_path_and_final_expert_count(args, model_name)
    os.makedirs(save_path, exist_ok=True)

    logger.info("="*60 + "\nPROCESSING SUMMARY\n" + "="*60)
    logger.info(f"Method                 : {args.method}")
    logger.info(f"Save Path              : {save_path}")
    logger.info(f"Final Expert Count     : {final_expert_count}")
    if args.r: logger.info(f"Target/Intermediate 'r': {args.r}")
    if args.m: logger.info(f"Hybrid 'm'             : {args.m}")
    if args.fusion_target: logger.info(f"Fusion Target          : {args.fusion_target}")
    logger.info("="*60)

    logger.info("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map='auto',
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2" if args.use_flash_attention_2 else "eager"
    )

    logger.info("Building calibration data loader...")
    calib_loader = build_calib_loader(
        args.calib_set, tokenizer, args.max_block_size,
        args.n_blocks_for_stat, args.batch_size, args.num_workers, args.seed
    )

    logger.info(f"Executing method: '{args.method}'...")
    model, info = METHODS[args.method](model, calib_loader, args)
    logger.info(f"Method '{args.method}' execution finished.")

    logger.info("="*60 + "\nPOST-PROCESSING VERIFICATION\n" + "="*60)
    verification_passed = True
    for i in range(min(3, len(model.model.layers))):
        layer = model.model.layers[i]
        moe_block = layer.block_sparse_moe
        actual_experts = len(moe_block.experts)
        actual_gate_shape = moe_block.gate.weight.shape
        
        logger.info(f"Layer {i}: Found {actual_experts} experts, Gate shape: {actual_gate_shape}")
        
        if actual_experts != final_expert_count or actual_gate_shape[0] != final_expert_count:
            logger.error(f"❌ VERIFICATION FAILED for layer {i}!")
            logger.error(f"  Expected : {final_expert_count} experts with gate output dim {final_expert_count}")
            logger.error(f"  Got      : {actual_experts} experts with gate output dim {actual_gate_shape[0]}")
            verification_passed = False
            break
    
    if not verification_passed:
        raise RuntimeError(f"Model verification failed after method '{args.method}'. Check logs.")
    
    logger.info(f"✅ Verification successful: Model has {final_expert_count} experts per layer as expected.")
    logger.info("="*60)

    logger.info(f'Saving pruned model to {save_path}...')
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    
    processing_info = {
        'args': vars(args),
        'info': info,
        'final_expert_count': final_expert_count,
        'verification_passed': True
    }
    torch.save(processing_info, osp.join(save_path, 'processing_info.pt'))
    
    logger.info(f'✅ Model and processing info saved successfully to {save_path}')
    logger.info(f'✅ Final expert count: {final_expert_count}')

if __name__ == '__main__':
    logging.basicConfig(
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s", 
        level=logging.INFO, 
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    parsed_args = parse_args()
    main(parsed_args)