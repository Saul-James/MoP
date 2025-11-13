import os
import os.path as osp
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import logging
import argparse
from argparse import Namespace
from datetime import datetime
import traceback
import json

import torch
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM, set_seed

from method import METHODS
from data import DATASETS, build_calib_loader
from utils import check_qwen2moe_model_compatibility, validate_pruning_parameters, print_model_summary

logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Pruning for MoE Models (e.g., Qwen2Moe)")
    parser.add_argument('--method', type=str, required=True,
                        choices=list(METHODS.keys()),
                        help=' '.join(['Supported methods:'] + list(METHODS.keys())))
    parser.add_argument('--r', type=int, required=True,
                        help='Number of experts to preserve (final experts count)')
    parser.add_argument('--m', type=int, default=None,
                        help='Number of experts to preserve in first phase (for hybrid methods only)')
    parser.add_argument('--calib_set', type=str, required=True,
                        choices=list(DATASETS.keys()),
                        help=' '.join(['Supported calibration datasets:'] + list(DATASETS.keys())))
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the MoE model to prune')
    parser.add_argument('--output_path', type=str, required=True,
                        help='Base output path for saving results')
    parser.add_argument('--max_block_size', type=int, default=2048)
    parser.add_argument('--n_blocks_for_stat', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--use_flash_attention_2', action='store_true')
    return parser.parse_args()


def main(args: Namespace):
    try:
        if not os.path.exists(args.model_path):
            raise FileNotFoundError(f"Model path does not exist: {args.model_path}")

        original_config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
        original_config_dict = original_config.to_dict()
        
        validate_pruning_parameters(args, original_config)
        set_seed(args.seed)

        model_name = os.path.basename(os.path.normpath(args.model_path))
        
        run_name_parts = [
            model_name,
            args.method,
            f"m{args.m}" if 'hybrid' in args.method and args.m is not None else None,
            f"r{args.r}",
            args.calib_set,
            f"n{args.n_blocks_for_stat}",
            datetime.now().strftime("%Y%m%d-%H%M%S")
        ]
        run_name = '_'.join(filter(None, run_name_parts))
        
        save_path = osp.join(args.output_path, run_name)
        
        os.makedirs(save_path, exist_ok=True)
        logger.info(f"Final results will be saved to: {save_path}")
        
        logger.info("Loading model and tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            device_map='auto',
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2" if args.use_flash_attention_2 else "eager",
            trust_remote_code=True
        )
        
        model.config.output_router_logits = True
        
        check_qwen2moe_model_compatibility(model)

        logger.info("Original model summary:")
        print_model_summary(model)

        logger.info("Building calibration data loader...")
        calib_loader = build_calib_loader(args.calib_set, tokenizer, args.max_block_size,
                                          args.n_blocks_for_stat, args.batch_size, args.num_workers, args.seed)
        
        total_experts = getattr(original_config, 'num_experts', getattr(original_config, 'n_routed_experts', 'N/A'))

        logger.info("="*60)
        logger.info(f"Starting Pruning Method: {args.method.upper()}")
        logger.info(f"Targeting {args.r} experts from {total_experts}")
        logger.info("="*60)

        model, info = METHODS[args.method](model, calib_loader, args)
        
        logger.info("✅ Pruning process completed.")
        
        logger.info("Displaying pruned model summary:")
        print_model_summary(model)

        logger.info("="*60)
        logger.info("POST-PRUNING VERIFICATION")
        logger.info("="*60)

        logger.info("Preparing model configuration for saving...")
        
        final_config_dict = original_config_dict.copy()
        
        if 'num_experts' in final_config_dict:
            final_config_dict['num_experts'] = args.r
        if 'n_routed_experts' in final_config_dict:
            final_config_dict['n_routed_experts'] = args.r
        final_config_dict['num_experts_per_tok'] = min(
            final_config_dict.get('num_experts_per_tok', 4), args.r)
        
        final_config_dict['pruning_info'] = {
            'original_experts': total_experts, 'pruned_experts': args.r,
            'pruning_method': args.method, 'pruning_date': datetime.now().isoformat(),
            'original_model_path': args.model_path
        }
        
        essential_fields = {
            'model_type': original_config_dict.get('model_type'),
            'architectures': original_config_dict.get('architectures'),
            '_name_or_path': save_path,
            'torch_dtype': str(model.dtype).split('.')[-1],
            'transformers_version': original_config_dict.get('transformers_version'),
            'auto_map': original_config_dict.get('auto_map')
        }
        
        for field, value in essential_fields.items():
            if value is not None:
                final_config_dict[field] = value
        
        logger.info(f"Model type: {final_config_dict.get('model_type', 'MISSING')}")
        logger.info(f"Architectures: {final_config_dict.get('architectures', 'MISSING')}")

        model.config = original_config.__class__.from_dict(final_config_dict)

        logger.info(f'Saving pruned model to {save_path}...')
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
        
        processing_info = {'args': vars(args), 'info': info}
        torch.save(processing_info, osp.join(save_path, 'pruning_info.pt'))
        
        logger.info(f'✅ Model saved successfully to {save_path}')
        
        logger.info("Verifying saved configuration...")
        saved_config = AutoConfig.from_pretrained(save_path, trust_remote_code=True)
        logger.info(f"Verification - Saved model type: {saved_config.model_type}")
        logger.info(f"Verification - Saved experts: {getattr(saved_config, 'num_experts', 'N/A')}")

    except Exception as e:
        logger.critical(f"A fatal error occurred in main: {e}", exc_info=True)
        exit(1)

if __name__ == '__main__':
    logging.basicConfig(
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s", 
        level=logging.INFO, 
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    args = parse_args()
    main(args)