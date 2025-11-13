import logging
import torch
from torch import nn

logger = logging.getLogger(__name__)

def check_qwen2moe_model_compatibility(model):
    model_type = getattr(model.config, 'model_type', None)
    if model_type != 'qwen2_moe':
        raise ValueError(f'Expected Qwen2MoE model, got {model_type}')
    
    required_attrs = ['num_experts', 'num_experts_per_tok', 'moe_intermediate_size']
    missing_attrs = [attr for attr in required_attrs if not hasattr(model.config, attr)]
    if missing_attrs:
        raise ValueError(f"Model config missing required attributes for Qwen2MoE: {missing_attrs}")
    
    logger.info(f"✅ Qwen2-MoE model compatibility verified")
    return True

def validate_pruning_parameters(args: 'Namespace', config):
    total_experts = getattr(config, 'num_experts', getattr(config, 'n_routed_experts', None))
    if total_experts is None:
        raise ValueError("Cannot determine the total number of experts from model config.")

    logger.info("Validating pruning parameters...")
    if args.r <= 0 or args.r > total_experts:
        raise ValueError(f"Target expert count 'r' ({args.r}) must be between 1 and {total_experts}.")
    if args.m is not None:
        if args.m <= 0 or args.m >= args.r:
            raise ValueError(f"Intermediate expert count 'm' ({args.m}) must be between 1 and {args.r-1}.")
    logger.info("✅ Pruning parameters are valid.")

def get_moe_layer_indices(model):
    moe_layers = []
    for i, layer in enumerate(model.model.layers):
        if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'experts'):
            moe_layers.append(i)
    return moe_layers

def calculate_model_params(model):
    total_params = sum(p.numel() for p in model.parameters())
    moe_params = 0
    for layer in model.model.layers:
        if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'experts'):
            for expert in layer.mlp.experts:
                moe_params += sum(p.numel() for p in expert.parameters())
            if hasattr(layer.mlp, 'gate'):
                moe_params += sum(p.numel() for p in layer.mlp.gate.parameters())
    
    non_moe_params = total_params - moe_params
    return {
        'total_params': total_params,
        'moe_params': moe_params,
        'non_moe_params': non_moe_params,
        'moe_percentage': (moe_params / total_params) * 100 if total_params > 0 else 0
    }

def print_model_summary(model):
    config = model.config
    params_info = calculate_model_params(model)
    moe_layers = get_moe_layer_indices(model)
    
    logger.info("="*60)
    logger.info("MODEL SUMMARY")
    logger.info("="*60)
    logger.info(f"Model Type: {config.model_type}")
    logger.info(f"Total Layers: {config.num_hidden_layers}")
    logger.info(f"MoE Layers: {len(moe_layers)} (indices: {moe_layers[:5]}{'...' if len(moe_layers) > 5 else ''})")
    logger.info(f"Hidden Size: {config.hidden_size}")
    
    if config.model_type == 'qwen2_moe':
        logger.info(f"Total Experts: {config.num_experts}")
        logger.info(f"Shared Expert Intermediate Size: {getattr(config, 'shared_expert_intermediate_size', 'N/A')}")
    
    logger.info(f"Experts per Token: {config.num_experts_per_tok}")
    logger.info(f"Total Parameters: {params_info['total_params']:,}")
    logger.info(f"MoE Parameters: {params_info['moe_params']:,} ({params_info['moe_percentage']:.1f}%)")
    logger.info(f"Non-MoE Parameters: {params_info['non_moe_params']:,}")
    logger.info("="*60)