import logging
from argparse import Namespace
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from .wrapper import MoEAnalyserWrapper
from utils import check_qwen2moe_model_compatibility

logger = logging.getLogger(__name__)

def greedy_reconstruction_pruning(mlp_block: nn.Module, model_config, cache_tensors: dict, num_to_keep: int, device: torch.device) -> list:
    original_num_experts = len(mlp_block.experts)
    num_to_drop = original_num_experts - num_to_keep
    if num_to_drop <= 0: return list(range(original_num_experts))

    try:
        actual_device = next(mlp_block.parameters()).device
    except StopIteration:
        actual_device = device
    
    model_dtype = mlp_block.gate.weight.dtype
    logger.info(f"🚀 Starting Greedy Reconstruction Pruning to drop {num_to_drop} experts on device {actual_device} with model dtype {model_dtype}...")

    X_cached_fp32 = cache_tensors['X'].to(actual_device, dtype=torch.float32)
    Z_cached_fp32 = cache_tensors['Z'].to(actual_device, dtype=torch.float32)
    router_logits_cached = cache_tensors['alpha'].to(actual_device, dtype=torch.float32)

    if router_logits_cached.shape[1] != original_num_experts:
        raise ValueError(f"Shape mismatch! Cached router logits have {router_logits_cached.shape[1]} experts, but the mlp_block has {original_num_experts}.")

    mlp_block.to(actual_device)
    kept_indices = list(range(original_num_experts))
    top_k = getattr(model_config, 'num_experts_per_tok', 4)

    X_cached_reshaped = X_cached_fp32.view(-1, X_cached_fp32.shape[-1])
    Z_cached_reshaped = Z_cached_fp32.view(-1, Z_cached_fp32.shape[-1])
    
    num_tokens = X_cached_reshaped.shape[0]

    with torch.no_grad():
        for i in tqdm(range(num_to_drop), desc="Greedy Reconstruction Dropping", leave=False):
            min_loss = float('inf')
            best_expert_to_drop = -1

            for expert_to_test_drop in kept_indices:
                temp_kept_indices = [idx for idx in kept_indices if idx != expert_to_test_drop]
                temp_logits = torch.full_like(router_logits_cached, -float('inf'))
                temp_logits[:, temp_kept_indices] = router_logits_cached[:, temp_kept_indices]
                
                num_to_select_from = len(temp_kept_indices)
                
                routing_weights = F.softmax(temp_logits, dim=-1)
                routing_weights, selected_expert_indices = torch.topk(routing_weights, min(top_k, num_to_select_from), dim=-1)
                
                final_hidden_states = torch.zeros_like(X_cached_reshaped)
                
                flat_routing_weights = routing_weights.flatten()
                flat_selected_experts = selected_expert_indices.flatten()
                
                token_indices = torch.arange(num_tokens, device=actual_device).unsqueeze(1).expand(-1, min(top_k, num_to_select_from)).flatten()
                
                for expert_idx in range(original_num_experts):
                    mask = (flat_selected_experts == expert_idx)
                    if not mask.any():
                        continue
                        
                    routed_tokens_indices = token_indices[mask]
                    expert_weights = flat_routing_weights[mask]
                    expert_input = X_cached_reshaped[routed_tokens_indices].to(dtype=model_dtype)
                    expert_output = mlp_block.experts[expert_idx](expert_input)
                    weighted_output = expert_output * expert_weights.unsqueeze(1)
                    final_hidden_states.index_add_(0, routed_tokens_indices, weighted_output.to(final_hidden_states.dtype))

                loss = F.mse_loss(final_hidden_states, Z_cached_reshaped).item()

                if loss < min_loss:
                    min_loss = loss
                    best_expert_to_drop = expert_to_test_drop
            
            if best_expert_to_drop != -1:
                logger.debug(f"  Dropping expert {best_expert_to_drop} with reconstruction loss {min_loss:.4f}")
                kept_indices.remove(best_expert_to_drop)
            else:
                logger.warning("Could not find an expert to drop, breaking."); break
            
    return kept_indices


def Enumeration(model: AutoModelForCausalLM, calib_loader: DataLoader, args: Namespace):
    check_qwen2moe_model_compatibility(model)
    config = model.config
    original_num_experts = getattr(config, 'num_experts', getattr(config, 'n_routed_experts', 64))
    target_num_experts = args.r
    logger.info("="*60); logger.info("LAYERWISE GREEDY RECONSTRUCTION PRUNING")
    logger.info(f"Original: {original_num_experts} -> Target: {target_num_experts} experts"); logger.info("="*60)
    layer_wrappers = {l: MoEAnalyserWrapper(layer.mlp) for l, layer in enumerate(model.model.layers) if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'experts')}
    for l, wrapper in layer_wrappers.items(): model.model.layers[l].mlp = wrapper
    for wrapper in layer_wrappers.values(): wrapper.start_caching()
    with torch.inference_mode():
        for batch in tqdm(calib_loader, desc='Collecting data'):
            model(**model.prepare_inputs_for_generation(**batch), output_router_logits=True)
    for wrapper in layer_wrappers.values(): wrapper.stop_caching()
    global_pruning_info = {}
    for layer_idx, wrapper in tqdm(layer_wrappers.items(), desc='Pruning Layer by Layer'):
        logger.info(f"\n{'='*40}\nProcessing Layer {layer_idx}\n{'='*40}")
        cache = wrapper.get_cache_as_tensors(); mlp = wrapper.moe_block
        if not all(key in cache and cache[key].numel() > 0 for key in ['X', 'Z', 'alpha']):
            logger.warning(f"Layer {layer_idx}: Insufficient cached data, skipping."); experts_to_keep = list(range(target_num_experts))
        else:
            device = torch.device(f'cuda:{layer_idx % torch.cuda.device_count()}' if torch.cuda.is_available() else 'cpu')
            try:
                experts_to_keep = greedy_reconstruction_pruning(mlp, config, cache, target_num_experts, device)
            except Exception as e:
                logger.error(f"Layer {layer_idx}: Greedy reconstruction pruning failed: {e}", exc_info=True); experts_to_keep = list(range(target_num_experts))
        logger.info(f"Layer {layer_idx}: Selected experts ({len(experts_to_keep)}): {sorted(experts_to_keep)}")
        try:
            pruning_device = next(mlp.parameters()).device
        except StopIteration:
            pruning_device = 'cpu'
        mlp.to(pruning_device)
        original_experts, original_gate = mlp.experts, mlp.gate
        in_features, dtype = original_gate.weight.shape[1], original_gate.weight.dtype
        mlp.experts = nn.ModuleList([original_experts[i] for i in experts_to_keep])
        new_gate = nn.Linear(in_features, len(experts_to_keep), bias=False, device=pruning_device, dtype=dtype)
        new_gate.weight.data.copy_(original_gate.weight.data[experts_to_keep])
        mlp.gate = new_gate
        mlp.to('cpu')
    for l, wrapper in layer_wrappers.items(): model.model.layers[l].mlp = wrapper.moe_block
    if hasattr(config, 'num_experts'): config.num_experts = target_num_experts
    if hasattr(config, 'n_routed_experts'): config.n_routed_experts = target_num_experts
    config.num_experts_per_tok = min(config.num_experts_per_tok, target_num_experts)
    logger.info("✅ Layer-wise reconstruction pruning completed."); return model, global_pruning_info