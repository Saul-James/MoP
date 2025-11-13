import logging
from argparse import Namespace
from tqdm import tqdm
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM
from torch.utils.data import DataLoader

from .wrapper import MoEAnalyserWrapper
from .Enumeration import greedy_reconstruction_pruning
from .pruning_utils import compute_variability_scores
from utils import check_qwen2moe_model_compatibility

logger = logging.getLogger(__name__)

def GVP(model: AutoModelForCausalLM, calib_loader: DataLoader, args: Namespace):
    check_qwen2moe_model_compatibility(model)
    
    assert args.m is not None, "Hybrid pruning requires the '--m' parameter."
    assert args.r > args.m, f"r ({args.r}) must be greater than m ({args.m})"
    
    config = model.config
    original_num_experts = getattr(config, 'num_experts', getattr(config, 'n_routed_experts', 64))
    r, m = args.r, args.m
    
    logger.info("="*60)
    logger.info("HYBRID PRUNING (Reconstruction + Variability)")
    logger.info(f"Original: {original_num_experts}, Phase 1: {m}, Final: {r}")
    logger.info("="*60)
    
    layer_wrappers = {l: MoEAnalyserWrapper(layer.mlp) for l, layer in enumerate(model.model.layers) if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'experts')}
    for l, wrapper in layer_wrappers.items(): model.model.layers[l].mlp = wrapper
    
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    logger.info(f"Data collection will be performed on device: {device}")

    for wrapper in layer_wrappers.values(): wrapper.start_caching()
    with torch.inference_mode():
        for batch in tqdm(calib_loader, desc='Collecting data'):
            batch_on_device = {k: v.to(device) for k, v in batch.items()}
            model(**model.prepare_inputs_for_generation(**batch_on_device), output_router_logits=True)
    for wrapper in layer_wrappers.values(): wrapper.stop_caching()

    pruning_info = {}
    for l, wrapper in tqdm(layer_wrappers.items(), desc="Pruning Layer by Layer"):
        cache = wrapper.get_cache_as_tensors()
        mlp = wrapper.moe_block
        
        if not all(key in cache and cache[key].numel() > 0 for key in ['X', 'Z', 'alpha']):
            logger.warning(f"Layer {l}: Insufficient cached data, skipping and keeping first {r} experts.")
            final_experts_to_keep = list(range(r))
        else:
            pruning_device = torch.device(f'cuda:{l % torch.cuda.device_count()}' if torch.cuda.is_available() else 'cpu')
            
            logger.info(f"Layer {l}: Phase 1 - Pruning to {m} experts via reconstruction loss...")
            phase1_kept = greedy_reconstruction_pruning(mlp, config, cache, m, pruning_device)
            
            logger.info(f"Layer {l}: Phase 2 - Selecting {r - len(phase1_kept)} more experts via variability...")
            
            class PruningBlock:
                def __init__(self, mlp_module, cache_dict, model_config): 
                    self.model = mlp_module
                    self.cache_space = cache_dict
                    self.config = model_config
            pruning_block = PruningBlock(mlp, cache, config)
            variability_scores = compute_variability_scores(pruning_block, pruning_device)

            candidates = list(set(range(original_num_experts)) - set(phase1_kept))
            
            scores_of_candidates = {c: variability_scores.get(c, -float('inf')) for c in candidates}
            
            num_to_select = r - len(phase1_kept)
            additional = sorted(scores_of_candidates, key=scores_of_candidates.get, reverse=True)[:num_to_select]
            
            final_experts_to_keep = sorted(list(set(phase1_kept + additional)))
            if len(final_experts_to_keep) < r:
                remaining_candidates = [c for c in candidates if c not in additional]
                final_experts_to_keep.extend(remaining_candidates[:r - len(final_experts_to_keep)])
                final_experts_to_keep = sorted(final_experts_to_keep)
        
        pruning_info[l] = {'final_kept_experts': tuple(final_experts_to_keep)}
        
        mlp.to('cpu')
        orig_experts, orig_gate = mlp.experts, mlp.gate
        in_feat, dtype = orig_gate.weight.shape[1], orig_gate.weight.dtype
        mlp.experts = nn.ModuleList([orig_experts[i] for i in final_experts_to_keep])
        mlp.gate = nn.Linear(in_feat, len(final_experts_to_keep), bias=False, dtype=dtype)
        mlp.gate.weight.data.copy_(orig_gate.weight.data[final_experts_to_keep])
    
    for l, wrapper in layer_wrappers.items(): model.model.layers[l].mlp = wrapper.moe_block
    
    if hasattr(config, 'num_experts'): config.num_experts = r
    if hasattr(config, 'n_routed_experts'): config.n_routed_experts = r
    config.num_experts_per_tok = min(config.num_experts_per_tok, r)
    
    return model, pruning_info