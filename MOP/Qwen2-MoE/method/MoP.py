import logging
from argparse import Namespace
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from .wrapper import MoEAnalyserWrapper
from .pruning_utils import (
    calculate_comprehensive_similarity,
    perform_hierarchical_clustering,
    calculate_importance_scores,
    select_experts_from_groups,
)
from .Enumeration import greedy_reconstruction_pruning
from utils import check_qwen2moe_model_compatibility

logger = logging.getLogger(__name__)

def MoP(model: AutoModelForCausalLM, calib_loader: DataLoader, args: Namespace):
    check_qwen2moe_model_compatibility(model)
    
    config = model.config
    original_num_experts = getattr(config, 'num_experts', getattr(config, 'n_routed_experts', 64))
    r, m = args.r, args.m
    
    if not m or not r or m >= r:
        raise ValueError(f"Invalid pruning parameters: r={r}, m={m}. Condition m < r must be met.")

    logger.info("="*60)
    logger.info("CUSTOM HYBRID PRUNING (Greedy + Clustering)")
    logger.info(f"Original: {original_num_experts} experts")
    logger.info(f"Phase 1 (Greedy): Keep {m} experts")
    logger.info(f"Phase 2 (Clustering): Keep {r - m} experts")
    logger.info(f"Final Target: {r} experts")
    logger.info("="*60)
    
    layer_wrappers = {l: MoEAnalyserWrapper(layer.mlp) for l, layer in enumerate(model.model.layers) if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'experts')}
    for l, wrapper in layer_wrappers.items(): model.model.layers[l].mlp = wrapper
    
    logger.info("Collecting calibration data (input, output, and router logits)...")
    for wrapper in layer_wrappers.values(): wrapper.start_caching()
    with torch.inference_mode():
        for batch in tqdm(calib_loader, desc='Collecting data'):
            model(**model.prepare_inputs_for_generation(**batch), output_router_logits=True)
    for wrapper in layer_wrappers.values(): wrapper.stop_caching()
    
    global_pruning_info = {}
    for l, wrapper in tqdm(layer_wrappers.items(), desc='Hybrid Pruning Layer by Layer'):
        logger.info(f"\n{'='*40}\nProcessing Layer {l}\n{'='*40}")
        
        cache = wrapper.get_cache_as_tensors()
        mlp = wrapper.moe_block

        if not all(key in cache and cache[key].numel() > 0 for key in ['X', 'Z', 'alpha']):
            logger.warning(f"Layer {l}: Insufficient cached data, skipping and keeping first {r} experts.") 
            final_experts_to_keep = list(range(r))
        else:
            device = torch.device(f'cuda:{l % torch.cuda.device_count()}' if torch.cuda.is_available() else 'cpu')
            
            logger.info(f"Layer {l}: Phase 1 - Pruning from {original_num_experts} to {m} experts via reconstruction loss...")
            phase1_experts = greedy_reconstruction_pruning(mlp, config, cache, m, device)
            
            remaining_experts = sorted(list(set(range(original_num_experts)) - set(phase1_experts)))
            num_to_select_from_clustering = r - m
            
            logger.info(f"Layer {l}: Phase 2 - Selecting {num_to_select_from_clustering} from {len(remaining_experts)} remaining experts via clustering...")
            
            phase2_selected_experts = []
            if num_to_select_from_clustering > 0 and remaining_experts:
                try:
                    class PruningBlock:
                        def __init__(self, mlp_module, cache_dict, model_config): 
                            self.model = mlp_module
                            self.cache_space = cache_dict
                            self.config = model_config
                    
                    pruning_block = PruningBlock(mlp, cache, config)

                    if num_to_select_from_clustering < len(remaining_experts):
                        logger.info(f"Layer {l}: Domain K-Means clusters for similarity calculation will be exactly {num_to_select_from_clustering} (r-m).")
                        
                        similarity_matrix = calculate_comprehensive_similarity(
                            pruning_block, device, num_clusters_for_domains=num_to_select_from_clustering
                        )
                        importance_scores = calculate_importance_scores(pruning_block, device)
                        
                        sub_similarity_matrix = similarity_matrix[np.ix_(remaining_experts, remaining_experts)]
                        groups = perform_hierarchical_clustering(sub_similarity_matrix, num_to_select_from_clustering)
                        
                        remapped_groups = [[remaining_experts[i] for i in g if i < len(remaining_experts)] for g in groups if g]
                        phase2_selected_experts = select_experts_from_groups(remapped_groups, importance_scores)
                    else:
                        logger.info(f"Layer {l}: Selecting all {len(remaining_experts)} remaining experts without clustering.")
                        phase2_selected_experts = remaining_experts[:num_to_select_from_clustering]
                        
                except Exception as e:
                    logger.error(f"Layer {l}: Error in clustering phase, using fallback (random selection): {e}", exc_info=True)
                    phase2_selected_experts = remaining_experts[:num_to_select_from_clustering]
            
            final_experts_to_keep = sorted(list(set(phase1_experts + phase2_selected_experts)))
            if len(final_experts_to_keep) > r:
                logger.warning(f"Final selection has {len(final_experts_to_keep)} experts, more than target {r}. Trimming.")
                final_experts_to_keep = final_experts_to_keep[:r]
            elif len(final_experts_to_keep) < r:
                logger.warning(f"Final selection has {len(final_experts_to_keep)} experts, less than target {r}. Padding.")
                excluded = list(set(range(original_num_experts)) - set(final_experts_to_keep))
                final_experts_to_keep.extend(excluded[:r - len(final_experts_to_keep)])
                final_experts_to_keep = sorted(final_experts_to_keep)
        
        global_pruning_info[l] = {'final_kept_experts': tuple(final_experts_to_keep)}
        logger.info(f"Layer {l}: Final expert selection ({len(final_experts_to_keep)} experts): {final_experts_to_keep}")
        
        mlp.to('cpu')
        original_experts, original_gate = mlp.experts, mlp.gate
        in_features, dtype = original_gate.weight.shape[1], original_gate.weight.dtype
        
        mlp.experts = nn.ModuleList([original_experts[i] for i in final_experts_to_keep])
        new_gate = nn.Linear(in_features, len(final_experts_to_keep), bias=False, dtype=dtype)
        new_gate.weight.data.copy_(original_gate.weight.data[final_experts_to_keep])
        mlp.gate = new_gate
    
    for l, wrapper in layer_wrappers.items(): model.model.layers[l].mlp = wrapper.moe_block

    if hasattr(config, 'num_experts'): config.num_experts = r
    if hasattr(config, 'n_routed_experts'): config.n_routed_experts = r
    config.num_experts_per_tok = min(config.num_experts_per_tok, r)
    
    logger.info("✅ CUSTOM HYBRID PRUNING COMPLETED SUCCESSFULLY")
    return model, global_pruning_info