# method/MoP.py

import logging
from argparse import Namespace
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from transformers.models.mixtral.modeling_mixtral import MixtralForCausalLM
from model.wrapper import PrunableMixtralSparseMoeBlockWrapper
from .pruning_utils import (
    calculate_comprehensive_similarity,
    perform_hierarchical_clustering,
    calculate_importance_scores,
    get_expert_device,
    select_experts_from_groups
)

logger = logging.getLogger(__name__)

def MoP(model: MixtralForCausalLM, calib_loader: DataLoader, args: Namespace):
    assert hasattr(args, 'r') and hasattr(args, 'm'), "Pruning parameters 'r' and 'm' must be provided."
    assert args.r > args.m, f"Total experts 'r'={args.r} must be greater than initial 'm'={args.m}."
    
    original_num_experts = model.config.num_local_experts
    logger.info("="*60)
    logger.info("HYBRID LAYERWISE-CLUSTERING PRUNING (Real Loss + Clustering)")
    logger.info(f"Original: {original_num_experts}, Phase 1 (m): {args.m}, Final (r): {args.r}")
    logger.info("="*60)

    logger.info("Collecting ALL data for hybrid analysis (X, Z, and alpha)...")
    for l, layer in enumerate(model.model.layers):
        if not isinstance(layer.block_sparse_moe, PrunableMixtralSparseMoeBlockWrapper):
            layer.block_sparse_moe = PrunableMixtralSparseMoeBlockWrapper(
                layer.block_sparse_moe, config=model.config, r=args.m
            )
        layer.block_sparse_moe.cache_X = True
        layer.block_sparse_moe.cache_Z = True
        layer.block_sparse_moe.cache_logits = True
        layer.block_sparse_moe.clear_cache()

    with torch.inference_mode():
        for batch in tqdm(calib_loader, desc='Collecting activations'):
            model(**model.prepare_inputs_for_generation(**batch))
    
    logger.info("Preparing collected data for analysis...")
    for layer in model.model.layers:
        if isinstance(layer.block_sparse_moe, PrunableMixtralSparseMoeBlockWrapper):
            layer.block_sparse_moe.prepare_for_loader()
    
    global_pruning_info = {}
    
    for l, layer in tqdm(list(enumerate(model.model.layers)), desc='Hybrid Pruning Layer by Layer'):
        logger.info(f"\n{'='*40}\nProcessing Layer {l}\n{'='*40}")
        
        block = layer.block_sparse_moe
        
        if not hasattr(block, 'cache_space') or block.cache_space.get('X') is None:
            logger.warning(f"Layer {l}: No cached data, skipping.")
            continue
        
        compute_device = get_expert_device(block.model.experts[0]) if block.model.experts else torch.device('cpu')
        block.to(compute_device)

        logger.info(f"Layer {l}: Running enumerate() with REAL reconstruction loss for phase 1...")
        loss_history = block.enumerate()
        
        if not loss_history:
            logger.warning(f"Layer {l}: No loss history from enumerate, using fallback to keep first {args.m} experts.")
            phase1_experts = list(range(args.m))
        else:
            best_drop_combination = min(loss_history, key=loss_history.get)
            phase1_experts = sorted(list(set(range(original_num_experts)) - set(best_drop_combination)))
        
        logger.info(f"Layer {l}: Phase 1 selected experts ({len(phase1_experts)}): {phase1_experts}")
        
        remaining_experts = sorted(list(set(range(original_num_experts)) - set(phase1_experts)))
        num_to_select_phase2 = args.r - args.m
        phase2_selected = []
        
        if num_to_select_phase2 > 0 and len(remaining_experts) > 0:
            if num_to_select_phase2 < len(remaining_experts):
                logger.info(f"Layer {l}: Clustering required on {len(remaining_experts)} experts to select {num_to_select_phase2} more.")
                
                similarity_matrix = calculate_comprehensive_similarity(block, compute_device)
                importance_scores = calculate_importance_scores(block, compute_device)
                
                sub_similarity = np.array([[similarity_matrix[i][j] for j in remaining_experts] for i in remaining_experts])
                
                expert_groups_relative = perform_hierarchical_clustering(sub_similarity, num_to_select_phase2)
                expert_groups_absolute = [[remaining_experts[idx] for idx in group] for group in expert_groups_relative if group]
                
                phase2_selected_from_clusters = select_experts_from_groups(expert_groups_absolute, importance_scores)
                
                if len(phase2_selected_from_clusters) < num_to_select_phase2:
                    logger.warning(f"Layer {l}: Clustering produced {len(expert_groups_absolute)} groups, but {num_to_select_phase2} were expected. Activating diversity-aware fallback.")
                    
                    num_still_needed = num_to_select_phase2 - len(phase2_selected_from_clusters)
                    
                    fallback_candidates = []
                    for group in expert_groups_absolute:
                        sorted_group = sorted(group, key=lambda x: importance_scores.get(x, -float('inf')), reverse=True)
                        fallback_candidates.extend(sorted_group[1:])
                    
                    fallback_candidates.sort(key=lambda x: importance_scores.get(x, -float('inf')), reverse=True)
                    
                    additional_experts = fallback_candidates[:num_still_needed]
                    
                    logger.info(f"Layer {l}: Fallback selected experts: {additional_experts}")
                    
                    phase2_selected = phase2_selected_from_clusters + additional_experts
                else:
                    phase2_selected = phase2_selected_from_clusters

            else:
                logger.info(f"Layer {l}: Selecting all {len(remaining_experts)} remaining experts without clustering.")
                phase2_selected = remaining_experts
        
        logger.info(f"Layer {l}: Phase 2 selected experts ({len(phase2_selected)}): {sorted(phase2_selected)}")
        
        final_experts_to_keep = sorted(list(set(phase1_experts + phase2_selected)))

        if len(final_experts_to_keep) != args.r:
            logger.error(f"Layer {l}: FINAL expert count validation failed after fallback!")
            logger.error(f"  - Combined total: {len(final_experts_to_keep)} experts -> {final_experts_to_keep}")
            logger.error(f"  - Expected total (r): {args.r}")
            raise RuntimeError(f"Could not select the exact number of required experts for layer {l}, even with improved fallback.")

        global_pruning_info[l] = {
            'phase1_loss_history': loss_history,
            'phase1_experts': phase1_experts,
            'phase2_experts': sorted(phase2_selected),
            'final_kept_experts': tuple(final_experts_to_keep),
        }
        
        block.prune(experts_to_keep=final_experts_to_keep)
        block.to('cpu')
        torch.cuda.empty_cache()
    
    logger.info('\nUnwrapping model layers...')
    for layer in model.model.layers:
        if isinstance(layer.block_sparse_moe, PrunableMixtralSparseMoeBlockWrapper):
            layer.block_sparse_moe = layer.block_sparse_moe.model
    
    model.config.num_local_experts = args.r
    if hasattr(model.config, 'num_experts_per_tok'):
        model.config.num_experts_per_tok = min(model.config.num_experts_per_tok, args.r)
    
    logger.info("="*60)
    logger.info("✅ HYBRID LAYERWISE-CLUSTERING PRUNING COMPLETED SUCCESSFULLY")
    
    return model, global_pruning_info