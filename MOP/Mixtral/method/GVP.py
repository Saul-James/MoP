# method/GVP.py

import logging
from argparse import Namespace
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from transformers.models.mixtral.modeling_mixtral import MixtralForCausalLM
from model.wrapper import PrunableMixtralSparseMoeBlockWrapper
from .pruning_utils import calculate_importance_scores, get_expert_device

logger = logging.getLogger(__name__)

def GVP(model: MixtralForCausalLM, calib_loader: DataLoader, args: Namespace):
    assert hasattr(args, 'r') and hasattr(args, 'm'), "Pruning parameters 'r' and 'm' must be provided."
    assert args.r > args.m, f"Total experts 'r'={args.r} must be greater than initial 'm'={args.m}."
    
    original_num_experts = model.config.num_local_experts
    logger.info("="*60)
    logger.info("HYBRID PRUNING (Real Reconstruction + Importance)")
    logger.info(f"Original: {original_num_experts}, Phase 1 target (m): {args.m}, Final target (r): {args.r}")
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

    pruning_info = {}
    
    for l, layer in tqdm(list(enumerate(model.model.layers)), desc='Pruning Layer by Layer'):
        logger.info(f"\n--- Processing Layer {l} ---")
        b = layer.block_sparse_moe
        
        if not hasattr(b, 'cache_space') or b.cache_space.get('X') is None:
            logger.warning(f"Layer {l}: No cached data, skipping.")
            continue

        compute_device = get_expert_device(b.model.experts[0]) if b.model.experts else torch.device('cpu')
        b.to(compute_device)

        logger.info(f"Layer {l}: Running enumerate() with REAL reconstruction loss for phase 1...")
        loss_history = b.enumerate()
        
        if loss_history:
            experts_to_drop_phase1 = min(loss_history, key=loss_history.get)
            phase1_kept = set(range(original_num_experts)) - set(experts_to_drop_phase1)
        else:
            logger.warning(f"Layer {l}: Enumerate returned no history, falling back to keeping first {args.m} experts.")
            phase1_kept = set(range(args.m))
        
        logger.info(f"Layer {l}: Phase 1 kept experts: {sorted(list(phase1_kept))}")

        logger.info(f"Layer {l}: Starting phase 2 importance calculation...")
        importance_scores = calculate_importance_scores(b, device=compute_device)
        
        phase2_candidate_pool = set(range(original_num_experts)) - phase1_kept
        num_to_add = args.r - args.m
        
        sorted_candidates = sorted(list(phase2_candidate_pool), key=lambda x: importance_scores.get(x, -float('inf')), reverse=True)
        additional_experts = set(sorted_candidates[:num_to_add])
        
        final_experts_to_keep = sorted(list(phase1_kept.union(additional_experts)))
        
        if len(final_experts_to_keep) != args.r:
            raise RuntimeError(f"Layer {l}: Pruning logic error. Expected {args.r} experts, got {len(final_experts_to_keep)}")
        
        pruning_info[l] = {
            'phase1_loss_history': loss_history,
            'phase2_importance_scores': importance_scores,
            'final_kept_experts': tuple(final_experts_to_keep),
            'original_gate_weight': b.model.gate.weight.data.clone().cpu(),
        }

        b.prune(experts_to_keep=final_experts_to_keep)
        b.to('cpu')
        torch.cuda.empty_cache()

    logger.info('\nUnwrapping model layers...')
    for layer in model.model.layers:
        if isinstance(layer.block_sparse_moe, PrunableMixtralSparseMoeBlockWrapper):
            layer.block_sparse_moe = layer.block_sparse_moe.model
    
    model.config.num_local_experts = args.r
    if hasattr(model.config, 'num_experts_per_tok'):
        model.config.num_experts_per_tok = min(model.config.num_experts_per_tok, args.r)
    
    logger.info("="*60)
    logger.info("✅ HYBRID PRUNING COMPLETED SUCCESSFULLY")
    
    return model, pruning_info