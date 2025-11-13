# method/Enumeration.py

from tqdm import tqdm
from argparse import Namespace
import logging
import torch
from torch.utils.data import DataLoader
from transformers.models.mixtral.modeling_mixtral import MixtralForCausalLM
from model.wrapper import PrunableMixtralSparseMoeBlockWrapper

logger = logging.getLogger(__name__)

def layerwise_pruning(model: MixtralForCausalLM, calib_loader: DataLoader, args: Namespace):
    assert isinstance(model, MixtralForCausalLM), 'Currently only `Mixtral` is supported'

    logger.info("Collecting data for REAL reconstruction loss analysis...")
    for l, layer in enumerate(model.model.layers):
        if not isinstance(layer.block_sparse_moe, PrunableMixtralSparseMoeBlockWrapper):
            layer.block_sparse_moe = PrunableMixtralSparseMoeBlockWrapper(
                layer.block_sparse_moe, config=model.config, r=args.r
            )
        
        layer.block_sparse_moe.cache_X = True
        layer.block_sparse_moe.cache_Z = True
        layer.block_sparse_moe.cache_logits = True
        layer.block_sparse_moe.clear_cache()

    with torch.inference_mode():
        for batch in tqdm(calib_loader, desc='Model forwarding on sample set...'):
            model(**model.prepare_inputs_for_generation(**batch))

    logger.info("Preparing collected data for analysis...")
    for layer in model.model.layers:
        if isinstance(layer.block_sparse_moe, PrunableMixtralSparseMoeBlockWrapper):
            layer.block_sparse_moe.prepare_for_loader()

    model.to('cpu'); torch.cuda.empty_cache()

    global_pruning_info = dict()
    for l, layer in tqdm(list(enumerate(model.model.layers)), desc='Enumerating REAL reconstruction loss...'):
        b = layer.block_sparse_moe
        
        if not hasattr(b, 'cache_space') or b.cache_space.get('X') is None:
            logger.warning(f"Layer {l}: No cached data, skipping.")
            continue

        if l < 16: b.to('cuda:0')
        else: b.to('cuda:1')
        
        loss_history = b.enumerate()
        global_pruning_info[l] = loss_history

        if not loss_history:
            logger.warning(f"Layer {l}: No loss history. Pruning first {args.r} experts as fallback.")
            experts_to_keep = list(range(args.r))
        else:
            experts_to_drop = min(loss_history, key=loss_history.get)
            experts_to_keep = sorted(list(set(range(len(b.model.experts))) - set(experts_to_drop)))

        b.prune(experts_to_keep=experts_to_keep)
        b.to('cpu'); torch.cuda.empty_cache()

    logger.info('Merging & saving...')
    for l, layer in enumerate(model.model.layers):
        if isinstance(layer.block_sparse_moe, PrunableMixtralSparseMoeBlockWrapper):
            layer.block_sparse_moe = layer.block_sparse_moe.model

    model.config.num_local_experts = args.r
    if hasattr(model, 'num_experts'):
         model.num_experts = args.r

    return model, global_pruning_info