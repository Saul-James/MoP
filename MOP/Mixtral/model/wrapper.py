# model/wrapper.py (VERSIÓN FINAL, DEFINITIVA Y CORREGIDA)

import itertools as I
import logging
from typing import Optional, List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import MixtralConfig
from tqdm import tqdm

logger = logging.getLogger(__name__)

class PrunableMixtralSparseMoeBlockWrapper(nn.Module):
    def __init__(self, model, config: MixtralConfig, r: Optional[int] = None):
        super().__init__()
        if isinstance(model, PrunableMixtralSparseMoeBlockWrapper):
            self.model = model.model
        else:
            self.model = model
        
        self.config = config
        self.r = r if r is not None else len(self.model.experts)
            
        self.cache_space: Dict[str, List[torch.Tensor]] = {'X': [], 'Z': [], 'alpha': []}
        self.prepared = False
        
        self.cache_logits = False
        self.cache_X = False
        self.cache_Z = False

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        router_logits = self.model.gate(hidden_states)
        z_output, _ = self.model(hidden_states, *args, **kwargs)

        if self.cache_X: self.cache_space['X'].append(hidden_states.detach().cpu())
        if self.cache_Z: self.cache_space['Z'].append(z_output.detach().cpu())
        if self.cache_logits: self.cache_space['alpha'].append(router_logits.detach().cpu())

        return z_output, router_logits
        
    def prepare_for_loader(self):
        if self.prepared: return
        for key in self.cache_space:
            if self.cache_space[key]:
                try:
                    self.cache_space[key] = torch.cat(self.cache_space[key], dim=0)
                except Exception as e:
                    logger.error(f"Error concatenating cache for key '{key}': {e}")
                    self.cache_space[key] = None
        self.prepared = True

    def clear_cache(self):
        self.cache_space = {'X': [], 'Z': [], 'alpha': []}
        self.prepared = False

    @torch.no_grad()
    def enumerate(self):
        loss_history = dict()

        if not self.prepared: self.prepare_for_loader()
            
        if 'X' not in self.cache_space or self.cache_space['X'] is None or \
           'Z' not in self.cache_space or self.cache_space['Z'] is None:
             logger.warning("Cache space for 'X' or 'Z_real' is invalid. Cannot calculate real reconstruction loss.")
             return {}

        compute_device = self.model.gate.weight.device
        num_current_experts = len(self.model.experts)
        num_experts_to_drop = num_current_experts - self.r

        if num_experts_to_drop < 0: return {}
        # Si no hay expertos que eliminar, no hay nada que enumerar.
        if num_experts_to_drop == 0: return {(): 0.0}

        all_X = self.cache_space['X'].to(compute_device)
        all_Z_real = self.cache_space['Z'].to(compute_device)
        
        combinations_iterator = I.combinations(range(num_current_experts), num_experts_to_drop)
        try:
            num_combinations = len(list(I.combinations(range(num_current_experts), num_experts_to_drop)))
        except OverflowError: # Puede ocurrir si las combinaciones son demasiadas
            num_combinations = 0 

        for dropped_indices in tqdm(combinations_iterator, total=num_combinations if num_combinations > 0 else None, desc="Enumerating combinations", leave=False):
            kept_indices = list(set(range(num_current_experts)) - set(dropped_indices))
            
            # Si por alguna razón no quedan expertos, la pérdida es infinita.
            if not kept_indices:
                loss_history[dropped_indices] = float('inf')
                continue

            new_to_old_map = {new_idx: old_idx for new_idx, old_idx in enumerate(kept_indices)}
            
            temp_gate = nn.Linear(self.config.hidden_size, len(kept_indices), bias=False, device=compute_device, dtype=all_X.dtype)
            temp_gate.weight.data.copy_(self.model.gate.weight.data[kept_indices])
            
            hidden_states_reshaped = all_X.view(-1, self.config.hidden_size)
            router_logits = temp_gate(hidden_states_reshaped)

            routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
            
            # === INICIO DE LA CORRECCIÓN FINAL ===
            # Ajustar 'k' dinámicamente para que no sea mayor que el número de expertos disponibles.
            k_for_topk = min(self.model.top_k, len(kept_indices))
            routing_weights, selected_experts = torch.topk(routing_weights, k_for_topk, dim=-1)
            # === FIN DE LA CORRECCIÓN FINAL ===

            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
            routing_weights = routing_weights.to(all_X.dtype)
            
            Z_pruned = torch.zeros_like(hidden_states_reshaped)
            expert_mask = F.one_hot(selected_experts, num_classes=len(kept_indices)).permute(2, 1, 0)

            for new_expert_idx in range(len(kept_indices)):
                old_expert_idx = new_to_old_map[new_expert_idx]
                expert_layer = self.model.experts[old_expert_idx]
                
                idx, top_x = torch.where(expert_mask[new_expert_idx])
                if top_x.shape[0] == 0: continue

                current_state = hidden_states_reshaped[top_x]
                current_routing_weights = routing_weights[top_x, idx, None]
                current_hidden_states = expert_layer(current_state, current_routing_weights)
                
                Z_pruned.index_add_(0, top_x, current_hidden_states.to(Z_pruned.dtype))

            loss = F.mse_loss(Z_pruned, all_Z_real.view(-1, self.config.hidden_size))
            loss_history[dropped_indices] = loss.item()
            
        return loss_history

    @torch.no_grad()
    def prune(self, experts_to_keep: Optional[List[int]] = None):
        if experts_to_keep is None:
            loss_history = self.enumerate()
            if not loss_history:
                 logger.error("Cannot prune. Enumerate found no best combination.")
                 return
            experts_to_drop = min(loss_history, key=loss_history.get)
            num_current_experts = len(self.model.experts)
            experts_to_keep = sorted(list(set(range(num_current_experts)) - set(experts_to_drop)))

        if not experts_to_keep:
            logger.error("prune() called but results in an empty list of experts to keep.")
            return

        num_experts_to_keep = len(experts_to_keep)
        original_gate = self.model.gate; original_experts = self.model.experts
        gate_new = nn.Linear(
            original_gate.in_features, num_experts_to_keep, bias=False, 
            device=original_gate.weight.device, dtype=original_gate.weight.dtype
        )
        gate_new.weight.data.copy_(original_gate.weight.data[experts_to_keep])
        experts_new = nn.ModuleList([original_experts[i] for i in experts_to_keep])
        self.model.gate = gate_new; self.model.experts = experts_new
        self.clear_cache()