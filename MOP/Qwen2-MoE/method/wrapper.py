# method/wrapper.py (Final, Simple, Passive Version - NO CHANGES NEEDED)
"""MoE Analysis Wrapper for capturing MoE outputs"""

import torch
import torch.nn as nn
import logging
import gc

logger = logging.getLogger(__name__)

class MoEAnalyserWrapper(nn.Module):
    """
    A passive wrapper around a MoE block to capture inputs, outputs, and routing decisions.
    It relies on the model's forward pass to provide the necessary data.
    """
    def __init__(self, moe_block: nn.Module):
        super().__init__()
        self.__dict__['moe_block'] = moe_block
        self.caching = False
        self.cache = {'X': [], 'Z': [], 'alpha': []}

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        if self.caching:
            self.cache['X'].append(hidden_states.detach().cpu())
        
        output = self.moe_block(hidden_states, *args, **kwargs)
        
        if self.caching:
            final_hidden_states = None
            router_logits = None

            if isinstance(output, tuple):
                final_hidden_states = output[0]
                if len(output) > 1 and output[1] is not None:
                    router_logits = output[1]
                else:
                    logger.warning("MoE block returned a tuple, but router logits are missing.")
            else: 
                final_hidden_states = output
                logger.warning("MoE block did not return a tuple. Router logits could not be captured.")

            if final_hidden_states is not None:
                self.cache['Z'].append(final_hidden_states.detach().cpu())
            if router_logits is not None:
                self.cache['alpha'].append(router_logits.detach().cpu())
        
        return output

    def start_caching(self): 
        self.caching = True; self.clear_cache()
    def stop_caching(self): 
        self.caching = False
    def clear_cache(self): 
        self.cache = {'X': [], 'Z': [], 'alpha': []}; gc.collect()

    def get_cache_as_tensors(self):
        cache_tensors = {}
        for key, values in self.cache.items():
            if values:
                try: cache_tensors[key] = torch.cat(values, dim=0).squeeze(0)
                except: cache_tensors[key] = torch.empty(0)
            else: cache_tensors[key] = torch.empty(0)
        return cache_tensors
    
    def __getattr__(self, name):
        try: return super().__getattr__(name)
        except AttributeError:
            if 'moe_block' in self.__dict__: return getattr(self.moe_block, name)
            raise