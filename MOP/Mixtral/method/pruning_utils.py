# method/pruning_utils.py

import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.special import rel_entr
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from tqdm import tqdm
from collections import defaultdict

logger = logging.getLogger(__name__)

def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    if tensor.dtype == torch.bfloat16: return tensor.float().cpu().numpy()
    return tensor.cpu().numpy()

def get_expert_device(expert_module: nn.Module) -> torch.device:
    try: return next(expert_module.parameters()).device
    except StopIteration:
        try: return next(expert_module.buffers()).device
        except StopIteration:
            logger.warning(f"Could not determine device for {type(expert_module).__name__}. Defaulting to CPU.")
            return torch.device("cpu")

def get_num_experts(block) -> int:
    if hasattr(block, 'model') and hasattr(block.model, 'experts'): return len(block.model.experts)
    if hasattr(block, 'config') and hasattr(block.config, 'num_local_experts'): return block.config.num_local_experts
    return 8

def create_domain_labels(num_samples: int, num_domains: int, features: torch.Tensor = None, method: str = 'kmeans') -> np.ndarray:
    if num_samples == 0 or num_domains <= 1: return np.zeros(num_samples, dtype=int)
    if method == 'kmeans' and features is not None and features.numel() > 0:
        try:
            features_flat = features.view(-1, features.shape[-1]) if features.dim() > 2 else features
            if features_flat.shape[0] != num_samples: num_samples = features_flat.shape[0]
            kmeans = KMeans(n_clusters=num_domains, random_state=42, n_init='auto')
            return kmeans.fit_predict(features_flat.to(torch.float32).cpu().numpy())
        except Exception as e:
            logger.warning(f"KMeans failed: {e}. Falling back to random assignment.")
    labels = np.array([i % num_domains for i in range(num_samples)]); np.random.shuffle(labels)
    return labels

def gram_linear(x: torch.Tensor) -> torch.Tensor: return torch.mm(x, x.t())

def center_gram(gram: torch.Tensor, unbiased: bool = False) -> torch.Tensor:
    if not torch.is_tensor(gram) or gram.dim() != 2 or gram.shape[0] != gram.shape[1]: raise ValueError("Input must be a square matrix.")
    n = gram.shape[0]
    if unbiased: gram = gram.clone(); gram.fill_diagonal_(0)
    means = gram.sum(dim=0) / (n - 2 if unbiased and n > 2 else n)
    means -= means.sum() / (2 * (n - 1) if unbiased and n > 1 else 2 * n)
    gram -= means[:, None]; gram -= means[None, :]
    if unbiased: gram.fill_diagonal_(0)
    else: gram.fill_diagonal_(gram.diagonal() - 2 * means)
    return gram

def cka_score(gram_x: torch.Tensor, gram_y: torch.Tensor, unbiased: bool = False) -> float:
    gram_x = center_gram(gram_x, unbiased=unbiased); gram_y = center_gram(gram_y, unbiased=unbiased)
    hsic = (gram_x * gram_y).sum()
    var1 = torch.sqrt((gram_x * gram_x).sum()); var2 = torch.sqrt((gram_y * gram_y).sum())
    return (hsic / (var1 * var2 + 1e-9)).item()

def compute_cka_similarity(block, device: torch.device, num_samples=1024) -> np.ndarray:
    if 'X' not in block.cache_space or block.cache_space['X'] is None or block.cache_space['X'].numel() == 0:
        return np.identity(get_num_experts(block))
    num_experts = get_num_experts(block)
    X_reshaped = block.cache_space['X'].view(-1, block.cache_space['X'].shape[-1])
    sample_size = min(num_samples, X_reshaped.shape[0])
    sample_indices = torch.randperm(X_reshaped.shape[0])[:sample_size]
    X_sampled = X_reshaped[sample_indices].to(device)
    expert_representations = []
    with torch.no_grad():
        for expert_idx in range(num_experts):
            if expert_idx >= len(block.model.experts): continue
            expert = block.model.experts[expert_idx]
            actual_device = get_expert_device(expert); model_dtype = next(expert.parameters()).dtype; expert.to(actual_device)
            expert_input = X_sampled.to(actual_device, dtype=model_dtype)
            simulated_routing_weights = torch.ones(expert_input.shape[0], 1, device=actual_device, dtype=model_dtype)
            if hasattr(expert, 'w1'): rep = expert.act_fn(expert.w1(expert_input))
            else: rep = expert(expert_input, simulated_routing_weights)
            expert_representations.append(rep.cpu())
    similarity_matrix = np.ones((num_experts, num_experts), dtype=np.float32)
    for i in tqdm(range(num_experts), desc="  CKA", leave=False):
        for j in range(i, num_experts):
            if i == j or i >= len(expert_representations) or j >= len(expert_representations): continue
            score = cka_score(gram_linear(expert_representations[i].float()), gram_linear(expert_representations[j].float()), unbiased=True)
            similarity_matrix[i, j] = similarity_matrix[j, i] = score
    return similarity_matrix

def compute_task_performance_similarity(block, device: torch.device, domain_labels=None, num_domains: int = None) -> np.ndarray:
    if 'X' not in block.cache_space or 'Z' not in block.cache_space or block.cache_space['X'] is None or block.cache_space['Z'] is None:
        return np.identity(get_num_experts(block))
    num_experts = get_num_experts(block)
    X_reshaped = block.cache_space['X'].view(-1, block.cache_space['X'].shape[-1])
    Z_true_reshaped = block.cache_space['Z'].view(-1, block.cache_space['Z'].shape[-1])
    num_total_tokens = X_reshaped.shape[0]
    if domain_labels is None:
        num_clusters_for_kmeans = num_domains if num_domains is not None and num_domains > 0 else max(3, num_experts // 3)
        token_domain_labels = create_domain_labels(num_total_tokens, num_clusters_for_kmeans, X_reshaped)
    else: token_domain_labels = domain_labels
    if len(token_domain_labels) != num_total_tokens: return np.identity(num_experts)
    domains = sorted(list(set(token_domain_labels)))
    expert_performances = np.zeros((num_experts, len(domains)))
    with torch.no_grad():
        for expert_idx in range(num_experts):
            if expert_idx >= len(block.model.experts): continue
            expert = block.model.experts[expert_idx]
            actual_device = get_expert_device(expert); expert.to(actual_device); model_dtype = next(expert.parameters()).dtype
            expert_input = X_reshaped.to(actual_device, dtype=model_dtype)
            z_true_device = Z_true_reshaped.to(actual_device, dtype=model_dtype)
            simulated_routing_weights = torch.ones(expert_input.shape[0], 1, device=actual_device, dtype=model_dtype)
            expert_out = expert(expert_input, simulated_routing_weights)
            for domain_idx, domain in enumerate(domains):
                mask = torch.from_numpy(token_domain_labels == domain).to(actual_device)
                if mask.any():
                    loss = F.mse_loss(expert_out[mask].float(), z_true_device[mask].float())
                    expert_performances[expert_idx, domain_idx] = loss.item()
    similarity_matrix = np.ones((num_experts, num_experts))
    for i in range(num_experts):
        for j in range(i + 1, num_experts):
            if np.std(expert_performances[i]) < 1e-9 or np.std(expert_performances[j]) < 1e-9:
                sim = 1.0 if np.allclose(expert_performances[i], expert_performances[j]) else 0.5
            else:
                try:
                    corr, _ = spearmanr(expert_performances[i], expert_performances[j]); sim = (corr + 1) / 2 if not np.isnan(corr) else 0.5
                except: sim = 0.5
            similarity_matrix[i, j] = similarity_matrix[j, i] = sim
    return similarity_matrix

def compute_routing_role_similarity(block, device, domain_labels=None, num_domains: int = None) -> np.ndarray:
    if 'alpha' not in block.cache_space or block.cache_space['alpha'] is None or block.cache_space['alpha'].numel() == 0:
        return np.identity(get_num_experts(block))
    num_experts = get_num_experts(block)
    all_logits = block.cache_space['alpha'].view(-1, block.cache_space['alpha'].shape[-1]).to(device, dtype=torch.float32)
    if all_logits.shape[1] != num_experts: return np.identity(num_experts)
    num_total_tokens = all_logits.shape[0]
    if domain_labels is None:
        num_clusters_for_kmeans = num_domains if num_domains is not None and num_domains > 0 else max(3, num_experts // 3)
        X_for_kmeans = block.cache_space['X'].view(-1, block.cache_space['X'].shape[-1]) if 'X' in block.cache_space else None
        token_domain_labels = create_domain_labels(num_total_tokens, num_clusters_for_kmeans, X_for_kmeans)
    else: token_domain_labels = domain_labels
    if len(token_domain_labels) != num_total_tokens:
        if len(token_domain_labels) > num_total_tokens: token_domain_labels = token_domain_labels[:num_total_tokens]
        else: token_domain_labels = np.pad(token_domain_labels, (0, num_total_tokens - len(token_domain_labels)), 'edge')
    domains = sorted(list(set(token_domain_labels))); dists = np.zeros((num_experts, len(domains)))
    all_probs = F.softmax(all_logits, dim=-1)
    for i, d in enumerate(domains):
        mask = torch.from_numpy(token_domain_labels == d).to(device)
        if mask.any(): dists[:, i] = all_probs[mask].sum(dim=0).cpu().numpy()
    dists /= (dists.sum(axis=1, keepdims=True) + 1e-9)
    sim_matrix = np.ones((num_experts, num_experts))
    def js_divergence(p, q): m = 0.5 * (p + q); return 0.5 * (np.sum(rel_entr(p, m)) + np.sum(rel_entr(q, m))) / np.log(2)
    for i in range(num_experts):
        for j in range(i + 1, num_experts): sim_matrix[i, j] = sim_matrix[j, i] = 1 - js_divergence(dists[i], dists[j])
    return sim_matrix

def compute_proxy_loss(block, device) -> dict:
    if 'alpha' not in block.cache_space or block.cache_space['alpha'] is None or block.cache_space['alpha'].numel() == 0: return {}
    all_logits = block.cache_space['alpha'].view(-1, block.cache_space['alpha'].shape[-1]).to(device, dtype=torch.float32)
    num_experts = get_num_experts(block)
    if all_logits.shape[1] != num_experts: return {}
    loss_scores = {}
    top_k = getattr(block.config, 'num_experts_per_tok', 2)
    orig_probs = F.softmax(all_logits, dim=-1)
    orig_top_k_probs, _ = torch.topk(orig_probs, min(top_k, num_experts), dim=-1)
    for i in range(num_experts):
        masked_logits = all_logits.clone(); masked_logits[:, i] = -float('inf')
        new_probs = F.softmax(masked_logits, dim=-1)
        new_top_k_probs, _ = torch.topk(new_probs, min(top_k, num_experts - 1 if num_experts > 1 else 1), dim=-1)
        if new_top_k_probs.shape[-1] < orig_top_k_probs.shape[-1]: new_top_k_probs = F.pad(new_top_k_probs, (0, orig_top_k_probs.shape[-1] - new_top_k_probs.shape[-1]))
        loss_scores[i] = torch.norm(orig_top_k_probs - new_top_k_probs, p='fro').item()
    return loss_scores

def compute_variability_scores(block, device) -> dict:
    if 'alpha' not in block.cache_space or block.cache_space['alpha'] is None or block.cache_space['alpha'].numel() == 0: return {}
    all_logits = block.cache_space['alpha'].view(-1, block.cache_space['alpha'].shape[-1]).to(device, dtype=torch.float32)
    num_experts = get_num_experts(block)
    if all_logits.shape[1] != num_experts: return {}
    var_scores = {}; all_probs = F.softmax(all_logits, dim=-1)
    avg_probs = torch.mean(all_probs, dim=0); epsilon = 1e-9
    for i in range(num_experts):
        p_i = all_probs[:, i]
        var_scores[i] = (p_i * torch.log2((p_i + epsilon) / (avg_probs[i] + epsilon))).sum().item()
    return var_scores

def calculate_importance_scores(block, device) -> dict:
    def normalize_scores(scores: dict) -> dict:
        if not scores: return {}
        vals = list(scores.values()); v_min, v_max = min(vals), max(vals)
        if v_max - v_min < 1e-9: return {k: 0.5 for k in scores}
        return {k: (v - v_min) / (v_max - v_min) for k, v in scores.items()}
    var_scores = normalize_scores(compute_variability_scores(block, device))
    return var_scores

def calculate_comprehensive_similarity(block, device, domain_labels=None, num_domains_for_analysis: int = None) -> np.ndarray:
    logger.info("  Computing task performance similarity...")
    sim = compute_task_performance_similarity(block, device, domain_labels, num_domains=num_domains_for_analysis)
    sim = (sim + sim.T) / 2
    np.fill_diagonal(sim, 1.0)
    return sim

def perform_hierarchical_clustering(similarity_matrix: np.ndarray, n_clusters: int) -> list:
    if n_clusters <= 0: return []
    num_items = similarity_matrix.shape[0]
    if n_clusters >= num_items: return [[i] for i in range(num_items)]
    
    try:
        dist_matrix = np.maximum(1 - similarity_matrix, 0)
        dist_matrix = (dist_matrix + dist_matrix.T) / 2
        np.fill_diagonal(dist_matrix, 0)
        
        condensed_dist = squareform(dist_matrix, checks=False)
        linkage_matrix = linkage(condensed_dist, method='ward')
        cluster_assignments = fcluster(linkage_matrix, n_clusters, criterion='maxclust')
        
        groups = defaultdict(list)
        for item_idx, cluster_id in enumerate(cluster_assignments):
            groups[cluster_id].append(item_idx)
            
        final_groups = list(groups.values())
        
        while len(final_groups) > n_clusters:
            final_groups.sort(key=len)
            smallest = final_groups.pop(0)
            second_smallest = final_groups.pop(0)
            final_groups.append(smallest + second_smallest)
        
        return final_groups
    except Exception as e:
        logger.error(f"Error in hierarchical clustering: {e}. Falling back to chunking.")
        chunk_size = max(1, num_items // n_clusters)
        return [list(range(i, min(i + chunk_size, num_items))) for i in range(0, num_items, chunk_size)][:n_clusters]

def select_experts_from_groups(groups: list, scores: dict) -> list:
    selected = []
    for g in groups:
        if not g: continue
        best_in_group = max(g, key=lambda i: scores.get(i, 0), default=g[0])
        selected.append(best_in_group)
    return sorted(selected)