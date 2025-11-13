import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from tqdm import tqdm

logger = logging.getLogger(__name__)

def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    if tensor.dtype == torch.bfloat16:
        return tensor.float().cpu().numpy()
    return tensor.cpu().numpy()

def get_expert_device(expert_module: nn.Module) -> torch.device:
    try:
        return next(expert_module.parameters()).device
    except StopIteration:
        try:
            return next(expert_module.buffers()).device
        except StopIteration:
            logger.warning(f"Could not determine device for {type(expert_module).__name__}. Defaulting to CPU.")
            return torch.device("cpu")

def get_num_experts(block) -> int:
    if hasattr(block, 'model') and hasattr(block.model, 'experts'):
        return len(block.model.experts)
    if hasattr(block, 'config'):
        return getattr(block.config, 'num_experts', getattr(block.config, 'n_routed_experts', 64))
    return 64

def create_domain_labels(num_samples: int, num_domains: int, features: torch.Tensor = None, method: str = 'kmeans') -> np.ndarray:
    if num_samples == 0 or num_domains <= 1:
        return np.zeros(num_samples, dtype=int)
    if method == 'kmeans' and features is not None and features.numel() > 0:
        try:
            logger.info(f"  Performing KMeans clustering for {num_samples} samples into {num_domains} domains.")
            X_flat_for_kmeans = features.view(num_samples, -1).to(torch.float32).cpu().numpy()
            kmeans = KMeans(n_clusters=num_domains, random_state=42, n_init='auto')
            return kmeans.fit_predict(X_flat_for_kmeans)
        except Exception as e:
            logger.warning(f"KMeans failed: {e}. Falling back to random assignment.")
    labels = np.array([i % num_domains for i in range(num_samples)])
    np.random.shuffle(labels)
    return labels

def compute_task_performance_similarity(block, device: torch.device, domain_labels=None, num_clusters_for_domains=None) -> np.ndarray:
    if 'X' not in block.cache_space or 'Z' not in block.cache_space or block.cache_space['X'].numel() == 0:
        logger.warning("Cache for 'X' or 'Z' is missing or empty for performance similarity.")
        return np.identity(get_num_experts(block))
    num_experts = get_num_experts(block)
    num_blocks, seq_len, _ = block.cache_space['X'].shape
    num_total_tokens = num_blocks * seq_len
    
    if domain_labels is None:
        if num_clusters_for_domains is not None and num_clusters_for_domains > 1:
            num_domains_to_create = num_clusters_for_domains
        else:
            num_domains_to_create = max(3, num_experts // 3)
            if num_clusters_for_domains is None:
                logger.warning(f"num_clusters_for_domains not provided. Falling back to default domain creation: num_domains={num_domains_to_create}")
        
        block_domain_labels = create_domain_labels(num_blocks, num_domains_to_create, block.cache_space['X'])
        token_domain_labels = np.repeat(block_domain_labels, seq_len)
    elif len(domain_labels) == num_blocks:
        token_domain_labels = np.repeat(domain_labels, seq_len)
    else:
        token_domain_labels = domain_labels
        
    if len(token_domain_labels) != num_total_tokens:
        logger.error(f"Shape mismatch: final domain_labels length {len(token_domain_labels)}, expected {num_total_tokens}.")
        return np.identity(num_experts)

    domains = sorted(list(set(token_domain_labels)))
    expert_performances = np.zeros((num_experts, len(domains)))
    X_all_cpu = block.cache_space['X'].cpu()
    Z_true_cpu = block.cache_space['Z'].cpu()
    X_all_reshaped_cpu = X_all_cpu.view(-1, X_all_cpu.shape[-1])
    Z_true_reshaped_cpu = Z_true_cpu.view(-1, Z_true_cpu.shape[-1])
    with torch.no_grad():
        for expert_idx in range(num_experts):
            if expert_idx >= len(block.model.experts): continue
            expert = block.model.experts[expert_idx]
            actual_device = get_expert_device(expert)
            expert.to(actual_device)
            model_dtype = torch.bfloat16
            for submodule in expert.modules():
                if isinstance(submodule, nn.Linear) and hasattr(submodule, 'weight'):
                    model_dtype = submodule.weight.dtype
                    break
            expert_input = X_all_reshaped_cpu.to(actual_device, dtype=model_dtype)
            expert_out = expert(expert_input)
            Z_true_reshaped_device = Z_true_reshaped_cpu.to(actual_device)
            for domain_idx, domain in enumerate(domains):
                mask = torch.from_numpy(token_domain_labels == domain).to(actual_device)
                if mask.any():
                    loss = F.mse_loss(expert_out[mask].float(), Z_true_reshaped_device[mask].float())
                    expert_performances[expert_idx, domain_idx] = loss.item()
    similarity_matrix = np.ones((num_experts, num_experts))
    for i in range(num_experts):
        for j in range(i + 1, num_experts):
            if np.std(expert_performances[i]) < 1e-9 or np.std(expert_performances[j]) < 1e-9:
                sim = 1.0
            else:
                try:
                    corr, _ = spearmanr(expert_performances[i], expert_performances[j])
                    sim = (corr + 1) / 2 if not np.isnan(corr) else 0.5
                except:
                    sim = 0.5
            similarity_matrix[i, j] = similarity_matrix[j, i] = sim
    return similarity_matrix

def compute_variability_scores(block, device) -> dict:
    if 'alpha' not in block.cache_space or not block.cache_space['alpha'].numel(): return {}
    all_logits = block.cache_space['alpha'].to(device, dtype=torch.float32)
    num_experts = get_num_experts(block)
    var_scores = {}
    if all_logits.shape[1] != num_experts: return {}
    all_probs = F.softmax(all_logits, dim=-1)
    avg_probs = torch.mean(all_probs, dim=0)
    epsilon = 1e-9
    for i in range(num_experts):
        p_i = all_probs[:, i]
        var_scores[i] = (p_i * torch.log2((p_i + epsilon) / (avg_probs[i] + epsilon))).sum().item()
    return var_scores

def calculate_importance_scores(block, device) -> dict:
    def normalize_scores(scores: dict) -> dict:
        if not scores: return {}
        vals = list(scores.values())
        v_min, v_max = min(vals), max(vals)
        if v_max - v_min < 1e-9: return {k: 0.5 for k in scores}
        return {k: (v - v_min) / (v_max - v_min) for k, v in scores.items()}
    
    var_scores = normalize_scores(compute_variability_scores(block, device))
    return var_scores

def calculate_comprehensive_similarity(block, device, domain_labels=None, num_clusters_for_domains=None) -> np.ndarray:
    logger.info("  Computing task performance similarity...")
    perf_sim = compute_task_performance_similarity(block, device, domain_labels, num_clusters_for_domains=num_clusters_for_domains)
    sim = perf_sim
    sim = (sim + sim.T) / 2
    np.fill_diagonal(sim, 1.0)
    return sim

def perform_hierarchical_clustering(similarity_matrix: np.ndarray, n_clusters: int) -> list:
    if n_clusters <= 0: return []
    if n_clusters >= similarity_matrix.shape[0]: return [[i] for i in range(similarity_matrix.shape[0])]
    try:
        dist = np.maximum(1 - similarity_matrix, 0)
        condensed = squareform(dist)
        linkage_matrix = linkage(condensed, method='ward')
        clusters = fcluster(linkage_matrix, n_clusters, criterion='maxclust')
        groups = {i: [] for i in range(1, n_clusters + 1)}
        for expert_idx, cluster_id in enumerate(clusters):
            groups[cluster_id].append(expert_idx)
        return list(groups.values())
    except Exception as e:
        logger.error(f"Error in hierarchical clustering: {e}. Falling back to chunking.")
        n_exp = similarity_matrix.shape[0]
        size = max(1, n_exp // n_clusters)
        return [list(range(i, min(i + size, n_exp))) for i in range(0, n_exp, size)][:n_clusters]

def select_experts_from_groups(groups: list, scores: dict) -> list:
    selected = []
    for g in groups:
        if not g: continue
        best_in_group = max(g, key=lambda i: scores.get(i, 0), default=g[0])
        selected.append(best_in_group)
    return sorted(selected)