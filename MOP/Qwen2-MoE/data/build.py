# data/build.py (Final Cleaned Version)
import os
import logging
import itertools
import random
import json
from tqdm import tqdm

import torch
import datasets
from datasets import load_dataset
import transformers
from transformers.testing_utils import CaptureLogger
from transformers import AutoTokenizer, default_data_collator, PreTrainedTokenizer

logger = logging.getLogger(__name__)

DATASETS = {
    'c4': lambda: load_dataset('json', data_files={'train': 'data/c4-train.00000-of-01024.json'}),
    'diverse': lambda: load_dataset('json', data_files={'train': 'data/diverse_calibration_set.json'}),
}

def build_calib_loader(dataset: str, tokenizer: PreTrainedTokenizer, max_block_size: int, n_blocks_for_stat: int, batch_size: int, num_workers: int, seed: int = 42):
    all_set = DATASETS[dataset]()

    block_size = min(tokenizer.model_max_length, max_block_size)
    if tokenizer.model_max_length > max_block_size:
        logger.info(f"Using block_size={block_size} instead of tokenizer.model_max_length={tokenizer.model_max_length}")

    if n_blocks_for_stat > 0:
        calib_set = all_set['train'].shuffle(seed=seed).select(
            range(min(n_blocks_for_stat * 16, len(all_set['train']))))
    else:
        logger.warning('n_blocks_for_stat <= 0, using the whole dataset.')
        calib_set = all_set['train'].shuffle(seed=seed)

    logger.info(f'Calibration dataset: {calib_set}')
    text_column_name = "text" if "text" in calib_set.features else list(calib_set.features)[0]

    tok_logger = transformers.utils.logging.get_logger("transformers.tokenization_utils_base")

    def tokenize_function(examples):
        with CaptureLogger(tok_logger) as cl:
            output = tokenizer(examples[text_column_name])
        if "Token indices sequence length is longer than the" in cl.out:
            tok_logger.warning("^^^^^^^^^^^^^^^^ Please ignore the warning above")
        return output

    tokenized_calib_set = calib_set.map(
        tokenize_function, batched=True, remove_columns=list(calib_set.features))

    def group_texts(examples):
        concatenated_examples = {k: list(itertools.chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        if total_length >= block_size:
            total_length = (total_length // block_size) * block_size
        result = {k: [t[i: i + block_size] for i in range(0, total_length, block_size)]
                  for k, t in concatenated_examples.items()}
        result["labels"] = result["input_ids"].copy()
        return result

    lm_calib_set = tokenized_calib_set.map(group_texts, batched=True)

    if n_blocks_for_stat > 0:
        assert len(lm_calib_set) > n_blocks_for_stat
        lm_calib_set = lm_calib_set.select(range(n_blocks_for_stat))

    return torch.utils.data.DataLoader(
        lm_calib_set, batch_size=batch_size, num_workers=num_workers,
        pin_memory=True, drop_last=False, shuffle=False, collate_fn=default_data_collator)