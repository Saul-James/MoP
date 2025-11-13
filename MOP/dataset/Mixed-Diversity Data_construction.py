import os
import json
import random
from tqdm import tqdm
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoConfig
import math

# --- Configuration ---
SEED = 42
TOKENIZER_NAME = "mistralai/Mistral-7B-v0.1"

# --- File Paths ---
C4_SHARD_PATH = "c4-train.00000-of-01024.json"
MATH_DATA_PATH = "math_pretrain_style.json"
OUTPUT_FILE = "diverse_calibration_set.json"

# Dataset Configurations:
DATASET_CONFIGS = [
    {
        "id": "c4_en",
        "hub_name": "allenai/c4", "config": "en", "split": "train",
        "text_fn": lambda x: x['text'],
        "percentage": 0.05,
        "streaming": True,
        "is_local": False
    },
    {
        "id": "wikipedia_en",
        "hub_name": "wikipedia", "config": "20220301.en", "split": "train",
        "text_fn": lambda x: x['text'],
        "percentage": 0.10,
        "streaming": True,
        "is_local": False
    },
    {
        "id": "the_stack_python",
        "hub_name": "bigcode/the-stack-dedup", "config": "data/python", "split": "train",
        "text_fn": lambda x: x['content'],
        "percentage": 0.30,
        "streaming": True,
        "is_local": False
    },
    {
        "id": "squad", # Question Answering
        "hub_name": "squad", "config": None, "split": "train",
        "text_fn": lambda x: f"Question: {x['question']}\nContext: {x['context']}\nAnswer: {x['answers']['text'][0] if x['answers']['text'] else ''}",
        "percentage": 0.15,
        "streaming": False,
        "is_local": False
    },
    {
        "id": "local_math",
        "file_path": LOCAL_MATH_DATA_PATH,
        "text_fn": lambda x: x['text'],
        "percentage": 0.25,
        "is_local": True
    },
    {
        "id": "alpaca", # Instruction-tuning dataset
        "hub_name": "tatsu-lab/alpaca", "config": None, "split": "train",
        "text_fn": lambda x: (x['instruction'] + ("\n" + x['input'] if x['input'] else "") + "\n" + x['output']).strip(),
        "percentage": 0.15,
        "streaming": False,
        "is_local": False
    }
]

# --- Ensure Percentages Sum Correctly ---
active_configs = [dc for dc in DATASET_CONFIGS if dc['percentage'] > 0]
total_percentage = sum(dc['percentage'] for dc in active_configs)
if not math.isclose(total_percentage, 1.0):
    print(f"Warning: Percentages sum to {total_percentage} (based on configs with >0%), not 1.0.")
    if abs(total_percentage - 1.0) > 1e-3:
        print("Normalizing percentages...")
        for dc in active_configs:
            dc['percentage'] /= total_percentage
    else:
        print("Difference is small, continuing.")
DATASET_CONFIGS = active_configs

# --- Helper Functions ---
def get_token_count_from_json_file(filepath, tokenizer):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Reference C4 shard not found at {filepath}. Please ensure it is downloaded.")
    print(f"Calculating token count for reference file: {filepath}...")
    total_tokens = 0
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except json.JSONDecodeError:
        print(f"Could not parse {filepath} as a single JSON object. Trying JSONL format.")
        data = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"Skipping malformed line in {filepath}: {line.strip()}")
                    continue
    if not data or not isinstance(data, list) or not (isinstance(data[0], dict) and 'text' in data[0]):
        raise ValueError(f"Could not correctly parse {filepath} or its format is not as expected.")
    for item in tqdm(data, desc="Tokenizing C4 shard"):
        total_tokens += len(tokenizer.encode(item['text']))
    print(f"Target total tokens (from {filepath}): {total_tokens}")
    return total_tokens

def sample_texts_for_token_budget(
    dataset_config: dict,
    tokenizer,
    target_tokens: int,
    buffer_size: int = 10000
):
    dataset_id = dataset_config['id']
    text_fn = dataset_config['text_fn']
    is_local = dataset_config.get('is_local', False)
    hf_auth_token = dataset_config.get("hf_auth_token")

    print(f"\nProcessing dataset: {dataset_id}, targeting ~{target_tokens} tokens.")

    if is_local:
        file_path = dataset_config['file_path']
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Local dataset file {file_path} not found.")
        print(f"Loading from local file: {file_path}")
        try:
            ds = load_dataset('json', data_files={'train': file_path}, split='train')
        except Exception as e:
            print(f"Failed to load local file {file_path} using datasets.load_dataset: {e}")
            print("Will attempt to load JSON file manually.")
            raw_data = []
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    raw_data = json.load(f)
            except json.JSONDecodeError:
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            raw_data.append(json.loads(line))
            if not raw_data:
                raise ValueError(f"Local file {file_path} is empty or could not be parsed.")
            ds = Dataset.from_list(raw_data)
        ds = ds.shuffle(seed=SEED)
        streaming = False
        ds_iterator = iter(ds)
        total_samples_in_ds = len(ds)
    else: # Load from Hugging Face Hub
        hub_name = dataset_config['hub_name']
        config_name = dataset_config.get('config')
        split = dataset_config['split']
        streaming = dataset_config.get('streaming', False)

        dataset_args = {"path": hub_name, "split": split, "streaming": streaming}
        if config_name:
            dataset_args["name"] = config_name
        if hub_name == "bigcode/the-stack-dedup" and config_name and config_name.startswith("data/"):
            dataset_args.pop("name", None)
            dataset_args["data_dir"] = config_name
            print(f"Using data_dir for the-stack-dedup: {config_name}")

        try:
            # Explicitly use token and trust_remote_code=True when loading the dataset
            ds = load_dataset(**dataset_args, token=hf_auth_token, trust_remote_code=True) # <--- Modified here
        except Exception as e:
            print(f"Error loading dataset {hub_name} (used explicit token '{hf_auth_token}' and trust_remote_code=True): {e}")
            raise

        if not streaming:
            ds = ds.shuffle(seed=SEED)
            total_samples_in_ds = len(ds)
            ds_iterator = iter(ds)
        else:
            ds = ds.shuffle(seed=SEED, buffer_size=buffer_size)
            estimated_samples_needed = target_tokens / 500
            initial_fetch_count = min(int(estimated_samples_needed * 2), 50000)
            total_samples_in_ds = initial_fetch_count
            print(f"Streaming mode: Will iterate over an initial fetch of ~{initial_fetch_count} samples.")
            ds_iterator = iter(ds)

    sampled_texts = []
    current_tokens = 0
    processed_samples = 0
    for sample in tqdm(ds_iterator, desc=f"Sampling {dataset_id}", total=total_samples_in_ds):
        if current_tokens >= target_tokens:
            print(f"{dataset_id} has reached target token count of {target_tokens}.")
            break
        try:
            text = text_fn(sample)
            if not text or not isinstance(text, str):
                continue
        except (KeyError, TypeError, IndexError) as e:
            print(f"Skipping sample due to text_fn error ({dataset_id}): {e} | Sample: {str(sample)[:200]}")
            continue
        sampled_texts.append({"text": text})
        current_tokens += len(tokenizer.encode(text))
        processed_samples += 1
        if streaming and processed_samples >= total_samples_in_ds * 1.5 and current_tokens < target_tokens :
             if processed_samples >= 100000 and current_tokens < target_tokens / 2 :
                print(f"Warning: Processed {processed_samples} samples for {dataset_id} but only got {current_tokens} tokens. Aborting early.")
                break
    if processed_samples == total_samples_in_ds and current_tokens < target_tokens and not streaming:
        print(f"Warning: All {total_samples_in_ds} samples for {dataset_id} were processed, but collected tokens ({current_tokens}) are less than the target ({target_tokens}).")
    print(f"Collected {len(sampled_texts)} samples with {current_tokens} tokens for {dataset_id}.")
    return sampled_texts, current_tokens

# --- Main Script ---
def main():
    random.seed(SEED)

    hf_token = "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"  # <--- VERY IMPORTANT: Replace with your actual TOKEN!

    if hf_token == "hf_YOUR_ACTUAL_HUGGINGFACE_TOKEN" or not hf_token.startswith("hf_"):
        print("Error: Please set your Hugging Face token correctly in the script (hf_token variable).")
        print("The token should start with 'hf_'.")
        print("You can get one from https://huggingface.co/settings/tokens.")
        return

    print(f"Using tokenizer: {TOKENIZER_NAME}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            TOKENIZER_NAME,
            token=hf_token,
            trust_remote_code=True
        )
    except Exception as e:
        print(f"Error loading tokenizer '{TOKENIZER_NAME}' (used explicit token '{hf_token}'): {e}")
        print("Please confirm:")
        print("1. That the token is correct and valid.")
        print(f"2. That your account has access to {TOKENIZER_NAME} (have you accepted the terms on the model page).")
        print("3. That your internet connection is working.")
        return

    if not os.path.exists(C4_SHARD_PATH):
        print(f"Error: Reference C4 shard file '{C4_SHARD_PATH}' not found.")
        return
    if any(cfg['id'] == 'local_math' for cfg in DATASET_CONFIGS) and not os.path.exists(LOCAL_MATH_DATA_PATH):
        print(f"Error: Local math dataset file '{LOCAL_MATH_DATA_PATH}' not found.")
        return

    TARGET_TOTAL_TOKENS = get_token_count_from_json_file(C4_SHARD_PATH, tokenizer)
    all_collected_texts = []
    actual_total_tokens = 0

    for config_item in DATASET_CONFIGS:
        if config_item['percentage'] == 0:
            print(f"Skipping dataset {config_item['id']} as its percentage is 0.")
            continue
        target_tokens_for_this_dataset = int(TARGET_TOTAL_TOKENS * config_item['percentage'])
        if target_tokens_for_this_dataset == 0 and TARGET_TOTAL_TOKENS > 0:
            print(f"Warning: Target tokens for {config_item['id']} is 0. Skipping this dataset.")
            continue

        if not config_item.get('is_local', False):
            config_item['hf_auth_token'] = hf_token

        texts, tokens_collected = sample_texts_for_token_budget(
            dataset_config=config_item,
            tokenizer=tokenizer,
            target_tokens=target_tokens_for_this_dataset
        )
        all_collected_texts.extend(texts)
        actual_total_tokens += tokens_collected

    print(f"\nTarget total tokens: {TARGET_TOTAL_TOKENS}")
    print(f"Actual total tokens collected: {actual_total_tokens}")
    print(f"Total samples collected: {len(all_collected_texts)}")
    print("Shuffling the combined dataset...")
    random.shuffle(all_collected_texts)
    print(f"Saving the combined dataset to {OUTPUT_FILE}...")
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_collected_texts, f, indent=None)
    print(f"Successfully created the diverse calibration set at {OUTPUT_FILE}.")

if __name__ == "__main__":
    main()