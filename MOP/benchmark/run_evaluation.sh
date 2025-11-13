#!/bin/bash

DATA_DIR="data"
NUM_GPUS=4
OUTPUT_BASE_DIR="evaluation_results"
PYTHON_EVAL_SCRIPT="evaluate_models_groups.py"
CONFIG_FILE="evaluation_config.yaml"
EVALUATION_TIMEOUT=36000

MODELS=(
   
)

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="${OUTPUT_BASE_DIR}/${TIMESTAMP}"
mkdir -p ${OUTPUT_DIR}/{logs,results,summaries}
LOG_FILE="${OUTPUT_DIR}/evaluation_log.txt"
ERROR_LOG="${OUTPUT_DIR}/error_log.txt"

log_message() {
    local level=$1; local message=$2; local timestamp=$(date '+%Y-%m-%d %H:%M:%S');
    case $level in
        "INFO")    echo "[${timestamp}][INFO] ${message}" | tee -a ${LOG_FILE} ;;
        "SUCCESS") echo "[${timestamp}][SUCCESS] ✅ ${message}" | tee -a ${LOG_FILE} ;;
        "ERROR")   echo "[${timestamp}][ERROR] ❌ ${message}" | tee -a ${LOG_FILE}; echo "[${timestamp}][ERROR] ❌ ${message}" >> ${ERROR_LOG} ;;
    esac
}

cleanup_resources() {
    log_message "INFO" "Performing resource cleanup..."
    pkill -9 -f "${PYTHON_EVAL_SCRIPT}" &>/dev/null
    pkill -9 -f "vllm.entrypoints" &>/dev/null
    python3 -c "import torch, gc; torch.cuda.empty_cache(); gc.collect()" &>/dev/null
}

evaluate_model() {
    local model_path=$1
    local model_name=$(basename "${model_path}")
    log_message "INFO" "=================================================="
    log_message "INFO" "Starting evaluation for: ${model_name}"
    
    local model_output_dir="${OUTPUT_DIR}/results/${model_name}"
    mkdir -p "${model_output_dir}"
    local model_log="${OUTPUT_DIR}/logs/${model_name}_eval.log"

    export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $(($NUM_GPUS-1)))
    export TOKENIZERS_PARALLELISM=false
    export OMP_NUM_THREADS=1

    timeout ${EVALUATION_TIMEOUT} python3 ${PYTHON_EVAL_SCRIPT} \
        --model "${model_path}" \
        --data-dir "${DATA_DIR}" \
        --num-gpus ${NUM_GPUS} \
        --output-dir "${model_output_dir}" \
        --config "${CONFIG_FILE}" > "${model_log}" 2>&1
    
    local exit_code=$?
    
    if [ $exit_code -eq 0 ]; then
        if [ -f "${model_output_dir}/model_summary.json" ]; then
            log_message "SUCCESS" "Model ${model_name} evaluation completed."
            cp "${model_output_dir}/model_summary.json" "${OUTPUT_DIR}/summaries/${model_name}.json"
            return 0
        else
            log_message "ERROR" "Model ${model_name} evaluation completed but no summary file found."
            return 1
        fi
    else
        log_message "ERROR" "Model ${model_name} evaluation failed with exit code $exit_code. Check log: ${model_log}"
        return 1
    fi
}

generate_final_report() {
    log_message "INFO" "Generating final summary tables from all completed models..."
    
    python3 - "${CONFIG_FILE}" "${OUTPUT_DIR}" <<'EOF'
import json
import sys
import numpy as np
import yaml
from pathlib import Path

config_file = sys.argv[1]
output_dir = Path(sys.argv[2])
summary_dir = output_dir / "summaries"

try:
    with open(config_file, "r") as f:
        config = yaml.safe_load(f)
except Exception as e:
    print(f"Error loading config: {e}", file=sys.stderr)
    sys.exit(1)

all_results = []
if summary_dir.exists():
    for json_file in summary_dir.glob("*.json"):
        try:
            with open(json_file, "r") as f:
                content = f.read().strip()
                if content:
                    data = json.loads(content)
                    all_results.append(data)
        except Exception as e:
            print(f"Error loading {json_file}: {e}", file=sys.stderr)

if not all_results:
    print("No valid model results found to generate a report.")
    sys.exit(0)

all_results = sorted(all_results, key=lambda x: x.get("model_name", ""))

json_groups = [
    {
        "name": "group1_full_benchmark",
        "datasets": ["arc_challenge", "arc_easy", "boolq", "hellaswag", "mmlu_all_subjects", "openbookqa", "winogrande"]
    },
    {
        "name": "group2_no_mmlu",
        "datasets": ["arc_challenge", "arc_easy", "boolq", "hellaswag", "openbookqa", "winogrande"]
    },
    {
        "name": "group3_code_generation",
        "datasets": ["humaneval", "mbpp"]
    },
    {
        "name": "group4_math_reasoning",
        "datasets": ["gsm8k", "math"]
    }
]

for group in json_groups:
    group_results = {}
    
    for res in all_results:
        model_name = res["model_name"]
        model_scores = {}
        
        scores = []
        for ds in group['datasets']:
            if ds in res.get("results", {}):
                accuracy = res["results"][ds]["accuracy"]
                model_scores[ds] = accuracy
                scores.append(accuracy)
        
        if scores:
            model_scores["average"] = np.mean(scores)
        else:
            model_scores["average"] = None
            
        group_results[model_name] = model_scores
    
    json_file_path = output_dir / f"{group['name']}.json"
    with open(json_file_path, "w") as f:
        json.dump(group_results, f, indent=2)
    
    print(f"Generated: {json_file_path}")

print(f"\n✅ Successfully generated 4 JSON files in: {output_dir}")

print("\n" + "="*80)
print("SUMMARY TABLES")
print("="*80)

display_groups = [
    {
        "name": "Group 1: Full Benchmark (7 tasks)",
        "datasets": ["arc_challenge", "arc_easy", "boolq", "hellaswag", "mmlu_all_subjects", "openbookqa", "winogrande"],
        "display_names": {
            "arc_challenge": "ARC-c",
            "arc_easy": "ARC-e", 
            "boolq": "BoolQ",
            "hellaswag": "HellaSwag",
            "mmlu_all_subjects": "MMLU",
            "openbookqa": "OBQA",
            "winogrande": "WinoGrande"
        }
    },
    {
        "name": "Group 2: No-MMLU Benchmark (6 tasks)",
        "datasets": ["arc_challenge", "arc_easy", "boolq", "hellaswag", "openbookqa", "winogrande"],
        "display_names": {
            "arc_challenge": "ARC-c",
            "arc_easy": "ARC-e",
            "boolq": "BoolQ", 
            "hellaswag": "HellaSwag",
            "openbookqa": "OBQA",
            "winogrande": "WinoGrande"
        }
    },
    {
        "name": "Group 3: Code Generation",
        "datasets": ["humaneval", "mbpp"],
        "display_names": {
            "humaneval": "HumanEval",
            "mbpp": "MBPP"
        }
    },
    {
        "name": "Group 4: Math Reasoning", 
        "datasets": ["gsm8k", "math"],
        "display_names": {
            "gsm8k": "GSM8K",
            "math": "MATH"
        }
    }
]

for group in display_groups:
    print(f"\n{'='*120}")
    print(f"{group['name']}")
    print(f"{'='*120}")
    
    header = f"| {'Model':<40} |"
    for ds in group['datasets']:
        display_name = group['display_names'].get(ds, ds)
        header += f" {display_name:<12} |"
    header += " Average      |"
    
    separator = "|-" + "-"*40 + "-|"
    for _ in group['datasets']:
        separator += "-"*14 + "|"
    separator += "-"*14 + "|"
    
    print(header)
    print(separator)
    
    for res in all_results:
        model_name = res["model_name"]
        row = f"| {model_name:<40} |"
        
        scores = []
        for ds in group['datasets']:
            if ds in res.get("results", {}):
                score = res["results"][ds]["accuracy"]
                scores.append(score)
                row += f" {score:>11.2f}% |"
            else:
                row += f" {'N/A':>12} |"
        
        if scores:
            avg = np.mean(scores)
            row += f" {avg:>11.2f}% |"
        else:
            row += f" {'N/A':>12} |"
            
        print(row)
    
    print(separator)
EOF
}

main() {
    log_message "INFO" "Starting LM-Eval Aligned Production Evaluation System"
    if [ ${#MODELS[@]} -eq 0 ]; then 
        log_message "ERROR" "MODELS array is empty. Please add model paths to the script."
        exit 1
    fi

    successful_models=0
    for model_path in "${MODELS[@]}"; do
        cleanup_resources
        if evaluate_model "${model_path}"; then
            ((successful_models++))
        fi
    done
    
    if [ "$successful_models" -gt 0 ]; then
        generate_final_report | tee -a ${LOG_FILE}
        log_message "INFO" "Generated 4 JSON summary files:"
        log_message "INFO" "  - ${OUTPUT_DIR}/group1_full_benchmark.json"
        log_message "INFO" "  - ${OUTPUT_DIR}/group2_no_mmlu.json"
        log_message "INFO" "  - ${OUTPUT_DIR}/group3_code_generation.json"
        log_message "INFO" "  - ${OUTPUT_DIR}/group4_math_reasoning.json"
    else
        log_message "WARNING" "No models were successfully evaluated. Skipping final report."
    fi
    
    log_message "INFO" "======================= EVALUATION COMPLETE ======================="
    log_message "INFO" "Results saved to: ${OUTPUT_DIR}"
}

trap 'log_message "ERROR" "Script interrupted!"; cleanup_resources; exit 1' INT TERM
main "$@"