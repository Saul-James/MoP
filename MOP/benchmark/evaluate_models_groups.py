#!/usr/bin/env python3

import os
import json
import argparse
import logging
import yaml
import time
import sys
import gc
import re
import sympy
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np
from tqdm import tqdm
import torch
from datasets import load_from_disk
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

def setup_logger() -> logging.Logger:
    logger = logging.getLogger("ModelEvaluator")
    logger.setLevel(logging.INFO)
    if logger.hasHandlers(): logger.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', '%H:%M:%S'))
    logger.addHandler(handler)
    return logger

class LocalCodeExecutor:
    def __init__(self, config: Dict, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.enabled = config.get('enabled', False)
        self.timeout = config.get('timeout_seconds', 10)
        self.python_exec = config.get('python_executable', 'python3')

    def execute(self, code: str, test_cases: List[str]) -> bool:
        if not self.enabled or not code or 'def ' not in code:
            return False

        full_script = f"{code}\n\n# --- Unit Tests ---\n"
        if len(test_cases) == 1 and '\n' in test_cases[0]:
            full_script += test_cases[0]
        else:
            full_script += "\n".join(test_cases)
        
        try:
            with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
                f.write(full_script)
                script_path = f.name
            
            result = subprocess.run(
                [self.python_exec, script_path],
                capture_output=True, text=True, timeout=self.timeout
            )
            
            if result.returncode != 0:
                self.logger.debug(f"Code exec failed. Stderr:\n{result.stderr}")
            return result.returncode == 0
            
        except subprocess.TimeoutExpired:
            self.logger.debug("Code execution timed out.")
            return False
        except Exception as e:
            self.logger.error(f"Unexpected error in code executor: {e}")
            return False
        finally:
            if 'script_path' in locals(): os.unlink(script_path)

class LmEvalAlignedEvaluator:
    def __init__(self, args):
        self.args = args
        self.logger = setup_logger()
        self.config = yaml.safe_load(Path(args.config).read_text())
        self.model_name = Path(args.model).name
        self.code_executor = LocalCodeExecutor(self.config['code_execution'], self.logger)
        
        self.logger.info(f"Loading model: {self.model_name}")
        self.llm = LLM(model=self.args.model, tensor_parallel_size=self.args.num_gpus, **self.config['model_config'])
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.args.model, trust_remote_code=True)
        except Exception:
            self.tokenizer = None
            self.logger.warning("Could not load tokenizer. Using generic chat template.")
        
        self.is_instruct = any(k in self.model_name.lower() for k in ["instruct", "chat"])
        self.logger.info(f"Model loaded. Instruction-tuned: {self.is_instruct}")

    def _apply_chat_template(self, prompt: str) -> str:
        if not self.is_instruct: return prompt
        if self.tokenizer and hasattr(self.tokenizer, 'apply_chat_template'):
            try:
                messages = [{"role": "user", "content": prompt}]
                return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception: pass
        return f"[INST] {prompt} [/INST]"

    def _format_prompt(self, item: Dict, dataset_name: str) -> Optional[str]:
        try:
            if dataset_name == "gsm8k": 
                return f"Question: {item['question'].strip()}\nLet's think step by step."
                
            elif dataset_name == "math": 
                return f"Problem: {item['problem'].strip()}\nSolution:"
                
            elif dataset_name == "humaneval": 
                return item['prompt'].rstrip()
                
            elif dataset_name == "mbpp":
                text = item.get('text', item.get('prompt', ''))
                test_list = item.get('test_list', [])
                
                func_name = None
                param_hints = []
                if test_list:
                    match = re.search(r'assert\s+(\w+)\s*\(([^)]*)\)', test_list[0])
                    if match:
                        func_name = match.group(1)
                        params_str = match.group(2)
                        if params_str:
                            params = [p.strip() for p in params_str.split(',')]
                            for param in params:
                                if param.startswith('[') or param.startswith('('):
                                    param_hints.append("list")
                                elif param.startswith('"') or param.startswith("'"):
                                    param_hints.append("str")
                                elif param.isdigit() or (param.startswith('-') and param[1:].isdigit()):
                                    param_hints.append("int")
                                else:
                                    param_hints.append("any")
                
                prompt = f"You are an expert Python programmer. Write a clean, efficient Python function to solve the following problem.\n\n"
                prompt += f"Problem: {text}\n\n"
                prompt += "Requirements:\n"
                prompt += "- Write only the function definition\n"
                prompt += "- Follow Python best practices\n"
                prompt += "- Handle edge cases appropriately\n"
                prompt += "- Ensure the function works correctly for all test cases\n\n"
                
                if func_name:
                    prompt += f"def {func_name}("
                    if param_hints:
                        if len(param_hints) == 1:
                            prompt += "x"
                        elif len(param_hints) == 2:
                            prompt += "x, y"  
                        elif len(param_hints) == 3:
                            prompt += "x, y, z"
                        else:
                            prompt += ", ".join([f"arg{i}" for i in range(len(param_hints))])
                else:
                    prompt += "def solve("
                
                prompt += "):"
                    
                return prompt
                
            elif dataset_name in ["arc_challenge", "arc_easy"]:
                prompt = f"Question: {item['question']}\n\n"
                
                choices = item.get('choices', {})
                if isinstance(choices, dict):
                    if 'text' in choices and 'label' in choices:
                        for i, choice in enumerate(choices['text']):
                            label = choices['label'][i] if i < len(choices['label']) else chr(65+i)
                            prompt += f"{label}. {choice}\n"
                    elif 'choices' in choices:
                        for i, choice in enumerate(choices['choices']):
                            prompt += f"{chr(65+i)}. {choice}\n"
                elif isinstance(choices, list):
                    for i, choice in enumerate(choices):
                        prompt += f"{chr(65+i)}. {choice}\n"
                
                prompt += "\nAnswer:"
                return prompt
                
            elif dataset_name == "openbookqa":
                q = item.get('question', item.get('question_stem', ''))
                choices_data = item.get('choices')
                choices_list = choices_data if isinstance(choices_data, list) else choices_data.get('text', [])
                choices_str = "\n".join([f"({chr(65+i)}) {c}" for i, c in enumerate(choices_list)])
                return f"Question: {q}\n{choices_str}\nThe correct answer is ("
                
            elif dataset_name == "mmlu_all_subjects":
                q = item.get('question', '')
                choices = item.get('choices', [])
                choices_str = "\n".join([f"({chr(65+i)}) {c}" for i, c in enumerate(choices)])
                return f"Question: {q}\n{choices_str}\nThe correct answer is ("
                
            elif dataset_name == 'boolq':
                return f"Passage: {item['passage']}\nQuestion: {item['question']}\nAnswer (True/False):"
                
            elif dataset_name == "hellaswag":
                ctx = item.get('ctx', '')
                endings = item.get('endings', [])
                if not endings:
                    return None
                prompt = f"Context: {ctx}\n\nWhich ending makes the most sense?\n"
                for i, ending in enumerate(endings):
                    prompt += f"({chr(65+i)}) {ending}\n"
                prompt += "\nThe answer is ("
                return prompt
                
            elif dataset_name == "winogrande":
                sentence = item.get('sentence', '')
                option1 = item.get('option1', '')
                option2 = item.get('option2', '')
                if not all([sentence, option1, option2]):
                    return None
                prompt = f"Sentence: {sentence}\n"
                prompt += f"Option 1: {option1}\n"
                prompt += f"Option 2: {option2}\n"
                prompt += "Which option best fills the blank in the sentence? Answer '1' or '2':"
                return prompt
                
        except Exception as e:
            self.logger.warning(f"Error formatting {dataset_name}: {e}. Keys: {list(item.keys())}")
        return None

    def _extract_prediction(self, response: str, dataset_name: str) -> Any:
        if dataset_name in ["gsm8k", "math"]:
            boxed_match = re.search(r'\\boxed\{(.+?)\}', response)
            if boxed_match: 
                return boxed_match.group(1).strip()
            
            patterns = [
                r'answer is:?\s*\$?([0-9,.-]+)',
                r'Therefore,?\s*\$?([0-9,.-]+)',
                r'=\s*\$?([0-9,.-]+)(?:\.|$)'
            ]
            for pattern in patterns:
                matches = re.findall(pattern, response, re.IGNORECASE)
                if matches:
                    return matches[-1]
                    
            numbers = re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?', response)
            return numbers[-1] if numbers else None

        elif dataset_name in ["humaneval", "mbpp"]:
            code_block = re.search(r'```(?:python)?\n(.*?)```', response, re.DOTALL)
            if code_block:
                return code_block.group(1).strip()
            
            lines = response.split('\n')
            func_start = -1
            for i, line in enumerate(lines):
                if line.strip().startswith('def ') and '(' in line:
                    func_start = i
                    break
                    
            if func_start >= 0:
                func_lines = [lines[func_start]]
                indent = len(lines[func_start]) - len(lines[func_start].lstrip())
                
                for i in range(func_start + 1, len(lines)):
                    line = lines[i]
                    if line.strip() == '':
                        func_lines.append(line)
                    elif len(line) - len(line.lstrip()) > indent:
                        func_lines.append(line)
                    else:
                        break
                        
                if len(func_lines) > 1:
                    return '\n'.join(func_lines)
                    
            return response.strip()

        elif dataset_name in ["arc_challenge", "arc_easy"]:
            response = response.strip()
            patterns = [
                r'^([ABCD])[.)]\s*',
                r'[Aa]nswer[:\s]*([ABCD])',
                r'[Cc]hoice\s*([ABCD])',
                r'\b([ABCD])\b',
            ]
            
            for pattern in patterns:
                match = re.search(pattern, response.upper())
                if match:
                    return match.group(1)
            
            for char in ['A', 'B', 'C', 'D']:
                if char in response.upper()[:10]:
                    return char
            return None
            
        elif dataset_name in ["openbookqa", "mmlu_all_subjects"]:
            match = re.search(r'\(?([A-D])\)?', response)
            return match.group(1).upper() if match else None
            
        elif dataset_name == "boolq":
            response_lower = response.lower()
            if 'true' in response_lower:
                return True
            elif 'false' in response_lower:
                return False
            return None
            
        elif dataset_name == "hellaswag":
            match = re.search(r'\(?([A-D])\)?', response)
            return match.group(1).upper() if match else None
            
        elif dataset_name == "winogrande":
            match = re.search(r'\b([12])\b', response[:30])
            if match:
                return match.group(1)
            return None
            
        return response.strip()

    def _get_ground_truth(self, item: Dict, dataset_name: str) -> Any:
        try:
            if dataset_name == "gsm8k": 
                answer = item['answer'].split("####")[-1].strip()
                return answer.replace(',', '').replace('$', '')
                
            elif dataset_name == "math": 
                match = re.search(r'\\boxed\{(.+?)\}', item['solution'])
                if match:
                    return match.group(1).strip().replace(',', '').replace('$', '')
                return None
                
            elif dataset_name == "humaneval": 
                return [item['test']]
                
            elif dataset_name == "mbpp": 
                return item['test_list']
                
            elif dataset_name in ["arc_challenge", "arc_easy"]: 
                return item.get('answerKey', item.get('answer_key', None))
                
            elif dataset_name == "openbookqa": 
                return item['answerKey']
                
            elif dataset_name == "mmlu_all_subjects": 
                return chr(65 + item['answer'])
                
            elif dataset_name == 'boolq': 
                answer = item.get('answer', item.get('label'))
                if isinstance(answer, bool):
                    return answer
                elif isinstance(answer, int):
                    return bool(answer)
                return None
                
            elif dataset_name == "hellaswag":
                label = item.get('label', -1)
                if isinstance(label, str) and label.isdigit():
                    label = int(label)
                if 0 <= label <= 3:
                    return chr(65 + label)
                return None
                
            elif dataset_name == "winogrande":
                answer = item.get('answer', item.get('label', None))
                if answer is not None:
                    return str(answer)
                return None
                
        except Exception as e:
            self.logger.warning(f"Error getting ground truth for {dataset_name}: {e}")
        return None

    def _normalize_math_answer(self, answer: str) -> str:
        answer = str(answer).replace(',', '').replace('$', '').strip()
        try:
            result = sympy.sympify(answer)
            if result.is_number:
                if result.is_integer:
                    return str(int(result))
                else:
                    return str(float(result))
        except:
            pass
        return answer

    def _compare_answers(self, pred: Any, truth: Any, dataset_name: str) -> bool:
        if pred is None or truth is None: 
            return False
        
        if dataset_name in ["gsm8k", "math"]:
            norm_pred = self._normalize_math_answer(str(pred))
            norm_truth = self._normalize_math_answer(str(truth))
            if norm_pred == norm_truth: 
                return True
            try:
                return abs(float(sympy.sympify(norm_pred)) - float(sympy.sympify(norm_truth))) < 1e-6
            except:
                return False

        elif dataset_name in ["humaneval", "mbpp"]:
            return self.code_executor.execute(str(pred), truth)
            
        elif dataset_name == "boolq":
            return bool(pred) == bool(truth)
            
        elif dataset_name in ["arc_challenge", "arc_easy"]:
            return str(pred).strip().upper() == str(truth).strip().upper()
            
        elif dataset_name == "winogrande":
            return str(pred).strip() == str(truth).strip()
            
        else:
            return str(pred).strip().upper() == str(truth).strip().upper()

    def evaluate_dataset(self, dataset_name: str):
        self.logger.info(f"--- Evaluating: {dataset_name} ---")
        try:
            dataset_path = Path(self.args.data_dir) / dataset_name
            dataset = load_from_disk(str(dataset_path))
            eval_data = dataset[self.config['dataset_splits'][dataset_name]]
        except Exception as e:
            self.logger.error(f"Failed to load {dataset_name}: {e}"); return None

        prompts, truths = [], []
        for item in tqdm(eval_data, desc=f"Formatting {dataset_name}", leave=False):
            prompt = self._format_prompt(item, dataset_name)
            truth = self._get_ground_truth(item, dataset_name)
            if prompt and truth is not None:
                prompts.append(self._apply_chat_template(prompt))
                truths.append(truth)
        
        if not prompts:
            self.logger.warning(f"No valid samples prepared for {dataset_name}.")
            return None

        task_type = "code" if dataset_name in ["humaneval", "mbpp"] else "math" if dataset_name in ["gsm8k", "math"] else "default"
        params = SamplingParams(**self.config['sampling_params'][task_type])
        
        self.logger.info(f"Generating {len(prompts)} responses...")
        outputs = self.llm.generate(prompts, params, use_tqdm=True)
        
        correct = sum(1 for i, out in enumerate(outputs) if self._compare_answers(self._extract_prediction(out.outputs[0].text, dataset_name), truths[i], dataset_name))
        accuracy = (correct / len(prompts)) * 100 if prompts else 0
        self.logger.info(f"✅ {dataset_name}: {accuracy:.2f}% ({correct}/{len(prompts)})")
        return {"accuracy": accuracy, "correct": correct, "total": len(prompts)}

    def run(self):
        tasks = self.config.get('tasks_to_run', [])
        results = {name: self.evaluate_dataset(name) for name in tasks}
        final_results = {k: v for k, v in results.items() if v}
        
        summary_data = {
            "model_name": self.model_name,
            "results": final_results
        }
        
        output_path = Path(self.args.output_dir) / "model_summary.json"
        output_path.write_text(json.dumps(summary_data, indent=2))
        self.logger.info(f"Summary for {self.model_name} saved.")
        
        sys.stdout.write(json.dumps(summary_data) + "\n")
        sys.stdout.flush()

def main():
    parser = argparse.ArgumentParser(description="LM-Eval Aligned Production Runner")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="/gemini/data")
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--config", type=str, default="evaluation_config.yaml")
    args = parser.parse_args()
    
    try:
        evaluator = LmEvalAlignedEvaluator(args)
        evaluator.run()
    except Exception as e:
        logging.basicConfig()
        logging.critical(f"FATAL ERROR: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()