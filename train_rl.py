"""Reinforcement fine-tuning (GRPO) of a Llama 3.2 1B model for event extraction.

Runs as a SageMaker training job (or locally for a smoke test). It starts from your SFT model
(the JumpStart fine-tuned Llama 3.2 1B), trains a LoRA adapter with TRL's GRPO trainer, then:
  1. scores the starting model and the RL model on the 50 held-out test examples, and
  2. saves the merged RL model so the same serving container can deploy it.

Reward modes (hyperparameter `reward_mode`):
  rlvr   - Reinforcement Learning with Verifiable Rewards: code checks the JSON against the
           known answer (format + field accuracy). Default.
  rlaif  - Reinforcement Learning from AI Feedback: an LLM judge on Amazon Bedrock scores each
           answer against the original message (no answer key). Needs Bedrock model access.
  both   - verifiable rewards + the AI judge.

SageMaker paths (set automatically in a training job; override with env vars for local runs):
  SM_CHANNEL_MODEL  folder with the starting model (config.json, *.safetensors, tokenizer files)
  SM_CHANNEL_DATA   folder with train.jsonl and test.jsonl ({"prompt": ..., "completion": ...})
  SM_MODEL_DIR      where the final merged model is saved (uploaded to S3 by SageMaker)
  SM_OUTPUT_DATA_DIR where eval results are saved (uploaded to S3 as output.tar.gz)
"""

import argparse
import json
import os
import re
import shutil
import sys
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score  # noqa: E402  (same scorer as the SFT project)

RESPONSE_MARKER = "\n\n### Response:\n"  # the format JumpStart used during SFT training
FIELDS = score.FIELDS


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--reward_mode", default="rlvr", choices=["rlvr", "rlaif", "both"])
    p.add_argument("--judge_model_id", default="us.amazon.nova-lite-v1:0")
    p.add_argument("--judge_region", default=os.environ.get("AWS_REGION", "us-east-2"))
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--num_generations", type=int, default=4)
    p.add_argument("--per_device_train_batch_size", type=int, default=8)
    p.add_argument("--max_completion_length", type=int, default=96)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--eval_limit", type=int, default=0, help="score only the first N test examples (0 = all)")
    p.add_argument("--skip_baseline_eval", type=str, default="false")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    # SageMaker also writes hyperparameters to this file; use it for anything not given on the command line.
    hp_file = "/opt/ml/input/config/hyperparameters.json"
    if os.path.exists(hp_file):
        given = {a.lstrip("-").split("=")[0] for a in sys.argv[1:] if a.startswith("--")}
        for key, value in json.load(open(hp_file)).items():
            key = key.replace("-", "_")
            if hasattr(args, key) and key not in given:
                default = getattr(args, key)
                value = str(value).strip('"')
                setattr(args, key, type(default)(value) if not isinstance(default, str) else value)
    args.skip_baseline_eval = str(args.skip_baseline_eval).lower() in ("1", "true", "yes")
    return args


def paths():
    return {
        "model": os.environ.get("SM_CHANNEL_MODEL", "/opt/ml/input/data/model"),
        "data": os.environ.get("SM_CHANNEL_DATA", "/opt/ml/input/data/data"),
        "model_out": os.environ.get("SM_MODEL_DIR", "/opt/ml/model"),
        "output": os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data"),
    }


def find_model_dir(root):
    """The model channel may contain the files directly or in a subfolder."""
    for dirpath, _, files in os.walk(root):
        if "config.json" in files and any(f.endswith((".safetensors", ".bin")) for f in files):
            return dirpath
    raise FileNotFoundError(f"No model (config.json + weights) found under {root}")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# Rewards
# ---------------------------------------------------------------------------
def _text(completion):
    # Plain-text datasets give strings; chat datasets give [{"role": ..., "content": ...}].
    if isinstance(completion, list):
        return completion[-1].get("content", "") if completion else ""
    return completion


def format_reward(prompts, completions, **kwargs):
    """Verifiable: 1.0 for a clean JSON object with exactly the 6 fields, partial credit otherwise."""
    rewards = []
    for c in completions:
        text = _text(c).strip()
        obj = score.parse(text)
        if obj is None:
            rewards.append(0.0)
            continue
        r = 0.5  # valid JSON
        if set(obj.keys()) == set(FIELDS):
            r += 0.4  # exactly the right fields
        if text.startswith("{") and text.endswith("}"):
            r += 0.1  # nothing before or after the JSON
        rewards.append(r)
    return rewards


def accuracy_reward(prompts, completions, expected, **kwargs):
    """Verifiable: share of the 6 fields that match the known answer (0.0 to 1.0)."""
    rewards = []
    for c, exp in zip(completions, expected):
        got = score.parse(_text(c))
        exp = json.loads(exp)
        if got is None:
            rewards.append(0.0)
            continue
        hits = sum(score.norm(f, got.get(f)) == score.norm(f, exp[f]) for f in FIELDS)
        rewards.append(hits / len(FIELDS))
    return rewards


JUDGE_PROMPT = """You are grading an AI assistant that extracts event details from a message into JSON.

The JSON must have exactly these fields:
- "title": the event name, lowercase as written in the message
- "date": "YYYY-MM-DD"
- "start_time": 24-hour "HH:MM"
- "duration_minutes": a number, or null if not mentioned
- "location": as written in the message, or null if not mentioned
- "attendees": a list of the people's names mentioned (not "I"), or [] if none

Message:
{message}

Assistant's answer:
{answer}

Check every field against the message. Reply with only a score from 0 to 10, where 10 means every field is
present and correct, and 0 means it is not valid JSON or mostly wrong."""


class BedrockJudge:
    """RLAIF: an LLM on Amazon Bedrock scores each answer (it does not see the answer key)."""

    def __init__(self, model_id, region):
        import boto3

        self.client = boto3.client("bedrock-runtime", region_name=region)
        self.model_id = model_id
        self.cache = {}
        self.calls = 0
        # Fail fast with a clear message if the model isn't available to this account/role.
        self._ask("Reply with only the number 7.")

    def _ask(self, text):
        for attempt in range(5):
            try:
                resp = self.client.converse(
                    modelId=self.model_id,
                    messages=[{"role": "user", "content": [{"text": text}]}],
                    inferenceConfig={"maxTokens": 5, "temperature": 0},
                )
                self.calls += 1
                return resp["output"]["message"]["content"][0]["text"]
            except Exception as err:  # throttling or transient errors
                if attempt == 4:
                    raise RuntimeError(
                        f"Bedrock judge call failed ({type(err).__name__}: {err}). Check that the model "
                        f"'{self.model_id}' is enabled in Bedrock and the role can call bedrock:InvokeModel."
                    ) from err
                time.sleep(2 ** attempt)

    def __call__(self, prompts, completions, **kwargs):
        rewards = []
        for prompt, c in zip(prompts, completions):
            message = prompt.split("Message: ", 1)[-1].split(RESPONSE_MARKER)[0].strip()
            answer = _text(c).strip()[:1000]
            key = (message, answer)
            if key not in self.cache:
                reply = self._ask(JUDGE_PROMPT.format(message=message, answer=answer))
                m = re.search(r"\d+(\.\d+)?", reply or "")
                self.cache[key] = min(max(float(m.group()) / 10.0, 0.0), 1.0) if m else 0.0
            rewards.append(self.cache[key])
        return rewards


# ---------------------------------------------------------------------------
# Evaluation (greedy decoding on the held-out test set)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, tokenizer, test_rows, max_new_tokens, batch_size=16):
    model.eval()
    tokenizer.padding_side = "left"
    outputs = []
    for i in range(0, len(test_rows), batch_size):
        batch = test_rows[i : i + batch_size]
        texts = [r["prompt"] + RESPONSE_MARKER for r in batch]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        for row_gen in gen[:, enc["input_ids"].shape[1] :]:
            outputs.append(tokenizer.decode(row_gen, skip_special_tokens=True))

    n = len(test_rows)
    valid = exact = 0
    field_hits = {f: 0 for f in FIELDS}
    for row, out in zip(test_rows, outputs):
        got = score.parse(out)
        if got is None:
            continue
        valid += 1
        exp = json.loads(row["completion"])
        ok_all = True
        for f in FIELDS:
            ok = score.norm(f, got.get(f)) == score.norm(f, exp[f])
            field_hits[f] += ok
            ok_all &= ok
        exact += ok_all
    metrics = {"valid_json": valid / n, "exact_match": exact / n, **{f: field_hits[f] / n for f in FIELDS}}
    return metrics, outputs


def fix_special_tokens(model, tokenizer, rows):
    """Make sure every token id we use exists in the model's embedding table.

    JumpStart's fine-tuning recipe can save a tokenizer with an extra pad token whose id is past the end of the
    model's vocabulary. Padding with it crashes on GPU ("index out of bounds" in a CUDA gather kernel).
    In that case, pad with the end-of-text token instead (the usual choice for Llama).
    """
    vocab = model.get_input_embeddings().num_embeddings
    print(
        f"Tokens: embedding rows={vocab}, len(tokenizer)={len(tokenizer)}, "
        f"pad={tokenizer.pad_token!r}({tokenizer.pad_token_id}), eos={tokenizer.eos_token!r}({tokenizer.eos_token_id}), "
        f"bos={tokenizer.bos_token!r}({tokenizer.bos_token_id})"
    )
    if tokenizer.eos_token_id is None or tokenizer.eos_token_id >= vocab:
        raise ValueError(f"The tokenizer's end-of-text token id {tokenizer.eos_token_id} is outside the model's vocabulary ({vocab}).")
    if tokenizer.pad_token_id is None or tokenizer.pad_token_id >= vocab:
        print(f"Pad token id {tokenizer.pad_token_id} is not usable; padding with the end-of-text token instead.")
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id

    # Check the actual training and test text too.
    sample = [r["prompt"] + RESPONSE_MARKER + r.get("completion", "") for r in rows]
    max_id = max(max(ids) for ids in tokenizer(sample)["input_ids"] if ids)
    if max_id >= vocab:
        raise ValueError(f"The data uses token id {max_id}, but the model only has {vocab} embedding rows.")
    print(f"Token check OK (largest token id in the data: {max_id}, pad id: {tokenizer.pad_token_id}).")


def print_metrics(name, metrics):
    print(f"\n=== {name} ===")
    for k, v in metrics.items():
        print(f"  {k:<17}{v:6.1%}")
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = get_args()
    p = paths()
    torch.manual_seed(args.seed)
    use_gpu = torch.cuda.is_available()
    dtype = torch.bfloat16 if use_gpu else torch.float32
    print("Settings:", vars(args), "| GPU:", use_gpu)

    model_dir = find_model_dir(p["model"])
    print("Starting model:", model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    train_rows = read_jsonl(os.path.join(p["data"], "train.jsonl"))
    test_rows = read_jsonl(os.path.join(p["data"], "test.jsonl"))
    if args.eval_limit:
        test_rows = test_rows[: args.eval_limit]
    print(f"{len(train_rows)} training prompts, {len(test_rows)} test examples")

    os.makedirs(p["output"], exist_ok=True)
    results = {"settings": vars(args)}

    # 1. Baseline: score the starting (SFT) model.
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    fix_special_tokens(model, tokenizer, train_rows + test_rows)
    if use_gpu:
        model.to("cuda")
    if not args.skip_baseline_eval:
        base_metrics, base_outputs = evaluate(model, tokenizer, test_rows, args.max_completion_length)
        print_metrics("Starting model (before RL)", base_metrics)
        results["before_rl"] = base_metrics
        with open(os.path.join(p["output"], "before_rl_outputs.jsonl"), "w") as f:
            for i, o in enumerate(base_outputs):
                f.write(json.dumps({"id": i, "output": o}) + "\n")

    # 2. RL training with GRPO.
    dataset = Dataset.from_list(
        [{"prompt": r["prompt"] + RESPONSE_MARKER, "expected": r["completion"]} for r in train_rows]
    )
    reward_funcs, weights = [], []
    if args.reward_mode in ("rlvr", "both"):
        reward_funcs += [format_reward, accuracy_reward]
        weights += [1.0, 2.0]
    if args.reward_mode in ("rlaif", "both"):
        judge = BedrockJudge(args.judge_model_id, args.judge_region)
        judge.__name__ = "ai_judge_reward"
        reward_funcs.append(judge)
        weights.append(2.0)

    config = GRPOConfig(
        output_dir="/tmp/grpo",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,
        reward_weights=weights,
        bf16=use_gpu,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        use_cpu=not use_gpu,
    )
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    tokenizer.padding_side = "left"
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    start = time.time()
    trainer.train()
    results["train_seconds"] = round(time.time() - start, 1)
    results["train_log"] = [h for h in trainer.state.log_history if "reward" in h or "loss" in h]
    if args.reward_mode in ("rlaif", "both"):
        results["judge_calls"] = judge.calls

    # 3. Merge the LoRA adapter and score the RL model.
    rl_model = trainer.model.merge_and_unload()
    rl_metrics, rl_outputs = evaluate(rl_model, tokenizer, test_rows, args.max_completion_length)
    print_metrics("RL model (after RL)", rl_metrics)
    results["after_rl"] = rl_metrics
    with open(os.path.join(p["output"], "after_rl_outputs.jsonl"), "w") as f:
        for i, o in enumerate(rl_outputs):
            f.write(json.dumps({"id": i, "output": o}) + "\n")
    with open(os.path.join(p["output"], "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nRESULTS_JSON", json.dumps({k: results[k] for k in ("before_rl", "after_rl") if k in results}))

    # 4. Save the merged model in the same layout as the SFT model, so the same container can serve it.
    os.makedirs(p["model_out"], exist_ok=True)
    rl_model = rl_model.to(torch.bfloat16)
    rl_model.save_pretrained(p["model_out"], safe_serialization=True)
    tokenizer.padding_side = "left"
    tokenizer.save_pretrained(p["model_out"])
    for name in os.listdir(model_dir):  # keep extra files from the SFT model (e.g. code/, generation config)
        src, dst = os.path.join(model_dir, name), os.path.join(p["model_out"], name)
        if os.path.exists(dst) or name.endswith((".safetensors", ".bin")) or name == "model.safetensors.index.json":
            continue
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    print("Saved the RL model to", p["model_out"])


if __name__ == "__main__":
    main()
