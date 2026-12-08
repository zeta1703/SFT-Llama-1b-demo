"""Send the 50 test prompts to a SageMaker endpoint, save the replies, and score them.

Use it for the base model first, then for your fine-tuned model, and compare.

Run it from a SageMaker Studio JupyterLab terminal (or any machine with AWS credentials),
in this project folder:

  # Option A: you already deployed the model from the Studio UI (JumpStart -> model -> Deploy)
  python run_eval.py --endpoint <endpoint-name> --out base_outputs.jsonl

  # Option B: let the script deploy a JumpStart model, run the test, then DELETE the endpoint
  python run_eval.py --deploy meta-textgeneration-llama-3-2-1b-instruct --out base_outputs.jsonl

  # A model fine-tuned with the JumpStart notebook (expects the "### Response:" prompt format)
  python run_eval.py --endpoint <endpoint-name> --prompt-style jumpstart --out finetuned_outputs.jsonl

Then the script prints the score (same as: python score.py base_outputs.jsonl).

Notes:
- Option B uses the `sagemaker` Python SDK (preinstalled in Studio; v3 or v2) and needs endpoint quota
  for the model's default instance type (often ml.g5.xlarge or ml.g6.xlarge).
- Replies use greedy decoding (temperature 0) so results are repeatable.
- The script deletes an endpoint only if it created it (Option B). If you deployed from the UI,
  delete that endpoint yourself when you're done: it's billed every hour it's running.
"""

import argparse
import json
import sys
import time

import score

MAX_NEW_TOKENS = 200


def llama3_chat_prompt(user_text):
    """Llama 3 chat template, used when the endpoint takes raw text instead of chat messages."""
    return (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        f"{user_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def extract_text(body):
    """Pull the generated text out of the common SageMaker LLM response shapes."""
    if isinstance(body, list) and body:
        body = body[0]
    if isinstance(body, dict):
        if "choices" in body:  # OpenAI-style messages API
            choice = body["choices"][0]
            return (choice.get("message") or {}).get("content") or choice.get("text", "")
        for key in ("generated_text", "generation", "output", "outputs"):
            if key in body:
                value = body[key]
                return value[0] if isinstance(value, list) else value
    return body if isinstance(body, str) else json.dumps(body)


JUMPSTART_RESPONSE_MARKER = "\n\n### Response:\n"


class Endpoint:
    def __init__(self, name, client, prompt_style="auto"):
        self.name = name
        self.client = client
        # "messages" or "inputs", detected on the first call; "jumpstart" for JumpStart fine-tuned models
        self.style = "jumpstart" if prompt_style == "jumpstart" else None

    def _invoke(self, payload):
        resp = self.client.invoke_endpoint(
            EndpointName=self.name, ContentType="application/json", Body=json.dumps(payload)
        )
        return json.loads(resp["Body"].read())

    def generate(self, prompt):
        if self.style == "jumpstart":
            # A JumpStart instruction-tuned model expects: prompt + "### Response:" marker (as in training).
            payload = {
                "inputs": prompt + JUMPSTART_RESPONSE_MARKER,
                "parameters": {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False},
            }
            return extract_text(self._invoke(payload))
        messages_payload = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": MAX_NEW_TOKENS,
            "temperature": 0,
        }
        inputs_payload = {
            "inputs": llama3_chat_prompt(prompt),
            "parameters": {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False},
        }
        if self.style in (None, "messages"):
            try:
                text = extract_text(self._invoke(messages_payload))
                self.style = "messages"
                return text
            except Exception as err:  # endpoint doesn't support the messages API
                if self.style == "messages":
                    raise
                print(f"Messages API not accepted ({type(err).__name__}); using raw text prompts.")
                self.style = "inputs"
        return extract_text(self._invoke(inputs_payload))


def deploy(model_id, instance_type=None):
    """Deploy a JumpStart model and return the endpoint name.

    Works with SageMaker Python SDK v3 (ModelBuilder, the default in Studio today)
    and falls back to SDK v2 (JumpStartModel) on older images.
    accept_eula=True accepts the model's license (for Llama, the Llama community license).
    """
    name = f"sft-mini-base-{int(time.time())}"
    print(f"Deploying {model_id} (this usually takes 5-10 minutes)...")
    try:
        from sagemaker.serve import ModelBuilder
        from sagemaker.core.jumpstart.configs import JumpStartConfig
    except ImportError:
        from sagemaker.jumpstart.model import JumpStartModel  # SDK v2

        predictor = JumpStartModel(model_id=model_id, instance_type=instance_type).deploy(
            accept_eula=True, endpoint_name=name
        )
        return predictor.endpoint_name

    config = JumpStartConfig(model_id=model_id, accept_eula=True)
    kwargs = {}
    if instance_type:
        from sagemaker.core.training.configs import Compute

        kwargs["compute"] = Compute(instance_type=instance_type)
    builder = ModelBuilder.from_jumpstart_config(jumpstart_config=config, **kwargs)
    builder.build(model_name=name)
    endpoint = builder.deploy(endpoint_name=name)
    return getattr(endpoint, "endpoint_name", name)


def delete_endpoint(sm, endpoint_name):
    """Delete an endpoint plus its inference components, endpoint config and models (plain boto3)."""
    try:
        config_name = sm.describe_endpoint(EndpointName=endpoint_name)["EndpointConfigName"]
    except sm.exceptions.ClientError as err:
        print(f"Could not find endpoint {endpoint_name}: {err}")
        return
    model_names = set()
    for ic in sm.list_inference_components(EndpointNameEquals=endpoint_name).get("InferenceComponents", []):
        name = ic["InferenceComponentName"]
        spec = sm.describe_inference_component(InferenceComponentName=name).get("Specification", {})
        if spec.get("ModelName"):
            model_names.add(spec["ModelName"])
        sm.delete_inference_component(InferenceComponentName=name)
    for variant in sm.describe_endpoint_config(EndpointConfigName=config_name).get("ProductionVariants", []):
        if variant.get("ModelName"):
            model_names.add(variant["ModelName"])
    if model_names and sm.list_inference_components(EndpointNameEquals=endpoint_name).get("InferenceComponents"):
        time.sleep(30)  # give inference components a moment to finish deleting
    sm.delete_endpoint(EndpointName=endpoint_name)
    sm.delete_endpoint_config(EndpointConfigName=config_name)
    for model_name in model_names:
        try:
            sm.delete_model(ModelName=model_name)
        except sm.exceptions.ClientError as err:
            print(f"Could not delete model {model_name}: {err}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--endpoint", help="name of an existing SageMaker endpoint")
    group.add_argument("--deploy", metavar="MODEL_ID", help="JumpStart model id to deploy, test, then delete")
    ap.add_argument("--instance-type", help="instance type for --deploy (default: the model's default)")
    ap.add_argument("--keep", action="store_true", help="with --deploy: keep the endpoint instead of deleting it")
    ap.add_argument("--out", required=True, help="where to save the replies, e.g. base_outputs.jsonl")
    ap.add_argument("--limit", type=int, help="only run the first N prompts (for a quick check)")
    ap.add_argument(
        "--prompt-style",
        choices=["auto", "jumpstart"],
        default="auto",
        help="auto: base/chat models (default). jumpstart: a model fine-tuned with the JumpStart notebook",
    )
    args = ap.parse_args()

    import boto3

    deployed_here = bool(args.deploy)
    if args.deploy:
        endpoint_name = deploy(args.deploy, args.instance_type)
        print(f"Endpoint ready: {endpoint_name}")
    else:
        endpoint_name = args.endpoint

    try:
        ep = Endpoint(endpoint_name, boto3.client("sagemaker-runtime"), args.prompt_style)
        prompts = [json.loads(line) for line in open("test_prompts.jsonl")]
        if args.limit:
            prompts = prompts[: args.limit]
        start = time.time()
        with open(args.out, "w") as f:
            for i, row in enumerate(prompts, 1):
                output = ep.generate(row["prompt"])
                f.write(json.dumps({"id": row["id"], "output": output}, ensure_ascii=False) + "\n")
                if i == 1:
                    print(f"\nFirst prompt:\n{row['prompt']}\n\nReply:\n{output}\n")
                print(f"\r{i}/{len(prompts)} prompts done", end="", flush=True)
        print(f"\nSaved replies to {args.out} ({time.time() - start:.0f}s)\n")
        score.main(args.out)
    finally:
        if deployed_here and not args.keep:
            print(f"\nDeleting endpoint {endpoint_name} and its model ...")
            delete_endpoint(boto3.client("sagemaker"), endpoint_name)
            print("Deleted. (Double-check in SageMaker AI -> Inference -> Endpoints.)")
        elif deployed_here:
            print(f"\nEndpoint {endpoint_name} is still running. Delete it when you're done.")


if __name__ == "__main__":
    sys.exit(main())
