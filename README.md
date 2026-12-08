# Mini SFT project: Event Extractor on Llama 3.2 3B (SageMaker AI)

Teach a small open-weights model one narrow skill with supervised fine-tuning (SFT):
turn a casual message into clean, consistent JSON.

**Input (prompt)**

```
Extract the event details from this message.

Message: Booked the book club at Seattle Public Library for January 24, 2026 starting at 11am for 30 minutes. cc Grace and Lucas
```

**Expected output (completion)**

```json
{"title": "book club", "date": "2026-01-24", "start_time": "11:00", "duration_minutes": 30, "location": "Seattle Public Library", "attendees": ["Grace", "Lucas"]}
```

The prompt never describes the JSON format. The base model has to guess the field names and formats
(and usually answers in prose or invents its own JSON). The fine-tuned model learns the exact schema,
the date and 24-hour time formats, and to use `null` or `[]` when something isn't mentioned.
That makes the before/after easy to see and to measure.

## What's in the folder

| File | What it is |
| --- | --- |
| `train.jsonl` | 300 training examples, in the `{"prompt", "completion"}` format SageMaker serverless SFT accepts |
| `test.jsonl` | 50 held-out examples (never used for training), same format |
| `test_prompts.jsonl` | The 50 test prompts with ids, for collecting model outputs |
| `score.py` | Scores model outputs: valid JSON %, exact match %, and accuracy per field |
| `run_eval.py` | Sends the test prompts to a SageMaker endpoint (base or fine-tuned), saves the replies, and scores them |
| `generate_data.py` | The script that made the data (synthetic, fixed random seed). Re-run or edit it to change the task |

The whole training set is about 23K tokens, so 3 epochs process roughly 70K tokens: a very small, cheap job.

## Step 1: Upload the data to S3

1. Pick one Region and stay in it. Serverless model customization is available in a few Regions,
   such as **US East (N. Virginia)** and **US West (Oregon)**.
2. In the S3 console, create a bucket whose name includes **sagemaker**, for example
   `sagemaker-sft-mini-<your-initials>`. The default model customization permissions only cover
   buckets named this way.
3. Upload `train.jsonl` (and `test.jsonl` if you want to use it for evaluation).

## Step 2: Start the serverless SFT job

1. Open **SageMaker Studio** and choose **Models** in the left navigation pane.
2. Find **Llama 3.2 Instruct 3B**, open **Customize model**, and choose **Customize with UI**.
3. **Customization technique:** Supervised fine-tuning (SFT). **Training type:** LoRA.
4. **Training data:** the S3 path to `train.jsonl`. Choose an S3 output location in the same bucket.
5. **Hyperparameters:** set `max_epochs` to **3**. Leave the rest at their defaults
   (learning rate, LoRA rank, and so on).
6. Accept the Llama license if asked, and submit.

There's no instance type to pick: SageMaker chooses the GPUs, runs the job, and cleans up.
You can watch the status and training loss on the job's page (and in MLflow).
The loss should drop quickly and level off, because the task is very consistent.

If you get a permissions error, attach the AWS managed policy
`AmazonSageMakerModelCustomizationCoreAccess` to your SageMaker execution role
(domains created with the console's Quick setup already include it).

## Step 3: Compare base vs. fine-tuned

**Quick look (no code).** Deploy the fine-tuned model, then send both models the same few test prompts
(copy them from `test_prompts.jsonl`). You'll usually see the base model reply in prose or with its own
field names, and the fine-tuned model reply with exactly the expected JSON.

**Measured comparison with `run_eval.py`.** It sends the 50 test prompts to an endpoint,
saves the replies, and prints the score.

1. In SageMaker Studio, open **JupyterLab** (the default small instance is fine, since the model runs
   on the endpoint), upload this folder, and open a **Terminal** in it.
2. Score the **base model**. Either deploy it from the UI (JumpStart → the model → **Deploy**) and run:

   ```
   python run_eval.py --endpoint <endpoint-name> --out base_outputs.jsonl
   ```

   or let the script deploy it, run the test, and delete the endpoint automatically:

   ```
   python run_eval.py --deploy meta-textgeneration-llama-3-2-3b-instruct --out base_outputs.jsonl
   ```

3. Deploy your **fine-tuned model** and run:

   ```
   python run_eval.py --endpoint <fine-tuned-endpoint-name> --out finetuned_outputs.jsonl
   ```

4. Compare the two scores. To re-print a score later: `python score.py base_outputs.jsonl`.

Tips: add `--limit 3` for a quick check first. Compare the base and fine-tuned versions of the
**same** model (for example both Llama 3.2 3B Instruct); a 1B base vs. a 3B fine-tune mixes two effects.
Deploying needs endpoint quota for the model's instance type (Service Quotas → Amazon SageMaker →
"... for endpoint usage"), and an endpoint can wait for capacity just like a training job.

You can also use the built-in evaluation on the fine-tuned model's page with `test.jsonl`,
which compares the fine-tuned model against the base model for you.

## Step 4: Clean up

- **Delete any endpoint** you deployed for testing. It's billed every hour it's running.
- Delete the S3 bucket when you're done, if you don't need the outputs.
- Set an AWS Budget alert (for example at $20 and $50) so a forgotten resource can't surprise you.

## Ideas to extend it

- **Fewer examples:** train on 50 or 100 examples and see how accuracy changes.
- **Harder inputs:** add relative dates ("next Tuesday") with a reference date in the prompt.
- **Your own task:** edit `generate_data.py`, or replace the data with real examples in the same format.
