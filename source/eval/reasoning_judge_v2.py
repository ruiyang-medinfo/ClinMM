import os
import re
import json
import asyncio
from pathlib import Path
from openai import AsyncOpenAI
from dotenv import load_dotenv
from tqdm.asyncio import tqdm_asyncio

load_dotenv()

EXTRACT_PROMPT = """You are a medical expert. Extract atomic facts from the diagnostic reasoning text.

An atomic fact should be:
1. A single, indivisible piece of medical information
2. Contains one subject-predicate-object relationship
3. Should be specific and factual (avoid vague statements)

Examples of good atomic facts:
- "Patient has bilateral vision loss"
- "RPR test is positive"
- "CSF shows pleocytosis"
- "Fundus exam reveals vitritis"

Examples of what to avoid:
- "Patient has multiple symptoms" (too vague)
- "Tests were done" (not specific enough)

Return only valid JSON in this exact format:
{{
  "facts": [
    "atomic fact 1",
    "atomic fact 2"
  ]
}}

Diagnostic reasoning:
{text}"""

MATCH_PROMPT = """You are a medical expert. Compare predicted atomic facts against ground-truth atomic facts.

Your tasks:
1. Match facts that express the same clinical meaning.
2. Allow N-to-M matching: multiple predicted facts may match one ground-truth fact, and one predicted fact may match multiple ground-truth facts.
3. Identify hallucinated predicted facts: predicted facts that are factually incorrect, contradict the ground truth, confuse critical clinical details, or make unsupported clinical claims.
4. Identify ground-truth facts not covered by the prediction.

Clinical matching rules:
- Do not match facts if the specimen differs, such as serum vs CSF.
- Do not match facts if the anatomical location or laterality differs.
- Do not match positive findings with negative, suspected, or ruled-out findings.
- Do not match causal or diagnostic relationships if the direction is different.
- If an unmatched predicted fact is merely not covered by the ground truth but is not clearly wrong, do not label it as hallucinated.

Important output rules:
- Use IDs only. Do not copy fact text into the JSON.
- Predicted IDs must come from the P-list.
- Ground-truth IDs must come from the G-list.
- Every unmatched predicted ID must appear in exactly one of: hallucinated_predicted_ids or valid_unmatched_predicted_ids.
- A predicted ID must not be both matched and hallucinated.

Return only valid JSON in this exact format:
{{
  "matched_pairs": [
    {{
      "predicted_ids": [1],
      "ground_truth_ids": [1, 2],
      "reasoning": "short explanation"
    }}
  ],
  "valid_unmatched_predicted_ids": [5],
  "hallucinated_predicted_ids": [3],
  "unmatched_ground_truth_ids": [4]
}}

Predicted facts:
{predicted_facts}

Ground-truth facts:
{ground_truth_facts}"""


class ReasoningJudge:
    def __init__(
        self,
        model="gpt-5.5",
        reasoning_effort="medium",
        max_concurrent=8,
        max_retries=3,
        checkpoint_dir="res/reasoning",
    ):
        self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self.max_retries = max_retries
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.failed_cases = []

    async def _call_json(self, messages, max_completion_tokens=4096, retry_count=0):
        try:
            response = await asyncio.wait_for(
                self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_completion_tokens=max_completion_tokens,
                    reasoning_effort=self.reasoning_effort,
                    response_format={"type": "json_object"},
                ),
                timeout=180,
            )
            return json.loads(response.choices[0].message.content)

        except Exception as e:
            if retry_count < self.max_retries:
                wait_time = (retry_count + 1) * 5
                print(f"API error, retry {retry_count + 1}/{self.max_retries}: {e}")
                await asyncio.sleep(wait_time)
                return await self._call_json(messages, max_completion_tokens, retry_count + 1)
            raise

    def _parse_facts_fallback(self, raw_text):
        facts = []
        for line in raw_text.splitlines():
            line = line.strip()
            match = re.match(r"^(?:[-*]|\d+[.)])\s*(.+)", line)
            if match:
                fact = match.group(1).strip()
                if fact:
                    facts.append(fact)
        return facts

    async def extract_facts(self, text):
        data = await self._call_json(
            messages=[{"role": "user", "content": EXTRACT_PROMPT.format(text=text)}],
            max_completion_tokens=4096,
        )
        if not isinstance(data, dict):
            return []

        facts = data.get("facts", [])
        if isinstance(facts, list):
            return [str(fact).strip() for fact in facts if str(fact).strip()]

        if isinstance(facts, str):
            return self._parse_facts_fallback(facts)

        return []

    def _format_numbered_facts(self, prefix, facts):
        return "\n".join(f"{prefix}{i}. {fact}" for i, fact in enumerate(facts, start=1))

    async def match_facts(self, predicted_facts, ground_truth_facts):
        prompt = MATCH_PROMPT.format(
            predicted_facts=self._format_numbered_facts("P", predicted_facts),
            ground_truth_facts=self._format_numbered_facts("G", ground_truth_facts),
        )
        return await self._call_json(
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=8192,
        )

    def _clean_ids(self, values, valid_ids):
        clean = set()
        for value in values or []:
            try:
                item = int(value)
            except (TypeError, ValueError):
                continue
            if item in valid_ids:
                clean.add(item)
        return clean

    def _matched_ids(self, matched_pairs, pred_ids, gt_ids):
        matched_pred = set()
        matched_gt = set()

        for pair in matched_pairs:
            if not isinstance(pair, dict):
                continue
            matched_pred.update(self._clean_ids(pair.get("predicted_ids", []), pred_ids))
            matched_gt.update(self._clean_ids(pair.get("ground_truth_ids", []), gt_ids))

        return matched_pred, matched_gt

    def calculate_metrics(self, matching_result, predicted_facts, ground_truth_facts):
        if not isinstance(matching_result, dict):
            matching_result = {}

        pred_total = len(predicted_facts)
        gt_total = len(ground_truth_facts)
        pred_ids = set(range(1, pred_total + 1))
        gt_ids = set(range(1, gt_total + 1))

        matched_pairs = matching_result.get("matched_pairs", [])
        if not isinstance(matched_pairs, list):
            matched_pairs = []
        matched_pred_ids, matched_gt_ids = self._matched_ids(matched_pairs, pred_ids, gt_ids)

        hallucinated_ids = self._clean_ids(
            matching_result.get("hallucinated_predicted_ids", []),
            pred_ids,
        )
        hallucinated_ids -= matched_pred_ids

        valid_unmatched_ids = self._clean_ids(
            matching_result.get("valid_unmatched_predicted_ids", []),
            pred_ids,
        )
        valid_unmatched_ids -= matched_pred_ids
        valid_unmatched_ids -= hallucinated_ids

        unmatched_pred_ids = pred_ids - matched_pred_ids - hallucinated_ids - valid_unmatched_ids
        unmatched_gt_ids = gt_ids - matched_gt_ids

        fact_recall = len(matched_gt_ids) / gt_total if gt_total > 0 else 0
        fact_density = len(matched_pred_ids) / pred_total if pred_total > 0 else 0
        hallucination = len(hallucinated_ids) / pred_total if pred_total > 0 else 0
        redundancy = len(valid_unmatched_ids) / pred_total if pred_total > 0 else 0

        return {
            "fact_recall": fact_recall,
            "fact_density": fact_density,
            "hallucination": hallucination,
            "redundancy": redundancy,
            "details": {
                "matched_predicted": len(matched_pred_ids),
                "matched_ground_truth": len(matched_gt_ids),
                "hallucinated_predicted": len(hallucinated_ids),
                "valid_unmatched_predicted": len(valid_unmatched_ids),
                "unclassified_predicted": len(unmatched_pred_ids),
                "unmatched_ground_truth": len(unmatched_gt_ids),
                "predicted_total": pred_total,
                "ground_truth_total": gt_total,
                "matched_predicted_ids": sorted(matched_pred_ids),
                "matched_ground_truth_ids": sorted(matched_gt_ids),
                "hallucinated_predicted_ids": sorted(hallucinated_ids),
                "valid_unmatched_predicted_ids": sorted(valid_unmatched_ids),
                "unclassified_predicted_ids": sorted(unmatched_pred_ids),
                "unmatched_ground_truth_ids": sorted(unmatched_gt_ids),
            },
        }

    def _with_ids(self, facts):
        return [{"id": i, "fact": fact} for i, fact in enumerate(facts, start=1)]

    async def evaluate_case(self, case_name, predicted_reasoning, ground_truth_reasoning):
        async with self.semaphore:
            try:
                predicted_facts, ground_truth_facts = await asyncio.gather(
                    self.extract_facts(predicted_reasoning),
                    self.extract_facts(ground_truth_reasoning),
                )

                if not predicted_facts or not ground_truth_facts:
                    return case_name, {
                        "error": "Empty facts extracted",
                        "predicted_facts": self._with_ids(predicted_facts),
                        "ground_truth_facts": self._with_ids(ground_truth_facts),
                    }

                matching = await self.match_facts(predicted_facts, ground_truth_facts)
                metrics = self.calculate_metrics(matching, predicted_facts, ground_truth_facts)

                return case_name, {
                    "status": "SUCCESS",
                    "predicted_facts": self._with_ids(predicted_facts),
                    "ground_truth_facts": self._with_ids(ground_truth_facts),
                    "matching": matching,
                    "metrics": metrics,
                }

            except Exception as e:
                return case_name, {"error": str(e)}

    def _save_checkpoint(self, results, checkpoint_file):
        path = self.checkpoint_dir / checkpoint_file
        with open(path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    async def evaluate_all(self, cases, checkpoint_every=25):
        results = {}
        tasks = [
            self.evaluate_case(
                case["name"],
                case["predicted_reasoning"],
                case["ground_truth_reasoning"],
            )
            for case in cases
        ]

        for i, task in enumerate(tqdm_asyncio.as_completed(tasks, total=len(tasks), desc="Reasoning evaluation")):
            case_name, result = await task
            results[case_name] = result

            if result.get("error"):
                self.failed_cases.append(case_name)

            if checkpoint_every and (i + 1) % checkpoint_every == 0:
                self._save_checkpoint(results, f"checkpoint_{i + 1}.json")

        self._save_checkpoint(results, "final_results.json")

        print(f"\nCompleted: {len(results)} cases")
        print(f"Failed: {len(self.failed_cases)} cases")
        if self.failed_cases:
            print(f"Failed cases: {self.failed_cases}")

        return results
