import os
import re
import json
import asyncio
import random
from pathlib import Path
from dotenv import load_dotenv
from openai import AsyncOpenAI
from anthropic import AsyncAnthropic
from tqdm.asyncio import tqdm_asyncio

load_dotenv()

class LLMJudger:
    
    def __init__(self, max_retries=3):
        
        self.openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.anthropic_client = AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        
        self.max_retries = max_retries
        
        self.judge_prompt = """Please determine whether the predicted diagnosis is correct.
        
Predicted Diagnosis: {predicted_diagnosis}
Ground Truth Diagnosis: {ground_truth_diagnosis}

Accuracy Evaluation:
0 - Completely Incorrect
1 - Partially Correct 
2 - Completely Correct

Output ONLY the following valid XML (no other text):

<result>
  <reasoning>your detailed explanation here</reasoning>
  <accuracy>0 or 1 or 2</accuracy>
</result>"""



    def extract_ground_truth(self, conversion_path):
        try:
            content = conversion_path.read_text(encoding="utf-8")
            
            final_diagnosis_pattern = r'"final_diagnosis":\s*\{[^}]*"english":\s*"([^"]*)"'
            match = re.search(final_diagnosis_pattern, content)
            
            if match:
                return match.group(1)
            else:
                print(f"Warning: Can't Extract Diagnosis from {conversion_path}")
                return None
                
        except Exception as e:
            print(f"Error: {conversion_path} - {e}")
            return None



    def extract_predicted_diagnosis(self, eval_result):
        try:
            final_analysis = eval_result.get("final_analysis", {})
        
            if isinstance(final_analysis, dict):
                diagnosis = final_analysis.get("final_diagnosis", "")
                return diagnosis if diagnosis else None
        
            return None
        
        except Exception as e:
            print(f"Error: Extraction Failed - {e}")
            return None



    def extract_last_tag(self, text, tag: str):
        if text is None:
            return None
        
        pattern = rf"<{tag}>(.*?)</{tag}>"
        matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)
        
        if matches:
            return matches[-1].strip()
        return None



    def parse_judge_response(self, result):
        accuracy = self.extract_last_tag(result, "accuracy")
        reasoning = self.extract_last_tag(result, "reasoning")
        
        return accuracy, reasoning
    
    
    
    async def judge_with_openai(self, predicted, ground_truth):
        
        for attempt in range(self.max_retries):
            
            try:
                response = await self.openai_client.responses.create(
                    model="gpt-5",
                    input=self.judge_prompt.format(
                        predicted_diagnosis=predicted,
                        ground_truth_diagnosis=ground_truth
                    ),
                    reasoning={"effort": "medium"},
                    max_output_tokens=4096
                )
            
                result = response.output_text.strip()
            
                accuracy, reasoning = self.parse_judge_response(result)

                if accuracy not in {"0", "1", "2"}:
                    print(f"⚠️ Unexpected OpenAI Response: {result}")
                    return {"Accuracy": "ERROR", "Reasoning": reasoning}

                return {"Accuracy": int(accuracy), "Reasoning": reasoning}
                
            except Exception as e:
                
                if attempt < self.max_retries - 1:
                    wait_time = (attempt + 1) * 5 
                    print(f"⚠️ OpenAI API Error (Try {attempt + 1}/{self.max_retries}): {e}")
                    await asyncio.sleep(wait_time)
                
                else:
                    print(f"❌ OpenAI API Error: {e}")
                    return {"Accuracy": "ERROR", "Reasoning": None}
        
        return {"Accuracy": "ERROR", "Reasoning": None}



    async def judge_with_claude(self, predicted, ground_truth):
        
        for attempt in range(self.max_retries):
            
            try:
                response = await self.anthropic_client.messages.create(
                    model="claude-sonnet-4-5-20250929",
                    max_tokens=4096,
                    messages=[
                        {"role": "user", "content": self.judge_prompt.format(
                            predicted_diagnosis=predicted,
                            ground_truth_diagnosis=ground_truth
                        )}
                    ]
                )
            
                result = response.content[0].text.strip()
            
                accuracy, reasoning = self.parse_judge_response(result)

                if accuracy not in {"0", "1", "2"}:
                    print(f"⚠️ Unexpected Claude Response: {result}")
                    return {"Accuracy": "ERROR", "Reasoning": reasoning}

                return {"Accuracy": int(accuracy), "Reasoning": reasoning}
            
            except Exception as e:
                
                if attempt < self.max_retries - 1:
                    wait_time = (attempt + 1) * 5 
                    print(f"⚠️ Claude API Error (Try {attempt + 1}/{self.max_retries}): {e}")
                    await asyncio.sleep(wait_time)
                    
                else:
                    print(f"❌ Claude API Error: {e}")
                    return {"Accuracy": "ERROR", "Reasoning": None}
        
        return {"Accuracy": "ERROR", "Reasoning": None}



    async def evaluate_diagnostic_accuracy(self, eval_res, conversion_dir):
        
        with open(eval_res, "r", encoding="utf-8") as f:
            eval_results = json.load(f)
        
        conversion_path = Path(conversion_dir)
        
        successful_cases = {k: v for k, v in eval_results.items() if "error" not in v}
        print(f"Found {len(successful_cases)} Cases")
        
        async def judge_one_case(case_id, case_data):
            
            conversion_file = conversion_path / f"{case_id}.txt"
            ground_truth = self.extract_ground_truth(conversion_file)
            
            if not ground_truth:
                return case_id, {"Error": "Can not Extract Ground Truth"}
            
            predicted = self.extract_predicted_diagnosis(case_data)
            
            if not predicted:
                return case_id, {"Error": "Can not Extract Predicted Diagnosis"}
            
            gpt_score, claude_score = await asyncio.gather(
                self.judge_with_openai(predicted, ground_truth),
                self.judge_with_claude(predicted, ground_truth)
            )

            gpt_acc = gpt_score.get("Accuracy") if isinstance(gpt_score, dict) else None
            claude_acc = claude_score.get("Accuracy") if isinstance(claude_score, dict) else None

            accs = []
            for a in [gpt_acc, claude_acc]:
                if isinstance(a, int) and a in {0, 1, 2}:
                    accs.append(a)

            consensus = sum(accs) / len(accs) if accs else None

            return case_id, {
                "ground_truth": ground_truth,
                "predicted": predicted,
                "gpt_score": gpt_score,
                "claude_score": claude_score,
                "consensus_score": consensus
            }
        
        MAX_CONCURRENT = 16
        semaphore = asyncio.Semaphore(MAX_CONCURRENT)
        
        async def judge_with_limit(case_id, case_data):
            
            async with semaphore:
                await asyncio.sleep(random.uniform(0.1, 0.3))
                return await judge_one_case(case_id, case_data)
        
        tasks = [judge_with_limit(cid, data) for cid, data in successful_cases.items()]
        
        results_list = []
        
        for task in tqdm_asyncio.as_completed(tasks, total=len(tasks), desc="Judging Progress"):
            result = await task
            results_list.append(result)
        
        return dict(results_list)