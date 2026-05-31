import os
import re
import shutil
import openai
import anthropic
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class PMCController:
    def __init__(self):
        self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.anthropic_client = anthropic.Anthropic(
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            base_url=os.getenv("ANTHROPIC_BASE_URL"),
        )

        self.control_prompt = """You are a medical expert. Your task is to evaluate the quality of a converted medical case report for use as a diagnostic examination case.
The converted content must strictly adhere to the facts of the original case report, without speculation or additions.

You will be provided with:
1. Original XML medical case report
2. Converted JSON structured format

Please evaluate the conversion quality.

---

## Evaluation Criteria

### Information Accuracy Score (1-5 Scale)

Rate how accurately the converted JSON preserves information from the original XML:

**5 - Excellent**: All information perfectly extracted and preserved
**4 - Good**: Minor discrepancies that don't affect meaning
**3 - Acceptable**: Some information loss but key elements preserved
**2 - Poor**: Significant information loss or errors
**1 - Unacceptable**: Major information loss or errors

### CRITICAL: Section Boundary Rules
The diagnostic_reasoning field must ONLY contain information from the Case Presentation / Case Report section. It must NOT contain:
- Retrospective conclusions from the Discussion section (e.g., "the patient met criteria for...")
- Differential diagnosis discussion from the Discussion section
- Literature references or general medical knowledge from the Discussion section

If the diagnostic_reasoning contains ANY content from the Discussion section, the score MUST be 1 or 2.

---

## Original XML Case Report:

{original_xml}

---

## Converted JSON Case Report:

{converted_json}

---

## Output Format

Please provide your evaluation in the following JSON format:

{{
  "information_accuracy_score": 1-5,
  "information_accuracy_reason": "Explanation of accuracy assessment"
}}

Return only the JSON result without additional explanations."""

    def read_original_xml(self, xml_path):
        try:
            with open(xml_path, "r", encoding="utf-8") as f:
                content = f.read()

            if len(content) > 70000:
                content = content[:70000] + "..."

            return content

        except Exception as e:
            print(f"Error reading file {xml_path}: {e}")

            return None

    def read_converted_json(self, json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                content = f.read()

            return content

        except Exception as e:
            print(f"Error reading file {json_path}: {e}")

            return None

    def parse_evaluation_result(self, result_text):
        if not result_text:
            return None
        accuracy_pattern = r'"information_accuracy_score":\s*(\d+)'
        accuracy_match = re.search(accuracy_pattern, result_text)
        accuracy_score = int(accuracy_match.group(1)) if accuracy_match else 0

        if accuracy_score == 0:
            return None

        return {
            "information_accuracy_score": accuracy_score
        }

    def copy_qualified_case(self, case_folder, output_path, case_name):
        dest_folder = output_path / case_name

        try:
            if dest_folder.exists():
                shutil.rmtree(dest_folder)
            shutil.copytree(case_folder, dest_folder)
            return True

        except Exception as e:
            print(f"Copy failed: {case_name} - {e}")
            return False

    def evaluate_with_openai(self, original_xml, converted_json):
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-5.5",
                messages=[
                    {"role": "user", "content": self.control_prompt.format(
                        original_xml=original_xml,
                        converted_json=converted_json
                    )}
                ],
                max_completion_tokens=1000,
            )

            result = response.choices[0].message.content.strip()
            return result, "SUCCESS"

        except Exception as e:
            print(f"OpenAI API error: {e}")
            return None, "ERROR"

    def evaluate_with_claude(self, original_xml, converted_json):
        try:
            response = self.anthropic_client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=1000,
                temperature=0,
                messages=[
                    {"role": "user", "content": self.control_prompt.format(
                        original_xml=original_xml,
                        converted_json=converted_json
                    )}
                ]
            )

            result = response.content[0].text.strip()
            return result, "SUCCESS"

        except Exception as e:
            print(f"Claude API error: {e}")
            return None, "ERROR"

    def evaluate_single_case(self, xml_path, json_path, case_name):
        original_xml = self.read_original_xml(xml_path)
        converted_json = self.read_converted_json(json_path)

        print(f"  [OpenAI] Evaluating {case_name}...")
        openai_result, openai_status = self.evaluate_with_openai(original_xml, converted_json)

        print(f"  [Claude] Evaluating {case_name}...")
        claude_result, claude_status = self.evaluate_with_claude(original_xml, converted_json)

        openai_parsed = self.parse_evaluation_result(openai_result) if openai_status == "SUCCESS" else None
        claude_parsed = self.parse_evaluation_result(claude_result) if claude_status == "SUCCESS" else None

        openai_score = openai_parsed["information_accuracy_score"] if openai_parsed else 0
        claude_score = claude_parsed["information_accuracy_score"] if claude_parsed else 0

        # Use the lower score as the final score
        final_score = min(openai_score, claude_score) if openai_score and claude_score else max(openai_score, claude_score)

        if final_score >= 3:
            qualification_status = "QUALIFIED"
        else:
            qualification_status = "NOT_QUALIFIED"

        return {
            "case_name": case_name,
            "status": "SUCCESS",
            "openai_score": openai_score,
            "claude_score": claude_score,
            "final_score": final_score,
            "openai_result": openai_result or "",
            "claude_result": claude_result or "",
            "qualification_status": qualification_status,
        }

    def evaluate_by_specialty(self, validated_dir, converted_dir, specialty_name, output_dir="data/pmc_control"):
        validated_path = Path(validated_dir) / specialty_name
        converted_path = Path(converted_dir) / specialty_name
        output_path = Path(output_dir) / specialty_name
        output_path.mkdir(parents=True, exist_ok=True)

        case_folders = [d for d in validated_path.iterdir() if d.is_dir()]

        if not case_folders:
            print(f"No folders found in {validated_path}")
            return {"error": "No folders found"}

        print(f"Starting evaluation of {len(case_folders)} cases for {specialty_name}...")

        results = []
        qualified_cases = []
        not_qualified_cases = []
        copy_errors = 0

        for case_folder in tqdm(case_folders, desc=f"Evaluating {specialty_name}"):
            case_name = case_folder.name

            xml_files = list(case_folder.rglob("*.nxml"))

            if not xml_files:
                print(f"  Warning: No XML file found in {case_name}")
                continue

            xml_path = xml_files[0]

            json_path = converted_path / f"{case_name}.txt"
            if not json_path.exists():
                print(f"  Warning: No converted JSON found for {case_name}")
                continue

            result = self.evaluate_single_case(xml_path, json_path, case_name)
            results.append(result)

            if result.get("status") == "SUCCESS":
                if result.get("qualification_status") == "QUALIFIED":
                    qualified_cases.append(case_name)

                    if self.copy_qualified_case(case_folder, output_path, case_name):
                        print(f"  Qualified and copied: {case_name}")
                    else:
                        copy_errors += 1
                        print(f"  Qualified (copy failed): {case_name}")

                else:
                    not_qualified_cases.append(case_name)
                    print(f"  Not qualified: {case_name} (GPT={result.get('openai_score')}, Claude={result.get('claude_score')})")
            else:
                not_qualified_cases.append(case_name)
                print(f"  Error: {case_name} - {result.get('error', 'Unknown error')}")

        results_df = pd.DataFrame(results)
        results_csv = output_path / "control_res.csv"
        results_df.to_csv(results_csv, index=False)

        total_cases = len(results)
        qualified_count = len(qualified_cases)
        not_qualified_count = len(not_qualified_cases)

        print(f"\nControl complete for {specialty_name}:")
        print(f"Total cases: {total_cases}")
        print(f"Qualified: {qualified_count}")
        print(f"Not qualified: {not_qualified_count}")
        print(f"Qualification rate: {qualified_count / total_cases * 100:.1f}%" if total_cases > 0 else "0%")

        if copy_errors > 0:
            print(f"Warning: Copy errors: {copy_errors}")

        return {
            "specialty": specialty_name,
            "total_cases": total_cases,
            "qualified_cases": qualified_count,
            "not_qualified_cases": not_qualified_count,
            "qualification_rate": qualified_count / total_cases * 100 if total_cases > 0 else 0,
            "copy_errors": copy_errors
        }
