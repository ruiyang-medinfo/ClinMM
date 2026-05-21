import os
import shutil
import openai
import anthropic
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class PMCValidator:
    
    def __init__(self):
        self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        
        self.prompt = """Please determine whether the following medical case report is suitable for use as a diagnostic teaching case (similar to USMLE format).

### A case report is suitable as a diagnostic teaching case if it meets the following criteria:

1. Describes a complete diagnostic process for a single patient;
2. Provides relevant clinical information such as: demographic characteristics, chief complaint, medical history, physical examination, laboratory and imaging findings;
3. Includes key diagnostic images (check for <fig> tags with <graphic> elements):
   * Initial clinical photographs (e.g., lesions, symptoms);
   * Diagnostic imaging (e.g., X-ray, CT, MRI, ultrasound, endoscopy);
   * Other relevant test images (e.g., ECG, pathology slides, blood smears);
4. States the final diagnosis clearly;
5. Contains the reasoning process that led to the diagnosis.

### Characteristics of an unsuitable report (NOT_DIAGNOSTIC_SUITABLE):

1. Focuses on treatment outcomes, surgical techniques, or follow-up results;
2. Reports adverse drug reactions or complication management;
3. Consists of literature reviews, theoretical analyses, or opinion statements;
4. Lacks diagnostic reasoning process with only simple case descriptions.

### Case Report:

{case_report}

### Output:

Please respond with only: "DIAGNOSTIC_SUITABLE" or "NOT_DIAGNOSTIC_SUITABLE"
"""
    
    
    
    def read_nxml_file(self, xml_path):

        try:
            with open(xml_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            if len(content) > 70000:
                content = content[:70000] + "..."
            
            return content
        
        except Exception as e:
            print(f"❌ Error Reading File {xml_path}: {e}")

            return None
    
    
    
    def validate_with_openai(self, case_report):
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4.1-2025-04-14", 
                messages=[
                    {"role": "user", "content": self.prompt.format(case_report=case_report)}
                ],
                temperature=0, 
                max_tokens=50,
            )
            
            result = response.choices[0].message.content.strip()
            print(result)
            
            if "DIAGNOSTIC_SUITABLE" in result and "NOT_DIAGNOSTIC_SUITABLE" not in result:
                return "DIAGNOSTIC_SUITABLE"
            elif "NOT_DIAGNOSTIC_SUITABLE" in result:
                return "NOT_DIAGNOSTIC_SUITABLE"
            else:
                print(f"⚠️ Unexpected OpenAI Response: {result}")
                return "ERROR"
                
        except Exception as e:
            print(f"❌ OpenAI API Error: {e}")
            return "ERROR"
    
    
    
    def validate_with_claude(self, case_report):
        
        try:
            response = self.anthropic_client.messages.create(
                model="claude-sonnet-4-20250514", 
                max_tokens=50,
                temperature=0, 
                messages=[
                    {"role": "user", "content": self.prompt.format(case_report=case_report)}
                ]
            )
            
            result = response.content[0].text.strip()
            print(result)
            
            if "DIAGNOSTIC_SUITABLE" in result and "NOT_DIAGNOSTIC_SUITABLE" not in result:
                return "DIAGNOSTIC_SUITABLE"
            elif "NOT_DIAGNOSTIC_SUITABLE" in result:
                return "NOT_DIAGNOSTIC_SUITABLE"
            else:
                print(f"⚠️ Unexpected Claude Response: {result}")
                return "ERROR"
                
        except Exception as e:
            print(f"❌ Claude API Error: {e}")
            return "ERROR"
    
    
    
    def validate_single_case(self, xml_path):

        case_name = Path(xml_path).parent.name
        
        case_text = self.read_nxml_file(xml_path)
        
        if not case_text or not case_text.strip():
            return {
                "case_name": case_name,
                "openai_result": "ERROR",
                "claude_result": "ERROR",
                "both_agree": False,
                "final_decision": "REJECTED",
                "reason": "Failed to Extract Text"
            }
        
        print(f"Validating {case_name} with OpenAI...")

        openai_result = self.validate_with_openai(case_text)
        
        
        print(f"Validating {case_name} with Claude...")

        claude_result = self.validate_with_claude(case_text)
        
        both_agree = (openai_result == claude_result == "DIAGNOSTIC_SUITABLE")
        
        if both_agree:
            final_decision = "ACCEPTED"
            reason = "Both LLMs Agree: DIAGNOSTIC_SUITABLE"

        elif openai_result == "ERROR" or claude_result == "ERROR":
            final_decision = "REJECTED"
            reason = "Output Error!"

        else:
            final_decision = "REJECTED"
            reason = f"LLMs Disagree: OpenAI={openai_result}, Claude={claude_result}"
        
        return {
            "case_name": case_name,
            "openai_result": openai_result,
            "claude_result": claude_result,
            "both_agree": both_agree,
            "final_decision": final_decision,
            "reason": reason
        }
    
    
    
    def validate_by_specialty(self, checked_dir, specialty_name, output_dir="data/pmc_validation"):
 
        input_path = Path(checked_dir) / specialty_name
        output_path = Path(output_dir) / specialty_name
        output_path.mkdir(parents=True, exist_ok=True)
        
        case_folders = [d for d in input_path.iterdir() if d.is_dir()]
        
        if not case_folders:
            print(f"❌ No Folders Found in {input_path}.")
            return {"Error": "No Folders Found."}
        
        print(f"Starting Validation of {len(case_folders)} Cases for {specialty_name}.")
        
        results = []
        accepted_cases = []
        rejected_cases = []
        
        for case_folder in tqdm(case_folders, desc=f"Validating {specialty_name}"):

            xml_files = list(case_folder.rglob("*.nxml"))
            
            if not xml_files:
                print(f"⚠️ No NXML File Found in {case_folder}.")
                continue
            
            xml_path = xml_files[0]
            
            result = self.validate_single_case(xml_path)
            results.append(result)
            
            if result["final_decision"] == "ACCEPTED":

                dest_folder = output_path / result["case_name"]
                try:
                    if dest_folder.exists():
                        shutil.rmtree(dest_folder)
                    shutil.copytree(case_folder, dest_folder)
                    accepted_cases.append(result["case_name"])
                    print(f"✅ Accepted: {result['case_name']}")
                except Exception as e:
                    print(f"⚠️ Error copying {case_folder}: {e}")
            else:
                rejected_cases.append(result["case_name"])
                print(f"❌ Rejected: {result['case_name']} - {result['reason']}")
        

        results_df = pd.DataFrame(results)
        results_csv = output_path / "validation_res.csv"
        results_df.to_csv(results_csv, index=False)
        
        print(f"\nValidation Complete for {specialty_name}:")
        print(f"Total Cases: {len(results)}")
        print(f"✅ Accepted: {len(accepted_cases)}")
        print(f"❌ Rejected: {len(rejected_cases)}")
        print(f"Acceptance Rate: {len(accepted_cases) / len(results) * 100:.1f}%" if results else "0%")
        
        return {
            "specialty": specialty_name,
            "total_cases": len(results),
            "accepted_cases": len(accepted_cases),
            "rejected_cases": len(rejected_cases),
            "acceptance_rate": len(accepted_cases) / len(results) * 100 if results else 0,
        }