import os
import openai
import anthropic
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class PMCConverter:
    
    def __init__(self):
        self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        
        self.conversion_prompt = """You are a medical information extraction expert. 
        You task is to convert a medical case report into a structured JSON format. 
        
        Return only the JSON result. Do not include explanations or additional comments.

---

## Task
Convert the original medical case report into the following JSON format:

{{
 "case_presentation": {{
   "english": {{
     "demographic_information": "",
     "chief_complaint": "",
     "history_of_present_illness": "",
     "lab_result": "",
     "physical_examination": ""
   }},
   "chinese": {{
     "demographic_information": "",
     "chief_complaint": "",
     "history_of_present_illness": "",
     "lab_result": "",
     "physical_examination": ""
   }}
 }},
 "images": {{
   "english": [
     {{
       "image_id": "",
       "image_type": "",
       "image_finding": "",
       "diagnostic_significance": ""
     }}
   ],
   "chinese": [
     {{
       "image_id": "",
       "image_type": "",
       "image_finding": "",
       "diagnostic_significance": ""
     }}
   ]
 }},
 "final_diagnosis": {{
   "english": "",
   "chinese": ""
 }},
 "diagnostic_reasoning": {{
   "english": "",
   "chinese": ""
 }}
}}

---

## Conversion Rules

### Case Presentation MUST NOT contain:

1. Final Diagnosis: 
- Case presentation must absolutely not reveal the final diagnosis.

2. Image Diagnostic Information: 
- Any information that can only be obtained through image analysis must not appear in the case presentation, including but not limited to:
   - Specific results of imaging examinations.
   - Pathological examination cell morphology and staining results.
   - Endoscopic examination lesion characteristics.
   - Dermatological lesion morphological descriptions.

### Case Presentation CAN include:
- Patient information (age, gender, etc.).
- Symptom descriptions.
- Medical history.
- Laboratory test values (blood routine, biochemistry, etc.).
- Examination process descriptions (e.g., "CT scan performed", "biopsy taken").

### Physical Examination Field:
Only write what examinations were performed, NOT the examination results.

Acceptable Examples:  
- "Chest CT scan performed".
- "Bone marrow biopsy conducted".
- "Immunohistochemical staining performed".
- "PET scan examination conducted".

Not Allowed:  
- "CT showed bilateral lung lesions".
- "Biopsy revealed malignant cells".
- "Immunohistochemistry positive expression".

### Images Field:
For each image/figure mentioned in the original text, extract:

- image_id: The figure number/label from the original text.
- image_type: Concise description of the image type (e.g., "H&E staining histological image", "Chest CT scan", "Dermatological photograph", "Immunohistochemistry stain").
- image_finding: What should be visible in this image based on the original text (e.g., "Malignant cells with nuclear atypia", "Bilateral lung nodules", "Erythematous skin lesions").
- diagnostic_significance: What this image contributes to the diagnosis (e.g., "Confirms malignancy", "Shows metastatic spread", "Indicates inflammatory process").

### Final Diagnosis Field:
Write out the clear final diagnosis as stated in the original text.

### Diagnostic Reasoning Field:
Explain how the diagnosis was reached based on the diagnostic evidence and process described in the original text. Include:
- How clinical findings contributed to the diagnosis
- How each image/test result supported or ruled out differential diagnoses
- The logical progression from initial presentation to final diagnosis

Must be strictly based on original text content, cannot add any content not in the original:
   - Cannot perform your own medical reasoning or add medical knowledge.
   - Cannot speculate or supplement information not mentioned in the original text.

---

## Case Report:

{case_report}

--- 

### Output

Please return ONLY the JSON format result:"""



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
          
          
          
    def convert_with_openai(self, case_report):
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4.1-2025-04-14", 
                messages=[
                    {"role": "user", "content": self.conversion_prompt.format(case_report=case_report)}
                ],
                temperature=0, 
                max_tokens=5000,
            )
            
            result = response.choices[0].message.content.strip()
            return result, "SUCCESS"
            
        except Exception as e:
            print(f"❌ OpenAI API Error: {e}")
            return None, "API_ERROR"



    def convert_with_claude(self, case_report):
        
        try:
            response = self.anthropic_client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=5000, 
                temperature=0,
                messages=[
                    {"role": "user", "content": self.conversion_prompt.format(case_report=case_report)}
                ]
            )
            
            result = response.content[0].text.strip()
            return result, "SUCCESS"
                    
        except Exception as e:
            print(f"❌ Claude API Error: {e}")
            return None, "API_ERROR"
  
  
        
    def convert_single_case(self, xml_path):
        
        case_name = xml_path.parent.name
        
        case_content = self.read_nxml_file(xml_path)
        
        if not case_content:
            return {
                "case_name": case_name,
                "status": "READ_ERROR",
                "error": "Failed to Read NXML File"
            }
        
        #LLM
        data, status = self.convert_with_openai(case_content)
        
        result = {
            "case_name": case_name,
            "status": status,
            "data": data if status == "SUCCESS" else None,
            "raw_response": data if status != "SUCCESS" else None
        }
        
        return result



    def convert_by_specialty(self, validated_dir, specialty_name, output_dir="data/pmc_conversion"):
        
        input_path = Path(validated_dir) / specialty_name
        output_path = Path(output_dir) / specialty_name
        output_path.mkdir(parents=True, exist_ok=True)
        
        case_folders = [d for d in input_path.iterdir() if d.is_dir()]
        
        if not case_folders:
            print(f"❌ No File Found in {input_path}")
            return {"Error": "No File Found"}
        
        print(f"Converting {len(case_folders)} {specialty_name} Case Reports...")

        for case_folder in tqdm(case_folders, desc=f"Converting {specialty_name}"):
            xml_files = list(case_folder.rglob("*.nxml"))
            
            if not xml_files:
                print(f"⚠️ No NXML File Found in {case_folder}")
                continue
            
            xml_path = xml_files[0]
            
            result = self.convert_single_case(xml_path)
            
            if result["status"] == "SUCCESS":
                case_txt = output_path / f"{result['case_name']}.txt"
                with open(case_txt, "w", encoding="utf-8") as f:
                    f.write(result["data"]) 
                                       
                print(f"✅ Conversion Successful: {result['case_name']}")
                
            else:
                print(f"❌ Conversion Failed: {result['case_name']} - {result['status']}")