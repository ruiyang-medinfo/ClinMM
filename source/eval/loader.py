import re
from lxml import etree

class Loader:

    def __init__(self):
        pass
    
    
    
    def parse_nxml_for_ordered_images(self, nxml_path, control_case_folder):
        
        if not nxml_path.exists():
            print(f"Error: No File Found in {nxml_path}")
            return []
        
        parser = etree.XMLParser(recover=True)
        tree = etree.parse(str(nxml_path), parser)
        
        ordered_images = []
        
        for i, graphic in enumerate(tree.findall(".//graphic")):
            
            filename_base = graphic.get("{http://www.w3.org/1999/xlink}href")
            
            if filename_base:
                image_path = control_case_folder / f"{filename_base}.jpg"
                
                if image_path.exists():
                    ordered_images.append({
                        "order": i + 1,
                        "image_name": filename_base,
                        "local_path": image_path
                    })
                else:
                    print(f"Warning: Image not Found: {image_path}")
        
        return ordered_images



    def parse_json_case_data(self, json_path):

        if not json_path.exists():
            print(f"Error: No File Found in {json_path}")
            return None
        
        try:
            content = json_path.read_text(encoding="utf-8")
            
            demographic_pattern = r'"demographic_information":\s*"([^"]*)"'
            chief_complaint_pattern = r'"chief_complaint":\s*"([^"]*)"'
            history_pattern = r'"history_of_present_illness":\s*"([^"]*)"'
            lab_pattern = r'"lab_result":\s*"([^"]*)"'
            physical_pattern = r'"physical_examination":\s*"([^"]*)"'
            
            demographic = re.search(demographic_pattern, content)
            chief_complaint = re.search(chief_complaint_pattern, content)
            history = re.search(history_pattern, content)
            lab_result = re.search(lab_pattern, content)
            physical = re.search(physical_pattern, content)
            
            case_presentation = f"""Patient Information: {demographic.group(1) if demographic else "N/A"}
Chief Complaint: {chief_complaint.group(1) if chief_complaint else "N/A"}
History of Present Illness: {history.group(1) if history else "N/A"}
Lab Result: {lab_result.group(1) if lab_result else "N/A"}
Physical Examination: {physical.group(1) if physical else "N/A"}"""

            image_metadata = []
            
            image_section_pattern = r'"english":\s*\[(.*?)\]'
            images_match = re.search(image_section_pattern, content, re.DOTALL)
            
            if images_match:
                images_content = images_match.group(1)
                
                image_object_pattern = r"\{([^}]*)\}"
                image_objects = re.findall(image_object_pattern, images_content)
                
                for img_obj in image_objects:
                    id_match = re.search(r'"image_id":\s*"([^"]*)"', img_obj)
                    type_match = re.search(r'"image_type":\s*"([^"]*)"', img_obj)
                    finding_match = re.search(r'"image_finding":\s*"([^"]*)"', img_obj)
                    significance_match = re.search(r'"diagnostic_significance":\s*"([^"]*)"', img_obj)
                    
                    image_metadata.append({
                        "image_id": id_match.group(1) if id_match else "Unknown Figure",
                        "image_type": type_match.group(1) if type_match else "Unknown Type",
                        "image_finding": finding_match.group(1) if finding_match else "",
                        "diagnostic_significance": significance_match.group(1) if significance_match else ""
                    })
            
            final_diagnosis_pattern = r'"final_diagnosis":\s*\{[^}]*"english":\s*"([^"]*)"'
            reasoning_pattern = r'"diagnostic_reasoning":\s*\{[^}]*"english":\s*"([^"]*)"'
            
            final_diagnosis_match = re.search(final_diagnosis_pattern, content)
            reasoning_match = re.search(reasoning_pattern, content)
            
            return {
                "case_presentation": case_presentation, 
                "image_metadata": image_metadata,
                "final_diagnosis": final_diagnosis_match.group(1) if final_diagnosis_match else "",
                "diagnostic_reasoning": reasoning_match.group(1) if reasoning_match else ""
            }
            
        except Exception as e:
            print(f"Error: Failed to Parse JSON File {json_path} - {e}")
            return None



    def load_case_data(self, control_case_folder, conversion_dir):

        pmcid = control_case_folder.name
        json_path = conversion_dir / f"{pmcid}.txt"
        
        if not json_path.exists():
            print(f"Error: No File Found for {pmcid}")
            return None

        nxml_files = list(control_case_folder.glob("*.nxml"))
        if not nxml_files:
            print(f"Error: No File Found in {control_case_folder}")
            return None
        
        nxml_path = nxml_files[0]
        
        ordered_images = self.parse_nxml_for_ordered_images(nxml_path, control_case_folder)
        
        case_data = self.parse_json_case_data(json_path)
        
        if not case_data:
            return None
        
        return {
            "case_name": pmcid,
            "case_presentation": case_data["case_presentation"],
            "images": ordered_images,
            "image_metadata": case_data["image_metadata"],
            "final_diagnosis": case_data["final_diagnosis"],
            "diagnostic_reasoning": case_data["diagnostic_reasoning"]
        }