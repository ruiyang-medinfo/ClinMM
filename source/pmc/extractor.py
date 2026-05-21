import tarfile
from tqdm import tqdm
from pathlib import Path

class PMCExtractor:
    
    def __init__(self, extract_base_dir="data/pmc_extraction"):

        self.extract_base_dir = Path(extract_base_dir)
        self.extract_base_dir.mkdir(parents=True, exist_ok=True)



    def extract_single_file(self, tar_path, extract_dir, specialty_name):

        try:
            with tarfile.open(tar_path, "r:gz") as tar:
                folder_name = tar_path.stem.replace(".tar", "")
                dest_path = extract_dir / folder_name
                dest_path.mkdir(exist_ok=True)
                
                tar.extractall(path=dest_path)
                
            self._log_success(tar_path.name, specialty_name)
            
            return True
            
        except Exception as e:
            print(f"❌ Extraction Failed: {tar_path.name}, Error: {e}")
            self._log_error(tar_path.name, specialty_name)
            
            return False
    
    
    
    def extract_by_specialty(self, download_dir, specialty_name):
 
        download_path = Path(download_dir) / specialty_name
        extract_dir = self.extract_base_dir / specialty_name
        extract_dir.mkdir(exist_ok=True)
        
        tar_files = list(download_path.glob("*.tar.gz"))
        
        if not tar_files:
            print(f"❌ No tar.gz Files Found in {download_path}")
            return []
        
        print(f"Starting extraction of {len(tar_files)} files...")
        
        extracted_files = []
        failed_files = []
        
        for tar_file in tqdm(tar_files, desc=f"Extracting {specialty_name}"):
            success = self.extract_single_file(tar_file, extract_dir, specialty_name)
            if success:
                extracted_files.append(tar_file.name)
            else:
                failed_files.append(tar_file.name)
        
        print(f"Extraction Complete: {len(extracted_files)} Success, {len(failed_files)} Failed.")
        
        return extracted_files
    
    
    
    def _log_success(self, filename, specialty_name):

        log_file = self.extract_base_dir / specialty_name / "extraction_log.txt"
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"✅ Extracted: {filename}\n")
    


    def _log_error(self, filename, specialty_name):

        error_file = self.extract_base_dir / specialty_name / "extraction_error.txt"
        with open(error_file, "a", encoding="utf-8") as f:
            f.write(f"❌ Failed: {filename}\n")