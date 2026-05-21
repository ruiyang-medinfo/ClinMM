import shutil
from tqdm import tqdm
from pathlib import Path
from PIL import Image

class PMCChecker:
    
    def __init__(self, output_base_dir="data/pmc_check", min_width=336, min_height=336):

        self.output_base_dir = Path(output_base_dir)
        self.output_base_dir.mkdir(parents=True, exist_ok=True)
        
        self.image_extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
        self.video_extensions = {".mp4", ".avi", ".mov", ".wmv", ".flv", ".mkv", ".webm"}
        
        self.min_width = int(min_width)
        self.min_height = int(min_height)
    
    
    
    def check_single_folder(self, folder):

        path = Path(folder)
        
        image_count = 0
        
        has_videos = False
        any_low_img = False
        
        for file_path in path.rglob("*"):
            
            if file_path.is_file():
                file_ext = file_path.suffix.lower()

                if file_ext in self.video_extensions:
                    has_videos = True
                    break
                
                if file_ext in self.image_extensions:
                    
                    try:
                        with Image.open(file_path) as im:
                            w, h = im.size
                        image_count += 1
                        
                        if w < self.min_width or h < self.min_height:
                            any_low_img = True
                            
                    except Exception:
                        pass
        
        return has_videos, any_low_img, image_count
    


    def copy_folder(self, source_folder, dest_folder):

        try:
            if dest_folder.exists():
                shutil.rmtree(dest_folder)
            
            shutil.copytree(source_folder, dest_folder)
            return True
            
        except Exception as e:
            print(f"❌ Copy Failed: {source_folder.name}, Error: {e}")
            return False
    


    def check_by_specialty(self, extracted_dir, specialty_name):

        extracted_path = Path(extracted_dir) / specialty_name
        high_dir = self.output_base_dir / specialty_name / "high_resolution"
        low_dir  = self.output_base_dir / specialty_name / "low_resolution"
        high_dir.mkdir(parents=True, exist_ok=True)
        low_dir.mkdir(parents=True, exist_ok=True)
        
        folders = [d for d in extracted_path.iterdir() if d.is_dir()]
        
        if not folders:
            print(f"❌ No Folders Found in {extracted_path}.")
            return []
        
        kept_high = []
        kept_low = []
        excluded_no_images = 0
        excluded_has_videos = 0
        copy_errors = 0
        
        for folder in tqdm(folders, desc=f"Checking {specialty_name}"):
            
            has_videos, any_low_img, image_count = self.check_single_folder(folder)
            
            if has_videos:
                excluded_has_videos += 1
                self._log_excluded(folder.name, "has_videos", specialty_name, {
                    "image_count": image_count
                })
                continue
            
            if image_count == 0:
                excluded_no_images += 1
                self._log_excluded(folder.name, "no_images", specialty_name, {
                    "image_count": image_count
                })
                continue


            if any_low_img:
                dest_folder = low_dir / folder.name
                if self.copy_folder(folder, dest_folder):
                    kept_low.append(folder.name)
                    self._log_kept(folder.name, "low_resolution", specialty_name, {
                        "image_count": image_count
                    })
                else:
                    copy_errors += 1
                    
            else:
                dest_folder = high_dir / folder.name
                if self.copy_folder(folder, dest_folder):
                    kept_high.append(folder.name)
                    self._log_kept(folder.name, "high_resolution", specialty_name, {
                        "image_count": image_count
                    })
                else:
                    copy_errors += 1
                    
        total_processed = len(folders)
        total_kept = len(kept_high) + len(kept_low)
        total_excluded = excluded_has_videos + excluded_no_images
        
        print(f"\nCheck Complete for {specialty_name}:")
        print(f"Total Cases: {total_processed}")
        print(f" ✅ Kept: {total_kept}")
        print(f"    - High Resolution: {len(kept_high)}") 
        print(f"    - Low Resolution: {len(kept_low)}")
        print(f"  ❌ Excluded: {total_excluded}")
        print(f"    - Has Videos: {excluded_has_videos}")
        print(f"    - No Images: {excluded_no_images}")
        

        return {
            "kept_high": kept_high,
            "kept_low": kept_low,
            "skipped_video": excluded_has_videos,
            "skipped_no_images": excluded_no_images,
            "copy_errors": copy_errors,
        }
    
    
    
    def _log_kept(self, name, bucket, specialty_name, stats):
    
        log_file = self.output_base_dir / specialty_name / f"check_{bucket}.txt"
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"✅ {bucket}: {name} ({stats['image_count']} images)\n")
  
    
    
    def _log_excluded(self, name, reason, specialty_name, stats):

        log_file = self.output_base_dir / specialty_name / "check_excluded.txt"
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"❌ Excluded: {name} (reason: {reason})\n")