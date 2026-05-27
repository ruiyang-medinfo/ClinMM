import subprocess
import shutil
from tqdm import tqdm
from pathlib import Path


class PMCDownloader:
    def __init__(self, base_dir="data/pmc_download", retries=5):
        self.base_dir = Path(base_dir)
        self.retries = retries
        self.wget_bin = shutil.which("wget")
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def download_single_file(self, url, specialty_name, filename=None):
        if filename is None:
            filename = url.split("/")[-1]

        specialty_dir = self.base_dir / specialty_name
        specialty_dir.mkdir(exist_ok=True)

        output_path = specialty_dir / filename
        success = False

        if self.wget_bin is None:
            print("❌ wget not found. Please install wget or add it to PATH.")
            self._log_error(filename, specialty_name)
            return False

        for attempt in range(self.retries):
            try:
                cmd = [self.wget_bin, "-c", "-q", "-P", str(specialty_dir), url]
                result = subprocess.run(cmd)

                if result.returncode == 0 and output_path.exists():
                    success = True
                    self._log_success(filename, specialty_name)
                    break
                else:
                    raise RuntimeError(f"Return code: {result.returncode}")

            except Exception as e:
                print(f"❌ Attempt {attempt+1}/{self.retries} failed for {filename}. Error: {e}")

        if not success:
            self._log_error(filename, specialty_name)

        return success

    def download_by_specialty(self, matched_data, specialty_name):
        print(f"Downloading {specialty_name} files...")

        urls = matched_data["ftp_url"].tolist()
        failed_downloads = []

        for url in tqdm(urls, desc=f"Downloading {specialty_name}"):
            filename = url.split("/")[-1]
            success = self.download_single_file(url, specialty_name, filename)

            if not success:
                failed_downloads.append(url)

        print(f"{specialty_name}: {len(urls) - len(failed_downloads)}/{len(urls)} files downloaded successfully.")

        return failed_downloads

    def _log_success(self, filename, specialty_name):
        log_file = self.base_dir / specialty_name / "download_log.txt"
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"✅ Downloaded: {filename}\n")

    def _log_error(self, filename, specialty_name):
        error_file = self.base_dir / specialty_name / "error_log.txt"
        with open(error_file, "a", encoding="utf-8") as f:
            f.write(f"❌ Failed: {filename}\n")
