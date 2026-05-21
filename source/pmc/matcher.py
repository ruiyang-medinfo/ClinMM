import pandas as pd
import xml.etree.ElementTree as ET


def load_pmid_list(pmid_list_path):

    with open(pmid_list_path, "r") as f:
        pmid_list = [line.strip() for line in f if line.strip().isdigit()]
    print(f"PMID Number: {len(pmid_list)}")

    return pmid_list



def load_oa_list(oa_csv_path):

    oa_list = pd.read_csv(oa_csv_path)
    oa_list = oa_list.dropna(subset=["PMID"])
    oa_list["PMID"] = oa_list["PMID"].astype(int).astype(str)
    print(f"OA List Number: {oa_list.shape[0]}")
    
    return oa_list



def match_pmids_with_oa(pmid_list, oa_list):

    matched_data = oa_list[oa_list["PMID"].isin(pmid_list)].copy()
    matched_data["ftp_url"] = "https://ftp.ncbi.nlm.nih.gov/pub/pmc/" + matched_data["File"]
    print(f"Match Number: {len(matched_data)}")
    
    return matched_data



def run_matching(pmid_file, oa_csv_file):

    pmid_list = load_pmid_list(pmid_file)
    oa_list = load_oa_list(oa_csv_file)
    matched_data = match_pmids_with_oa(pmid_list, oa_list)
    
    return matched_data



def save_data(pmid_file, oa_csv_file, output_path):

    matched_data = run_matching(pmid_file, oa_csv_file)
    
    data = matched_data.rename(columns={
        "File": "file",
        "Accession ID": "PMCID"
    })
    
    columns_to_drop = ["Article Citation", "Last Updated (YYYY-MM-DD HH:MM:SS)", "License"]
    data = data.drop(columns=columns_to_drop)
    
    data.to_csv(output_path, index=False)
    
    return data