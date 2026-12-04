# download pretrained weights for PLB-SiteFusion
import os
from pathlib import Path
from huggingface_hub import snapshot_download

DEFAULT_TOOLS_DIR = Path(os.environ.get("PLB_SITEFUSION_TOOLS_DIR", Path(__file__).resolve().parents[1] / "tools"))

pretrain_path = { # Please modify 
    'esmfold_path': str(DEFAULT_TOOLS_DIR / 'esmfold_v1'), # esmfold path
    'ankh_path': str(DEFAULT_TOOLS_DIR / 'ankh-large'), # ankh path
    'molformer_path': str(DEFAULT_TOOLS_DIR / 'MoLFormer-XL-both-10pct'), # molformer path
}
if 'HF_MIRROR' in os.environ: # set huggingface mirror
    HF_MIRROR = os.environ['HF_MIRROR']
else:
    HF_MIRROR = "https://huggingface.co/" # If you're in China, please set https://hf-mirror.com/ 

# download pretrained weights
def download_all_weights(outpath= None, pretrain_path = None):
    if outpath is None:
        outpath = str(DEFAULT_TOOLS_DIR)

    # ESMFold
    esmfold_path = outpath + "/esmfold_v1" if pretrain_path == None else pretrain_path.get("esmfold_path")
    if esmfold_path:
        snapshot_download(
            repo_id = "facebook/esmfold_v1", 
            local_dir = esmfold_path,
            allow_patterns= "*",
            endpoint = HF_MIRROR
        )
    # Ankh-large
    ankh_path = outpath + "/ankh-large" if pretrain_path == None else pretrain_path.get("ankh_path")
    if ankh_path:
        snapshot_download(
            repo_id = "ElnaggarLab/ankh-large",
            local_dir = ankh_path,
            allow_patterns= "*",
            endpoint = HF_MIRROR
        )
    # MolFormer
    molformer_path = outpath + "/MoLFormer-XL-both-10pct" if pretrain_path == None else pretrain_path.get("molformer_path")
    if molformer_path:
        snapshot_download(
            repo_id = "ibm/MoLFormer-XL-both-10pct", 
            local_dir = molformer_path,
            allow_patterns= "*",
            endpoint = HF_MIRROR
        )
    print("All models downloaded successfully.")
    

if __name__ == "__main__":
    # set up argument parser
    import argparse
    parser = argparse.ArgumentParser(description='Download pretrained weights for PLB-SiteFusion')
    parser.add_argument("-o", "--outpath", type=str, default=str(DEFAULT_TOOLS_DIR), help='Saved path')
    parser.add_argument("-e", "--endpoint", type=str, default=HF_MIRROR, help='Huggingface endpoint')
    args = parser.parse_args()
    outpath = args.outpath
    HF_MIRROR = args.endpoint
    # download pretrained weights
    download_all_weights(outpath)
