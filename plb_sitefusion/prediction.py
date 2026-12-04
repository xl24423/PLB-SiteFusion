import argparse
import gc
import os
import shutil
import pickle as pkl
import pandas as pd
import requests
import torch
from tqdm import tqdm
from .utils import *
from scipy.spatial import cKDTree
from Bio.PDB.DSSP import DSSP
from Bio import SeqIO
from lxml import etree
from Bio.PDB.ResidueDepth import get_surface
from .model import PLBSiteFusion
from .readData import LoadData
from .config import nn_config, pretrain_path, tool_dir
from torch.utils.data import DataLoader
from torch import nn
from transformers import AutoModel, AutoTokenizer, EsmForProteinFolding
from Bio.PDB import PDBParser
from .download_weights import download_all_weights
from ast import literal_eval


def effective_ligand_dim(cfg=nn_config):
    return cfg['ligand_dim']


# msms
def getMSMS(pdb_path, msms_path=None):
    """
    Args:
        pdb_file (str): 蛋白质结构文件路径
    """
    msms_path = str(tool_dir / 'msms') if msms_path is None else msms_path
    for pdb_file_name in tqdm(os.listdir(pdb_path),desc='MSMS running',ncols=80,unit='proteins'):
        pdb_file = pdb_path+pdb_file_name
        save_file = pdb_file.replace('.pdb','.npy').replace('pdb','pos')
        if os.path.exists(save_file):
            continue
        parser = PDBParser(QUIET=True)
        X = []
        chain_atom = ['N', 'CA', 'C', 'O']
        model = parser.get_structure('model', pdb_file)[0]
        chain = next(model.get_chains())
        try:
            surf = get_surface(chain,MSMS=msms_path)
            surf_tree = cKDTree(surf)
        except:
            surf = np.empty(0)
        for residue in chain:
            line = []
            atoms_coord = np.array([atom.get_coord() for atom in residue])
            if surf.size != 0:
                dist, _ = surf_tree.query(atoms_coord)
                closest_atom = np.argmin(dist)
                closest_pos = atoms_coord[closest_atom]
            else:
                closest_pos = atoms_coord[-1]
            atoms = list(residue.get_atoms())
            ca_pos= residue['CA'].get_coord() if 'CA' in residue else residue.child_list[0].get_coord()
            pos_s = 0
            un_s = 0
            for atom in atoms:
                if atom.name in chain_atom:
                    line.append(atom.get_coord())
                else:
                    pos_s += calMass(atom,True)
                    un_s += calMass(atom,False)
            # 此处line应该等于4
            if len(line) != 4:
                line = line + [list(ca_pos)]*(4-len(line))
            if un_s == 0:
                R_pos = ca_pos
            else:
                R_pos = pos_s / un_s
            line.append(R_pos)  
            line.append(closest_pos) # 加入最近点的残基信息
            X.append(line) 
        np.save(save_file, X)

# dssp
def getDSSP(pdb_path, dssp_path=None): # get dssp feature
    dssp_path = str(tool_dir / 'mkdssp') if dssp_path is None else dssp_path
    mapSS = {' ':[0,0,0,0,0,0,0,0,0],
             '-':[1,0,0,0,0,0,0,0,0],
             'H':[0,1,0,0,0,0,0,0,0],
             'B':[0,0,1,0,0,0,0,0,0],
             'E':[0,0,0,1,0,0,0,0,0],
             'G':[0,0,0,0,1,0,0,0,0],
             'I':[0,0,0,0,0,1,0,0,0],
             'P':[0,0,0,0,0,0,1,0,0],
             'T':[0,0,0,0,0,0,0,1,0],
             'S':[0,0,0,0,0,0,0,0,1]}
    p = PDBParser(QUIET=True)
    for pdb_file_name in tqdm(os.listdir(pdb_path),desc='DSSP running',ncols=80,unit='proteins'):
        pdb_file = pdb_path+pdb_file_name
        save_file = pdb_file.replace('.pdb','.npy').replace('pdb','dssp')
        if os.path.exists(save_file):
            continue
        structure = p.get_structure("tmp", pdb_file)
        model = structure[0]
        try:
            dssp = DSSP(model, pdb_file, dssp=dssp_path)
            keys = list(dssp.keys())
        except:
            keys = []
        res_np = []
        for chain in model:
            for residue in chain:
                res_key = (chain.id,(' ', residue.id[1], residue.id[2]))
                if res_key in keys:
                    tuple_dssp = dssp[res_key]
                    res_np.append(mapSS[tuple_dssp[2]] + list(tuple_dssp[3:]))
                else:
                    res_np.append(np.zeros(20))
        res_data = np.array(res_np)
        if res_data.dtype == '<U32':
            res_data = np.where(res_data == 'NA', 0, res_data).astype(np.float32)
        np.save(save_file, np.array(res_np))

# get precomputed protein language model embeddings
def getEmbed(fasta_file, embed_path=None, device='cuda', out_path='./'):
    sequences = list(SeqIO.parse(fasta_file, "fasta"))
    feature_name = nn_config.get('protein_lm_name', 'ankh')
    source_dir = embed_path or nn_config.get('protein_lm_dir')
    if not source_dir or not os.path.isdir(source_dir):
        raise FileNotFoundError(
            f'{feature_name} feature dir does not exist: {source_dir}. '
            'Update protein_lm_feature_dirs in scripts/config.py.'
        )

    os.makedirs(out_path, exist_ok=True)
    if len(sequences) == len([f for f in os.listdir(out_path) if f.endswith('.npy')]):
        print(f'The number of proteins is consistent with the number of {feature_name} files, so feature copying is not required.')
        return

    for record in tqdm(sequences, desc=f'{feature_name} feature copying', ncols=80, unit='proteins'):
        target_file = os.path.join(out_path, f'{record.id}.npy')
        if os.path.exists(target_file):
            continue
        source_file = os.path.join(source_dir, f'{record.id}.npy')
        if not os.path.exists(source_file):
            raise FileNotFoundError(f'Missing {feature_name} feature: {source_file}')
        shutil.copy(source_file, target_file)
    
def downloadLigand(name):
    pdb_url = f'https://www.rcsb.org/ligand/{name}'
    response = requests.get(pdb_url)
    # 使用xpath获取信息
    html_content = response.content
    tree = etree.HTML(html_content)
    smiles= tree.xpath('//tr[@id="chemicalIsomeric"]/td/text()')[0]
    return smiles

def getMolEmbed(fasta_file, smiles_file=None, mol_path=None, device='cuda'):
    mol_path = pretrain_path['molformer_path'] if mol_path is None else mol_path
    target_pkl = fasta_file.replace('protein.fa','ligand.pkl')
    if os.path.exists(target_pkl):
        return
    if smiles_file and os.path.exists(smiles_file):
        with open(smiles_file,'r') as f:
            smiles_dict = {line.split()[0]:line.split()[1] for line in f}
        if os.path.abspath(smiles_file) != os.path.abspath(fasta_file.replace('protein.fa','smiles.txt')):
            shutil.copy(smiles_file,fasta_file.replace('protein.fa','smiles.txt'))
    else:
        name_list = readDataList(fasta_file) 
        # 去重复
        lig_list = list(set([lig for _,lig in name_list]))
        smiles_dict = {}
        smiles_str = ''
        for lig_name in tqdm(lig_list,desc='downloading smiles from RCSB',ncols=80,unit='molecules'):
            smiles = downloadLigand(lig_name)
            smiles_dict[lig_name] = smiles
            smiles_str += f'{lig_name} {smiles}\n'
        writeText(fasta_file.replace('protein.fa','smiles.txt'),smiles_str)
        
    model = AutoModel.from_pretrained(mol_path, deterministic_eval=True, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(mol_path, trust_remote_code=True)
    model.to(device)
    res_dict = {}
    for smiles_name in tqdm(smiles_dict,desc='MolFormer running',ncols=80,unit='molecules'):
        smiles = smiles_dict[smiles_name]
        with torch.no_grad():
            inputs = tokenizer(smiles, padding=True, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            pooler = outputs.pooler_output.cpu().numpy()
            res_dict[smiles_name] = pooler
    # 保存文件
    with open(fasta_file.replace('protein.fa','ligand.pkl'), 'wb') as f:
        pkl.dump(res_dict, f)
    del model
    gc.collect()

def prepareLigandSmiles(fasta_file, smiles_file=None):
    target_file = fasta_file.replace('protein.fa', 'smiles.txt')
    if smiles_file and os.path.exists(smiles_file):
        if os.path.abspath(smiles_file) != os.path.abspath(target_file):
            shutil.copy(smiles_file, target_file)
        return

    name_list = readDataList(fasta_file)
    lig_list = list(set([lig for _, lig in name_list]))
    smiles_str = ''
    for lig_name in tqdm(lig_list, desc='downloading smiles from RCSB', ncols=80, unit='molecules'):
        smiles_str += f'{lig_name} {downloadLigand(lig_name)}\n'
    writeText(target_file, smiles_str)
    
def getESMFold(fasta_file, fold_path=None, out_path='./', device='cuda'):
    fold_path = pretrain_path['esmfold_path'] if fold_path is None else fold_path
    # 提前判断
    sequences = list(SeqIO.parse(fasta_file, "fasta"))
    flag = True
    for record in sequences:
        if not os.path.exists(out_path+record.id+'.pdb'):
            flag = False
            break
    if flag:
        print('The number of proteins is consistent with the number of pdb files, so ESMFold prediction is not required.')
        return
    # 如果不存在则创建
    tokenizer = AutoTokenizer.from_pretrained(fold_path)
    model = EsmForProteinFolding.from_pretrained(fold_path, low_cpu_mem_usage=True)
    model = model.eval()
    model.esm = model.esm.half()
    model = model.to(device)
    
    for record in tqdm(sequences, desc='ESMFold running', ncols=80, unit='proteins'):
        if os.path.exists(out_path+record.id+'.pdb'):
            continue
        tokenized_input = tokenizer([str(record.seq)], return_tensors="pt", add_special_tokens=False)['input_ids']
        tokenized_input = tokenized_input.to(device)
        with torch.no_grad():
            output = model(tokenized_input)
        pdb = convert_outputs_to_pdb(output)
        with open(out_path+record.id+'.pdb', "w") as f:
            f.write(''.join(pdb))
    del model
    gc.collect()
    
def getReprDict(path, repr_path):
    with open(path + '/ligand.pkl', 'rb') as f:
        ligand_dict = pkl.load(f)
    with open(repr_path, 'rb') as f:
        repr_dict = pkl.load(f)
    repr_dict['protein_lm_max_repr'] = nn_config['protein_lm_max_repr']
    repr_dict['protein_lm_min_repr'] = nn_config['protein_lm_min_repr']
    return ligand_dict, repr_dict
    with open(path+'/ligand.pkl','rb') as f:# 配体嵌入
        ligand_dict = pkl.load(f)
    with open(repr_path,'rb') as f:
        repr_dict = pkl.load(f)
    repr_dict['protein_lm_max_repr'] = nn_config['protein_lm_max_repr']
    repr_dict['protein_lm_min_repr'] = nn_config['protein_lm_min_repr']
    return ligand_dict, repr_dict  
  
def prediction(fasta_path,batch_size=5,device_ids=[0],out_path='./',model_path='../model/Unseen/'):
    run_device = f'cuda:{device_ids[0]}'
    # 加载模型
    models = []
    for fold in range(5):
        ckpt_path = model_path + 'fold%s.ckpt' % fold
        state_dict = torch.load(ckpt_path, run_device)
        model = PLBSiteFusion(
        rfeat_dim=nn_config['rfeat_dim'], ligand_dim=effective_ligand_dim(), hidden_dim=nn_config['hidden_dim'], heads=nn_config['heads'], augment_eps=nn_config['augment_eps'], 
        rbf_num=nn_config['rbf_num'],top_k=nn_config['top_k'], attn_drop=nn_config['attn_drop'], dropout=nn_config['dropout'], num_layers=nn_config['num_layers'],
        pose_dim=nn_config.get('pose_geom_dim', 80),
        rfeat_hidden_dim=nn_config.get('rfeat_hidden_dim', None), rfeat_dropout=nn_config.get('rfeat_dropout', nn_config.get('dropout', 0.0)),
        conservation_dim=nn_config.get('conservation_dim', 8),
        conservation_alpha=nn_config.get('conservation_alpha', 0.05),
        conservation_alpha_max=nn_config.get('conservation_alpha_max', 0.1),
        conservation_dropout=nn_config.get('conservation_dropout', 0.1),
        use_pose_geom=nn_config.get('use_pose_geom', True),
        use_pose_chem=nn_config.get('use_pose_chem', True),
        ).to(run_device)
        model = nn.DataParallel(model,device_ids=device_ids)
        model.load_state_dict(state_dict)
        model.eval()
        models.append(model)
    ligand_dict, repr_dict = getReprDict(out_path, repr_path=str(tool_dir / 'repr.pkl'))
    fa_dict = SeqIO.to_dict(SeqIO.parse(fasta_path, "fasta"))
    seq_dict = {record.id: str(record.seq) for record in fa_dict.values()}
    with open(out_path+'/smiles.txt','r') as f:
        smiles_dict = {line.split()[0]:line.split()[1] for line in f}
        
    test_list = readDataList(fasta_path)
    test_data = LoadData(name_list=test_list,
                         proj_dir=out_path,
                         lig_dict=ligand_dict,
                         repr_dict=repr_dict,
                         seq_dict=seq_dict)
    test_loader = DataLoader(test_data, batch_size=batch_size, collate_fn=test_data.collate_fn,shuffle=False,drop_last=False)
    
    df = pd.DataFrame(columns=['Protein Name','Protein Sequence','Ligand Name','Ligand SMILES','Binding Site Probability'])
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='PLB-SiteFusion running', ncols=80, unit='batches'):
            names, ligs = batch[0], batch[1]
            tensors = [tensor.to(run_device) for tensor in batch[2:]]
            if len(tensors) == 4:
                rfeat, ligand, xyz, mask = tensors
                pose_feat = None
                conservation_feat = None
            elif len(tensors) == 5:
                rfeat, ligand, xyz, extra, mask = tensors
                if int(extra.shape[-1]) == nn_config.get('pose_geom_dim', 80):
                    pose_feat = extra
                    conservation_feat = None
                else:
                    pose_feat = None
                    conservation_feat = extra
            elif len(tensors) == 6:
                rfeat, ligand, xyz, pose_feat, conservation_feat, mask = tensors
            else:
                raise ValueError(f'Unexpected prediction batch length: {len(batch)}')
            logits = [
                model(
                    rfeat,
                    ligand,
                    xyz,
                    mask,
                    pose_geom_feat=pose_feat,
                    conservation_feat=conservation_feat,
                ).sigmoid()
                for model in models
            ]
            logits = torch.stack(logits,0).mean(0)
            logits = logits.half()
            logits = logits.cpu().detach().numpy()
            # 转换为float64
            for idx,logit in enumerate(logits):
                df = pd.concat([df,pd.DataFrame([[names[idx], str(fa_dict[names[idx]].seq), 
                ligs[idx], smiles_dict[ligs[idx]],list(logit[:mask[idx].sum()])]],columns=df.columns)])
    # 按顺序保存为csv文件
    df.to_csv(out_path+'/RESULT.csv',index=False)

def cluster_residues(out_path=""):
    from sklearn.cluster import MeanShift
    from Bio.PDB import PDBIO, Select
    class PocketSelect(Select):
        def __init__(self, pocket):
            self.pocket = pocket
        def accept_residue(self, residue):
            return residue.get_id() in self.pocket
    ms = MeanShift(bandwidth=12.0)
    parser = PDBParser(QUIET=1)
    io = PDBIO()
    
    pred_site_df = pd.read_csv(f"{out_path}/RESULT.csv", na_filter=False, converters={"Binding Site Probability": literal_eval})
    pdb_path = f"{out_path}/pdb/"
    pkt_path = f"{out_path}/pocket/"
    os.makedirs(pkt_path, exist_ok=True)
    
    site_center_df = pd.DataFrame(columns=['Protein Name', 'Ligand Name', 'Binding Site Center'])
    for idx, row in tqdm(pred_site_df.iterrows(), desc='Clustering residues', ncols=80, unit='proteins'):
        prot_name = row['Protein Name']
        ligd_name = row['Ligand Name']
        bind_resi = row["Binding Site Probability"]
        bind_resi = [1 if resi > 0.48 else 0 for resi in bind_resi]
        pdb_structure = parser.get_structure(prot_name, os.path.join(pdb_path ,f"{prot_name}.pdb"))
        residues = list(pdb_structure.get_residues())
        pocket = set()
        for idx, res in enumerate(residues): 
            if bind_resi[idx] == 1: pocket.add(res.get_id())
        io.set_structure(pdb_structure)
        io.save(os.path.join(pkt_path, f"{prot_name}_{ligd_name}.pdb"), select=PocketSelect(pocket))
        
        pkt_structure = parser.get_structure(f"{prot_name}_{ligd_name}", os.path.join(pkt_path, f"{prot_name}_{ligd_name}.pdb"))
        atoms = list(pkt_structure.get_atoms())
        coords = np.array([atom.coord for atom in atoms])
        ms.fit(coords)
        cluster_label = ms.labels_
        cluster_centers = np.array([coords[cluster_label == i].mean(axis=0) for i in range(cluster_label.max() + 1)])
        site_center_df = pd.concat([site_center_df, pd.DataFrame({'Protein Name': [prot_name], 'Ligand Name': [ligd_name], 'Binding Site Center': [cluster_centers.tolist()]})], ignore_index=True)
    site_center_df.to_csv(os.path.join(out_path, 'site_centers.csv'), index=False)
                
def SetParser(parser_args):
    # 如果不存在预训练的模型，则下载到config的模型路径
    download_all_weights(pretrain_path = pretrain_path)
    gpus = parser_args.gpu_id
    run_device = f'cuda:{gpus[0]}' if torch.cuda.is_available() else 'cpu'
    # # 创建输出文件夹
    protein_lm_name = nn_config.get('protein_lm_name', 'ankh')
    os.makedirs(parser_args.outpath, exist_ok = True), os.makedirs(parser_args.outpath+'/pdb/', exist_ok = True), os.makedirs(parser_args.outpath+f'/{protein_lm_name}', exist_ok = True)
    os.makedirs(parser_args.outpath+'/dssp/', exist_ok = True), os.makedirs(parser_args.outpath+'/pos/', exist_ok = True)
    # 判断pdbpath是否存在
    if parser_args.input_pdbpath:
        if not os.path.exists(parser_args.input_pdbpath):
            raise FileNotFoundError(f'pdb path {parser_args.input_pdbpath} does not exist!')
        # 从pdb路径提取fasta文件中有的蛋白质
        name_list = readDataList(parser_args.input_fasta)
        for prot,_ in name_list:
            if os.path.exists(parser_args.input_pdbpath+f'/{prot}.pdb') and os.path.abspath(parser_args.input_pdbpath+f'/{prot}.pdb') != os.path.abspath(parser_args.outpath+'/pdb/'+f'{prot}.pdb'):
                shutil.copy(parser_args.input_pdbpath+f'/{prot}.pdb',parser_args.outpath+'/pdb/')
    #使用esmfold生成pdb文件 or 生成没有pdb的文件
    getESMFold(parser_args.input_fasta, fold_path=pretrain_path['esmfold_path'], out_path=parser_args.outpath+'/pdb/', device=run_device)
    parser_args.input_pdbpath = parser_args.outpath+'/pdb/'
    
    # # 提取DSSP和MSMS
    getDSSP(parser_args.input_pdbpath)
    getMSMS(parser_args.input_pdbpath)
    if os.path.abspath(parser_args.input_fasta) != os.path.abspath(parser_args.outpath+'/protein.fa'):
        shutil.copy(parser_args.input_fasta, parser_args.outpath+'/protein.fa')
    parser_args.input_fasta = parser_args.outpath+'/protein.fa'
    
    # use precomputed protein language model features
    getEmbed(parser_args.input_fasta, embed_path=pretrain_path['protein_lm_dir'], device=run_device, out_path=parser_args.outpath+f'/{protein_lm_name}/')
    getMolEmbed(parser_args.input_fasta, smiles_file=parser_args.input_ligand, mol_path=pretrain_path['molformer_path'], device=run_device)
    
    prediction(parser_args.input_fasta,batch_size=parser_args.batch, device_ids=gpus, out_path=parser_args.outpath)
    # based on DS3, threshold 0.48
    if args.cluster:
        cluster_residues(parser_args.outpath)
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='predict protein ligand binding site, you can input PDB file and protein sequence! Good Luck!')
    
    parser.add_argument("-if", "--input_fasta", type = str, help = "Input fasta file, if you enter a fasta file, you are not allowed to enter a protein structure", required=True)
    parser.add_argument("-ip", "--input_pdbpath", type = str, help = "Input a pdb path, proteins that have PDB files will no longer use ESMFold for prediction.")
    parser.add_argument("-il", "--input_ligand", type= str, default='', help = "Input the lignad smiles file, like prot_name lig_name. Please use the RCSB standard ligand representation.")
    parser.add_argument('--cluster', action='store_true', default=False, help='Perform clustering on residues and output the binding site center.')
    parser.add_argument("-op", "--outpath", type = str, default='./output/',help = "Output path to save intermediate files and final predictions") #保存对于配体的结合概率

    parser.add_argument("-b", "--batch", type = int, default = 1, help = "Batch size of the model prediction")
    parser.add_argument("-g", "--gpu_id", default = [0], nargs='+', help = "The GPU id used for feature extraction and binding site prediction, can parallel!")
    
    args = parser.parse_args()
    args = SetParser(args)

    
