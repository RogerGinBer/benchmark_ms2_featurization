import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import scipy
from math import isclose
import docker
from matchms import Spectrum
from matchms.exporting import save_as_mgf
from os import getcwd, remove
import os
# import subprocess
import fileinput


def add_representations(df, dir = Path("../../Data/DatasetAttributes")):
    print("Calculating regular binning")
    df["binned_binarized"] = add_regular_binning(df, 0.01, 700)
    
    print("Calculating adaptive binning")
    df["adaptive_1k_binarized"] = add_adaptive(df, dir / "adaptive_bins_1k_categories.pkl")
    df["adaptive_5k_binarized"] = add_adaptive(df, dir /"adaptive_bins_5k_categories.pkl")
    
    print("Calculating Top N")
    df["top_500"] = add_top_peaks(df, dir / "./top_500_freq_mz.pkl", binarize = False)
    df["top_1000"] = add_top_peaks(df, dir / "./top_1k_freq_mz.pkl", binarize = False)
    df["top_3000"] = add_top_peaks(df, dir / "./top_3k_freq_mz.pkl", binarize = False)
    df["top_5000"] = add_top_peaks(df, dir / "./top_5k_freq_mz.pkl", binarize = False)
    
    print("Calculating Top N Binarized")
    df["top_500_binarized"] = add_top_peaks(df, dir / "./top_500_freq_mz.pkl", binarize = True)
    df["top_1000_binarized"] = add_top_peaks(df, dir / "./top_1k_freq_mz.pkl", binarize = True)
    df["top_3000_binarized"] = add_top_peaks(df, dir / "./top_3k_freq_mz.pkl", binarize = True)
    df["top_5000_binarized"] = add_top_peaks(df, dir / "./top_5k_freq_mz.pkl", binarize = True)

    print("Calculating ANN-SoLo")
    export_mgf_from_df(df.reset_index(), "./temp.mgf")
    run_ann_solo("temp.mgf", 100, "temp_annsolo_100.pkl")
    run_ann_solo("temp.mgf", 300, "temp_annsolo_300.pkl")
    run_ann_solo("temp.mgf", 500, "temp_annsolo_500.pkl")
    run_ann_solo("temp.mgf", 1000, "temp_annsolo_1000.pkl")
    run_ann_solo("temp.mgf", 3000, "temp_annsolo_3000.pkl")
    run_ann_solo("temp.mgf", 5000, "temp_annsolo_5000.pkl")
    df["ANN-SoLo_100"] = add_ann_solo("./ANN-SoLo/outputs/temp_annsolo_100.pkl")
    df["ANN-SoLo_300"] = add_ann_solo("./ANN-SoLo/outputs/temp_annsolo_300.pkl")
    df["ANN-SoLo_500"] = add_ann_solo("./ANN-SoLo/outputs/temp_annsolo_500.pkl")
    df["ANN-SoLo_1000"] = add_ann_solo("./ANN-SoLo/outputs/temp_annsolo_1000.pkl")
    df["ANN-SoLo_3000"] = add_ann_solo("./ANN-SoLo/outputs/temp_annsolo_3000.pkl")
    df["ANN-SoLo_5000"] = add_ann_solo("./ANN-SoLo/outputs/temp_annsolo_5000.pkl")

    print("Calculating MS2DeepScore")
    df["MS2DS_500"] = add_ms2deepscore(df, model_path="./MS2DeepScore/ms2deepscore_model.pt", out_path="./temp_ms2ds.pkl")

    print("Calculating Spec2Vec")
    df["Spec2Vec_300"] = add_spec2vec("temp.mgf", out_path = "./temp_s2v.pkl", model_path = "./Spec2Vec/Model_v2_2025/150225_Spec2Vec_pos_CleanedLibraries.model")
    
    print("Calculating DreaMS")
    df["DreaMS_1024"] = add_dreams("temp.mgf", out_path = "./temp_dreams.pkl")
    
    print("Calculating SpecEmbedding")
    df["SpecEmbedding_512"] = add_specembedding("temp.mgf", out_path = "./temp_se.pkl")

    #Clean up temporary files
    os.remove("temp.mgf") 
    os.remove("./temp_ms2ds.pkl") 
    os.remove("./temp_s2v.pkl") 
    os.remove("./temp_dreams.pkl")
    os.remove("./temp_se.pkl") 

    return df

def export_mgf_from_df (df, out_path="temp.mgf"):
    specs = []
    for index, row in df.iterrows():
        spectrum = Spectrum(mz=np.array(row["mz"], dtype="float"),
                            intensities=np.array(row["intensity"], dtype="float"),
                            metadata={
                                    "TITLE": row['identifier'],
                                    "RTINSECONDS": index,
                                    "charge": 1,
                                    "PEPMASS": row["precursor_mz"]}, metadata_harmonization=False)
        specs.append(spectrum)
    save_as_mgf(specs, out_path, file_mode="w")
    for line in fileinput.input(out_path, inplace=True):
        #I hate to edit metadata manually, but I see no other option
        print(line.replace("RETENTION_TIME", "RTINSECONDS"), end="")
    
def run_ann_solo (mgf_filename, n=100, out_path="./ann_solo_100.pkl"):
    client = docker.from_env()
    client.containers.run("ann-solo:latest",
                          "python /app/ANN-SoLo/process_file.py " + "/app/" + mgf_filename + " " + str(n) + " " + out_path,
                          volumes = [getcwd()+":/app"],
                          detach=False)
    
def add_ann_solo (path):
    vecs = pd.read_pickle(path)
    output = [scipy.sparse.csr_matrix(x) for x in vecs]
    return output

def add_ms2deepscore (df, model_path = "./MS2DeepScore/ms2deepscore_model.pt", out_path="./temp_ms2ds.pkl"):
    df.loc[:, ["mz","intensity", "identifier", "precursor_mz"]].to_pickle("./input_ms2ds.pkl")
    client = docker.from_env()
    client.containers.run("ms2deepscore:latest",
                          "python /app/MS2DeepScore/process_file.py " + "/app/input_ms2ds.pkl"+ " /app/" + model_path + " /app/" + out_path,
                          volumes = [getcwd()+":/app"],
                          detach=False)
    ms2ds_embeddings = pd.read_pickle(out_path)
    return ms2ds_embeddings

def add_spec2vec (mgf_filename, out_path = "./temp_s2v.pkl", model_path = "./Spec2Vec/Model_v2_2025/150225_Spec2Vec_pos_CleanedLibraries.model"):
    client = docker.from_env()
    client.containers.run("spec2vec:latest",
                          "python /app/Spec2Vec/process_file.py " + "/app/" + model_path + " /app/" + mgf_filename  + " /app/" + out_path,
                          volumes = [getcwd()+":/app"],
                          detach=False)
    s2v_embeddings = pd.read_pickle(out_path)
    return(s2v_embeddings)
    
def add_dreams(mgf_filename, out_path = "./temp_dreams.pkl"):
    client = docker.from_env()
    client.containers.run("dreams:latest",
                          ['bash','-c', "conda init bash && . ~/.bashrc && conda activate dreams && python /app/DreaMS/process_file.py " +" /app/" + mgf_filename  + " /app/" + out_path],
                          volumes = [getcwd()+":/app"],
                          detach=False)
    dreams_embeddings = pd.read_pickle(out_path)
    return(dreams_embeddings)

def add_specembedding(mgf_filename, out_path = "./temp_se.pkl"):
    client = docker.from_env()
    client.containers.run("specembedding:latest",
                          ['sh','-c', "pip install pandas numba matchms && python /app/SpecEmbedding/process_file.py " + "/app/" + mgf_filename + " /app/" + out_path],
                          volumes = [getcwd()+":/app"],
                          detach=False)
    se_embeddings =  pd.read_pickle(out_path)
    return se_embeddings

def group_mz_and_sum_intensities(mz, int, tolerance=0.01):
    combined_data = sorted(zip(mz, int), key=lambda x: x[0])
    grouped_data = []

    current_group = [combined_data[0]]

    for i in range(1, len(combined_data)):
        if abs(combined_data[i][0] - combined_data[i-1][0]) <= tolerance:
            current_group.append(combined_data[i])
        else:
            mz_mean = sum(mz for mz, _ in current_group) / len(current_group)
            intensity_sum = sum(intensity for _, intensity in current_group)
            grouped_data.append((round(mz_mean / tolerance, 0) * tolerance, intensity_sum))
            current_group = [combined_data[i]]

    if current_group:
        mz_mean = sum(mz for mz, _ in current_group) / len(current_group)
        intensity_sum = sum(intensity for _, intensity in current_group)
        grouped_data.append((round(mz_mean, 3), intensity_sum))

    return grouped_data

def bin_masses(df, tolerance=0.01):
    f_up_mz = []
    f_up_ints = []
    for i in range(len(df)):
        grouped_data = group_mz_and_sum_intensities(df['mz'].iloc[i], df['intensity'].iloc[i], tolerance)
        up_mz = []
        up_ints = []
        for group in grouped_data:
            up_mz.append(group[0])
            up_ints.append(group[1])
        f_up_mz.append(up_mz)
        f_up_ints.append(up_ints)

    df['mz'] = f_up_mz
    df['intensity'] = f_up_ints
    return df

def normalize_intensity_max(df, max_val=100):
    #Normalize intensities to a maximum value of 100
    df["intensity"] = df["intensity"].apply(lambda x: [i / max(x) * max_val for i in x])
    return df

def add_regular_binning(df, bin_size=0.01, max_mz=700):
    new_spec=[]
    for i in range(len(df)):
        spec = align_spectra_binarized(bin_size, max_mz, df["mz"].iloc[i])
        new_spec.append(spec)
    return new_spec

def align_spectra_binarized(bin_size, max_mz, row):
    bin_edges = np.arange(0, max_mz + bin_size, bin_size)
    hist, _ = np.histogram(row, bins=bin_edges)
    result=scipy.sparse.csr_matrix(hist)
    return result

def add_adaptive(df, path = "adaptive_bins_1k_categories.pkl"):
    with open(path, "rb") as f:
        adaptive_bins = pickle.load(f)
    new_spec = []
    for i in range(len(df)):
        spec = [1 if x else 0 for x in pd.cut(df["mz"].iloc[i], bins=adaptive_bins).value_counts()]
        new_spec.append(scipy.sparse.csr_matrix(spec))
    return new_spec

def subset_spectra(mz, intensity, target_mz, binarize = False):
    int_vec = np.zeros(len(target_mz))
    mz_idx = [(i, np.where(np.isclose(target_mz, mz_value))) for i, mz_value in enumerate(mz) if mz_value in target_mz]
    if len(mz_idx):
        for i in range(len(mz_idx)):
            if binarize:
                int_vec[mz_idx[i][1]] = 1
            else:
                int_vec[mz_idx[i][1]] = intensity[mz_idx[i][0]]
    return int_vec

def add_top_peaks(df, path = "./top_500_freq_mz.pkl", binarize = False):
    top_peaks = pd.read_pickle(path)
    new_spec=[]
    for i in range(len(df)):
        spec = subset_spectra(df["mz"].iloc[i], df["intensity"].iloc[i], top_peaks.index.sort_values(), binarize=binarize)
        new_spec.append(scipy.sparse.csr_matrix(spec))
    return new_spec
    