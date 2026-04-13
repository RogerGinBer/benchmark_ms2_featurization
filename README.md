## Benchmarking MS/MS spectral featurization methods

### Introduction

This repository serves as companion to the upcoming article to be published in JASMS, which focuses on comparing different strategies for MS/MS featurization to train ML models used in molecular structure annotation tasks.

All results and figures shown in the article can be reproduced using the Jupyter notebooks  in the `/Code` subfolder. Since large datasets (several GBs) are needed to run the analysis, a separate `/Data` subfolder has to be downloaded from the Zenodo repository https://doi.org/10.5281/zenodo.17866068 and copied into this repository root. 

Also, the folders in `/Data` named `ANN_SoLo`, `Spec2Vec`, `MS2DeepScore`, `SpecEmbedding` and `DreaMS` must be cut/copied to `/Code/data_preprocessing`, as they contain the corresponding models used for featurization.

In summary, the folder structure should be arranged like this:
```
-/benchmark_ms2_featurization
    - /Code
        - /data_preprocessing
            -  CalculateMol2Vec.ipynb
            -  PreprocessSpectraverse.ipynb
            -  ANN_SoLo
            -  Spec2Vec
            -  ...
        - ...
    - /Data
        - /Datasets
            - /casmi_metadata_pos.csv
            - ...
        - /DatsetAttributes
        - ...
    - README.md (this document)
```


### Setting the work environment 

We used a conda environment to facilitate reproducibility: 

```
conda env create -f environment.yml -n benchmark_ms2 
conda activate benchmark_ms2
```

The above configuration was last successfully tested on April 2026. If for some reason version incompatibilities arise in the future or the precise package versions become unavailable, the ipynb scripts require `matchms`, `numpy`, `pandas`, `scipy`, `torch` (PyTorch, either CUDA or CPU versions, depending on your hardware), `docker-py`, `matplotlib` and `seaborn`. 
If using CUDA,  may need to adjust the CUDA version of the Pytorch package to your installed version (ie. change --extra-url inside the file `environment.yml` from `cu121` to your version code).

#### Calculating spectral features

In order to calculate the different spectral features from the MS/MS spectra, a functioning installation of ANN-SoLo, Spec2Vec, MS2DeepScore, SpecEmbedding and DreaMS is needed. Since the package dependencies of these tools are mutually incompatible, we have opted to use Docker containers to isolate their dependencies and simplify their usage.

The corresponding dockerfiles are present within each tool's folder (copied from `/Data` in a previous step), and the images can be built with:

```
docker build -t image_name ./path/to/dockerfile
```
 
Specifically, the image names must match those specified in the `/Code/data_preprocessing/utils.py` script: `ann-solo`, `ms2deepscore`, `spec2vec` `specembedding` and `dreams`.


We also provide the MassSpecGym and Spectraverse datasets along with their pre-calculated spectral feature vectors in `/Data/DatasetAttributes/` using the suffix `_representations`.

### Running the analysis

The analysis are split into three subfolders, which should be run sequentially: data preprocessing (organizing the raw datasets and calculating spectral features), training the models and evaluating their performance against their corresponding test folds and against CASMI22.

For example, for reproducing the results with Spectraverse, the following notebooks must be run sequentially:

```
/Code/data_preprocessing/PreprocessSpectraverse.ipynb
/Code/data_proprocessing/CalculateMol2Vec.ipynb
/Code/model_training/TrainSpectraverse.ipynb
/Code/evaluation/EvaluateSpectraverse.ipynb
```

Regarding the spectral dataset used for training the models shown in Figures 2-4, it contains propietary data from NIST and thus cannot be distributed. However, The corresponding InChiKey strings of the compounds used for each train/test fold are available to reconstruct the dataset. The "PrivateDB" affix in some script filenames refers to this dataset.