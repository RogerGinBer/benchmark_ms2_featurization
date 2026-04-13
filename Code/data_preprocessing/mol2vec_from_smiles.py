from rdkit import Chem
from mol2vec.features import mol2alt_sentence, MolSentence, DfVec, sentences2vec
from gensim.models import word2vec
import pandas as pd
import numpy as np



def finalVector(df_smiles_column, model, df_mol):
    # Embedding dataframe
    dfSmilesEmb = pd.DataFrame()
    dfSmilesEmb['smiles'] = df_smiles_column

    # Constructing sentences
    dfSmilesEmb['mol'] = df_smiles_column.apply(lambda x: Chem.MolFromSmiles(x))
    naMols = []


    for c, mol in enumerate(dfSmilesEmb.mol):
        if mol == None:
            naMols += [c]

    dfSmilesEmb = dfSmilesEmb.drop(dfSmilesEmb.index[naMols])
    df_mol = df_mol.drop(df_mol.index[naMols])

    dfSmilesEmb.reset_index(inplace=True, drop=True)
    df_mol.reset_index(inplace=True, drop=True)

    col2 = dfSmilesEmb['mol'].copy()
    dfSmilesEmb['sentence'] = col2

    for count, value in enumerate(dfSmilesEmb['mol']):
        if value == None:
            try:
                dfSmilesEmb['sentence'][count] = None
            except:
                dfSmilesEmb['sentence'][count] = None
        else:
            try:
                dfSmilesEmb['sentence'][count] = MolSentence(mol2alt_sentence(value, radius=1))
            except:
                dfSmilesEmb['sentence'][count] = None


    naMols = []
    for c, sentence in enumerate(dfSmilesEmb.sentence):
        if ((sentence == None)):
            naMols += [c]

    try:
        dfSmilesEmb = dfSmilesEmb.drop(dfSmilesEmb.index[naMols])
        df_mol = df_mol.drop(df_mol.index[naMols])
    except:
        None

    dfSmilesEmb.reset_index(inplace=True, drop=True)
    df_mol.reset_index(inplace=True, drop=True)

    # Extracting embeddings to a numpy.array
    col2 = dfSmilesEmb['sentence'].copy()
    dfSmilesEmb['mol2vec'] = col2

    for c, x in enumerate(sentences2vec(dfSmilesEmb['sentence'], model)):
        if (type(x) != int):
            try:
                dfSmilesEmb['mol2vec'][c] = DfVec(x)
            except:
                dfSmilesEmb['mol2vec'][c] = None
        else:
            try:
                dfSmilesEmb['mol2vec'][c] = None
            except:
                None


    naMols = []
    for c, sentence in enumerate(dfSmilesEmb.mol2vec):
        if ((sentence == None)):
            naMols += [c]

    try:
        dfSmilesEmb = dfSmilesEmb.drop(dfSmilesEmb.index[naMols])
        df_mol = df_mol.drop(df_mol.index[naMols])
    except:
        None


    dfSmilesEmb.reset_index(inplace=True, drop=True)
    df_mol.reset_index(inplace=True, drop=True)

    Molvectors = np.array([x.vec for x in dfSmilesEmb['mol2vec']])

    # Add the results to the dataframe
    dfSmilesEmb['mol2vec'] = list(Molvectors)


    return dfSmilesEmb, df_mol


def calculate_mol2vec(df, model_path = './Mol2Vec_model/model_300dim.pkl'):
    model = word2vec.Word2Vec.load(model_path)
    
    # calculate molecule mass
    df["molecule"] = df["smiles"].apply(Chem.MolFromSmiles)
    df["molecule_mass"] = df["molecule"].apply(Chem.rdMolDescriptors.CalcExactMolWt)
    datafr = df.smiles  # INPUT DATA (insert the smiles column of the dataframe)

    dataTestR, df = finalVector(datafr, model, df)  # EMBEDDING = dataTestR["FinalVec"]
    return dataTestR.mol2vec

if __name__ == "__main__":
    # Mol2vec model uploading
    model = word2vec.Word2Vec.load('./Mol2Vec_model/model_300dim.pkl')

    #dfMolecules = pd.read_csv("./casmi_metadata_pos.csv")

    dfMolecules = pd.DataFrame({"smiles":["CC1=CCC(=CC1)C(C)C"]})
    # calculate molecule mass
    dfMolecules["molecule"] = dfMolecules["smiles"].apply(Chem.MolFromSmiles)
    dfMolecules["molecule_mass"] = dfMolecules["molecule"].apply(Chem.rdMolDescriptors.CalcExactMolWt)

    # Calculation of the Mol2vec embedding:
    datafr = dfMolecules.smiles  # INPUT DATA (insert the smiles column of the dataframe)

    dataTestR, dfMolecules = finalVector(datafr, model, dfMolecules)  # EMBEDDING = dataTestR["FinalVec"]
    print(dataTestR.mol2vec)
    #dfMolecules = pd.concat([dfMolecules, dataTestR.mol2vec], axis="columns")
    #dataTestR.mol2vec.to_pickle("./casmi_pos_mol2vec.pickle")