from torch.utils.data import DataLoader
from ann_model import ANN_Class, EarlyStopping
from dataset_loader import MyDataset
import torch.optim as optim
from torch.optim import Adam
from torch.nn import MSELoss
import torch
import scipy
import pickle

def train_models(df_train, df_test, device = "cuda", pred_variables=["binned_binarized"], save_dir="../../Data/Models/test", load_num_workers=2):
    for var in pred_variables:
        print("Starting model training for variable " + str(var))
        if type(df_train[var].iloc[0]) != "scipy.sparse._csr.csr_matrix":
            print("Adapting variable format to csr matrix")
            df_train[var] = [scipy.sparse.csr_matrix(x) for x in df_train[var]]
            df_test[var] = [scipy.sparse.csr_matrix(x) for x in df_test[var]]

        train_data = MyDataset(df_train, var)
        test_data = MyDataset(df_test, var)
        
        dim = train_data.X[0].shape[1]            
        model = ANN_Class(dim)

        if device == 'cuda':
            model = model.cuda()
        else:
            model = model.cpu()
        
        train_loader = DataLoader(dataset=train_data,
                          batch_size=256,
                          drop_last=True,
                          shuffle=True, # want to shuffle the dataset
                          num_workers=load_num_workers) # number processes/CPUs to use
        
        test_loader = DataLoader(dataset=test_data,
                          batch_size=256,
                          drop_last=True,
                          shuffle=False, # want to shuffle the dataset
                          num_workers=load_num_workers) # number processes/CPUs to use
        
        criterion = MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.0002)
        early_stopping = EarlyStopping(patience=10, delta=0.01, device = device)

        print("Starting model training")
        count = 0
        epoch_train_loss = []
        epoch_test_loss = []
        total_step = 5e3
        num_epochs = 300
        # save_dir= "./definitive_models"
        for epoch in range(num_epochs):
            loss_train = []
            loss_valid = []
            count = 0
            count_valid = 0
            for inputs, labels in train_loader:                
                model.train()
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                # clear the gradients
                optimizer.zero_grad()

                # compute the model output
                yhat = model(inputs)
                # calculate loss
                loss = criterion(yhat, labels)

                loss.backward()
                
                # update model weights
                optimizer.step()
        
                loss = loss.item()
                loss_train.append(loss)
        
        
            with torch.no_grad():
        
                model.eval()
        
                for inputs, labels in test_loader:
                    inputs = inputs.to(device) 
                    labels = labels.to(device)

                    outputs = model(inputs)
        
                    loss_v = criterion(outputs, labels)
                    loss_v = loss_v.item()
        
                    loss_valid.append(loss_v)
        
            avg_loss_tr = sum(loss_train) / len(loss_train)
            avg_loss_val = sum(loss_valid) / len(loss_valid)

            print("Epoch " + str(epoch) +  ". Train loss: " + str(avg_loss_tr) + ". Validation loss: " + str(avg_loss_val))
            
            epoch_train_loss.append(avg_loss_tr)
            epoch_test_loss.append(avg_loss_val)

            early_stopping(avg_loss_val, model)
            if early_stopping.early_stop:
                print("Early stopping at epoch " + str(epoch) + " with score " + str(-early_stopping.best_score))
                break
        fname = save_dir + "/" + var
        torch.save(early_stopping.best_model_state, fname)
        with open(fname + '_loss.pkl', 'wb') as file:
            pickle.dump([epoch_train_loss, epoch_test_loss, epoch, -early_stopping.best_score], file)
