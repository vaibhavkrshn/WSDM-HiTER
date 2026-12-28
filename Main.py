import pandas as pd
import torch

import HiTER

#### MAIN


## defining the datasets (saved in Data_Extracted folder)
data_file = ['3dprinting','biology','history']

end_dt = '2022-12-31'   #### Define the end date of the dataset (posts created on or before this day are used)
min_post = 5            #### Define the minimum number of distinct training questions a user answered with a positive score to be a graph user
cache_dir = 'cache'     #### Define the folder of the SBERT question-embedding cache

epochs = 400            #### Define the number of training epochs (full batch) of the standard run
eval_every = 10         #### Define the validation interval (epochs)
min_epoch = 10          #### Define the first epoch that validation may keep (epochs count from 0)
dim = 64                #### Define the embedding size
n_layers = 3            #### Define the number of propagation layers
lr = 1e-3               #### Define the Adam learning rate
l2 = 5e-7               #### Define the L2 penalty of the input embeddings (also the Adam weight decay)
seed = 0                #### Define the random seed
n_threads = 8           #### Define the number of CPU threads (the reported results use 8)

torch.set_num_threads(n_threads)

User_Rank=[]

for CQA in (range(len(data_file))):


    i=data_file[CQA]

    ## getting the standard and the refit datasets
    data_std, data_refit = HiTER.HiTER_data('Data_Extracted/{}_ProcessedData.ft'.format(i), end_dt, min_post, cache_dir)


    ### standard run: train on the training period, keep the epoch with the best validation MRR (from min_epoch on)
    model_std, best_epoch = HiTER.HiTER_train(data_std, epochs, eval_every, min_epoch, seed, dim, n_layers, lr, l2)


    ### refit: retrain on everything observed before the test period for best_epoch + 1 epochs (no validation)
    model_refit, _ = HiTER.HiTER_train(data_refit, best_epoch + 1, eval_every, min_epoch, seed, dim, n_layers, lr, l2, refit=True)


    #Predicting users rank for questions in test data
    MRR, P_1, P_3 = HiTER.HiTER_eval(model_refit, data_refit, n_layers)
    HiTER.HiTER_rankings(model_refit, data_refit, n_layers, 'Rankings', i)

    User_Rank.append({
        'CQA': i,
        'MRR' : MRR,
        'HIT_1' : P_1,
        'HIT_3' : P_3,
        'Best_Epoch' : best_epoch
    })

print(pd.DataFrame(User_Rank))