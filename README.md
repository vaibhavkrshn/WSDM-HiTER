# WSDM-HiTER
This is the repository for our WSDM 2027 publication

## Introduction

This is the repo of "HiTER: Routing Questions to Evolving Experts in Hyperbolic Space" in Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining (WSDM), 2027

## Preparing Data

* The archive of the dataset is available [here](https://archive.org/download/stackexchange). Download the dataset and unzip the 7z files into ./Raw_Data/. 

For example, download for the History SE community, store the xml files in Raw_Data/History folder into Data_Extracted folder

* Then run
$ python preprocessing.py

to process the xml files to dataframes and save them into ./Data_Extracted/.


* The processed datasets of the 3dprinting, biology and history SE communities (posts up to March 2024, Main.py uses the posts up to 2022-12-31) are in ./Data_Extracted/. 

For example, the dataset of the 3dprinting SE community is Data_Extracted/3dprinting_ProcessedData.ft

* The SBERT embeddings of the questions are computed in the first run and saved into ./cache/.

## Run

Execute the Main.py to get the performance on the datasets and the rankings of the test questions (saved into ./Rankings/).


