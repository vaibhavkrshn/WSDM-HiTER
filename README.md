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

## Run
