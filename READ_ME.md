# HiTER


## Introduction

This is the repo of "HiTER: Routing Questions to Evolving Experts in Hyperbolic Space"

## Preparing Data

* The processed datasets of the 3dprinting, biology and history SE communities (posts up to March 2024, Main.py uses the posts up to 2022-12-31) are in ./Data_Extracted/. 

For example, the dataset of the 3dprinting SE community is Data_Extracted/3dprinting_ProcessedData.ft

* The SBERT embeddings of the questions are computed in the first run and saved into ./cache/.

## Run

Execute the Main.py to get the performance on the datasets and the rankings of the test questions (saved into ./Rankings/).
