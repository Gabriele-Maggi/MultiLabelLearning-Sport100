#!/bin/bash

# Run the contrastive training and pipe output to cont.txt
echo "Starting Contrastive Training..."
torchrun train_contrastive.py > cont.txt 2>&1
# Run the multitask training and pipe output to temp.txt
echo "Starting Multitask Training..."
torchrun train_multitask.py > temp.txt 2>&1



echo "All training jobs completed."