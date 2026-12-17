"""Reusable pieces for the Banking77 experiments (the script to run is train.py at the project root).

Modules:
    embeddings  frozen encoder embeddings, cached on disk
    classifier  classification head, training loop and evaluation
    pooling     mean and vector attention pooling
    finetune    fine-tuning the encoder together with the head (finetune.py)
"""
