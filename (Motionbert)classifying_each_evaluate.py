# -*- coding: utf-8 -*-
import os
import sys

# ================================================================
# System Path Setup (Crucial for Git structure)
# ================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.append(os.path.join(PROJECT_ROOT, 'MotionBERT-main'))

import numpy as np
import glob
import argparse
from tqdm import tqdm
from collections import defaultdict
import multiprocessing

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Imports from MotionBERT/lib
from lib.utils.tools import *
from lib.utils.learning import *
from lib.model.model_action import ActionNet

# ================================================================
# Simplified Dataset for Evaluation (60 frames)
# ================================================================
class SignActionDataset(Dataset):
    def __init__(self, data_root, split='test', clip_len=60):
        self.data_root = data_root
        self.split = split
        self.clip_len = clip_len
        self.db = []
        
        target_path = os.path.join(data_root, 'train') 
        self.classes = sorted([d for d in os.listdir(target_path) if os.path.isdir(os.path.join(target_path, d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        search_path = os.path.join(data_root, split)
        print(f"Scanning {search_path} ...")
        
        for action in self.classes:
            action_dir = os.path.join(search_path, action)
            if not os.path.exists(action_dir): continue
            seqs = [d for d in os.listdir(action_dir) if os.path.isdir(os.path.join(action_dir, d))]
            for seq in seqs:
                files = sorted(glob.glob(os.path.join(action_dir, seq, "*.npy")))
                if len(files) > 0:
                    self.db.append({ 
                        'files': files, 
                        'label': self.class_to_idx[action]
                    })
        print(f"INFO: Loaded {len(self.db)} sequences for {split}")

    def __len__(self):
        return len(self.db)

    def __getitem__(self, index):
        item = self.db[index]
        data = [np.load(f) for f in item['files']]
        data = np.array(data, dtype=np.float32)
        
        N = data.shape[0]
        T = self.clip_len
        
        if N < T:
            padding = np.tile(data[-1:], (T - N, 1, 1))
            data = np.concatenate([data, padding], axis=0)
        elif N > T:
            start = (N - T) // 2
            data = data[start:start+T]
            
        M, J, C = 2, 48, 3
        out_data = np.zeros((M, T, J, C), dtype=np.float32)
        out_data[0] = data
        return out_data, item['label']

# ================================================================
# Main Evaluation & Mistake Aggregation Loop
# ================================================================
def main():
    args = argparse.Namespace()
    # Relative path to the numpy dataset
    args.data_root = os.path.join(PROJECT_ROOT, 'MotionBERT_Data_48Points')
    # Relative path to the trained weights
    args.checkpoint = os.path.join(PROJECT_ROOT, "checkpoints", "motionbert_baseline_120frames", "best_action.bin")

    # Model architecture (must match training parameters)
    args.dim_in, args.dim_out = 3, 3
    args.dim_feat, args.dim_rep = 64, 128
    args.depth, args.num_heads = 4, 4
    args.mlp_ratio = 2.0
    args.qkv_bias = True
    args.qk_scale = None
    args.drop_rate = 0.0
    args.attn_drop_rate = 0.0
    args.drop_path_rate = 0.0
    args.att_fuse = True
    args.maxlen = 243
    args.dropout_ratio = 0.5
    args.model_version = 'class' 
    args.hidden_dim = 256
    args.num_joints = 48
    
    args.clip_len = 120
    args.batch_size = 4

    # Using 'test' split by default for genuine evaluation
    test_dataset = SignActionDataset(args.data_root, 'test', clip_len=args.clip_len)
    
    # Fallback to train if test folder is empty (common in initial dev phases)
    if len(test_dataset) == 0:
        print("⚠️ Test set empty. Falling back to evaluate on 'train' set.")
        test_dataset = SignActionDataset(args.data_root, 'train', clip_len=args.clip_len)

    args.action_classes = len(test_dataset.classes)
    class_names = test_dataset.classes 

    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print("\nCreating ActionNet...")
    model_backbone = load_backbone(args)
    model = ActionNet(backbone=model_backbone, dim_rep=args.dim_rep, num_classes=args.action_classes, 
                      dropout_ratio=args.dropout_ratio, version=args.model_version, 
                      hidden_dim=args.hidden_dim, num_joints=args.num_joints)
    
    if torch.cuda.is_available():
        model = model.cuda()

    if os.path.isfile(args.checkpoint):
        print(f"Loading checkpoint: {args.checkpoint}")
        # Note: Added map_location for better cross-device compatibility when cloning the repo
        model.load_state_dict(torch.load(args.checkpoint, map_location=torch.device('cuda' if torch.cuda.is_available() else 'cpu')))
        print("Success!\n")
    else:
        print(f"❌ Error: Checkpoint not found at {args.checkpoint}")
        return

    model.eval()
    total_correct = 0
    total_samples = 0
    
    # Dictionary to count misclassifications
    mistake_counts = defaultdict(int)
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Evaluating"):
            if torch.cuda.is_available():
                inputs = inputs.cuda()
                labels = labels.cuda().long()
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)
            
            # Analyze batch item by item to record specific mistakes
            for i in range(len(labels)):
                t_label = labels[i].item()
                p_label = preds[i].item()
                
                if t_label != p_label:
                    t_name = class_names[t_label]
                    p_name = class_names[p_label]
                    mistake_counts[(t_name, p_name)] += 1

# ==========================================
    # Display Results
    # ==========================================
    print("\n\n=======================================")
    print(" 🚨 Misclassification Report (True -> Predicted)")
    print("=======================================")
    

    dynamic_routing = defaultdict(set)
    
    if not mistake_counts:
        print(" 🎉 No mistakes found! Perfect Accuracy.")
    else:
        # Sort alphabetically for readability
        for (t_name, p_name), count in sorted(mistake_counts.items()):
            print(f"[✗] True: {t_name:<12} -> Predicted: {p_name:<12} | Count: {count}")
            
            dynamic_routing[t_name].add(t_name)
            dynamic_routing[t_name].add(p_name)
            dynamic_routing[p_name].add(p_name)
            dynamic_routing[p_name].add(t_name)

    final_acc = 100 * total_correct / total_samples
    print(f"\n=======================================")
    print(f"  Overall Accuracy: {final_acc:.2f}% ({total_correct}/{total_samples})")
    print(f"  Total Mistakes  : {total_samples - total_correct}")
    print(f"=======================================")

    # ==========================================
    # Auto-Generate ROUTING_DICT for ResNet
    # ==========================================
    if dynamic_routing:
        print("\n\n================================================================")
        print(" 🛠️ Suggested ROUTING_DICT for ResNet Training & Inference")
        print("================================================================")
        print("ROUTING_DICT = {")
        for key in sorted(dynamic_routing.keys()):
            val_list = sorted(list(dynamic_routing[key]))
            print(f"    '{key}': {val_list},")
        print("}")
        print("================================================================\n")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()