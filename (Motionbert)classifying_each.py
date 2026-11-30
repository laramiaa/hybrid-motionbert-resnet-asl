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
import time
import argparse
import errno
import random
import glob
import json
from collections import OrderedDict
import tensorboardX
from tqdm import tqdm
import multiprocessing

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Imports from MotionBERT/lib
from lib.utils.tools import *
from lib.utils.learning import *
from lib.model.loss import *
from lib.model.model_action import ActionNet

# ================================================================
# Dataset Class
# ================================================================
class SignActionDataset(Dataset):
    def __init__(self, data_root, split='train', clip_len=60):
        self.data_root = data_root
        self.split = split
        self.clip_len = clip_len
        self.db = []
        
        target_path = os.path.join(data_root, 'train') 
        if not os.path.exists(target_path):
            print(f"Error: Directory {target_path} does not exist.")
            return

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
        # Adjust length to avoid incomplete batches with batch_size=4
        total_len = len(self.db)
        if total_len % 4 != 0:
            return total_len - (total_len % 4)
        return total_len

    def __getitem__(self, index):
        item = self.db[index]
        data = [np.load(f) for f in item['files']]
        data = np.array(data, dtype=np.float32) 
        
        N = data.shape[0]
        T = self.clip_len
        
        # Padding or Cropping sequence to match target clip length
        if N < T:
            padding = np.tile(data[-1:], (T - N, 1, 1))
            data = np.concatenate([data, padding], axis=0)
        elif N > T:
            if self.split == 'train':
                start = np.random.randint(0, N - T)
            else:
                start = (N - T) // 2
            data = data[start:start+T]
            
        M, J, C = 2, 48, 3
        out_data = np.zeros((M, T, J, C), dtype=np.float32)
        out_data[0] = data 
        
        return out_data, item['label']

# ================================================================
# Helper Functions
# ================================================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/pretrain.yaml")
    parser.add_argument('-c', '--checkpoint', default='checkpoint', type=str, metavar='PATH')
    parser.add_argument('-p', '--pretrained', default='checkpoint', type=str, metavar='PATH')
    parser.add_argument('-r', '--resume', default='', type=str)
    parser.add_argument('-e', '--evaluate', default='', type=str)
    parser.add_argument('-freq', '--print_freq', default=10)
    parser.add_argument('-ms', '--selection', default='latest_epoch.bin', type=str)
    opts = parser.parse_args()
    return opts

def validate(test_loader, model, criterion, opts): 
    model.eval()
    losses = AverageMeter()
    top1 = AverageMeter()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for idx, (batch_input, batch_gt) in tqdm(enumerate(test_loader), desc="Validating"):
            batch_size = len(batch_input)    
            if torch.cuda.is_available():
                batch_gt = batch_gt.cuda().long()
                batch_input = batch_input.cuda()
            
            output = model(batch_input)
            loss = criterion(output, batch_gt)

            losses.update(loss.item(), batch_size)
            k = min(5, output.size(1))
            acc1, _ = accuracy(output, batch_gt, topk=(1, k))
            top1.update(acc1[0], batch_size)
            
            _, preds = torch.max(output, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_gt.cpu().numpy())

    print(f'Test: Loss {losses.avg:.4f} \t Acc@1 {top1.avg:.3f}')
    return losses.avg, top1.avg, all_labels, all_preds

# ================================================================
# Main Training Loop
# ================================================================
def train_with_config(args, opts):
    if torch.cuda.is_available():
        print(f"★ GPU ACTIVE: {torch.cuda.get_device_name(0)}")
    else:
        print("!!!!!!!! WARNING: GPU NOT FOUND. Running on CPU !!!!!!!!")
    
    args.num_joints = 48
    
   
    args.data_root = os.path.join(PROJECT_ROOT, 'MotionBERT_Data_48Points') 
    
    os.makedirs(opts.checkpoint, exist_ok=True)
    train_writer = tensorboardX.SummaryWriter(os.path.join(opts.checkpoint, "logs"))

    print('Loading dataset...')
    train_dataset = SignActionDataset(args.data_root, 'train', clip_len=args.clip_len)
    test_dataset = SignActionDataset(args.data_root, 'test', clip_len=args.clip_len)
    
    args.action_classes = len(train_dataset.classes)
    print(f"Num Classes: {args.action_classes}")

    # Set num_workers=0 to prevent multiprocessing memory errors
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                              num_workers=0, pin_memory=True, drop_last=True)
    
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, 
                             num_workers=0, pin_memory=True, drop_last=True)

    print("Creating ActionNet...")
    model_backbone = load_backbone(args)

    model = ActionNet(backbone=model_backbone, dim_rep=args.dim_rep, num_classes=args.action_classes, 
                      dropout_ratio=args.dropout_ratio, version=args.model_version, 
                      hidden_dim=args.hidden_dim, num_joints=args.num_joints)
    
    criterion = torch.nn.CrossEntropyLoss()
    
    if torch.cuda.is_available():
        model = model.cuda()
        criterion = criterion.cuda()

    start_epoch = 0
    if opts.resume:
        if os.path.isfile(opts.resume):
            print(f"★ Loading checkpoint from '{opts.resume}'")
            checkpoint = torch.load(opts.resume)
            model.load_state_dict(checkpoint, strict=False) 
            print("★ Resume successful!")
        else:
            print(f"★ Warning: No checkpoint found. Training from scratch.")

    optimizer = optim.AdamW([
        {"params": filter(lambda p: p.requires_grad, model.backbone.parameters()), "lr": args.lr_backbone},
        {"params": filter(lambda p: p.requires_grad, model.head.parameters()), "lr": args.lr_head},
    ], weight_decay=args.weight_decay)

    scheduler = StepLR(optimizer, step_size=10, gamma=0.8)
    scaler = GradScaler()
    best_acc = 0
    
    for epoch in range(start_epoch, args.epochs):
        print(f'\nTraining epoch {epoch+1}/{args.epochs}')
        losses_train = AverageMeter()
        top1 = AverageMeter()
        model.train()
        
        for idx, (batch_input, batch_gt) in tqdm(enumerate(train_loader), total=len(train_loader)):
            if torch.cuda.is_available():
                batch_gt = batch_gt.cuda().long()
                batch_input = batch_input.cuda()
            
            optimizer.zero_grad()

            with autocast():
                output = model(batch_input)
                loss = criterion(output, batch_gt)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            losses_train.update(loss.item(), batch_input.size(0))
            k = min(5, output.size(1))
            acc1, _ = accuracy(output, batch_gt, topk=(1, k))
            top1.update(acc1[0], batch_input.size(0))
        
        print(f'Train: Loss {losses_train.avg:.4f} \t Acc@1 {top1.avg:.3f}')
        train_writer.add_scalar('train_loss', losses_train.avg, epoch + 1)
        train_writer.add_scalar('train_acc', top1.avg, epoch + 1)
        scheduler.step()

        # Run validation every epoch
        test_loss, test_acc, all_labels, all_preds = validate(test_loader, model, criterion, opts)
        train_writer.add_scalar('test_loss', test_loss, epoch + 1)
        train_writer.add_scalar('test_acc', test_acc, epoch + 1)

        # Save model and plot confusion matrix when best accuracy is achieved
        if test_acc > best_acc:
            best_acc = test_acc
            print(f"★ Best Checkpoint Saved (Acc: {best_acc:.2f}%)")
            torch.save(model.state_dict(), os.path.join(opts.checkpoint, 'best_action.bin'))
            
            plt.figure(figsize=(16, 14))
            cm = confusion_matrix(all_labels, all_preds)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=train_dataset.classes, yticklabels=train_dataset.classes)
            plt.ylabel('True Class')
            plt.xlabel('Predicted Class')
            plt.title(f'Best Confusion Matrix (Epoch {epoch+1}, Acc: {best_acc:.2f}%)')
            plt.xticks(rotation=90)
            plt.yticks(rotation=0)
            plt.tight_layout()
            plt.savefig(os.path.join(opts.checkpoint, 'best_confusion_matrix.png'))
            plt.close()

if __name__ == "__main__":
    multiprocessing.freeze_support()
    opts = parse_args()
    
    # Destination folder
    opts.checkpoint = os.path.join(PROJECT_ROOT, "checkpoints", "motionbert_baseline_120frames")
    
  
    opts.resume = os.path.join(opts.checkpoint, 'best_action.bin')
    
    args = argparse.Namespace()
    
    args.dim_in = 3
    args.dim_out = 3
    args.dim_feat = 64
    args.dim_rep = 128
    args.depth = 4
    args.num_heads = 4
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
    
    args.batch_size = 4
    args.clip_len = 120 
    args.epochs = 50  
    args.finetune = False
    args.partial_train = None
    args.weight_decay = 1e-4
    args.lr_backbone = 1e-4
    args.lr_head = 1e-3
    
    train_with_config(args, opts)