# -*- coding: utf-8 -*-
import os
import sys
import csv
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# ================================================================
# System Path Setup 
# ================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.append(os.path.join(PROJECT_ROOT, 'MotionBERT-main'))

import glob
import numpy as np
import collections
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
from torchvision import transforms
from PIL import Image

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

# Imports from MotionBERT/lib
from lib.utils.tools import *
from lib.utils.learning import *
from lib.model.model_action import ActionNet

# ================================================================
# Configuration Paths 
# ================================================================
MB_DATA_ROOT   = os.path.join(PROJECT_ROOT, 'MotionBERT_Data_48Points')
IMG_TEST_ROOT  = os.path.join(PROJECT_ROOT, 'dataset_images', 'test')
MB_CKPT        = os.path.join(PROJECT_ROOT, 'checkpoints', 'motionbert_baseline_120frames', 'best_action.bin')
RESNET_MODELS_SAVE_BASE_DIR = os.path.join(PROJECT_ROOT, 'checkpoints', 'resnet_group_models')

# ================================================================
# ★ Automated Routing Dictionary
# ================================================================

ROUTING_DICT = {
    
    'bad':         ['bad', 'expensive', 'good'],
    'embarrassed': ['bad', 'embarrassed', 'go'],
  
    'time':        ['dance', 'time'],

    'with':        ['march', 'small', 'with'],
    
    'request':     ['please', 'request'],
    'pray':        ['pray', 'request'],
    'what':        ['want', 'what']
}

# ================================================================
# 1. Dataset (All 40 words)
# ================================================================
class SignActionDataset(Dataset):
    def __init__(self, data_root, split='test', clip_len=120):
        self.clip_len = clip_len
        self.db = []
        
        train_path = os.path.join(data_root, 'train') 
        self.classes = sorted([d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        test_path = os.path.join(data_root, split)
        print(f"Scanning MotionBERT {split} data for all {len(self.classes)} words ...")
        
        for action in self.classes:
            action_dir = os.path.join(test_path, action)
            if not os.path.exists(action_dir): continue
            
            seqs = [d for d in os.listdir(action_dir) if os.path.isdir(os.path.join(action_dir, d))]
            for seq in seqs:
                files = sorted(glob.glob(os.path.join(action_dir, seq, "*.npy")))
                if len(files) > 0:
                    self.db.append({ 
                        'files': files, 
                        'label': self.class_to_idx[action],
                        'word': action,
                        'seq_name': seq 
                    })

    def __len__(self): return len(self.db)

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
            
        out_data = np.zeros((2, T, 48, 3), dtype=np.float32)
        out_data[0] = data
        return out_data, item['word'], item['seq_name']

# ================================================================
# 2. ResNet Dynamic Loader & VRAM Management
# ================================================================
MODEL_CACHE = collections.OrderedDict()
CACHE_SIZE_LIMIT = 4

def get_resnet_model(target_words, hand, device):
    model_name = f"resnet_{'_'.join(target_words)}.pth"
    model_path = os.path.join(RESNET_MODELS_SAVE_BASE_DIR, hand, model_name)
    cache_key = f"{hand}_{model_name}"
    
    if cache_key in MODEL_CACHE:
        MODEL_CACHE.move_to_end(cache_key)
        return MODEL_CACHE[cache_key]
        
    if len(MODEL_CACHE) >= CACHE_SIZE_LIMIT:
        oldest_key, oldest_model = MODEL_CACHE.popitem(last=False)
        del oldest_model
        torch.cuda.empty_cache()
        
    net = models.resnet50(weights=None)
    num_features = net.fc.in_features
    net.fc = nn.Linear(num_features, len(target_words))
    
    if os.path.exists(model_path):
        net.load_state_dict(torch.load(model_path, map_location=device))
        net.to(device)
        net.eval()
        MODEL_CACHE[cache_key] = net
        return net
    return None

class ImageTransform(object):
    def __init__(self, resize, mean, std):
        self.transform = transforms.Compose([
            transforms.Resize((resize, resize)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
    def __call__(self, img): return self.transform(img)

def get_resnet_logits_and_count(model, word, seq_name, hand, transform, device):
    if model is None: return None, 0
    img_dir = os.path.join(IMG_TEST_ROOT, word, seq_name, hand)
    files = glob.glob(os.path.join(img_dir, '*.png')) + glob.glob(os.path.join(img_dir, '*.jpg'))
    
    if not files: return None, 0

    logits_sum = None
    with torch.no_grad():
        for f in files:
            try:
                img = Image.open(f).convert('RGB')
                img_t = transform(img).unsqueeze(0).to(device)
                outputs = model(img_t)
                
                if logits_sum is None: logits_sum = outputs
                else: logits_sum += outputs
            except:
                continue
    return logits_sum, len(files)

def evaluate_and_report(y_true, y_pred, labels, model_name, save_dir):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    sd_list = []
    
    for word in labels:
        
        indices = np.where(y_true_arr == word)[0]
        if len(indices) > 1:
          
            correct_flags = (y_pred_arr[indices] == y_true_arr[indices]).astype(float)
            sd = np.std(correct_flags, ddof=1)
        else:
            sd = 0.0
        sd_list.append(sd)

    
    csv_path = os.path.join(save_dir, f'metrics_{model_name}.csv')
    with open(csv_path, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Word', 'Recall', 'Precision', 'F1-Score', 'SD'])
        for w, r, p, f1_val, sd in zip(labels, recall, precision, f1, sd_list):
            writer.writerow([w, f"{r:.4f}", f"{p:.4f}", f"{f1_val:.4f}", f"{sd:.4f}"])
        
       
        avg_r = float(np.mean(recall))
        avg_p = float(np.mean(precision))
        avg_f = float(np.mean(f1))
        avg_sd = float(np.mean(sd_list))
        writer.writerow(['Average', f"{avg_r:.4f}", f"{avg_p:.4f}", f"{avg_f:.4f}", f"{avg_sd:.4f}"])
    
   
    print(f"\n--- Metrics: {model_name} ---")
    print(f"{'Word':<15} {'Recall':<10} {'Precision':<10} {'F1-Score':<10} {'SD':<10}")
    print("-" * 57)
    
    for w, r, p, f1_val, sd in zip(labels, recall, precision, f1, sd_list):
        print(f"{w:<15} {r:<10.4f} {p:<10.4f} {f1_val:<10.4f} {sd:<10.4f}")
        
    print("-" * 57)
    print(f"{'Average':<15} {avg_r:<10.4f} {avg_p:<10.4f} {avg_f:<10.4f} {avg_sd:<10.4f}")
    print(f"  (Saved to: {csv_path})")

# ================================================================
# 3. Main Experimental Loop
# ================================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    print("Loading Baseline MotionBERT Model...")
    import argparse
    args = argparse.Namespace(
        dim_in=3, dim_out=3, dim_feat=64, dim_rep=128, depth=4, num_heads=4,
        mlp_ratio=2.0, qkv_bias=True, qk_scale=None, drop_rate=0.0, attn_drop_rate=0.0,
        drop_path_rate=0.0, att_fuse=True, maxlen=243, dropout_ratio=0.5,
        model_version='class', hidden_dim=256, num_joints=48, action_classes=40,
        clip_len=120
    )
    model_backbone = load_backbone(args)
    mb_model = ActionNet(backbone=model_backbone, dim_rep=args.dim_rep, num_classes=args.action_classes, 
                         dropout_ratio=args.dropout_ratio, version=args.model_version, 
                         hidden_dim=args.hidden_dim, num_joints=args.num_joints)
    
    if not os.path.exists(MB_CKPT):
        print(f"❌ Error: MotionBERT checkpoint not found at {MB_CKPT}")
        return
        
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mb_model.load_state_dict(torch.load(MB_CKPT, map_location=device, weights_only=False))
        
    mb_model.to(device)
    mb_model.eval()

    img_transform = ImageTransform(224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    test_dataset = SignActionDataset(MB_DATA_ROOT, split='test', clip_len=120)
    
    if len(test_dataset) == 0:
        print("⚠️ Test dataset is empty. Check paths.")
        return
        
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    mb_classes = test_dataset.classes

    total_samples = 0
    correct_mb_only = 0
    correct_hybrid = 0
    
    all_true_words = []
    all_pred_mb_only = []
    all_pred_hybrid = []

    print("\n=======================================================================")
    print(" 🚀 Hybrid Inference: Execution Log (Right Hand Only)")
    print("=======================================================================")

    with torch.no_grad():
        for inputs, true_words, seq_names in test_loader:
            inputs = inputs.to(device)
            true_word = true_words[0]
            seq_name = seq_names[0]
            total_samples += 1
            
            # --- 1. Baseline MotionBERT Inference ---
            mb_outputs = mb_model(inputs)
            _, mb_preds = torch.max(mb_outputs, 1)
            mb_pred = mb_classes[mb_preds[0].item()]
            
            pred_hybrid = mb_pred
            
            # --- 2. ResNet Routing ---
            if mb_pred in ROUTING_DICT:
                target_group = ROUTING_DICT[mb_pred]
                
                resnet_r = get_resnet_model(target_group, 'right', device)
                
                if resnet_r is None:
                    print(f"      ❌ [Warning] ResNet model not found. Path: {RESNET_MODELS_SAVE_BASE_DIR}")
                
                logits_r, count_r = get_resnet_logits_and_count(resnet_r, true_word, seq_name, 'right', img_transform, device)

                print(f"[{total_samples:03d}][True: {true_word:<11}] MB: {mb_pred:<11} ⚠️ ResNet, activate!")
                
                if count_r == 0:
                     print(f"      ❌ [Warning] Image for evaluation not found! Path: {IMG_TEST_ROOT}\\{true_word}\\{seq_name}")
                
                
                if logits_r is not None and count_r > 0:
                    probs_r = torch.nn.functional.softmax(logits_r, dim=1).squeeze().cpu().numpy()
                    if probs_r.ndim == 0: probs_r = np.array([probs_r])
                    prob_str_r = " | ".join([f"{w}:{p*100:5.1f}%" for w, p in zip(target_group, probs_r)])
                    
                    pred_hybrid = target_group[torch.argmax(logits_r, 1).item()]
                    print(f"      -> 🧠 ResNet(right) {count_r:3d} Checking: [ {prob_str_r} ]")
                
                mark_h = "✅" if pred_hybrid == true_word else "❌"
                print(f"      => Result -> (Hybrid: {pred_hybrid:<11} {mark_h})")
                
            else:
                mark = "✅" if mb_pred == true_word else "❌"
                print(f"[{total_samples:03d}][True: {true_word:<11}] MB: {mb_pred:<11} ⏩ Skipped {mark}")
                
            # --- 3. Accuracy Count ---
            if mb_pred == true_word: correct_mb_only += 1
            if pred_hybrid == true_word: correct_hybrid += 1
            
            all_true_words.append(true_word)
            all_pred_mb_only.append(mb_pred)
            all_pred_hybrid.append(pred_hybrid)

    # ==========================================
    # Final Results Announcement
    # ==========================================
    acc_mb = 100 * correct_mb_only / total_samples
    acc_hybrid = 100 * correct_hybrid / total_samples
    
    print("\n\n=======================================================================")
    print(f" 🏆 Final Results (Evaluated {total_samples} sequences)")
    print("=======================================================================")
    print(f" 🎯 1. Baseline MotionBERT Only : {acc_mb:.2f}% ({correct_mb_only}/{total_samples})")
    print(f" 🤚 2. Hybrid (Right Hand Only) : {acc_hybrid:.2f}% ({correct_hybrid}/{total_samples})")
    print("=======================================================================")

    metrics_save_dir = os.path.join(PROJECT_ROOT, 'results')
    os.makedirs(metrics_save_dir, exist_ok=True)
    labels = test_dataset.classes

    print("\nComputing Recall, Precision, and F1-Scores...")
    evaluate_and_report(all_true_words, all_pred_mb_only, labels, 'baseline_motionbert', metrics_save_dir)
    evaluate_and_report(all_true_words, all_pred_hybrid, labels, 'hybrid_right_only', metrics_save_dir)

    # ==========================================
    # Confusion Matrix Generation (2 Images)
    # ==========================================
    print("\n📊 Generating Confusion Matrices...")
    cm_save_dir = os.path.join(PROJECT_ROOT, 'results')
    os.makedirs(cm_save_dir, exist_ok=True)
    
    def save_cm(y_true, y_pred, title, filename):
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        plt.figure(figsize=(16, 14))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
        plt.ylabel('True Class')
        plt.xlabel('Predicted Class')
        plt.title(title)
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(cm_save_dir, filename))
        plt.close()

    save_cm(all_true_words, all_pred_mb_only, 
            f'Baseline (MotionBERT Only) - Acc: {acc_mb:.2f}%', 
            '1_confusion_matrix_baseline.png')

    save_cm(all_true_words, all_pred_hybrid, 
            f'Hybrid (Right Hand Only) - Acc: {acc_hybrid:.2f}%', 
            '2_confusion_matrix_hybrid.png')

    print(f"✅ 2 Confusion Matrices successfully saved to: {cm_save_dir}")

if __name__ == "__main__":
    main()