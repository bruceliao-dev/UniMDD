import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np
from torch import optim
import time
from torch.utils.tensorboard import SummaryWriter
from dataset import get_lmvd_dataloader
from model.transformer import PipelineTransformer as Model
from timm.utils import accuracy
from tqdm import tqdm
import yaml
import random
import os
import argparse

os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'
def parse_args():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config_path",type=str,default="./config.yaml")
    parser.add_argument("--dataset_path",type=str,default="./dataset")
    parser.add_argument("--batch_size",type=int,default=1)
    parser.add_argument("--device",type=str,default="cuda:0")
    parser.add_argument("--ckpt_path",type=str,default="/out/time/best.pt")
    args = parser.parse_args()
    return args

def open_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as file:
        data=yaml.safe_load(file)
    model_config=data["model"]
    return model_config

def calculate_metrics(y_true, y_pred):
    """
    计算 F1 分数、Precision 分数、Recall 分数
    """
    y_pred = torch.argmax(y_pred, dim=1)
    TP = (y_true * y_pred).sum().float()
    FP = ((1 - y_true) * y_pred).sum().float()
    FN = (y_true * (1 - y_pred)).sum().float()
    precision = TP / (TP + FP + 1e-10)
    recall = TP / (TP + FN + 1e-10)

    f1_score = 2 * (precision * recall) / (precision + recall + 1e-10)

    return precision.cpu().numpy(), recall.cpu().numpy(), f1_score.cpu().numpy()

def inference(model_config, args):
    # 构建测试集 DataLoader
    test_loader = get_lmvd_dataloader(
        args.dataset_path, "test", batch_size=args.batch_size
    )

    # 构建模型并加载权重
    device = args.device if torch.cuda.is_available() else "cpu"
    model = Model(**model_config).to(device)
    ckpt = torch.load(args.ckpt_path, map_location=device)
    model.load_state_dict(ckpt)
    model.eval()

    # 损失：这里用 per-sample loss，方便后面做平均
    criterion = torch.nn.CrossEntropyLoss(reduction='none')

    # 用来收集所有 batch 的结果
    all_logits = []
    all_labels = []
    all_losses = []

    # 推理
    with torch.no_grad():
        for data, label, padding_mask in tqdm(test_loader, total=len(test_loader)):
            data  = data.to(device)
            label = label.long().to(device)

            logits = model(data)               # [B, C]
            loss_per_sample = criterion(logits, label)  # [B]

            # 收集到 CPU
            all_logits.append(logits.cpu())
            all_labels.append(label.cpu())
            all_losses.append(loss_per_sample.cpu())

    # 拼成完整的 (N, C), (N,), (N,)
    all_logits = torch.cat(all_logits, dim=0)       # [N, C]
    all_labels = torch.cat(all_labels, dim=0)       # [N]
    all_losses = torch.cat(all_losses, dim=0)       # [N]

    # 1) 平均 loss
    avg_loss = all_losses.mean().item()

    # 2) top-1 & top-5 准确率（timm 返回百分比）
    top1, top5 = accuracy(all_logits, all_labels, topk=(1,5))
    top1 = top1.item()
    top5 = top5.item()

    # 3) precision/recall/f1 —— 先做 argmax 拿到每个样本的预测类别

    prec, rec, f1 = calculate_metrics(all_labels, all_logits)
    return avg_loss,top1,prec*100,rec*100, f1*100
if __name__=="__main__":
    args=parse_args()
    model_config=open_config(args.config_path)
    test_loss,test_acc1,test_precision,test_recall,test_f1=inference(model_config,args)
    print(f"test Loss:{test_loss} , test Accuracy:{test_acc1} , test Precision:{test_precision} ,test Recall:{test_recall} test F1:{test_f1}")