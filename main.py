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

def parse_args():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config_path",type=str,default="./config.yaml")
    parser.add_argument("--dataset_path",type=str,default="./dataset")
    parser.add_argument("--seed",type=int,default=1234)
    parser.add_argument("--epochs",type=int,default=100)
    parser.add_argument("--batch_size",type=int,default=4)
    parser.add_argument("--learning_rate",type=float,default=1e-4)
    parser.add_argument("--cosin_learning_rate",type=bool,default=False)
    parser.add_argument("--min_learning_rate",type=float,default=1e-4)
    parser.add_argument("--weight_decay",type=float,default=0.1)
    parser.add_argument("--device",type=str,default="cuda:0")
    args = parser.parse_args()
    return args

os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'
def set_seed(seed=42):
    random.seed(seed)  # Python 随机数
    np.random.seed(seed)  # NumPy 随机数
    torch.manual_seed(seed)  # CPU 随机数
    torch.cuda.manual_seed(seed)  # GPU 随机数
    torch.cuda.manual_seed_all(seed)  # 多个 GPU 的随机数
    torch.backends.cudnn.deterministic = True  # 保证卷积操作的确定性
    torch.backends.cudnn.benchmark = False  # 禁用自动优化
    g = torch.Generator()
    g.manual_seed(seed)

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

def main(model_config,args):
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    log_dir = f"./log/experiment_{timestamp}"
    writer = SummaryWriter(log_dir)

    train_loader = get_lmvd_dataloader(
        args.dataset_path, "train",batch_size=args.batch_size
        )
    valid_loader = get_lmvd_dataloader(
        args.dataset_path, "valid",batch_size=1
    )

    test_loader = get_lmvd_dataloader(
        args.dataset_path, "test",batch_size=1
    )
    model=Model(**model_config)
    device=args.device if torch.cuda.is_available() else "cpu"
    coss_loss=torch.nn.CrossEntropyLoss()
    optimizer=optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=args.weight_decay)
    if args.cosin_learning_rate:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_learning_rate,)
    old_acc=0
    for epoch in range(args.epochs):
        #train
        model.train()
        all_pred,all_losses,all_labels=[],[],[]
        for data, label, padding_mask in tqdm(train_loader, total=len(train_loader)):
            data  = data.to(device)
            label = label.long().to(device)

            optimizer.zero_grad()
            pred = model(data)             
            loss = coss_loss(pred, label) 
            loss.backward()
            optimizer.step()

            all_pred.append(pred.cpu())
            all_labels.append(label.cpu())
            all_losses.append(loss.cpu().detach().numpy())

        all_pred = torch.cat(all_pred, dim=0)      
        all_labels = torch.cat(all_labels, dim=0)           

        avg_loss = np.mean(all_losses)

        top1, top5 = accuracy(all_pred, all_labels, topk=(1,5))
        top1 = top1.item()
        top5 = top5.item()

        prec, rec, f1 = calculate_metrics(all_labels, all_pred)
        if args.cosin_learning_rate:
            scheduler.step()

        lr=optimizer.param_groups[0]['lr']
        writer.add_scalar("train/Loss", avg_loss, epoch)
        writer.add_scalar("train/Acc@1", top1, epoch)
        writer.add_scalar("train/F1-score", f1, epoch)
        writer.add_scalar("train/Precision", prec, epoch)
        writer.add_scalar("train/Recall", rec, epoch)
        writer.add_scalar("lr",lr,epoch)

        for name, param in model.named_parameters():
            writer.add_histogram(f"weights/{name}", param, epoch)
            writer.add_histogram(f"grads/{name}", param.grad, epoch)
        #eval
        model.eval()
        all_pred,all_losses,all_labels=[],[],[]
        with torch.no_grad():
            for data, label, padding_mask in tqdm(valid_loader, total=len(valid_loader)):
                data  = data.to(device)
                label = label.long().to(device)

                pred = model(data)             
                loss = coss_loss(pred, label) 


                all_pred.append(pred.cpu())
                all_labels.append(label.cpu())
                all_losses.append(loss.cpu().numpy())

            all_pred = torch.cat(all_pred, dim=0)      
            all_labels = torch.cat(all_labels, dim=0)        

            avg_loss = np.mean(all_losses)

            top1, top5 = accuracy(all_pred, all_labels, topk=(1,5))
            top1 = top1.item()
            top5 = top5.item()

            prec, rec, f1 = calculate_metrics(all_labels, all_pred)

            writer.add_scalar("val/Loss", avg_loss, epoch)
            writer.add_scalar("val/Acc@1", top1, epoch)
            writer.add_scalar("val/F1-score", f1, epoch)
            writer.add_scalar("val/Precision", prec, epoch)
            writer.add_scalar("val/Recall", rec, epoch)

            if old_acc<np.mean(top1) :
                old_acc=np.mean(top1)
                os.makedirs(f"out/{timestamp}",exist_ok=True)
                torch.save(model.state_dict(), f'out/{timestamp}/{epoch}.pt')
                torch.save(model.state_dict(), f'out/{timestamp}/best.pt')
            os.makedirs(f"out/{timestamp}/history",exist_ok=True)
            torch.save(model.state_dict(), f'out/{timestamp}/history/{epoch}.pt')

        all_pred,all_losses,all_labels=[],[],[]
        with torch.no_grad():
            for data, label, padding_mask in tqdm(test_loader, total=len(test_loader)):
                data  = data.to(device)
                label = label.long().to(device)

                pred = model(data)             
                loss = coss_loss(pred, label) 


                all_pred.append(pred.cpu())
                all_labels.append(label.cpu())
                all_losses.append(loss.cpu().numpy())

            all_pred = torch.cat(all_pred, dim=0)      
            all_labels = torch.cat(all_labels, dim=0)        

            avg_loss = np.mean(all_losses)

            top1, top5 = accuracy(all_pred, all_labels, topk=(1,5))
            top1 = top1.item()
            top5 = top5.item()

            prec, rec, f1 = calculate_metrics(all_labels, all_pred)
        writer.add_scalar("test/Loss", avg_loss, epoch)
        writer.add_scalar("test/Acc@1", top1, epoch)
        writer.add_scalar("test/F1-score", f1, epoch)
        writer.add_scalar("test/Precision", prec, epoch)
        writer.add_scalar("test/Recall", rec, epoch)
    #test
    model.load_state_dict(torch.load(f'out/{timestamp}/best.pt'))
    all_pred,all_losses,all_labels=[],[],[]
    with torch.no_grad():
        for data, label, padding_mask in tqdm(test_loader, total=len(test_loader)):
            data  = data.to(device)
            label = label.long().to(device)

            pred = model(data)             
            loss = coss_loss(pred, label) 


            all_pred.append(pred.cpu())
            all_labels.append(label.cpu())
            all_losses.append(loss.cpu().numpy())

        all_pred = torch.cat(all_pred, dim=0)      
        all_labels = torch.cat(all_labels, dim=0)        

        avg_loss = np.mean(all_losses)

        top1, top5 = accuracy(all_pred, all_labels, topk=(1,5))
        top1 = top1.item()
        top5 = top5.item()

        prec, rec, f1 = calculate_metrics(all_labels, all_pred)

    return avg_loss,top1,prec,rec,f1

if __name__=="__main__":
    args=parse_args()
    model_config=open_config(args.config_path)
    set_seed(args.seed)
    
    test_loss,test_acc1,test_precision,test_recall,test_f1=main(model_config,args)
    print(f"test Loss:{test_loss} , test Accuracy:{test_acc1} , test Precision:{test_precision} ,test Recall:{test_recall} test F1:{test_f1}")
    