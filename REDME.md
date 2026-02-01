# UniMDD

## 启动训练

```
python main.py --config_path ./config/LMVD.yaml --dataset_path ./dataset/LMVD/
tensorboard --log_dir ./log
```

## 推理测试

```
python inference --config_path ./config/LMVD.yaml --dataset_path ./dataset/LMVD/ --ckpt_path ./out/time/best.pt
```
