# CNN Image Classifier (PyTorch)

This project trains a CNN (ResNet18 by default) to classify images into **cat / dog / bear**.

## 1) Put images in folders

Place your images under:

```
data/raw/cat/
data/raw/dog/
data/raw/bear/
```

Folder names can also be Chinese (the scripts try to canonicalize common names).

## 2) Clean + split dataset

```
python scripts/prepare_data.py --src data/raw --dst data/processed --val-ratio 0.15 --test-ratio 0.15
```

This will create:

```
data/processed/train/<class>/
data/processed/val/<class>/
data/processed/test/<class>/
```

## 3) Train

```
python train.py --data data/processed --epochs 10 --batch-size 32 --lr 0.0005
```

The best checkpoint is saved to `checkpoints/best.pt`.

## 4) Evaluate (test set)

```
python eval.py --data data/processed --ckpt checkpoints/best.pt --split test
```

## 5) Predict one image

```
python predict.py --ckpt checkpoints/best.pt --image path/to/your.jpg
```

