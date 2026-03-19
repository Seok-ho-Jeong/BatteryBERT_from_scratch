# BatteryBERT_from_scratch

1. conda create -n batterybert python=3.10.16

2. pip install -r requirements.txt

3. python -m pip install --upgrade pip
4. python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
  --index-url https://download.pytorch.org/whl/cu128

5. CUDA_VISIBLE_DEVICES=0,1,2,3 python fold_ddp_train.py


