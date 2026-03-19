import os
import sys
from tqdm import tqdm
import torch
import numpy as np
import math
from model.battery_bert import BatteryBERT

from sklearn.metrics import (
    roc_auc_score,

)

def get_model(args):
    # load model configuration
    params = dict(**args.model_config) # ** : 딕셔너리 key-value 쌍이 함수 인자로 전달
    params['d_in'] = args.feature_dim
    params['random_state'] = args.random_state
    params['device'] = args.device
    model = BatteryBERT(**params).to(args.device)
    return model

def adjust_learning_rate(args, optimizer, epoch):
    """Decay the learning rate with half-cycle cosine after warmup"""
    if epoch < args.warmup_epochs:
        lr = args.lr * epoch / args.warmup_epochs 
    else:
        lr = args.min_lr + (args.lr - args.min_lr) * 0.5 * \
            (1. + math.cos(math.pi * (epoch - args.warmup_epochs) / (args.epochs - args.warmup_epochs)))
    for param_group in optimizer.param_groups:
        if "lr_scale" in param_group:
            param_group["lr"] = lr * param_group["lr_scale"]
        else:
            param_group["lr"] = lr
    return lr

def run_model(
    args,
    model,
    dataloader,
    epoch,
    logger,
    optimizer=None,
    device="cpu",
    train_mode=True,
    desc_mode="train",
    train_type="pretrain",
):
    if train_mode:
        model.train()
    else:
        model.eval()

    tot_probs, tot_logits, tot_ys= [], [], []
        
    result = None
    meta_info = None
    
    p_bar = tqdm(
        dataloader,
        total=len(dataloader),
        ncols=160,
        mininterval=1,
        maxinterval=10,
        miniters=1,
        file = sys.stdout,
    )
    
    tot_loss = 0
    
    seen = 0
    for i, batch in enumerate(p_bar):
        
        with torch.set_grad_enabled(train_mode):
            x, masked_x, mask, vehicle_label, charge_segment, mileage, lengths, vehicle_id = batch
            x = x.to(device, dtype=torch.float32, non_blocking=True)
            masked_x = masked_x.to(device, dtype=torch.float32, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            vehicle_label = vehicle_label.to(device, dtype=torch.int64, non_blocking=True)
            charge_segment = charge_segment.to(device, dtype=torch.float32, non_blocking=True)
            mileage = mileage.to(device, dtype=torch.float32, non_blocking=True)
            vehicle_id = vehicle_id.to(device, dtype=torch.int64, non_blocking=True)
            
            batch_size = x.size(0)
            
            if train_mode:
                adjust_learning_rate(args, optimizer, i / len(dataloader) + epoch,)
            
            if train_type == "pretrain":
                train_info = (x, masked_x, mask)
                
            else: # finetune
                
                if args.model_config['metadata_num'] == 3:
                    meta_info = (mileage, charge_segment.float(), vehicle_id.float())
                elif args.model_config['metadata_num'] == 2:
                    meta_info = (mileage, charge_segment.float())
                else:
                    meta_info = mileage
                
                train_info = (x, meta_info, vehicle_label)     
                           
            out = model(train_info)
                
            loss = out["loss"]

            tot_loss += loss.item() * batch_size
            
            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
        seen += batch_size
        epoch_desc = f"[{epoch+1} epoch - {desc_mode};{train_type}] loss : {tot_loss/seen:.6f}"
        p_bar.set_description(epoch_desc)  

    num_samples = len(dataloader.dataset) # dataset의 전체 샘플 개수
    tot_loss = tot_loss / num_samples


    loss_info = {
        "tot_loss": tot_loss,
    }
 
    total_desc = f"[{epoch+1} epoch - {desc_mode};{train_type}], loss : {tot_loss:.6f}"
    
    logger.info(total_desc)

    return loss_info, result
    
class embedding_func:
        
    def pre_embedding(args,
                    model,
                    dataloader,
                    logger,
                    device,
                    desc,
                    out_dir,
                    tau=None,):
        
        os.makedirs(out_dir, exist_ok=True)
        
        p_bar = tqdm(
            dataloader,
            total=len(dataloader),
            ncols=160,
            mininterval=1,
            maxinterval=10,
            miniters=1,
            file = sys.stdout,
        )
        
        model.eval()
        
        raw_embs = []
        norm_embs=[]
        vehicle_ids = []
        tot_ys = []
        tot_brands = []
        
        for i, batch in enumerate(p_bar):
            
            with torch.set_grad_enabled(False):
                
                x, masked_x, mask, vehicle_label, charge_segment, mileage, lengths, vehicle_id = batch
                x = x.to(device, non_blocking=True)
                masked_x = masked_x.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                vehicle_label = vehicle_label.to(device, non_blocking=True)
                charge_segment = charge_segment.to(device, non_blocking=True)
                mileage = mileage.to(device, non_blocking=True)
                vehicle_id = vehicle_id.to(device, non_blocking=True)
                
                batch_size = x.size(0)
                
                norm_embs.append(x.detach().cpu().numpy().reshape(batch_size, -1))
                raw_embs.append(masked_x.detach().cpu().numpy().reshape(batch_size, -1)) # masked_x = raw_x

                vehicle_ids.append(vehicle_id.detach().cpu().numpy())
                tot_ys.append(vehicle_label.detach().cpu().numpy())
                tot_brands.append(mask.detach().cpu().numpy())
                
        # Visualization
        norm_embs = np.concatenate(norm_embs,axis=0)
        raw_embs = np.concatenate(raw_embs,axis=0)
        vehicle_ids = np.concatenate(vehicle_ids, axis=0)
        tot_ys = np.concatenate(tot_ys, axis=0)
        tot_brands = np.concatenate(tot_brands, axis=0)
        
        return (raw_embs, norm_embs), (tot_ys, tot_brands, vehicle_ids)

        
    def post_embedding(args,
                        model,
                        dataloader,
                        logger,
                        device,
                        desc,
                        out_dir,
                        tau=None,):
        
        model.eval()
        
        tot_ys= []
          
        meta_info = None
        
        p_bar = tqdm(
            dataloader,
            total=len(dataloader),
            ncols=160,
            mininterval=1,
            maxinterval=10,
            miniters=1,
            file = sys.stdout,
        )
        
        embs=[]
        cls_embs=[]
        
        vehicle_ids=[]
        tot_brands=[]
        
        for i, batch in enumerate(p_bar):
            
            with torch.set_grad_enabled(False):
                
                x, masked_x, mask, vehicle_label, charge_segment, mileage, lengths, vehicle_id = batch
                x = x.to(device, non_blocking=True)
                masked_x = masked_x.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                vehicle_label = vehicle_label.to(device, non_blocking=True)
                charge_segment = charge_segment.to(device, non_blocking=True)
                mileage = mileage.to(device, non_blocking=True)
                vehicle_id = vehicle_id.to(device, non_blocking=True)
                
                batch_size = x.size(0)

                if args.model_config['metadata_num'] == 3:
                        meta_info = (mileage, charge_segment.float(), vehicle_id.float())
                elif args.model_config['metadata_num'] == 2:
                    meta_info = (mileage, charge_segment.float())
                else:
                    meta_info = mileage
                
                train_info = (x, meta_info, vehicle_label)
        
                out = model(train_info) 
                
                emb = out["emb"]
                cls_emb = out["cls_emb"]

                vehicle_ids.append(vehicle_id.detach().cpu().numpy())
                tot_ys.append(vehicle_label.detach().cpu().numpy())
                embs.append(emb.detach().cpu().numpy())
                cls_embs.append(cls_emb.detach().cpu().numpy())
                tot_brands.append(mask.detach().cpu().numpy())
                
        
        # Visualization
        embs = np.concatenate(embs,axis=0)
        cls_embs = np.concatenate(cls_embs,axis=0)
        
        vehicle_ids = np.concatenate(vehicle_ids, axis=0)
        tot_ys = np.concatenate(tot_ys, axis=0)
        tot_brands = np.concatenate(tot_brands, axis=0)

        return (embs, cls_embs), (tot_ys, tot_brands, vehicle_ids)

def get_embedding(args,
                  model,
                  dataloader,
                  logger,
                  device,
                  desc,
                  out_dir,
                  data_type = "pre_embedding", # pre_embedding / post_embedding
                  ):
    

    logger.info(f"[Get Embedding] data_type : {data_type} ...\n")
    
    fn = getattr(embedding_func, data_type)

    emb, label = fn(args=args,
                    model=model,
                    dataloader=dataloader,
                    logger=logger,
                    device=device,
                    desc=desc,
                    out_dir=out_dir,)
    
    return emb, label