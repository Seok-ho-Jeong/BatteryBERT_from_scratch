import os
import numpy as np
import random

import torch
from torch.utils.data import DataLoader

from data.norm_per_dataset.dataset_open import EVBatteryDataset 

def build_dataloaders(rank, args, brandnum, load_normalizer = False, world_size = None, verbose: bool = True,):
    num_core = args.num_core
    random_state = args.random_state
    logger = args.logger
    metadata_num = args.model_config["metadata_num"]
    feature_dim = args.feature_dim
    train_type = args.model_config["train_type"]
    fold_num = args.fold_num
    class_imbalance = args.class_imbalance
    batch_size = args.batch_size
    data_path = args.data_path
    all_car_path = os.path.join(args.car_path, "all_car_dict.npz.npy")
    
    device = args.device
    
    # dyad
    # ev1_normalization = args.ev1_normalization
    # ev2_normalization = args.ev2_normalization
    # ev3_normalization = args.ev3_normalization
    
    # fmae
    ev1_normalization = args.ev1_normalization
    ev2_normalization = args.ev2_normalization
    ev3_normalization = args.ev3_normalization
    ev4_normalization = args.ev4_normalization
    ev5_normalization = args.ev5_normalization
    ev6_normalization = args.ev6_normalization
    
    # --- 로깅 토글 러퍼 ---
    _log = logger.info if verbose and logger is not None else None
    
    # 전체 차량 번호 load
    ok_ng_car_dicts = {'train' : {'ok' : 0, 'ng' : 0},
                       'val' : {'ok' : 0, 'ng' : 0}, 
                       'test' : {'ok' : 0, 'ng' : 0}}

    train_dataset = EVBatteryDataset(feature_dim=feature_dim,
                                     normalization_path=(ev1_normalization,ev2_normalization,ev3_normalization,ev4_normalization,ev5_normalization,ev6_normalization),
                                     all_car_dict_path=all_car_path,
                                     data_path=data_path,
                                     data_type="train",
                                     train_type=train_type,
                                     device=device,
                                     logger=logger)
    
    if class_imbalance:
        args.model_config['pos_weight'] = train_dataset.pos_weight
        if _log is not None:
            _log(f"Train Class Imbalance : {class_imbalance}, Train pos_weight : {args.model_config['pos_weight']}")
    
    val_dataset = EVBatteryDataset(feature_dim=feature_dim,
                                   normalization_path=(ev1_normalization,ev2_normalization,ev3_normalization,ev4_normalization,ev5_normalization,ev6_normalization),
                                   all_car_dict_path=all_car_path,
                                   data_path=data_path,
                                   data_type="val",
                                   train_type=train_type,
                                   device=device,
                                   logger=logger)
    
    
    test_dataset = EVBatteryDataset(feature_dim=feature_dim,
                                    normalization_path=(ev1_normalization,ev2_normalization,ev3_normalization,ev4_normalization,ev5_normalization,ev6_normalization),
                                    all_car_dict_path=all_car_path,
                                    data_path=data_path,
                                    data_type="test",
                                    train_type=train_type,
                                    device=device,
                                    logger=logger)
    # dyad
    # if brandnum == -1:
    #     brand_list = [1,2,3]
    # else:
    #     brand_list = [brandnum]
    
    # fmae
    if brandnum == -1:
        brand_list = [1,2,3,4,5,6]
    else:
        brand_list = [brandnum]
    
    
    
    for i in brand_list:  
        if _log is not None:
            _log(f"BatteryBrand{i} loading...")
        rng = random.Random(random_state)
        
        brand_car_path = os.path.join(args.car_path, f"ind_odd_dict{i}.npz.npy")
        ind_ood_car_dict = np.load(brand_car_path, allow_pickle=True).item()
        
        # 정상 차량, 이상 차량 번호 load
        ind_car_num_list = ind_ood_car_dict['ind_sorted']
        ood_car_num_list = ind_ood_car_dict['ood_sorted']
        
        rng.shuffle(ind_car_num_list)
        rng.shuffle(ood_car_num_list)
    
        train_ok = ind_car_num_list[:int(fold_num * len(ind_car_num_list) / 5)] + ind_car_num_list[
                                                int((fold_num + 1) * len(ind_car_num_list) / 5):]
        train_ng = ood_car_num_list[int(fold_num * len(ood_car_num_list) / 5):int((fold_num + 1) * len(ood_car_num_list) / 5)]
        
        test_ok = ind_car_num_list[int(fold_num * len(ind_car_num_list) / 5):int((fold_num + 1) * len(ind_car_num_list) / 5)]
        test_ng = ood_car_num_list[:int(fold_num * len(ood_car_num_list) / 5)] + ood_car_num_list[int((fold_num + 1) * len(ood_car_num_list) / 5):]
        
        # train 차량, val 차량으로 분할
        val_ok = rng.sample(train_ok, k= max(1, int(len(train_ok)/5)) if len(train_ok) >=5 else 0)
        val_ng = rng.sample(train_ng, k= max(1, int(len(train_ng)/5)) if len(train_ng) >=5 else 0)
        
        train_ok = [car for car in train_ok if car not in val_ok]
        train_ng = [car for car in train_ng if car not in val_ng]
        
        train_dataset.load_batterybrand(car_list = train_ok+train_ng,
                                        brandnum = i)
        val_dataset.load_batterybrand(car_list = val_ok+val_ng,
                                        brandnum = i)
        test_dataset.load_batterybrand(car_list = test_ok+test_ng,
                                        brandnum = i)
        
        ok_ng_car_dicts['train']['ok'] += len(train_ok)
        ok_ng_car_dicts['train']['ng'] += len(train_ng)
        ok_ng_car_dicts['val']['ok'] += len(val_ok) 
        ok_ng_car_dicts['val']['ng'] += len(val_ng)
        ok_ng_car_dicts['test']['ok'] += len(test_ok)
        ok_ng_car_dicts['test']['ng'] += len(test_ng)

        if _log is not None:
            _log(f"BatteryBrand{i} load")
            _log(f"Train Ok Car : {len(train_ok)}, Ng Car : {len(train_ng)}")
            _log(f"Val Ok Car : {len(val_ok)}, Ng Car : {len(val_ng)}")
            _log(f"Test Ok Car : {len(test_ok)}, Ng Car : {len(test_ng)}\n")
            
    if _log is not None:
        
        train_dataset.get_total_num_snippets()
        val_dataset.get_total_num_snippets()
        test_dataset.get_total_num_snippets()
        
        _log(f"Metadata Number : {metadata_num}\n") # 1 : mileage, 2 : mileage, charge_segment
    
    # data loader
    drop_last = False

    if load_normalizer:
        return None, None, None, None, None, None
    
    train_sampler = torch.utils.data.distributed.DistributedSampler(
                        train_dataset,
                        num_replicas=world_size,
                        rank=rank,
                        shuffle=True,
                    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_core,
        pin_memory=True,
        drop_last=drop_last,
    )
    
    val_sampler = None
    test_sampler = None
    
    val_loader = None
    test_loader = None
    
    if rank == 0:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            num_workers=num_core,
            pin_memory=True,
            drop_last=drop_last,
            )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            num_workers=num_core,
            pin_memory=True,
            drop_last=drop_last,
        )

    if _log is not None:
        _log(
            f"Dataloader - shuffle : {False}, drop last : {drop_last}, variable_length : {False}"
        )

    
    return train_loader, val_loader, test_loader, train_sampler, val_sampler, test_sampler
 
