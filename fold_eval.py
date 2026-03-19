import os
import sys
import argparse
from shutil import copyfile
import yaml
from munch import Munch
import torch
import numpy as np
from tqdm import tqdm
from utils.utils import make_save_dir, init_seeds, select_device, get_logger
from utils.evaluation import tsne_save
from data import build_dataloaders

from model import get_model, embedding_func, get_embedding
from model.lgbm import classifier_head



def eval(args):
    # init
    init_seeds(args.random_state)

    args.device = select_device(args.device, batch_size=args.batch_size)
    model = get_model(args)
    
    model.load_state_dict(torch.load(os.path.join(args.model_path,"model","best_model.pt"), map_location="cpu"))
    model.to(args.device)
    
    # dataset load
    args.logger.info(f"Dataset - Fold {args.fold_num} loading...\n")
    
    # BatteryBrand 1 Dataset Load
    train_loader, val_loader, test_loader = build_dataloaders(args, brandnum=1)
    
    args.logger.info("Battery dataset loaded")
    
    # training
    args.logger.info(model)
    args.logger.info(
        f"number of parameters : {sum(p.numel() for p in model.parameters() if p.requires_grad)}"
    )
    
    # EV1
    (train_pre_ev1_raw_emb, train_pre_ev1_norm_emb), (train_pre_ev1_labels, train_pre_ev1_brands, train_pre_ev1_ids) = get_embedding(args=args,
                                        model=model,
                                        dataloader=train_loader,
                                        logger=args.logger,
                                        device=args.device,
                                        desc="ev1_pre",
                                        out_dir=args.save_result_dir,
                                        data_type = "pre_embedding", # pre_embedding / post_embedding
                                        )
    
    (train_post_ev1_emb, train_post_ev1_cls_emb), (train_post_ev1_labels, train_post_ev1_brands, train_post_ev1_ids) = get_embedding(args=args,
                                    model=model,
                                    dataloader=train_loader,
                                    logger=args.logger,
                                    device=args.device,
                                    desc="ev1_post",
                                    out_dir=args.save_result_dir,
                                    data_type = "post_embedding", # pre_embedding / post_embedding
                                    )
    
    (val_pre_ev1_raw_emb, val_pre_ev1_norm_emb), (val_pre_ev1_labels, val_pre_ev1_brands, val_pre_ev1_ids) = get_embedding(args=args,
                                    model=model,
                                    dataloader=val_loader,
                                    logger=args.logger,
                                    device=args.device,
                                    desc="ev1_pre",
                                    out_dir=args.save_result_dir,
                                    data_type = "pre_embedding", # pre_embedding / post_embedding
                                    )
    
    (val_post_ev1_emb, val_post_ev1_cls_emb), (val_post_ev1_labels, val_post_ev1_brands, val_post_ev1_ids) = get_embedding(args=args,
                                    model=model,
                                    dataloader=val_loader,
                                    logger=args.logger,
                                    device=args.device,
                                    desc="ev1_post",
                                    out_dir=args.save_result_dir,
                                    data_type = "post_embedding", # pre_embedding / post_embedding
                                    )
    
    (test_pre_ev1_raw_emb, test_pre_ev1_norm_emb), (test_pre_ev1_labels, test_pre_ev1_brands, test_pre_ev1_ids)  = get_embedding(args=args,
                                    model=model,
                                    dataloader=test_loader,
                                    logger=args.logger,
                                    device=args.device,
                                    desc="ev1_pre",
                                    out_dir=args.save_result_dir,
                                    data_type = "pre_embedding", # pre_embedding / post_embedding
                                    )
    
    (test_post_ev1_emb, test_post_ev1_cls_emb), (test_post_ev1_labels, test_post_ev1_brands, test_post_ev1_ids) = get_embedding(args=args,
                                    model=model,
                                    dataloader=test_loader,
                                    logger=args.logger,
                                    device=args.device,
                                    desc="ev1_post",
                                    out_dir=args.save_result_dir,
                                    data_type = "post_embedding", # pre_embedding / post_embedding
                                    )
    

    classifier_head(args=args,
                    logger=args.logger,
                    train_set=(train_post_ev1_cls_emb, train_post_ev1_labels),
                    val_set=(val_post_ev1_cls_emb, val_post_ev1_labels),
                    test_set=(test_post_ev1_cls_emb, test_post_ev1_labels),
                    train_ids = train_post_ev1_ids,
                    val_ids = val_post_ev1_ids,
                    test_ids = test_post_ev1_ids,
                    desc="EV1 post embedding label based Classifier")
    
    
    # BatteryBrand 2 Dataset Load
    train_loader, val_loader, test_loader = build_dataloaders(args, brandnum=2)
    
    (train_pre_ev2_raw_emb, train_pre_ev2_norm_emb), (train_pre_ev2_labels, train_pre_ev2_brands, train_pre_ev2_ids) = get_embedding(args=args,
                                model=model,
                                dataloader=train_loader,
                                logger=args.logger,
                                device=args.device,
                                desc="ev2_pre",
                                out_dir=args.save_result_dir,
                                data_type = "pre_embedding", # pre_embedding / post_embedding
                                  )
    
    (train_post_ev2_emb, train_post_ev2_cls_emb), (train_post_ev2_labels, train_post_ev2_brands, train_post_ev2_ids) = get_embedding(args=args,
                                    model=model,
                                    dataloader=train_loader,
                                    logger=args.logger,
                                    device=args.device,
                                    desc="ev2_post",
                                    out_dir=args.save_result_dir,
                                    data_type = "post_embedding", # pre_embedding / post_embedding
                                    )
    
    (val_pre_ev2_raw_emb, val_pre_ev2_norm_emb), (val_pre_ev2_labels, val_pre_ev2_brands, val_pre_ev2_ids) = get_embedding(args=args,
                                model=model,
                                dataloader=val_loader,
                                logger=args.logger,
                                device=args.device,
                                desc="ev2_pre",
                                out_dir=args.save_result_dir,
                                data_type = "pre_embedding", # pre_embedding / post_embedding
                                )
    
    (val_post_ev2_emb, val_post_ev2_cls_emb), (val_post_ev2_labels, val_post_ev2_brands, val_post_ev2_ids) = get_embedding(args=args,
                                    model=model,
                                    dataloader=val_loader,
                                    logger=args.logger,
                                    device=args.device,
                                    desc="ev2_post",
                                    out_dir=args.save_result_dir,
                                    data_type = "post_embedding", # pre_embedding / post_embedding
                                    )
    
    (test_pre_ev2_raw_emb, test_pre_ev2_norm_emb), (test_pre_ev2_labels, test_pre_ev2_brands, test_pre_ev2_ids) = get_embedding(args=args,
                                model=model,
                                dataloader=test_loader,
                                logger=args.logger,
                                device=args.device,
                                desc="ev2_pre",
                                out_dir=args.save_result_dir,
                                data_type = "pre_embedding", # pre_embedding / post_embedding
                                )
    
    (test_post_ev2_emb, test_post_ev2_cls_emb), (test_post_ev2_labels, test_post_ev2_brands, test_post_ev2_ids)  = get_embedding(args=args,
                                model=model,
                                dataloader=test_loader,
                                logger=args.logger,
                                device=args.device,
                                desc="ev2_post",
                                out_dir=args.save_result_dir,
                                data_type = "post_embedding", # pre_embedding / post_embedding
                                )
    
    # LightGBM Classifier  
    classifier_head(args=args,
                    logger=args.logger,
                    train_set=(train_post_ev2_cls_emb, train_post_ev2_labels),
                    val_set=(val_post_ev2_cls_emb, val_post_ev2_labels),
                    test_set=(test_post_ev2_cls_emb, test_post_ev2_labels),
                    train_ids = train_post_ev2_ids,
                    val_ids = val_post_ev2_ids,
                    test_ids = test_post_ev2_ids,
                    desc="EV2 post embedding label based Classifier")
    
    # BatteryBrand 3 Dataset Load
    train_loader, val_loader, test_loader = build_dataloaders(args, brandnum=3)
    
    (train_pre_ev3_raw_emb, train_pre_ev3_norm_emb), (train_pre_ev3_labels, train_pre_ev3_brands, train_pre_ev3_ids) = get_embedding(args=args,
                                model=model,
                                dataloader=train_loader,
                                logger=args.logger,
                                device=args.device,
                                desc="ev2_pre",
                                out_dir=args.save_result_dir,
                                data_type = "pre_embedding", # pre_embedding / post_embedding
                                  )
    
    (train_post_ev3_emb, train_post_ev3_cls_emb), (train_post_ev3_labels, train_post_ev3_brands, train_post_ev3_ids) = get_embedding(args=args,
                                    model=model,
                                    dataloader=train_loader,
                                    logger=args.logger,
                                    device=args.device,
                                    desc="ev3_post",
                                    out_dir=args.save_result_dir,
                                    data_type = "post_embedding", # pre_embedding / post_embedding
                                    )
    
    (val_pre_ev3_raw_emb, val_pre_ev3_norm_emb), (val_pre_ev3_labels, val_pre_ev3_brands, val_pre_ev3_ids) = get_embedding(args=args,
                                model=model,
                                dataloader=val_loader,
                                logger=args.logger,
                                device=args.device,
                                desc="ev2_pre",
                                out_dir=args.save_result_dir,
                                data_type = "pre_embedding", # pre_embedding / post_embedding
                                )
    
    (val_post_ev3_emb, val_post_ev3_cls_emb), (val_post_ev3_labels, val_post_ev3_brands, val_post_ev3_ids) = get_embedding(args=args,
                                    model=model,
                                    dataloader=val_loader,
                                    logger=args.logger,
                                    device=args.device,
                                    desc="ev3_post",
                                    out_dir=args.save_result_dir,
                                    data_type = "post_embedding", # pre_embedding / post_embedding
                                    )
    
    (test_pre_ev3_raw_emb, test_pre_ev3_norm_emb), (test_pre_ev3_labels, test_pre_ev3_brands, test_pre_ev3_ids) = get_embedding(args=args,
                                model=model,
                                dataloader=test_loader,
                                logger=args.logger,
                                device=args.device,
                                desc="ev2_pre",
                                out_dir=args.save_result_dir,
                                data_type = "pre_embedding", # pre_embedding / post_embedding
                                )
    
    (test_post_ev3_emb, test_post_ev3_cls_emb), (test_post_ev3_labels, test_post_ev3_brands, test_post_ev3_ids)  = get_embedding(args=args,
                                model=model,
                                dataloader=test_loader,
                                logger=args.logger,
                                device=args.device,
                                desc="ev3_post",
                                out_dir=args.save_result_dir,
                                data_type = "post_embedding", # pre_embedding / post_embedding
                                )
    
    # LightGBM Classifier 
    classifier_head(args=args,
                    logger=args.logger,
                    train_set=(train_post_ev3_cls_emb, train_post_ev3_labels),
                    val_set=(val_post_ev3_cls_emb, val_post_ev3_labels),
                    test_set=(test_post_ev3_cls_emb, test_post_ev3_labels),
                    train_ids = train_post_ev3_ids,
                    val_ids = val_post_ev3_ids,
                    test_ids = test_post_ev3_ids,
                    desc="EV3 post embedding label based Classifier")
    

    def _visualization_per_dataset(args, total_pre_ev1_emb, total_pre_ev2_emb, total_post_ev1_emb, total_post_ev2_emb, label_id = [1,2], desc="train"):
        # total (ev1 vs ev2)
        total_pre_emb = np.concatenate([total_pre_ev1_emb, total_pre_ev2_emb])
        
        pre_emb_dict = {'test': {'emb' : None, 'length' : [len(total_pre_ev1_emb),len(total_pre_ev2_emb)]},}
        pre_emb_dict['test']['emb'] = total_pre_emb
        
        total_post_emb = np.concatenate([total_post_ev1_emb, total_post_ev2_emb], axis=0)
        
        post_emb_dict = {'test': {'emb' : None, 'length' : [len(total_post_ev1_emb),len(total_post_ev2_emb)]},}
        post_emb_dict['test']['emb'] = total_post_emb
        
        tsne_save(args, pre_emb_dict ,s=args.s, alpha=args.alpha, same_num=args.same_num, pref = f"{desc}_pre_ev{label_id[0]}_ev{label_id[1]}", label_list=[f"EV{label_id[0]}", f"EV{label_id[1]}"])
        tsne_save(args, post_emb_dict ,s=args.s, alpha=args.alpha, same_num=args.same_num, pref = f"{desc}_post_ev{label_id[0]}_ev{label_id[1]}", label_list=[f"EV{label_id[0]}", f"EV{label_id[1]}"])


    # train
    total_pre_ev1_emb = np.concatenate([train_pre_ev1_raw_emb], axis=0)
    total_pre_ev2_emb = np.concatenate([train_pre_ev2_raw_emb], axis=0)
    total_pre_ev3_emb = np.concatenate([train_pre_ev3_raw_emb], axis=0)
    
    total_post_ev1_emb = np.concatenate([train_post_ev1_emb], axis=0)
    total_post_ev2_emb = np.concatenate([train_post_ev2_emb], axis=0)
    total_post_ev3_emb = np.concatenate([train_post_ev3_emb], axis=0)
    
   
    _visualization_per_dataset(args=args,
                              total_pre_ev1_emb=total_pre_ev1_emb,
                              total_pre_ev2_emb=total_pre_ev2_emb,
                              total_post_ev1_emb=total_post_ev1_emb,
                              total_post_ev2_emb=total_post_ev2_emb,
                              label_id=[1,2],
                              desc="train")
    
    _visualization_per_dataset(args=args,
                              total_pre_ev1_emb=total_pre_ev2_emb,
                              total_pre_ev2_emb=total_pre_ev3_emb,
                              total_post_ev1_emb=total_post_ev2_emb,
                              total_post_ev2_emb=total_post_ev3_emb,
                              label_id=[2,3],
                              desc="train")
    
    _visualization_per_dataset(args=args,
                              total_pre_ev1_emb=total_pre_ev1_emb,
                              total_pre_ev2_emb=total_pre_ev3_emb,
                              total_post_ev1_emb=total_post_ev1_emb,
                              total_post_ev2_emb=total_post_ev3_emb,
                              label_id=[1,3],
                              desc="train")
    
    # val
    total_pre_ev1_emb = np.concatenate([val_pre_ev1_raw_emb], axis=0)
    total_pre_ev2_emb = np.concatenate([val_pre_ev2_raw_emb], axis=0)
    total_pre_ev3_emb = np.concatenate([val_pre_ev3_raw_emb], axis=0)
    
    total_post_ev1_emb = np.concatenate([val_post_ev1_emb], axis=0)
    total_post_ev2_emb = np.concatenate([val_post_ev2_emb], axis=0)
    total_post_ev3_emb = np.concatenate([val_post_ev3_emb], axis=0)
    
    
    _visualization_per_dataset(args=args,
                              total_pre_ev1_emb=total_pre_ev1_emb,
                              total_pre_ev2_emb=total_pre_ev2_emb,
                              total_post_ev1_emb=total_post_ev1_emb,
                              total_post_ev2_emb=total_post_ev2_emb,
                              label_id=[1,2],
                              desc="val")
    
    _visualization_per_dataset(args=args,
                              total_pre_ev1_emb=total_pre_ev2_emb,
                              total_pre_ev2_emb=total_pre_ev3_emb,
                              total_post_ev1_emb=total_post_ev2_emb,
                              total_post_ev2_emb=total_post_ev3_emb,
                              label_id=[2,3],
                              desc="val")
    
    _visualization_per_dataset(args=args,
                              total_pre_ev1_emb=total_pre_ev1_emb,
                              total_pre_ev2_emb=total_pre_ev3_emb,
                              total_post_ev1_emb=total_post_ev1_emb,
                              total_post_ev2_emb=total_post_ev3_emb,
                              label_id=[1,3],
                              desc="val")
    
    # test
    total_pre_ev1_emb = np.concatenate([test_pre_ev1_raw_emb], axis=0)
    total_pre_ev2_emb = np.concatenate([test_pre_ev2_raw_emb], axis=0)
    total_pre_ev3_emb = np.concatenate([test_pre_ev3_raw_emb], axis=0)
    
    total_post_ev1_emb = np.concatenate([test_post_ev1_emb], axis=0)
    total_post_ev2_emb = np.concatenate([test_post_ev2_emb], axis=0)
    total_post_ev3_emb = np.concatenate([test_post_ev3_emb], axis=0)
    
    
    _visualization_per_dataset(args=args,
                              total_pre_ev1_emb=total_pre_ev1_emb,
                              total_pre_ev2_emb=total_pre_ev2_emb,
                              total_post_ev1_emb=total_post_ev1_emb,
                              total_post_ev2_emb=total_post_ev2_emb,
                              label_id=[1,2],
                              desc="test")
    
    _visualization_per_dataset(args=args,
                              total_pre_ev1_emb=total_pre_ev2_emb,
                              total_pre_ev2_emb=total_pre_ev3_emb,
                              total_post_ev1_emb=total_post_ev2_emb,
                              total_post_ev2_emb=total_post_ev3_emb,
                              label_id=[2,3],
                              desc="test")
    
    _visualization_per_dataset(args=args,
                              total_pre_ev1_emb=total_pre_ev1_emb,
                              total_pre_ev2_emb=total_pre_ev3_emb,
                              total_post_ev1_emb=total_post_ev1_emb,
                              total_post_ev2_emb=total_post_ev3_emb,
                              label_id=[1,3],
                              desc="test")

    # total
    total_pre_ev1_emb = np.concatenate([train_pre_ev1_raw_emb, val_pre_ev1_raw_emb], axis=0)
    total_pre_ev2_emb = np.concatenate([train_pre_ev2_raw_emb, val_pre_ev2_raw_emb], axis=0)
    total_pre_ev3_emb = np.concatenate([train_pre_ev3_raw_emb, val_pre_ev3_raw_emb], axis=0)
    
    total_post_ev1_emb = np.concatenate([train_post_ev1_emb, val_post_ev1_emb], axis=0)
    total_post_ev2_emb = np.concatenate([train_post_ev2_emb, val_post_ev2_emb], axis=0)
    total_post_ev3_emb = np.concatenate([train_post_ev3_emb, val_post_ev3_emb], axis=0)
    
    _visualization_per_dataset(args=args,
                              total_pre_ev1_emb=total_pre_ev1_emb,
                              total_pre_ev2_emb=total_pre_ev2_emb,
                              total_post_ev1_emb=total_post_ev1_emb,
                              total_post_ev2_emb=total_post_ev2_emb,
                              label_id=[1,2],
                              desc="train_val")
    
    _visualization_per_dataset(args=args,
                              total_pre_ev1_emb=total_pre_ev2_emb,
                              total_pre_ev2_emb=total_pre_ev3_emb,
                              total_post_ev1_emb=total_post_ev2_emb,
                              total_post_ev2_emb=total_post_ev3_emb,
                              label_id=[2,3],
                              desc="train_val")
    
    _visualization_per_dataset(args=args,
                              total_pre_ev1_emb=total_pre_ev1_emb,
                              total_pre_ev2_emb=total_pre_ev3_emb,
                              total_post_ev1_emb=total_post_ev1_emb,
                              total_post_ev2_emb=total_post_ev3_emb,
                              label_id=[1,3],
                              desc="train_val")
    
    
    # total(train+val+test)
    total_pre_ev1_emb = np.concatenate([train_pre_ev1_raw_emb, val_pre_ev1_raw_emb, test_pre_ev1_raw_emb], axis=0)
    total_pre_ev2_emb = np.concatenate([train_pre_ev2_raw_emb, val_pre_ev2_raw_emb, test_pre_ev2_raw_emb], axis=0)
    total_pre_ev3_emb = np.concatenate([train_pre_ev3_raw_emb, val_pre_ev3_raw_emb, test_pre_ev3_raw_emb], axis=0)
    
    total_post_ev1_emb = np.concatenate([train_post_ev1_emb, val_post_ev1_emb, test_post_ev1_emb], axis=0)
    total_post_ev2_emb = np.concatenate([train_post_ev2_emb, val_post_ev2_emb, test_post_ev2_emb], axis=0)
    total_post_ev3_emb = np.concatenate([train_post_ev3_emb, val_post_ev3_emb, test_post_ev3_emb], axis=0)
    
   
    _visualization_per_dataset(args=args,
                              total_pre_ev1_emb=total_pre_ev1_emb,
                              total_pre_ev2_emb=total_pre_ev2_emb,
                              total_post_ev1_emb=total_post_ev1_emb,
                              total_post_ev2_emb=total_post_ev2_emb,
                              label_id=[1,2],
                              desc="all")
    
    _visualization_per_dataset(args=args,
                              total_pre_ev1_emb=total_pre_ev2_emb,
                              total_pre_ev2_emb=total_pre_ev3_emb,
                              total_post_ev1_emb=total_post_ev2_emb,
                              total_post_ev2_emb=total_post_ev3_emb,
                              label_id=[2,3],
                              desc="all")
    
    _visualization_per_dataset(args=args,
                              total_pre_ev1_emb=total_pre_ev1_emb,
                              total_pre_ev2_emb=total_pre_ev3_emb,
                              total_post_ev1_emb=total_post_ev1_emb,
                              total_post_ev2_emb=total_post_ev3_emb,
                              label_id=[1,3],
                              desc="all")
    
    

    args.logger.info(f"Evaluation done!!\n")

    
if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="[SDI] training torch model")
    parser.add_argument(
        "--config", default='./cfg/eval_open_2.yaml', help="path to yaml config file", type=str
    )
    parser.add_argument(
        "--s", default=4.0, type=float
    )
    parser.add_argument(
        "--alpha", default=0.7, type=float
    )
    parser.add_argument(
        "--same_num", default=False, type=bool
    )
    parser.add_argument("--device_num", default=0, type=int)
 
    parsed_args = parser.parse_args()

    with open(parsed_args.config, "r") as f:
        params = yaml.load(f, Loader=yaml.FullLoader)
    args = Munch(params, **vars(parsed_args))

    # Save setting
    args.save_dir = os.path.abspath(args.save_dir)
    args = make_save_dir(args)
    args.logger = get_logger(args)
    
    
    copyfile(
        os.path.abspath(sys.argv[0]),
        os.path.join(args.save_dir, os.path.basename(sys.argv[0])),
    )

    eval(args)


    
    

