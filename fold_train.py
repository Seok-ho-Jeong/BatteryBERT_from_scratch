import os
import sys
import argparse
from shutil import copyfile
import yaml
import torch
from munch import Munch
from utils.utils import make_save_dir, init_seeds, select_device, get_logger
from utils.plot import loss_visual
from data import build_dataloaders
from model import get_model, run_model


# from torch.optim.lr_scheduler import CosineAnnealingLR

def train(args):
    # init
    init_seeds(args.random_state)
    
    args.device = select_device(args.device, batch_size=args.batch_size)

    model = get_model(args)
    
    # dataset load
    args.logger.info(f"Dataset - Fold {args.fold_num} loading...\n")
    train_loader, val_loader, test_loader = build_dataloaders(args, brandnum=-1)
    if args.model_config['pos_weight'] != 1:
        args.logger.info(f"Updated pos_weight : {args.model_config['pos_weight']}")
    args.logger.info("Battery dataset loaded")
    
    # training
    args.logger.info(model)
    args.logger.info(
        f"number of parameters : {sum(p.numel() for p in model.parameters() if p.requires_grad)}"
    )

    args.logger.info(f"Model training type : {args.model_config['train_type']}\n")

    optimizer = torch.optim.AdamW(
    model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    
    
    args.logger.info("Model Training start")
    
    best_loss = 10**9
    
    loss_dict = {"train": [], "val": []}

    # pretrain
    try:
        for epoch in range(args.epochs):
            train_loss_info, _  = run_model(
                args=args,
                model=model,
                dataloader=train_loader,
                epoch=epoch,
                optimizer=optimizer,
                device=args.device,
                train_mode=True,
                logger=args.logger,
                desc_mode="train",
                train_type=args.model_config["train_type"],
            )

            val_loss_info, _  = run_model(
                args=args,
                model=model,
                dataloader=val_loader,
                epoch=epoch,
                device=args.device,
                train_mode=False,
                logger=args.logger,
                desc_mode="val",
                train_type=args.model_config["train_type"],
            )

            val_tot_loss = val_loss_info["tot_loss"]
            
            # save loss
            loss_dict["train"].append(train_loss_info)
            loss_dict["val"].append(val_loss_info)

            # model save
            if val_tot_loss < best_loss:
                best_loss = val_tot_loss
                best_epoch = epoch + 1
                best_model_path = os.path.join(args.save_model_dir, "best_model.pt")
                torch.save(model.state_dict(), best_model_path)
            torch.save(
                model.state_dict(), os.path.join(args.save_model_dir, "last_model.pt")
            )

    except KeyboardInterrupt:
        print("Caught keyboard interrupt; quit training.")
        pass
    
    args.logger.info("Model Training Done !!!")
    args.logger.info(f"Best epoch : {best_epoch}, best loss : {best_loss:.5f}\n")
    
    # save loss
    loss_visual(loss_dict, args.save_plot_dir)

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="[SDI] training torch model")
    parser.add_argument(
        "--config", default='./cfg/pretrain_2.yaml', help="path to yaml config file", type=str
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

    train(args)


    
    

