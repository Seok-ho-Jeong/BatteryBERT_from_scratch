import os
import random
from shutil import copyfile
import logging
import yaml
from munch import Munch

import torch
import numpy as np

def init_seeds(seed=0):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_test_config(args):
    result_config_path = os.path.join(args.result_dir, "train.yaml")
    with open(result_config_path, "r") as f:
        params = yaml.load(f, Loader=yaml.FullLoader)

    result_config = Munch(params)
    result_config.update(args)
    result_config.best_model_path = os.path.join(args.result_dir, "model/best_model.pt")
    
    return result_config

def make_save_dir(args, train=True):

    # Make save directory
    counter = 0
    save_dir = os.path.join(args.save_dir,f"fold_{args.fold_num}",args.name)

    while True:
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            break
        else:
            counter += 1
            save_dir = os.path.join(args.save_dir,f"fold_{args.fold_num}",args.name + "_" + str(counter))
            
    args.save_dir = save_dir

    # Configuration file
    config_file = os.path.basename(args.config)
    with open(os.path.join(save_dir,config_file), "w") as f:
        yaml.safe_dump(args, f, default_flow_style=False, sort_keys=False)

    if train:
        # model
        args.save_model_dir = os.path.join(args.save_dir, "model")
        os.makedirs(args.save_model_dir)

    # plot
    args.save_plot_dir = os.path.join(args.save_dir, "plot")
    os.makedirs(args.save_plot_dir)

    # result
    args.save_result_dir = os.path.join(args.save_dir, "result")
    os.makedirs(args.save_result_dir)
    return args

def select_device(device="", batch_size=None, visible=True):
    # device = 'cpu' or '0' or '0,1,2,3'
    s = f"[SDI] Model training, torch {torch.__version__} "  # string
    cpu = str(device).lower() == "cpu"
    if cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = (
            "-1"  # force torch.cuda.is_available() = False
        )
    elif device and visible:  # non-cpu device requested
        os.environ["CUDA_VISIBLE_DEVICES"] = device  # set environment variable
        assert (
            torch.cuda.is_available()
        ), f"CUDA unavailable, invalid device {device} requested"  # check availability

    cuda = not cpu and torch.cuda.is_available()
    if cuda:
        n = torch.cuda.device_count()
        if (
            n > 1 and batch_size
        ):  # check that batch_size is compatible with device_count
            assert (
                batch_size % n == 0
            ), f"batch-size {batch_size} not multiple of GPU count {n}"
        space = " " * len(s)
        for i, d in enumerate(device.split(",") if device else range(n)):
            p = torch.cuda.get_device_properties(i)
            s += f"{'' if i == 0 else space}CUDA:{d} ({p.name}, {p.total_memory / 1024 ** 2}MB)\n"  # bytes to MB

        dev_id = int(str(device).strip())
        torch.cuda.set_device(dev_id)
        # torch.cuda.set_device(0)
    else:
        s += "CPU\n"
    # print(s.encode().decode('ascii', 'ignore'))
    # print("We don't support multi-gpu yet.")
    return torch.device(f"cuda:{dev_id}" if cuda else "cpu")
    # return torch.device(f"cuda:{0}" if cuda else "cpu")

def get_logger(
    args, stream=True, silent=False
):  # stream : 콘솔에 로그를 출력할지 여부를 결정하는 매개변수
    # os.environ['LOGURU_BACKTRACE'] = 'True'
    # os.environ['LOGURU_DIAGNOSE'] = 'True'

    logger = logging.getLogger(
        __name__
    )  # logging 모듈을 사용하여 로거 객체를 생성함. 로거의 이름은 현재 모듈의 이름으로 설정
    if silent:
        format = logging.Formatter(
            "%(message)s"
        )  # 로그 메시지의 형식을 지정함. (로그 메시지의 시간, 로그 레벨, 파일 이름, 라인 번호, 실제 메시지)
    else:
        format = logging.Formatter(
            "[%(asctime)s][%(levelname)s|%(filename)s:%(lineno)s] >> [SDI] %(message)s"
        )  # 로그 메시지의 형식을 지정함. (로그 메시지의 시간, 로그 레벨, 파일 이름, 라인 번호, 실제 메시지)

    if stream:
        stream_handler = (
            logging.StreamHandler()
        )  # 콘솔에 로그를 출력하기 위한 핸들러 생성
        stream_handler.setFormatter(
            format
        )  # 콘솔 핸들러에 앞서 정의한 로그 형식을 설정함.
        logger.addHandler(stream_handler)  # 로거에 파일 핸들러를 추가함.

    file_handler = logging.FileHandler(
        os.path.join(args.save_dir, "result.log")
    )  # 파일에 로그를 기록하기 위한 핸들러를 생성함.

    file_handler.setFormatter(format)  # 파일 핸들러에 앞서 정의한 로그 형식을 설정함.

    logger.addHandler(file_handler)  # 로거에 파일 핸들러를 추가함.
    logger.setLevel(level=logging.DEBUG)  # 로거의 로그 레벨을 설정함.

    return logger  # 설정이 완료된 로거 객체를 반환. 이 로거를 사용하여 로그 메시지를 기록할 수 있음.
