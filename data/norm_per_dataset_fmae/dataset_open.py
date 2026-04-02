import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
import pdb
MAX_NUM = 2000000000000000000000

"""
feature 순서
['volt',
'current',
'soc',
'max_single_volt',
'min_single_volt',
'max_temp',
'min_temp',
'timestamp']
"""

def load_normalizer(_log, normalization_path, transform_normalizer, dataset):
    
    if os.path.exists(normalization_path):
        try:
            state = torch.load(normalization_path, weights_only=False)
            transform_normalizer.mean = state["mean"]
            transform_normalizer.std = state["std"]
            transform_normalizer.max_norm = state["max_norm"]
            transform_normalizer.min_norm = state["min_norm"]
        except Exception as e:
            raise RuntimeError(
                f"[ERROR] Failed to load data from {normalization_path}: {e}"
            )
        if _log is not None:
            _log(f"Normalizer load from : {normalization_path}")
    else:
        
        try:
            transform_normalizer.compute_min_max(dataset)
            torch.save(
                {
                    "mean": transform_normalizer.mean,
                    "std": transform_normalizer.std,
                    "max_norm": transform_normalizer.max_norm,
                    "min_norm": transform_normalizer.min_norm,
                },
                normalization_path,
            )
        except Exception as e:
            raise RuntimeError(
                f"[ERROR] Failed to normalize dataset, dataset could not be defined"
            )
    
    return transform_normalizer



class BrandNormalizer:
    def __init__(self, feature_dim):
        self.feat_dim = feature_dim
        self.max_norm = torch.ones(self.feat_dim, dtype=torch.float32)
        self.min_norm = torch.zeros(self.feat_dim, dtype=torch.float32)
        self.mean = torch.zeros(self.feat_dim, dtype=torch.float32)
        self.std = torch.ones(self.feat_dim, dtype=torch.float32)
        self.std = torch.clamp(self.std, min=1e-4)

        self.manual_mean = None
        self.manual_std = None
        self.manual_max =None
        self.manual_min = None

    def compute_min_max(self, sample_keys):
        n = 0

        mean = torch.zeros(self.feat_dim, dtype=torch.float32)
        M2 = torch.zeros(self.feat_dim, dtype=torch.float32)
        feat_max = torch.full((self.feat_dim,), -float("inf"), dtype=torch.float32)
        feat_min = torch.full((self.feat_dim,), float("inf"), dtype=torch.float32)
        
        for key in tqdm(sample_keys, ncols=60): 
            
            x, _ = torch.load(key, weights_only=False)
            
            if not torch.is_tensor(x):
                x = torch.as_tensor(x, dtype=torch.float32)
            else:
                x = x.to(torch.float32)

            x = x[:,:self.feat_dim]
            
            # 배치 평균, 분산 누적 (Welford)
            b_mean = x.mean(dim=0)
            b_M2 = ((x - b_mean) ** 2).sum(dim=0)
            b_n = len(x)
            
            tot = n + b_n
            delta = b_mean - mean
            mean += delta * (b_n / tot)
            M2 += b_M2 + (delta**2) * (n*b_n / tot)
            n = tot

            # min-max 갱신
            feat_max = torch.max(feat_max, x.max(dim=0).values)
            feat_min = torch.min(feat_min, x.min(dim=0).values)

        var = M2 / max(n - 1, 1)
        
        self.std = torch.sqrt(torch.clamp(var, min=1e-16))
        self.mean = mean
        self.max_norm = feat_max
        self.min_norm = feat_min
        
    def __call__(self, x):
        return self.std_norm(x)

    def std_norm(self, data):
        return (data - self.mean) / self.std

    def std_unnorm(self, data_norm, filter=None):
        """
        data_norm: np.ndarray or torch.Tensor, shape (..., D_selected)
        반환값: np.ndarray (항상 numpy)
        마지막 축이 feature 차원이라고 가정합니다.
        """
        # --- 입력을 numpy로 통일 ---
        if isinstance(data_norm, torch.Tensor):
            x = data_norm.detach().cpu().numpy()
        else:
            x = np.asarray(data_norm, dtype=np.float32)

        # --- 통계치 선택 (torch -> numpy) ---
        mean_t = self.mean if filter is None else self.mean[filter]
        std_t = self.std if filter is None else self.std[filter]

        mean = mean_t.detach().cpu().numpy()
        std = std_t.detach().cpu().numpy()

        # --- 브로드캐스팅을 위한 reshape (마지막 축 기준) ---
        if x.ndim == 0:  # 극히 드문 경우: 스칼라
            return (x * std) + mean

        D = mean.shape[0]
        if x.shape[-1] != D:
            raise ValueError(
                f"std_unnorm: feature dimension mismatch: data has {x.shape[-1]}, stats have {D}"
            )

        bshape = (1,) * (x.ndim - 1) + (D,)  # (..., D)에 맞춰 확장
        mean = mean.reshape(bshape)
        std = std.reshape(bshape)

        return x * std + mean


# inspired by DyAD Data Load
class EVBatteryDataset(Dataset):
    def __init__(self, 
                 feature_dim,
                 normalization_path,
                 all_car_dict_path,
                 data_path,
                 data_type = "train",
                 train_type="finetune",
                 device=None,
                 logger=None,
                 verbose=True,):
        
        self.all_car_dict_path = all_car_dict_path
        self.all_car_dict = np.load(self.all_car_dict_path, allow_pickle=True).item()

        self.data_path = data_path
        self.log = logger.info if verbose and logger is not None else None

        self.feature_dim = feature_dim
        
        self.device = device
        
        
        self.train_type = train_type
        self.data_type = data_type
        assert (self.train_type in ["pretrain", "finetune", "load_result"]), f"self.train_type should be 'pretrain'or'finetune'or'load_result', got {self.train_type}"
        
        # load data path & labels
        self.sample_keys = []
        self.sample_vehicle_labels = []
        self.sample_cycle_numbers = []
        self.sample_mileage = []
        self.sample_lengths = []
        self.sample_vehicle_ids=[]
        self.snippet_num_dict = {'ok' : 0, 'ng' : 0}
        self.pos_weight = None
        
        self.max_mileage_dict = {}
        self.max_charge_segment_dict = {}
        if self.log is not None:
            self.log(f"{data_type} dataset loading...")
        self.length = 128
        
        self.sample_brandnum = [] # EV1 : 1, EV2 : 2, EV3 : 3
        
        # dyad
        self.normalize_path = {"ev1" : normalization_path[0],
                               "ev2" : normalization_path[1],
                               "ev3" : normalization_path[2],}
        
        self.normalizer = {"ev1" : None,
                           "ev2" : None,
                           "ev3" : None,}
        
        self.brand_num_snippets = {"ev1" : 0,
                                    "ev2" : 0,
                                    "ev3" : 0,}
        
        # fmae
        # self.normalize_path = {"ev1" : normalization_path[0],
        #                        "ev2" : normalization_path[1],
        #                        "ev3" : normalization_path[2],
        #                        "ev4" : normalization_path[3],
        #                        "ev5" : normalization_path[4],
        #                        "ev6" : normalization_path[5],}
        
        # self.normalizer = {"ev1" : None,
        #                    "ev2" : None,
        #                    "ev3" : None,
        #                    "ev4" : None,
        #                    "ev5" : None,
        #                    "ev6" : None,}
        
        # self.brand_num_snippets = {"ev1" : 0,
        #                             "ev2" : 0,
        #                             "ev3" : 0,
        #                             "ev4" : 0,
        #                             "ev5" : 0,
        #                             "ev6" : 0,}
        
                    
    def load_batterybrand(self, car_list, brandnum):
        
        # dyad
        # assert (brandnum in [1,2,3]), f"brandnum should be in [1, 2, 3], got {brandnum}, type : {type(brandnum)}"

        self.brand_keys = []
        self.brand_vehicle_labels = []
        self.brand_cycle_numbers = []
        self.brand_mileage = []
        self.brand_lengths = []
        self.brand_vehicle_ids=[]

        total_snippets = 0
        brand_snippet_num_dict = {'ok' : 0, 'ng' : 0}
        
        
        for car in tqdm(car_list):
            
            total_snippets += len(self.all_car_dict[car])
            
            for file in self.all_car_dict[car]:
                
                # dyad
                # _, meta = torch.load(file, weights_only=False)
                
                # fmae
                self.sample_brandnum.append(brandnum)
                
                _, meta = torch.load(os.path.join(self.data_path,file[0]), weights_only=False)

                # dyad
                # vehicle_label = 0 if meta["label"] == "00" else 1 # "00" : ok, else : ng
                # fmae
                vehicle_label = int(meta["label"]) 
                
                brand_snippet_num_dict['ok' if vehicle_label == 0 else 'ng'] += 1
                
                
                # fmae
                # if meta["charge_segment"] == "last":
                #     charge_segment = 1e3 # 임시, 어차피 pretrain때는 사용하지 않기 때문
                # else:
                #     charge_segment = int(meta["charge_segment"])
                
                # dyad
                charge_segment = int(meta["charge_segment"]) 
                    
                mileage = float(meta["mileage"])
                vehicle_ids = int(meta["car"])
                
                self.update_dict(vehicle_ids, mileage, type="mileage") # 차량별 최대 마일리지 값으로 갱신
                self.update_dict(vehicle_ids, charge_segment, type="charge_segment") # 차량별 최대 충전 사이클 번호로 갱신
                
                # dyad
                # self.brand_keys.append(file)
                
                # fmae
                self.brand_keys.append(os.path.join(self.data_path,file[0]))
                
                self.brand_vehicle_labels.append(vehicle_label)
                self.brand_cycle_numbers.append(charge_segment)
                self.brand_mileage.append(mileage)
                self.brand_lengths.append(self.length)
                self.brand_vehicle_ids.append(vehicle_ids)
                
        
        self.brand_num_snippets[f"ev{brandnum}"] = total_snippets
        
        # normalizer
        normalization_path = str(self.normalize_path[f"ev{brandnum}"])
        transform_normalizer = BrandNormalizer(feature_dim=self.feature_dim) # 데이터셋별 정규화 클래스 정의

        load_normalizer(self.log, normalization_path, transform_normalizer, self.brand_keys) # 데이터셋별 정규화 통계(평균, 표준편차) 계산
        
        self.normalizer[f"ev{brandnum}"] = transform_normalizer
        
        self.sample_keys.extend(self.brand_keys)
        self.sample_vehicle_labels.extend(self.brand_vehicle_labels)
        self.sample_cycle_numbers.extend(self.brand_cycle_numbers)
        self.sample_mileage.extend(self.brand_mileage)
        self.sample_lengths.extend(self.brand_lengths)
        self.sample_vehicle_ids.extend(self.brand_vehicle_ids)
        
        self.snippet_num_dict["ok"] += brand_snippet_num_dict["ok"]
        self.snippet_num_dict["ng"] += brand_snippet_num_dict["ng"]
        if self.log is not None:
            self.log(f"{self.data_type} dataset : BatteryBrand{brandnum}")
            self.log(f"{self.data_type} dataset : {len(self.brand_keys)} data entries")
            self.log(f"{self.data_type} ok snippet : {brand_snippet_num_dict['ok']}, ng snippet : {brand_snippet_num_dict['ng']}\n")
            
    def update_posweight(self):
        self.pos_weight = self.snippet_num_dict['ok'] / self.snippet_num_dict['ng']
    
    def get_total_num_snippets(self):
        if self.log is not None:
            self.log(f"Total {self.data_type} dataset : {len(self.sample_keys)} data entries")
            self.log(f"{self.data_type} ok snippet : {self.snippet_num_dict['ok']}, ng snippet : {self.snippet_num_dict['ng']}\n")
        
    def update_dict(self, car, metadata, type ="mileage"):
        if type == "mileage":
            meta_dict = self.max_mileage_dict
        elif type == "charge_segment":
            meta_dict = self.max_charge_segment_dict
        
        if car not in meta_dict.keys():
            meta_dict[car] = metadata
            
        if meta_dict[car] < metadata:
            meta_dict[car] = metadata
    
    def __len__(self):
        return len(self.sample_vehicle_labels)
    
    def mask_features(self, x, mask_ratio=0.15, mask_value=0.0):
        """ timestep 단위의 마스킹 """
        T, F = x.shape
        N = T*F
        K = max(1, int(mask_ratio*F))
        
        mask_1d = torch.zeros(N, dtype=torch.bool)
        mask = mask_1d.view(T,F)
        
        for i in range(T):
            idx = torch.randperm(F)[:K]
            mask[i][idx] = True
        
        masked_x = x.clone()
        masked_x[mask] = mask_value
        
        return masked_x, mask

    def __getitem__(self, idx):
        
        # dyad
        x, _ = torch.load(self.sample_keys[idx], weights_only=False)
        
        # fmae
        # x, _ = torch.load(os.path.join(self.data_path,self.sample_keys[idx]), weights_only=False)
        
        x = torch.as_tensor(x[:,:self.feature_dim], dtype=torch.float32) # float32 변환
        
        if hasattr(self, "feature_dim"): # self.feature_dim이 정의되어 있는지 확인
            assert (
                x.shape[-1] == self.feature_dim == 7
            ), f"feature_dim mismatch: got {x.shape[-1]} vs self.feature_dim={self.feature_dim}"

        vehicle_label = self.sample_vehicle_labels[idx]
        charge_segment = self.sample_cycle_numbers[idx]
        mileage = self.sample_mileage[idx]
        lengths = self.sample_lengths[idx]
        vehicle_ids = self.sample_vehicle_ids[idx]
        brandnum = self.sample_brandnum[idx]
        
        raw_x = x.clone()
        
        if self.normalizer[f"ev{brandnum}"] is not None:
            
            normalize = self.normalizer[f"ev{brandnum}"] 
            x = normalize(x)
        
        norm_mileage = mileage / self.max_mileage_dict[vehicle_ids] if self.max_mileage_dict[vehicle_ids] != 0 else 1e-12
        norm_charge_segment = charge_segment / self.max_charge_segment_dict[vehicle_ids] if self.max_charge_segment_dict[vehicle_ids] != 0 else 1e-12
        
        if self.train_type == "pretrain":
            masked_x, mask = self.mask_features(x)
        else:
            masked_x, mask = raw_x, brandnum 
        
        return x, masked_x, mask, vehicle_label, norm_charge_segment, norm_mileage, lengths, vehicle_ids


        

        
