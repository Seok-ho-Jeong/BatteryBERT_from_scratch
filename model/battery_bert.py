import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertConfig, BertModel, BertTokenizer

"""
BatteryBERT의 Contribution
 1) 배터리 시계열 데이터의 토큰 임베딩 수행
    - 시계열 속 샘플을 토큰으로 삼아서 MLP를 통해 임베딩함
 
 2) point-MSM pretraining을 수행
    - 마스킹 행렬 : 0과 1로 구성 (0 : 마스킹 안 함, 1 : 마스킹 함)
    - 시계열 속 timestep 단위 샘플에서 일부 feature를 마스킹 후 이를 복원수행
    - timestep별 feature간 관계뿐만 아니라 timestep마다 기록된 샘플 간의 변화 또한 포착할 수 있다고 함
    
 3) BERT 출력 중, CLS 토큰 임베딩과 차량 메타 데이터를 결합(concatenate)해서 분류기에 적용 -> 차량 단위 이상 진단 수행
    - 논문에서 사용한 분류기(LGBMClassifier)와 따로 만든 분류기 헤드(MLP)에서의 분류 성능 확인
    
    ⅰ) LGBMClassifier : CLS 토큰 임베딩과 차량 레이블 넘파이 배열을 따로 만들어 학습 및 평가
    ⅱ) 분류기 헤드 : 미니 배치 단위로 학습하고 평가
    
"""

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

class MLP(nn.Module):
    def __init__(self,
                 in_dim,
                 hidden,
                 out_dim,):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h)]
            prev = h
        layers += [nn.Linear(prev, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class Time_series_embedding(nn.Module):
    """Construct the embeddings from position embeddings."""

    def __init__(self, 
                 input_size=7,
                 hidden_size=768, 
                 dropout=0.1,
                 layer_norm_eps=1e-12,
                 max_position_embeddings=128,):
        super().__init__()
        
        self.input_size=input_size
        self.hidden_size=hidden_size
        self.dropout=dropout
        self.layer_norm_eps=layer_norm_eps
        self.max_position_embeddings=max_position_embeddings
        
        self.feature_proj = MLP(in_dim=self.input_size, hidden=[], out_dim=hidden_size)
        self.position_embeddings = nn.Embedding(max_position_embeddings+1, hidden_size)
    
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(dropout)
 
        self.register_buffer(
            "position_ids", torch.arange(self.max_position_embeddings+1).expand((1, -1)), persistent=False
        )

    def forward(
        self,
        inputs,
        cls_token,
    ) -> torch.Tensor:
        Batch, seq_length, _ = inputs.shape

        inputs_embeds = self.feature_proj(inputs)

        position_ids = self.position_ids[:, :seq_length+1] # 문장 길이 만큼 생성
        
        cls = cls_token.repeat(Batch, 1, 1).contiguous() # (B, 1, 768)
        inputs_embeds = torch.cat([cls, inputs_embeds], dim=1).contiguous() # (B, T+1, 768)
        
        position_embeddings = self.position_embeddings(position_ids) # 포지션 임베딩
        embeddings = inputs_embeds + position_embeddings
        
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        
        return embeddings

class BatteryBERT(nn.Module):
    def __init__(self, 
                 d_in : int = 7, # 시계열을 구성하는 샘플의 차원 (feature 종류)
                 d_model : int = 768, # 임베딩 벡터 차원 크기
                 num_heads : int = 12, # 어텐션 헤드 개수
                 num_layers : int = 12, # BERT 레이어 개수
                 dropout : float = 0.1, 
                 max_len : int = 512, # 시계열 데이터 길이
                 pos_weight : float | None = None,
                 metadata_num : int = 1,
                 train_type : str = "pretrain", # pretrain, finetune, load_result(finetune 학습 결과만 뽑는 경우)
                 batch_first : bool = True,
                 random_state : int = 42,
                 device : str = "cpu",
                 ):
        """
        BCE pos_weight 사용시
        config에 pos_weight : True 값 추가 -> train.py에서 데이터셋 로드시 양성 가중치 계산해서 BatteryBERT 모델 입력으로 넣기
        pos_weight : torch.Tensor | None = None
        
        메타 데이터 2개 사용시
        BatteryBERT 모델 입력 파라미터에 metadata_num : int = 2, 정의 및 config로부터 해당 값을 읽어오는 방향으로 수정하기
        
        """
        super().__init__()
        self.d_in = d_in
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout = dropout
        self.batch_first = batch_first
        self.max_len = max_len
        self.train_type = train_type
        self.pos_weight = pos_weight
        self.metadata_num = metadata_num # 1, 2
        
        self.random_state = random_state
        self.device = device

        assert train_type in ["pretrain", "finetune", "load_result"], "[ERROR] train_type should be 'pretrain', 'finetune', or 'load_result'"
        
        # 토큰 임베딩
        self.embedding = Time_series_embedding(input_size=self.d_in,
                                               hidden_size=self.d_model, 
                                               dropout=self.dropout,
                                               max_position_embeddings=self.max_len,)
        
        # BERT를 구성하는 트랜스포머 인코더 레이어를 파이토치로 구현
        # BERT에서 포지셔널 임베딩을 수행후, 입력으로 넣게 됨 
        config = BertConfig(
            hidden_size=self.d_model,
            num_hidden_layers=self.num_layers,
            num_attention_heads=self.num_heads,
            intermediate_size=self.d_model*4,
            hidden_dropout_prob=self.dropout,
            attention_probs_dropout_prob=self.dropout,
            attn_implementation="sdpa", # sdpa : scaled dot-product attention
        ) 
        
        self.backbone = BertModel.from_pretrained("bert-base-uncased", config=config).encoder # bert-base-uncased : 대소문자 구분 X, bert-base-cased : 대소문자 구분 O

        # CLS 토큰 정의
        tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        cls_id = tokenizer.cls_token_id
        bert_cls = BertModel.from_pretrained("bert-base-uncased", config=config).embeddings.word_embeddings.weight[cls_id]
        cls_init = bert_cls.detach().clone().view(1,1,-1) # (1,1, self.d_model)
        self.cls_token = nn.Parameter(cls_init.to(torch.float32)) # 768
        # self.cls_token = nn.Parameter(torch.randn(1, 1, self.d_model, dtype=torch.float32))
        # 시계열 회귀 헤드
        self.recon_head = MLP(in_dim=self.d_model, 
                              hidden=[],
                              out_dim=self.d_in)

    def _loss(self, info , eps = 1e-8):
        
        
        src, tgt, mask = info # x_recon, x, mask
        mask_float = mask.to(src.dtype)
        
        masked_diff = (src-tgt) * mask_float # 마스킹 데이터에 대하여 MSE 계산
        
        nominator = (masked_diff**2).sum(dim=(1,2))
        denominator = mask_float.sum(dim=(1,2))
        
        loss = nominator / (denominator + eps) 
        
        return loss.mean()
    
    def forward(self, train_info):
        
        loss = None
        cls_input = None
        loss_input = None
        
        if self.train_type == "pretrain":
            x, x_masked, mask = train_info # raw x, 마스킹된 x, 마스킹 행렬(0 : 마스킹 X, 1 : 마스킹 O)
            x = x.float() if x.dtype != torch.float32 else x
            x_masked = x_masked.float() if x_masked.dtype != torch.float32 else x_masked
            x_input = x_masked
        else: # finetune, load_result
            x, meta_info, y = train_info # raw x, 차량 마일리지, 차량 레이블
            x = x.float() if x.dtype != torch.float32 else x
            x_input = x
            meta = torch.stack((*meta_info,), dim=1) if self.metadata_num >= 2 else meta_info.unsqueeze(-1)
            meta = meta.to(dtype=torch.float32, device=x.device).contiguous()
        
        B, _, _ = x_input.shape
        
        # 1) 임베딩 수행
        x_emb = self.embedding(inputs=x_input,
                               cls_token=self.cls_token)
        
        # 2) backbone
        enc_out = self.backbone(hidden_states=x_emb)
        
        # 3) loss 계산
        if self.train_type == "pretrain":
            x_recon = self.recon_head(enc_out.last_hidden_state[:,1:,:].contiguous())
            loss_input = (x_recon,x,mask)
        else: # finetune, load_result
            cls_input = torch.cat([enc_out.last_hidden_state[:,0,:], meta], dim=1).to(torch.float32).contiguous() # CLS 토큰과 메타정보 결합, (B,H+meta_num)
                
        # 3) loss 계산
        if loss_input is not None:
            loss= self._loss(loss_input)
    
        out = {
                "loss" : loss,
            }

        # original
        out["emb"] = enc_out.last_hidden_state[:,0,:].contiguous()
        
        if self.train_type in ["finetune","load_result"]:
            out["cls_emb"] = cls_input
        return out
        
        
        
    
