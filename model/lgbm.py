import pandas as pd
import numpy as np
from lightgbm import LGBMClassifier
from sklearn import metrics
from sklearn.metrics import (
    auc
)
from utils.evaluation import get_fault_diagnosis

def classifier_head(args,
                    logger,
                    train_set,
                    val_set,
                    test_set,
                    train_ids,
                    val_ids,
                    test_ids,
                    desc):
    
    X_train, y_train = train_set
    X_val, y_val = val_set
    X_test, y_test = test_set
    
    classifier = LGBMClassifier(n_estimators=400, # 랜럼포레스트에 사용될 결정 트리의 개수
                                objective="binary", # task 명시 : binary - 이진 분류, multiclass - 다중분류
                                random_state=args.random_state,
                                n_jobs=-1) # n_jobs : 모든 cpu 코어를 활용해서 학습
    
    evals = [(X_val, y_val)]
    
    classifier.fit(X_train,
                   y_train,
                   eval_metric='binary_logloss', # 이진 크로스엔트로피
                   eval_set=evals,)
    
    y_train_score = classifier.predict_proba(X_train, raw_score= True) # 로짓값 계산
    y_val_score = classifier.predict_proba(X_val, raw_score= True)
    y_test_score = classifier.predict_proba(X_test, raw_score= True)

    train_auc = get_fault_diagnosis(train_ids, y_train, y_train_score)
    val_auc = get_fault_diagnosis(val_ids, y_val, y_val_score)
    test_auc = get_fault_diagnosis(test_ids, y_test, y_test_score)

    logger.info(f"Classifier {desc} Result")
    logger.info(f"Classifier Train AUROC : {train_auc:.4f}")
    logger.info(f"Classifier Val AUROC : {val_auc:.4f}")
    logger.info(f"Classifier Test AUROC : {test_auc:.4f}\n")
    
    
    