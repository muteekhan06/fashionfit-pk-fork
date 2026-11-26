import numpy as np
from .data import NAMES

def confusion(pred,gt):
    if pred.shape!=gt.shape: raise ValueError('Prediction/GT shape mismatch')
    if not np.isin(gt,[0,1,2,3,255]).all() or not np.isin(pred,[0,1,2,3]).all(): raise ValueError('Unknown semantic class')
    valid=gt!=255
    return np.bincount(gt[valid].astype(int)*4+pred[valid].astype(int),minlength=16).reshape(4,4)

def summary(cm):
    total=int(cm.sum()); classes={}; values=[]; fg=[]
    for i,name in enumerate(NAMES):
        tp=int(cm[i,i]); gt=int(cm[i].sum()); predicted=int(cm[:,i].sum()); union=gt+predicted-tp
        iou=tp/union if gt and union else None
        classes[name]=dict(gt_pixels=gt,predicted_pixels=predicted,false_positive_pixels=predicted-tp,
            iou=iou,dice=2*tp/(gt+predicted) if gt else None)
        if iou is not None:
            values.append(iou)
            if i: fg.append(iou)
    return dict(valid_pixels=total,pixel_accuracy=float(np.trace(cm)/total) if total else None,
        supported_all_class_miou=float(np.mean(values)) if values else None,
        supported_foreground_miou=float(np.mean(fg)) if fg else None,per_class=classes,
        confusion_matrix=cm.tolist())
