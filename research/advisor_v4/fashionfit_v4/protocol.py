import numpy as np

def scenario(source_domain,target_domain,mode):
    if source_domain=='wedding_formals' or mode=='flared_lehenga': return 'bridal_upper' if mode=='upper_body' else 'bridal_full'
    if target_domain=='kids_ethnic': return 'child_to_child' if source_domain=='kids_ethnic' else 'adult_to_child'
    return 'child_to_adult' if source_domain=='kids_ethnic' else 'adult_to_adult'

def build_mask(seg,mode='upper_body',protected=None,expand_ratio=.18):
    if seg.ndim!=2 or not np.isin(seg,[0,1,2,3,255]).all(): raise ValueError('Expected a four-class semantic map')
    if mode not in {'upper_body','lower_body','full_outfit','flared_lehenga'}: raise ValueError('Unknown try-on mode')
    mask=np.isin(seg,[1] if mode=='upper_body' else ([2] if mode=='lower_body' else [1,2]))
    if mode=='flared_lehenga':
        lower=np.flatnonzero(np.any(seg==2,axis=1))
        if len(lower):
            start,end=int(lower[0]),int(lower[-1])
            for y in range(start,end+1):
                xs=np.flatnonzero(mask[y])
                if len(xs):
                    pad=round(seg.shape[1]*expand_ratio*(y-start)/max(1,end-start))
                    mask[y,max(0,int(xs[0])-pad):min(seg.shape[1],int(xs[-1])+pad+1)]=True
    mask[seg==3]=False
    mask[seg==255]=False
    if protected is not None:
        if protected.shape!=seg.shape: raise ValueError('Protection map dimensions mismatch')
        mask[np.asarray(protected)>0]=False
    return mask.astype(np.uint8)*255
