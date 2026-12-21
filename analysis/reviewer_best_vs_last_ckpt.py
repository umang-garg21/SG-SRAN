"""Score checkpoints of an SG-SRAN run on the held-out test set (same metrics as reviewer_trainsize_score.py).
Usage: <key> <exp_dir> [ckpt1,ckpt2]  (default best_model.pt,last_checkpoint.pt)."""
import sys, json, numpy as np, torch
from pathlib import Path
ROOT=Path('/data/home/umang/Materials/Reynolds-QSR_paper'); sys.path[:0]=[str(ROOT),str(ROOT/'analysis')]
import metric_panel_hardened as mph
from analysis.run_reviewer_phase3_decoder_diagnostics import MATERIALS
from analysis.reviewer_input_noise_robustness import SYM
from inference.infer_iso_embedding_sr_attn import _load_model_from_checkpoint
from training.config_utils import load_and_prepare_config
key, exp = sys.argv[1], ROOT/sys.argv[2]
spec=next(m for m in MATERIALS if m['key']==key); ops=mph.conjugated_ops(mph.configure_symmetry(SYM[key]))
sdir=Path(spec['sample_dir']); n=len(list(sdir.glob('sample_*_hr.npy'))); dev=torch.device('cuda')
cfg=load_and_prepare_config(exp/'config_new.json')
for ck in (sys.argv[3].split(',') if len(sys.argv)>3 else ('best_model.pt','last_checkpoint.pt')):
    ep=torch.load(exp/'checkpoints'/ck,map_location='cpu',weights_only=False).get('epoch')
    model=_load_model_from_checkpoint(cfg, exp/'checkpoints'/ck, device=dev).eval()
    errs=[];tp=fp=fn=0
    for i in range(n):
        hr=np.load(sdir/f'sample_{i:06d}_hr.npy').astype(np.float32); lr=np.load(sdir/f'sample_{i:06d}_lr.npy').astype(np.float32)
        flat=torch.from_numpy(lr).to(dev).reshape(-1,4)
        with torch.enable_grad(): sr=model.forward_sr(flat,lr_shape=tuple(lr.shape[:2]),normalize_input=True)
        sr=sr.reshape(lr.shape[0]*4,lr.shape[1]*4,4).detach().cpu().numpy(); sr/=np.linalg.norm(sr,axis=-1,keepdims=True)
        errs.append(float(mph.misorientation_fast(sr,hr,ops).mean()))
        pb=mph.boundary_mask_fast(sr,ops,5.0); hb=mph.boundary_mask_fast(hr,ops,5.0)
        tp+=int((pb&hb).sum()); fp+=int((pb&~hb).sum()); fn+=int((~pb&hb).sum())
    p,r=tp/max(tp+fp,1),tp/max(tp+fn,1)
    print(f'RESULT {key} {exp.name} {ck} epoch={ep} mean_err={np.mean(errs):.4f} F1={2*p*r/max(p+r,1e-12):.4f}',flush=True)
    del model; torch.cuda.empty_cache()
