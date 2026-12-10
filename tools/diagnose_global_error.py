#!/usr/bin/env python3
"""Stage 14.3.9.3: CPU diagnostics on saved RGB PNGs, in [0,1]."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
from PIL import Image

RUNS = [
    ('exploratory', 'palace', 'stage14_full_image_probe', 100),
    ('sky', 'palace', 'stage14_full_image_overfit_200', 200),
    ('fur', 'lion', 'stage14_full_image_overfit_sample03', 200),
    ('fur', 'palace', 'stage14_cross_sample03_palace', 200),
    ('sky', 'lion', 'stage14_cross_sample01_lion', 200),
]

def load(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'), dtype=np.float64) / 255.0

def psnr(mse):
    return -10 * math.log10(mse) if mse > 0 else math.inf

def analyze(sr, hr):
    if sr.shape != hr.shape:
        raise ValueError(f'Shape mismatch: {sr.shape} vs {hr.shape}')
    axes = (0, 1)
    sm, hm = sr.mean(axis=axes), hr.mean(axis=axes)
    s, h = sr-sm, hr-hm
    sv, hv = (s*s).mean(axis=axes), (h*h).mean(axis=axes)
    e = sr-hr
    mse = float(np.mean(e*e))
    bias = float(np.mean((sm-hm)**2))
    spatial = float(np.mean((s-h)**2))
    np.testing.assert_allclose(mse, bias+spatial, rtol=1e-10, atol=1e-14)
    corrected = s+hm
    clipped = np.clip(corrected, 0, 1)
    cmse = float(np.mean((clipped-hr)**2))
    cov = (s*h).mean(axis=axes)
    corr = np.divide(cov, np.sqrt(sv*hv), out=np.full(3,np.nan), where=(sv>1e-24)&(hv>1e-24))
    ratio = np.divide(sv,hv,out=np.full(3,np.nan),where=hv>1e-24)
    row = dict(mse_rgb=mse, psnr_rgb=psnr(mse), mse_bias=bias, mse_spatial=spatial,
               bias_fraction=bias/mse if mse else math.nan,
               psnr_oracle_unclipped=psnr(spatial), psnr_oracle_clipped=psnr(cmse),
               oracle_clipped_fraction=float(np.mean((corrected<0)|(corrected>1))))
    for i,c in enumerate('RGB'):
        row.update({f'hr_mean_{c}':hm[i], f'sr_mean_{c}':sm[i], f'bias_{c}':sm[i]-hm[i],
                    f'hr_var_{c}':hv[i], f'sr_var_{c}':sv[i], f'corr_{c}':corr[i], f'var_ratio_{c}':ratio[i]})
    return row, clipped

def write_csv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('benchmark_results'))
    p.add_argument('--output-dir',type=Path,default=Path('benchmark_results/stage14_global_error'))
    a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True)
    rows=[]; refs={}
    for model, image, run, step in RUNS:
        folder=a.root/run
        hr=load(folder/'hr.png'); bic=load(folder/'bicubic.png')
        if image in refs:
            if not np.array_equal(hr,refs[image][0]) or not np.array_equal(bic,refs[image][1]):
                raise ValueError(f'Inconsistent HR/bicubic reference: {run}')
        else:
            refs[image]=(hr,bic)
        with (folder/'metrics.csv').open(newline='') as f:
            original={r['model']:float(r['psnr_rgb']) for r in csv.DictReader(f)}
        cases=[(model,load(folder/f'sr_step_{step:06d}.png'),original[f'CKAN {step}'])]
        if not any(r['model']=='bicubic' and r['image']==image for r in rows):
            cases.insert(0,('bicubic',bic,original['bicubic']))
        for name,sr,orig in cases:
            result,corrected=analyze(sr,hr)
            row=dict(model=name,image=image,run=run,psnr_original=orig,**result)
            row['psnr_png_delta']=result['psnr_rgb']-orig
            rows.append(row)
            Image.fromarray(np.rint(corrected*255).astype(np.uint8)).save(a.output_dir/f'{name}_{image}_oracle.png')
            print(f'{name:12s} {image:7s} PSNR={row["psnr_rgb"]:8.4f} bias={100*row["bias_fraction"]:6.2f}% oracle={row["psnr_oracle_clipped"]:8.4f}')
    write_csv(a.output_dir/'global_error.csv',rows)
    print(f'Results: {a.output_dir}')

if __name__=='__main__':
    main()
