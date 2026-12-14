"""Run the paired offline trials and write observation-level results."""
import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, features
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from skimage.metrics import structural_similarity

from model import (DEVELOPMENT, FREQUENCY, GROUPS, Protocol, capacity, embed, jpeg_bytes,
                   layout, plan, read_jpeg, recompress, recover, rgb)

ROOT = Path("data")
WORK = Path("work")
QUALITIES = (95, 85, 75, 65, 55)
LENGTHS = (32, 96, 192)
SEEDS = (17, 31, 47, 61, 79)
PRIMARY = ("raster", "texture", "adaptive")
ABLATIONS = ("no_margin", "no_distortion", "no_interleave", "no_erasure")
THRESHOLDS = (0, .04, .08, .12, .18)
PROFILES = {str(q): ((q,0),) for q in QUALITIES}
PROFILES |= {"75-420": ((75,2),), "85-75": ((85,0),(75,0)), "85-75-65": ((85,0),(75,0),(65,0))}
TEST_KEY = None

def set_key(key):
    # Public deterministic fixture exclusively for reproducing offline experiments.
    global TEST_KEY
    TEST_KEY = key

def test_image(path):
    with Image.open(path) as original:
        return original.convert("RGB") if path.parent.name == "kodak" else (
            original.convert("RGB").resize((512,512), Image.Resampling.LANCZOS))

def difference(first, second):
    first = np.asarray(first)
    second = np.asarray(second)
    mse = float(np.mean((first.astype(np.float32)-second)**2))
    psnr = float(10*np.log10(255**2/mse)) if mse else None
    ssim = float(structural_similarity(first,second,channel_axis=2,data_range=255))
    return psnr, ssim

def detector_features(jpeg, grid):
    coef = jpeg.coef_arrays[0]
    stats = []
    for u,v in ((0,1),(1,0),(1,1),(1,2),(2,1),(2,2),(0,3),(3,0)):
        value = coef[grid.y+u,grid.x+v]
        magnitude = np.abs(value)
        stats.extend([np.mean(magnitude==k) for k in range(6)])
        stats.extend([np.mean(magnitude),np.mean(value%2),np.std(magnitude),
                      np.mean(np.abs(np.diff(value)))])
    return [float(v) for v in stats]

def pictured_block_map(grid, margins, bitmap, shape):
    cols = shape[0]//8
    selected = np.concatenate([g for i,g in enumerate(grid.groups) if bitmap >> i & 1])
    mask = np.zeros(len(grid.x),dtype=int)
    mask[grid.header] = 1
    mask[selected] = 2
    return margins.reshape(-1,cols), mask.reshape(-1,cols)

def save_example(path, base, stego, received, grid, selection, bitmap):
    dest = WORK / "examples"
    dest.mkdir(exist_ok=True)
    margin, mask = pictured_block_map(grid,selection["margin"],bitmap, rgb(base).size)
    np.savez_compressed(dest/f"{path.stem}.npz", cover=np.asarray(rgb(base)),
                        stego=np.asarray(rgb(stego)), received=np.asarray(rgb(received)),
                        margin=margin, mask=mask)

def tune_job(job):
    path, index = job
    image = test_image(path)
    base = jpeg_bytes(image)
    grid = layout(*image.size)
    aes = AESGCM(TEST_KEY)
    rows=[]
    with tempfile.TemporaryDirectory() as directory:
        scratch=Path(directory)/"carrier.jpg"
        ref=read_jpeg(base,scratch)
        table=ref.quant_tables[0].copy()
        for i, multiplier in enumerate((3,4,5,6,7)):
            proto=Protocol(multiplier)
            selection=plan(ref,grid,scratch,proto)
            nonce=(index*10+i).to_bytes(12,"big")
            message=np.random.default_rng(index).bytes(96)
            trial=embed(ref,grid,*image.size,message,aes,nonce,proto,selection["adaptive"],scratch)
            if trial is None:
                continue
            stego,_,truth,*_=trial
            scores=[]
            for channel in DEVELOPMENT:
                rec=read_jpeg(recompress(stego,(channel,)),scratch)
                for threshold in (.04,.08,.12):
                    plain,stage,stat=recover(rec,grid,*image.size,aes,proto,table,truth,threshold)
                    scores.append(dict(threshold=threshold,q=channel[0],success=int(plain==message),
                                       ber=stat.get("ber"),stage=stage))
            rows.append(dict(image=path.stem,multiplier=multiplier,scores=scores))
    return rows

def evaluate(job):
    path,index,proto = job
    dataset = path.parent.name
    image = test_image(path)
    width,height = image.size
    base = jpeg_bytes(image)
    grid = layout(width,height)
    aes = AESGCM(TEST_KEY)
    rows=[]
    detector=[]
    tuning=[]
    with tempfile.TemporaryDirectory() as directory:
        scratch=Path(directory)/"carrier.jpg"
        reference=read_jpeg(base,scratch)
        quantizers=reference.quant_tables[0].copy()
        selection=plan(reference,grid,scratch,proto)
        matched_refs={}
        for channel in ("base","75"):
            jpeg = reference if channel=="base" else read_jpeg(recompress(base,PROFILES[channel]),scratch)
            detector.append(dict(image=path.stem,dataset=dataset,channel=channel,
                                 label=0,features=detector_features(jpeg,grid)))
        for variant_index,variant in enumerate(PRIMARY+ABLATIONS):
            if dataset=="kodak" and variant not in PRIMARY:
                continue
            ablation=variant in ABLATIONS
            order=selection["adaptive" if variant in ("no_interleave","no_erasure") else variant]
            for length in ((96,) if ablation else LENGTHS):
                for repeat, seed in enumerate(SEEDS if not ablation else SEEDS[:2]):
                    message=np.random.default_rng(np.random.SeedSequence([index,length,seed])).bytes(length)
                    nonce=(((((index*8+variant_index)*256)+length)*8)+repeat).to_bytes(12,"big")
                    trial=embed(reference,grid,width,height,message,aes,nonce,proto,order,scratch,
                                variant!="no_interleave")
                    profiles = ("75","65","55") if ablation else tuple(map(str,QUALITIES))
                    if variant=="adaptive" and length==96 and repeat==0:
                        profiles += ("75-420","85-75","85-75-65")
                    core = dict(dataset=dataset,image=path.stem,width=width,height=height,
                                variant=variant,length=length,seed=seed,capacity=capacity(grid),
                                texture=float(np.std(selection["activity"])),
                                blocks=len(grid.x))
                    if trial is None:
                        rows.extend(core|dict(profile=p,stage="capacity",success=0) for p in profiles)
                        continue
                    stego,_,truth,bitmap,coding,embedding=trial
                    use_erasure=0 if variant=="no_erasure" else None
                    plain,identity,_=recover(read_jpeg(stego,scratch),grid,width,height,aes,proto,
                                            quantizers,truth,use_erasure)
                    if plain!=message:
                        rows.extend(core|dict(profile=p,stage="identity",success=0) for p in profiles)
                        continue
                    qualify=None
                    if variant=="adaptive" and length==96 and repeat==0:
                        qualify=all(recover(read_jpeg(recompress(stego,(channel,)),scratch),
                            grid,width,height,aes,proto,quantizers,truth)[0]==message
                            for channel in DEVELOPMENT)
                    measure=repeat==0 and length==96 and not ablation
                    if measure:
                        decoded_stego=rgb(stego)
                        base_psnr,base_ssim=difference(rgb(base),decoded_stego)
                    for label in profiles:
                        channel=PROFILES[label]
                        received_bytes=recompress(stego,channel)
                        received=read_jpeg(received_bytes,scratch)
                        plain,stage,stat=recover(received,grid,width,height,aes,proto,quantizers,
                                                truth,use_erasure)
                        if stage=="success" and plain!=message:
                            raise RuntimeError("Authenticated plaintext mismatch")
                        row=core|dict(profile=label,stage=stage,success=int(plain==message))
                        if repeat==0 and length==96 and label=="75" and not ablation:
                            row.update(coding_ms=coding*1000,embedding_ms=embedding*1000,
                                       probe_ms=(selection["seconds"]*1000 if variant=="adaptive" else 0))
                        if qualify is not None:
                            row["qualified"]=int(qualify)
                        if measure and label in ("85","75","65"):
                            if label not in matched_refs:
                                matched_refs[label]=rgb(recompress(base,channel))
                            psnr,ssim=difference(matched_refs[label],rgb(received_bytes))
                            row.update(psnr=psnr,ssim=ssim,base_psnr=base_psnr,base_ssim=base_ssim)
                        if variant=="adaptive" and length==96 and repeat==0 and label=="75":
                            detector.extend([dict(image=path.stem,dataset=dataset,channel=stage_name,
                                                 label=1,features=detector_features(candidate,grid))
                                for stage_name,candidate in (("base",read_jpeg(stego,scratch)),
                                                             ("75",received))])
                            if dataset=="kodak" or path.stem in ("0801","0832","0889"):
                                save_example(path,base,stego,received_bytes,grid,selection,bitmap)
                        if variant=="adaptive" and length==96 and repeat==0 and label in ("75","65","55"):
                            for threshold in THRESHOLDS:
                                recovered,terminal,details=recover(received,grid,width,height,aes,
                                                                 proto,quantizers,truth,threshold)
                                tuning.append(core|dict(profile=label,threshold=threshold,
                                    stage=terminal,success=int(recovered==message),
                                    erasures=details.get("erasures")))
                        row.update(stat)
                        rows.append(row)
    return rows, detector, tuning

def files(dataset):
    return sorted((ROOT/dataset).glob("*.png"))

def save_json_lines(path, rows):
    with path.open("a", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row,allow_nan=False)+"\n")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["tune","run"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int)
    args=parser.parse_args()
    WORK.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers,
                             initializer=set_key,initargs=(hashlib.sha256(('public offline benchmark key: '+args.stage).encode()).digest(),)) as executor:
        if args.stage=="tune":
            jobs=list(zip(files("dev"),range(1,13)))
            options=[item for batch in executor.map(tune_job,jobs) for item in batch]
            scores=[]
            for multiplier in (3,4,5,6,7):
                for threshold in (.04,.08,.12):
                    subset=[r for row in options if row["multiplier"]==multiplier
                            for r in row["scores"] if r["threshold"]==threshold]
                    scores.append(dict(multiplier=multiplier,threshold=threshold,
                                       successes=sum(r["success"] for r in subset),
                                       attempts=len(subset)))
            chosen=min(scores,key=lambda x:(-x["successes"],x["multiplier"],x["threshold"]))
            (WORK/"development.json").write_text(json.dumps(dict(scores=scores,chosen=chosen),indent=2))
            print(chosen,flush=True)
        else:
            config=json.loads((WORK/"development.json").read_text())["chosen"]
            proto=Protocol(multiplier=config["multiplier"],erasure=config["threshold"])
            for name in ("trials","detector","threshold"):
                (WORK/f"{name}.jsonl").write_text("")
            selected=files("kodak")+files("valid")
            if args.limit is not None:
                selected=selected[:args.limit]
            jobs=[(path,i+100,proto) for i,path in enumerate(selected)]
            started=perf_counter()
            for i,(rows,detector,tuning) in enumerate(executor.map(evaluate,jobs),1):
                for name,data in (("trials",rows),("detector",detector),("threshold",tuning)):
                    save_json_lines(WORK/f"{name}.jsonl",data)
                if i%4==0 or i==len(jobs):
                    print(f"{i}/{len(jobs)} images in {perf_counter()-started:.1f}s",flush=True)
            (WORK/"run_info.json").write_text(json.dumps(dict(
                seconds=perf_counter()-started, images=len(jobs),libjpeg=features.version_codec("jpg"),
                seeds=SEEDS,workers=args.workers),indent=2))

if __name__=="__main__":
    main()
