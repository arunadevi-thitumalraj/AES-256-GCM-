"""Render the standalone Section 4 report from recorded observations."""
from pathlib import Path
from io import BytesIO
from base64 import b64encode
from html import escape
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WORK=Path("work")
QUALITIES=[95,85,75,65,55]
METHODS=["raster","texture","adaptive"]
LABEL={"raster":"Fixed raster","texture":"Texture-only","adaptive":"Proposed",
       "no_margin":"Without margin","no_distortion":"Without distortion",
       "no_interleave":"Without interleaving","no_erasure":"Without erasure marking"}
COLORS={"raster":"#64748B","texture":"#C57616","adaptive":"#006C66"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.labelcolor":"#24364B",
                     "axes.titlecolor":"#13263A","axes.grid":True,"grid.alpha":.22})
TABLES={}
FIGURES={}
rng=np.random.default_rng(20261211)

def read(name):
    return pd.read_json(WORK/f"{name}.jsonl",lines=True,dtype={"profile":str,"image":str})

def pct(value):
    return "—" if pd.isna(value) else f"{100*value:.1f}%"

def fmt(value,digits=2):
    return "—" if pd.isna(value) else f"{value:.{digits}f}"

def ci(values):
    values=np.asarray(values,dtype=float)
    if not len(values):
        return (np.nan,np.nan)
    boot=values[np.random.default_rng(20261211).integers(len(values),size=(3000,len(values)))].mean(axis=1)
    return tuple(np.quantile(boot,[.025,.975]))

def arr(frame):
    return float(frame.success.mean()) if len(frame) else np.nan

def interval(values):
    lo,hi=ci(values)
    return f"{pct(lo)}–{pct(hi)}"

def add_table(number,title,head,rows):
    TABLES[number]=(title,head,list(rows))

def add_fig(number,title,fig,alt):
    buf=BytesIO()
    fig.savefig(buf,format="png",dpi=140,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    FIGURES[number]=(title,b64encode(buf.getvalue()).decode(),alt)

def setup():
    data=read("trials")
    data["q"]=pd.to_numeric(data.profile,errors="coerce")
    data["sent"]=~data.stage.isin(["capacity","identity"])
    data["header_ok"]=data.stage.isin(["payload","tag","success"])
    data["code_ok"]=data.stage.isin(["tag","success"])
    main=data[(data.dataset=="valid")&data.variant.isin(METHODS)&data.q.notna()]
    return data,main

def run_detector():
    data=read("detector")
    outputs={}
    for domain,group in data[data.dataset=="valid"].groupby("channel"):
        X=np.array(group.features.to_list())
        labels=group.label.to_numpy()
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.25,max_iter=1000))
        pp=cross_val_predict(model,X,labels,groups=group.image,cv=GroupKFold(5),
                            method="predict_proba")[:,1]
        by_image=[g.index.to_numpy() for _,g in group.reset_index(drop=True).groupby("image")]
        boot=[]
        for draw in rng.integers(len(by_image),size=(1000,len(by_image))):
            idx=np.concatenate([by_image[i] for i in draw])
            boot.append(roc_auc_score(labels[idx],pp[idx]))
        outputs[domain]=(labels,pp,np.quantile(boot,[.025,.975]))
    return outputs

def make_tables(data, main, normal, sensitivity, detector, config, run):
    sizes=main[["image","width","height","blocks"]].drop_duplicates()
    pilot=data[(data.dataset=="kodak")&data.q.notna()]
    kodak_sizes=pilot[["image","width","height","blocks"]].drop_duplicates()
    add_table(1,"Datasets, image splits, and evaluation units",
              ["Subset","Images","Image preparation","Complete luminance blocks","Recorded trials"],[
        ("DIV2K development",12,"512 × 512 RGB resize","4,096",24),
        ("Kodak24 pilot",len(kodak_sizes),"Native 768 × 512 or 512 × 768 RGB",
         f"{int(kodak_sizes.blocks.iloc[0]):,}",len(pilot)),
        ("DIV2K held-out",len(sizes),"512 × 512 RGB resize",f"{int(sizes.blocks.iloc[0]):,}",len(main))])
    add_table(2,"JPEG profiles and tuned model configuration",["Parameter","Executed setting"],[
        ("Reference encoding","Quality 95, 4:4:4"),("Development channel","Qualities 82 and 70, 4:4:4"),
        ("Principal evaluation","95, 85, 75, 65 and 55, 4:4:4"),
        ("Additional channels","75 at 4:2:0, 85→75 and 85→75→65"),
        ("Coefficient positions","Header (0,1), payload (1,2)"),
        ("Lattice step multipliers",f"Header 10, payload {config['multiplier']} times reference quantizer"),
        ("Error control",f"Header RS(63,24), payload RS(63,39), erasure threshold {config['threshold']}"),
        ("Cipher and header","AES-256-GCM, 96-bit nonce, 128-bit tag, 24-byte header"),
        ("Payload settings",f"32, 96 and 192 application bytes, seeds {', '.join(map(str,run['seeds']))}"),
        ("Codec",f"Pillow libjpeg version {run['libjpeg']}, coefficient access through jpegio"),
        ("Development recovery",f"{config['successes']}/{config['attempts']} with selected setting")])
    add_table(3,"Baseline configurations and matched comparison conditions",
              ["Method","Placement","Header/cipher/codes","Trials on DIV2K"],[
        (LABEL[m],x,"Same configuration and user payload",len(main[main.variant==m]))
        for m,x in zip(METHODS,["Fixed group order","Standardized block activity",
                               "Recompression margin and distortion cost"])])
    pp=pilot[pilot.length==96]
    add_table(4,"Kodak24 pilot at 96 application bytes",["Method","JPEG quality","Sent / attempted",
              "Identity checks failed","Verified","ARR"],[
        (LABEL[m],q,f"{g.sent.sum()}/{len(g)}",int((g.stage=="identity").sum()),
         int(g.success.sum()),pct(arr(g))) for (m,q),g in pp.groupby(["variant","q"],sort=False)])
    add_table(5,"Primary authenticated recovery on the held-out DIV2K split",
              ["Method","JPEG quality","Verified / attempted","ARR","95% image bootstrap interval"],[
        (LABEL[m],q,f"{g.success.sum()}/{len(g)}",pct(arr(g)),interval(g.groupby("image").success.mean()))
        for (m,q),g in normal.groupby(["variant","q"],sort=False)])
    lengths=main[(main.variant=="adaptive")&(main.q==75)]
    add_table(6,"Feasible capacity and effective transmission at quality 75",
              ["Requested bytes","Largest feasible bytes","Sent / attempted","Gross bpp*","Verified bytes / attempt"],[
        (l,int(g.capacity.max()),f"{g.sent.sum()}/{len(g)}",
         fmt((504+504*((l+16+38)//39))/(512*512),5),fmt(g.success.mean()*l,1))
        for l,g in lengths.groupby("length")])
    add_table(7,"Header, extraction, and correction performance at 96 bytes",
              ["Method","Quality","Header recovered","Raw BER†","Erased bytes†","Code decoded","Authenticated"],[
        (LABEL[m],q,pct(g.header_ok.mean()),pct(g.ber.mean()),pct(g.erasures.mean()),
         pct(g.code_ok.mean()),pct(arr(g))) for (m,q),g in normal.groupby(["variant","q"],sort=False)])
    add_table(8,"First terminating outcome for the proposed method",
              ["Quality","Capacity","Identity","Header","Payload code","Tag","Verified"],[
        (q,*[int(g.stage.eq(s).sum()) for s in ("capacity","identity","header","payload","tag","success")])
        for q,g in normal[normal.variant=="adaptive"].groupby("q",sort=False)])
    quality=normal[(normal.seed==17)&normal.psnr.notna()]
    add_table(9,"Cover fidelity before and after recompression",
              ["Method","Quality","Images","Pre PSNR (dB)","Pre SSIM","Post PSNR (dB)","Post SSIM"],[
        (LABEL[m],q,len(g),fmt(g.base_psnr.mean()),fmt(g.base_ssim.mean(),4),
         fmt(g.psnr.mean()),fmt(g.ssim.mean(),4)) for (m,q),g in quality.groupby(["variant","q"],sort=False)])
    add_table(10,"Payload, framing, and Reed–Solomon overhead",
              ["User bytes","Tag bits","Coded header bits","Payload padding bits","Payload parity bits",
               "All embedded bits","Useful fraction"],[
        (l,128,504,(39*n-l-16)*8,192*n,504+504*n,pct(l*8/(504+504*n)))
        for l,n in [(l,(l+16+38)//39) for l in (32,96,192)]])
    ab=data[(data.dataset=="valid")&(data.length==96)&(data.seed.isin([17,31]))&
            data.q.isin([75,65,55])&data.variant.isin(list(LABEL)[2:])]
    add_table(11,"Component ablations on matched payload repeats",
              ["Variant","Quality","Verified / attempted","ARR","Raw BER†","Capacity failures"],[
        (LABEL[m],q,f"{g.success.sum()}/{len(g)}",pct(arr(g)),pct(g.ber.mean()),
         int((g.stage=="capacity").sum())) for (m,q),g in ab.groupby(["variant","q"],sort=False)])
    extra=data[(data.dataset=="valid")&data.q.isna()]
    single=normal[(normal.variant=="adaptive")&(normal.seed==17)&(normal.q==75)]
    rows=[]
    for name,g in pd.concat([single,extra]).groupby("profile",sort=False):
        rows.append((name,len(g),int(g.success.sum()),pct(arr(g)),pct(g.header_ok.mean()),pct(g.ber.mean())))
    add_table(12,"Generalization to unseen recompression profiles",["Profile","Attempted","Verified",
              "ARR","Header recovery","Raw BER†"],rows)
    key=["q","image","seed"]
    paired=normal.pivot(index=key,columns="variant",values="success")
    contrasts=[]
    for q,g in paired.groupby(level="q",sort=False):
        for other in ("raster","texture"):
            v=(g.adaptive-g[other]).groupby(level="image").mean()
            lo,hi=ci(v)
            contrasts.append((q,LABEL[other],f"{100*v.mean():+.1f}",f"[{100*lo:+.1f}, {100*hi:+.1f}]",
                              int((v>0).sum()),int((v<0).sum())))
    add_table(13,"Paired image-level differences in authenticated recovery",
              ["Quality","Comparator","Proposed minus comparator (pp)","95% bootstrap interval (pp)",
               "Images improved","Images worsened"],contrasts)
    times=data[(data.profile=="75")&(data.seed==17)&(data.length==96)]
    timing_rows=[]
    for dataset,g in times[times.variant=="adaptive"].groupby("dataset"):
        for col,label in [("probe_ms","Carrier scoring and probing"),("coding_ms","Encryption and coding"),
                          ("embedding_ms","Embedding and coefficient writing"),("header_ms","Header recovery"),
                          ("payload_ms","Payload extraction and correction"),("auth_ms","Authenticated decryption")]:
            s=g[col].dropna()
            timing_rows.append((dataset,label,len(s),fmt(s.median(),3),
                                f"{fmt(s.quantile(.25),3)}–{fmt(s.quantile(.75),3)}"))
    add_table(14,"Sender and receiver timing on the executed environment",
              ["Dataset","Stage","Observed operations","Median (ms)","IQR (ms)"],timing_rows)
    add_table(15,"Held-out image-grouped steganalysis at 96 bytes",
              ["Domain","Paired images","ROC-AUC","95% paired bootstrap interval","Balanced accuracy"],[
        (name,len(y)//2,fmt(roc_auc_score(y,pp),3),f"{fmt(conf[0],3)}–{fmt(conf[1],3)}",
        pct(balanced_accuracy_score(y,pp>=.5))) for name,(y,pp,conf) in detector.items()])
    return paired,quality,ab,times

def make_figures(data,main,normal,paired,quality,ab,times,sensitivity,detector,config):
    exemplars=data[(data.dataset=="kodak")&(data.variant=="adaptive")&(data.seed==17)&
                   (data.length==96)&(data.q==75)].sort_values("texture")
    ids=[exemplars.image.iloc[0],exemplars.image.iloc[-1]]
    examples=[np.load(WORK/"examples"/f"{image}.npz") for image in ids]
    fig,axs=plt.subplots(2,4,figsize=(10.6,5.2))
    for i,(name,file) in enumerate(zip(ids,examples)):
        residual=np.max(np.abs(file["stego"].astype(int)-file["cover"]),axis=-1)
        for j,key in enumerate(("cover","stego","received","residual")):
            ax=axs[i,j]
            if key=="residual":
                residual_image=ax.imshow(residual,cmap="magma",vmin=0,vmax=24)
            else:
                ax.imshow(file[key])
            if i==0:
                ax.set_title(("Reference JPEG","Stego JPEG","Recompressed JPEG","Max RGB change")[j])
            ax.set_xticks([]); ax.set_yticks([])
        axs[i,0].set_ylabel(name)
    fig.colorbar(residual_image,ax=axs[:,3],fraction=.04,label="Pixel levels")
    add_fig(2,"Visual comparison and embedding residuals",fig,"Two Kodak covers, stego, recompressed images and fixed-scale residuals")
    fig,axs=plt.subplots(1,2,figsize=(9.1,4.2),layout="constrained")
    margin=axs[0].imshow(examples[1]["margin"],cmap="coolwarm_r",vmin=-24,vmax=24)
    fig.colorbar(margin,ax=axs[0],label="DCT coefficient units")
    axs[0].set_title("Minimum probe margin")
    axs[1].imshow(examples[1]["mask"],cmap=matplotlib.colors.ListedColormap(["#E4EAF0","#BB722B","#087C72"]),
                  vmin=0,vmax=2)
    axs[1].set_title("Gray: unused · gold: header · teal: payload groups")
    for ax in axs:
        ax.set(xlabel="Block column",ylabel="Block row")
        ax.grid(False)
    add_fig(3,"Carrier map and predicted robustness",fig,"Per-block predicted margin and header/payload group map")
    fig,ax=plt.subplots(figsize=(7.2,3.9),layout="constrained")
    v=(main[main.variant=="adaptive"].pivot_table(index="length",columns="q",values="success")
        .reindex(index=[32,96,192],columns=QUALITIES))
    im=ax.imshow(v,aspect="auto",cmap="YlGn",vmin=0,vmax=1)
    ax.set(xticks=range(5),xticklabels=QUALITIES,yticks=range(3),yticklabels=v.index,
           xlabel="JPEG quality",ylabel="Application payload (bytes)")
    for (i,j),value in np.ndenumerate(v.to_numpy()):
        ax.text(j,i,pct(value),ha="center",va="center",color="white" if value>.62 else "#142437")
    ax.grid(False)
    fig.colorbar(im,ax=ax,label="Authenticated recovery fraction")
    add_fig(4,"Authenticated recovery across quality and payload length",fig,"Heat map for three payloads and five JPEG qualities")
    fig,ax=plt.subplots(figsize=(7.7,4.2),layout="constrained")
    for method in METHODS:
        curve=[]
        for q in QUALITIES:
            group=main[(main.variant==method)&(main.q==q)].groupby("length").success.mean()
            eligible=group[group>=.95]
            curve.append(max(eligible.index) if len(eligible) else 0)
        ax.plot(QUALITIES,curve,marker="o",label=LABEL[method],color=COLORS[method],alpha=.85)
    ax.set(xlabel="JPEG quality",ylabel="Largest tested payload (bytes)",yticks=[0,32,96,192])
    ax.invert_xaxis()
    ax.legend(frameon=False)
    add_fig(5,"Largest tested payload meeting the 95% recovery threshold",fig,"Zero denotes that none of the tested payload lengths reached the threshold")
    fig,ax=plt.subplots(figsize=(7.8,4.2),layout="constrained")
    delta=(paired.adaptive-paired.raster).groupby(level=["q","image"]).mean()
    grouped=[delta.loc[q].to_numpy()*100 for q in QUALITIES]
    ax.boxplot(grouped,tick_labels=QUALITIES,patch_artist=True,
               boxprops=dict(facecolor="#B5DCD7"),medianprops=dict(color="#074842"))
    ax.axhline(0,color="#64748B",ls="--",lw=1)
    ax.set(xlabel="JPEG quality",ylabel="Proposed minus raster (percentage points)")
    add_fig(6,"Distribution of paired differences across individual images",fig,"Box plots of per-image authenticated recovery differences over five repeated messages")
    fig,ax=plt.subplots(figsize=(7.8,4.2),layout="constrained")
    v=normal[(normal.variant=="adaptive")&normal.ber.notna()]
    bins=np.array([0,.0001,.005,.015,.03,.06,.12,.24,.51])
    for good,label,c in [(0,"Rejected","#C57616"),(1,"Authenticated","#087C72")]:
        ax.hist(v[v.success==good].ber,bins=bins,histtype="step",linewidth=2,label=label,color=c)
    ax.set(xlabel="Raw payload bit-error rate",ylabel="Attempts with readable headers",yscale="symlog")
    ax.legend(frameon=False)
    add_fig(7,"Raw extraction errors and authenticated message outcomes",fig,"Overlaid raw BER histograms for verified and rejected frames")
    fig,ax=plt.subplots(figsize=(7.2,4.5),layout="constrained")
    points={}
    for _,row in v.iterrows():
        for e,s in row.codewords:
            points[e,s]=points.get((e,s),0)+1
    scatter=ax.scatter([i[0] for i in points],[i[1] for i in points],
                       c=np.log1p(list(points.values())),s=21,cmap="viridis",alpha=.8)
    ax.plot([0,12],[24,0],color="#A44732",lw=1.7,label="2e + s = 24")
    fig.colorbar(scatter,ax=ax,label="log(1 + codewords)")
    ax.set(xlabel="Unflagged erroneous bytes e",ylabel="Erased bytes s")
    ax.legend(frameon=False)
    add_fig(8,"Observed codewords relative to the Reed–Solomon correction boundary",fig,"Scatter of errors versus erasures with the RS(63,39) correction boundary")
    fig,ax=plt.subplots(figsize=(7.7,4.2),layout="constrained")
    for q in (85,75,65):
        x=quality[(quality.variant=="adaptive")&(quality.q==q)]
        ax.scatter(x.psnr,x.ber,s=20,alpha=.6,label=f"Q{q}")
    ax.set(xlabel="Matched post-recompression PSNR (dB)",ylabel="Observed raw payload BER")
    ax.legend(frameon=False)
    add_fig(9,"Observed extraction reliability versus visual distortion",fig,"Image-level post-channel PSNR versus raw BER for three JPEG profiles")
    fig,ax=plt.subplots(figsize=(7.7,4.2),layout="constrained")
    p=normal[(normal.variant=="adaptive")&(normal.q.isin([75,65,55]))].copy()
    image_texture=p.groupby("image").texture.first()
    quartile=pd.qcut(image_texture,4,labels=[1,2,3,4])
    p["quartile"]=p.image.map(quartile)
    for q,g in p.groupby("q"):
        quart=g.groupby("quartile",observed=True).success.mean()
        ax.plot(quart.index.astype(int),quart.values,marker="o",label=f"Q{q}")
    ax.set(xticks=[1,2,3,4],xlabel="Image activity-dispersion quartile",
           ylabel="Authenticated recovery fraction",ylim=(-.02,1.04))
    ax.legend(frameon=False)
    add_fig(10,"Recovery across image activity-dispersion quartiles",fig,"ARR by quartiles of standardized block activity dispersion")
    fig,ax=plt.subplots(figsize=(7.7,4.2),layout="constrained")
    extra=data[(data.dataset=="valid")&(data.variant=="adaptive")&(data.length==96)&(data.seed==17)]
    series=extra.pivot(index="image",columns="profile",values="success")
    passes=np.array([3,2,1])
    sequence=np.stack([series["85"],series["85-75"],series["85-75-65"]],axis=1)
    cumulative=np.cumprod(sequence,axis=1).mean(axis=0)
    ax.plot(passes[::-1],sequence.mean(axis=0),marker="o",label="Verified at that pass",color="#087C72")
    ax.plot(passes[::-1],cumulative,marker="s",ls="--",label="Verified at every pass so far",color="#C57616")
    ax.set(xticks=[1,2,3],xticklabels=["85","85→75","85→75→65"],ylim=(-.025,1.03),
           xlabel="Successive JPEG quality settings",ylabel="Fraction of 100 images")
    ax.legend(frameon=False)
    add_fig(11,"Authenticated recovery over consecutive JPEG recompression passes",fig,"Per-pass yield and cumulative yield for the same payloads")
    fig,ax=plt.subplots(figsize=(7.7,4.2),layout="constrained")
    for m in METHODS:
        x=quality[quality.variant==m].groupby("q").agg(p=("psnr","mean"),a=("success","mean"))
        ax.plot(x.p,x.a,marker="o",label=LABEL[m],color=COLORS[m])
        for q,row in x.iterrows():
            ax.annotate(str(int(q)),(row.p,row.a),textcoords="offset points",xytext=(4,4),fontsize=8)
    ax.set(xlabel="Mean matched post-channel PSNR (dB)",ylabel="Authenticated recovery fraction")
    ax.legend(frameon=False)
    add_fig(12,"Measured recovery–fidelity trade-off at 96 bytes",fig,"Method-specific mean PSNR and ARR operating points annotated by JPEG quality")
    fig,ax=plt.subplots(figsize=(8,4.4),layout="constrained")
    observed=normal[(normal.variant=="adaptive")&(normal.seed==17)]
    carrier=observed.groupby("q").agg(coverage=("sent","mean"),yield_base=("success","mean"))
    qual=observed.assign(qual_good=observed.success*observed.qualified.fillna(0))
    qyield=qual.groupby("q").qual_good.mean()
    qcov=qual.groupby("q").qualified.mean()
    ax.plot(carrier.index,carrier.coverage,":o",label="Accepted, identity check",color="#64748B")
    ax.plot(carrier.index,qcov,":o",label="Accepted, strict qualification",color="#C57616")
    ax.plot(carrier.index,carrier.yield_base,"-o",label="Verified, identity check",color="#087C72")
    ax.plot(carrier.index,qyield,"-o",label="Verified, strict qualification",color="#79469B")
    ax.invert_xaxis()
    ax.set(xlabel="Evaluation JPEG quality",ylabel="Fraction of attempted covers",ylim=(-.025,1.03))
    ax.legend(frameon=False,ncol=2)
    add_fig(13,"Coverage and delivered payload under sender qualification",fig,"Paired recorded coverage and authenticated delivery with and without strict qualification")
    fig,ax=plt.subplots(figsize=(7.7,4.2),layout="constrained")
    for name,g in times[times.variant=="adaptive"].groupby("dataset"):
        ax.scatter(g.blocks,g.probe_ms+g.coding_ms+g.embedding_ms,s=16,alpha=.5,label=name.upper())
    ax.set(xlabel="Complete luminance blocks",ylabel="Observed sender processing (ms)")
    ax.set_xticks([4096,6144])
    ax.legend(frameon=False)
    add_fig(14,"Sender timing by processed image geometry",fig,"Sender timing distributions for 4096 and 6144 luminance blocks")
    fig,ax=plt.subplots(figsize=(6.7,5),layout="constrained")
    for domain,(y,pp,_) in detector.items():
        fpr,tpr,_=roc_curve(y,pp)
        ax.plot(fpr,tpr,label=f"{domain}: AUC {roc_auc_score(y,pp):.3f}")
    ax.plot([0,1],[0,1],ls="--",c="#64748B",label="Chance reference")
    ax.set(xlabel="False-positive rate",ylabel="True-positive rate",xlim=(0,1),ylim=(0,1.02))
    ax.legend(frameon=False)
    add_fig(15,"Image-grouped steganalysis ROC curves",fig,"Cross-validated ROC curves for reference and recompressed domains")
    fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    for q,g in sensitivity[sensitivity.dataset=="valid"].groupby("profile"):
        x=g.groupby("threshold").agg(a=("success","mean"),e=("erasures","mean"))
        axs[0].plot(x.index,x.a,marker="o",label=f"Q{q}")
        axs[1].plot(x.index,x.e,marker="o",label=f"Q{q}")
    for ax in axs:
        ax.axvline(config["threshold"],ls="--",c="#64748B")
        ax.set_xlabel("Erasure threshold")
    axs[0].set_ylabel("Authenticated recovery fraction")
    axs[1].set_ylabel("Erased bytes among readable headers")
    axs[0].legend(frameon=False)
    add_fig(16,"Erasure-threshold sensitivity on the held-out split",fig,"Authentication and erasure rates across five fixed threshold values")
    return v,examples,ids

def explanations(data,main,normal,paired,quality,ab,times,sensitivity,detector,config,ids):
    at75=normal[(normal.variant=="adaptive")&normal.q.eq(75)]
    raster=normal[(normal.variant=="raster")&normal.q.eq(75)]
    texture=normal[(normal.variant=="texture")&normal.q.eq(75)]
    diffs=(paired.loc[75].adaptive-paired.loc[75].raster).groupby(level="image").mean()
    lo,hi=ci(diffs)
    pp=int(at75.success.sum())
    count=len(at75)
    low=pd.concat([at75,normal[(normal.variant=="adaptive")&normal.q.eq(55)]])
    pilot=data[(data.dataset=="kodak")&(data.variant=="adaptive")&data.length.eq(96)&data.q.eq(75)]
    jpeg75=quality[(quality.variant=="adaptive")&quality.q.eq(75)]
    good75=sensitivity[(sensitivity.dataset=="valid")&sensitivity.profile.eq("75")]
    t75=good75.groupby("threshold").success.mean()
    ab75=ab[ab.q.eq(75)].groupby("variant").success.mean()
    qual=at75[at75.seed.eq(17)]
    timings=times[(times.variant=="adaptive")&(times.dataset=="valid")]
    auct=roc_auc_score(detector["75"][0],detector["75"][1])
    extra=data[(data.dataset=="valid")&data.q.isna()].groupby("profile").success.sum()
    sized=main[(main.variant=="adaptive")&main.q.eq(75)].groupby("length").success.mean()
    tested=main[main.variant=="adaptive"].groupby(["q","length"]).success.mean()
    reverse3=main[(main.variant=="adaptive")&main.q.eq(85)].groupby("length").success.mean()
    high=normal[normal.q.eq(85)].groupby("variant").success.mean()
    emp=normal[normal.q.isin([65,55])].groupby("variant").success.max()
    qualify_word=f"{config['threshold']:.2f}"
    expl={
    "T1":f"""The study used 24 native Kodak24 photographs, 12 images taken from the official DIV2K training archive, and all 100 DIV2K validation photographs. DIV2K images were resized to a uniform 512 × 512 grid, giving 4,096 complete luminance blocks per image. Kodak24 retained its native geometry and supplied 6,144 blocks per image. The held-out principal grid contains {len(main):,} matched attempts. The resize controls carrier supply across validation images, while the unchanged Kodak geometry exposes the pipeline to a larger and differently shaped carrier grid.""",
    "T2":f"""The protocol selected a payload lattice multiplier of {config['multiplier']} and an erasure threshold of {config['threshold']:.2f} after {config['successes']} of {config['attempts']} successful development image–quality trials with that configuration. The grid search used quality 82 and 70, with ties resolved using the smaller multiplier and threshold. Evaluation qualities and the repeated recompression profiles were fixed separately. Recompression used genuine JPEG decoding and encoding, and the receiver read the quantization table from the resulting file. This procedure keeps parameter selection independent of results on the 100 held-out images.""",
    "T3":"""All three methods carried the same requested messages using the same AES-GCM framing, header reserve, coefficient frequency, error-control profiles, and payload lengths. Fixed raster placement follows the public block-group order. Texture-only placement ranks groups by standardized activity, while the proposed approach incorporates the measured recompression margin and a distortion penalty. The matched setup isolates the placement decision. These comparisons are independent controls for Section 3 and support causal interpretation within this implementation. They do not establish a ranking against the six publication-specific systems discussed in Section 2.""",
    "T4":f"""On the native Kodak24 pilot, the proposed method verified {int(pilot.success.sum())} of {len(pilot)} messages at quality 75 and 96 application bytes. Each of the 24 images was tested with five reproducible payload sequences. The identity-channel count checks whether the result of coefficient writing can be decoded and authenticated before transport. Five qualities then expose the same embedded payloads to progressively different quantization settings. These observations demonstrate operation on real colour photographs and describe the small pilot collection. The independent DIV2K results support the principal method comparisons.""",
    "T5":f"""At quality 75 and 96 bytes, the proposed method authenticated {pp}/{count} attempts ({pct(arr(at75))}), compared with {pct(arr(raster))} for raster and {pct(arr(texture))} for texture-only placement. At quality 85, the variants reached {pct(high.min())} to {pct(high.max())}. The highest success fraction at qualities 65 and 55 was {pct(emp.max())}. The moderate-quality result identifies the region where carrier selection affects recovery. The confidence intervals resample images, preserving the dependence between five payloads on the same cover and avoiding an inflated effective sample size.""",
    "T6":"""Each DIV2K cover supplies the same number of complete blocks after resizing, so the theoretical capacity bound is common across the validation set. The requested payload is measured in plaintext bytes, whereas gross bpp includes the complete header and error-corrected protected frame. Verified bytes per attempted image decline when the receiver rejects a longer message, even though its requested byte count is larger. This outcome distinguishes available storage from delivered information and gives a practical basis for selecting the offered payload size at quality 75.""",
    "T7":f"""At quality 75, the proposed method decoded the header for {pct(at75.header_ok.mean())} of attempts, but its raw BER remained {pct(at75.ber.mean())} among attempts with usable headers. Payload error correction and authenticated decryption are evaluated as subsequent stages. Header and authentication fractions use all attempts, whereas raw BER and erased-byte fractions use only frames with readable payload locations. A direct comparison of these denominators explains how a header can survive and still be followed by a rejected message. Authentication requires successful recovery of the entire protected frame.""",
    "T8":f"""At quality 75, {int(at75.stage.eq('payload').sum())} proposed attempts stopped at payload-code decoding, {int(at75.stage.eq('tag').sum())} reached tag rejection, and {pp} delivered verified plaintext. At quality 55, {int(low[low.q.eq(55)].stage.eq('header').sum())} attempts stopped at the header. Stage counts assign each attempt to its first terminating event. This prevents a lost header from also being counted as a payload failure and identifies the main bottleneck under the moderate channel. Tag rejections show that the final cryptographic check filtered outputs that passed the preceding decoding stage.""",
    "T9":f"""At quality 75, the proposed stego images had a mean matched post-channel PSNR of {fmt(jpeg75.psnr.mean())} dB and an SSIM of {fmt(jpeg75.ssim.mean(),4)} on the first payload repeat. The pre-channel pair compares the modified JPEG with its unmodified reference. The post-channel pair applies identical recompression to both members before comparison, isolating the residual difference associated with embedding. Measurements remain conditional on available image pairs. Small perceptual differences explain only the visual component of the result, and the steganalysis experiments assess statistical detectability separately.""",
    "T10":"""A 96-byte message occupies 2,016 carrier bits after adding the 128-bit tag, 504 coded header bits, Reed–Solomon parity, and codeword padding. With the same fixed header, a 32-byte message uses a smaller share of its embedded frame to carry application data. Increasing the application payload can improve that fraction because fixed fields are amortized over more bytes. It also increases the number of codewords that must survive jointly. The table accounts for every transmitted bit and explains why gross and useful payload rates differ.""",
    "T11":f"""On the two matched repeats at quality 75, the full model verified {pct(ab75['adaptive'])}. Omitting the recompression margin reduced recovery to {pct(ab75['no_margin'])}, whereas omitting distortion weighting gave {pct(ab75['no_distortion'])}. Interleaving and erasure marking were each removed in separate variants. The comparison identifies the margin as the main positive selection term at this operating point, while the distortion penalty may compete with recovery. Because this ablation uses two repeats, the full five-repeat primary result remains the principal recovery estimate, and the ablation differences are descriptive.""",
    "T12":f"""The proposed scheme verified {int(extra['75-420'])} of 100 messages at quality 75 with 4:2:0 sampling, {int(extra['85-75'])} after quality 85 followed by 75, and {int(extra['85-75-65'])} after adding a third pass at quality 65. These profiles were outside sender qualification and used the first payload replicate. The comparison separates a change in subsampling from the cumulative effect of repeated JPEG encoding. Results describe this codec and these exact transformations. They provide an empirical boundary for the tested recovery pipeline and create no expectation for resized, cropped, or otherwise misaligned images.""",
    "T13":f"""At quality 75, the proposed advantage over raster was {100*diffs.mean():+.1f} percentage points, with an image-bootstrap interval of [{100*lo:+.1f}, {100*hi:+.1f}] percentage points. The paired contrast subtracts the outcome for the same image and payload before averaging across images. The interval spans zero, so the experiment does not resolve a recovery advantage over raster at this setting. The larger contrast with texture-only placement supports the importance of channel-aware selection within the tested configuration. These are effect estimates accompanied by uncertainty, with no significance claim from multiple quality comparisons.""",
    "T14":f"""Median carrier scoring and probing took {fmt(timings.probe_ms.median(),1)} ms per DIV2K cover in the measured sender task. Coding, coefficient writing, and receiver stages were timed separately. The probe cost is per image and can be amortized when the same cover is evaluated with several experimental payloads. A receiver stage contributes timing observations only when execution reaches it, so authentication measurements omit trials rejected earlier. Durations reflect the recorded software environment during a parallel run. They support relative pipeline accounting under those conditions rather than a platform-independent throughput claim.""",
    "T15":f"""The image-grouped logistic detector achieved a ROC-AUC of {auct:.4f} after quality-75 recompression. Both members of each cover–stego pair were assigned to the same fold, so the model had no access to the paired version of its test image during fitting. It used simple coefficient histogram and parity summaries. The high separability indicates that the coefficient changes remain statistically conspicuous despite high PSNR and SSIM. This limitation is central to the interpretation: the tested embedding supports recovery over some channels while providing weak concealment against the measured detector.""",
    "F2":f"""The two examples, {ids[0]} and {ids[1]}, come from opposite ends of the Kodak block-activity dispersion ranking. Each row shows the decoded reference image, emitted stego image, and received JPEG under quality 75. The residual panel gives the largest absolute change across the RGB channels on a common display scale. This view makes small localized changes easier to locate and reveals how one global image quality score can hide spatial variation. The images are illustrative cases and complement the aggregate measurements on the full split.""",
    "F3":"""The margin panel assigns each candidate block the smallest decision margin observed across both embedded bits and the development channels. The adjacent carrier map marks the fixed header and the groups selected for the adaptive frame. Group selection balances collective margin against a distortion penalty, so a selected group can still contain individual vulnerable coefficients. This explains why the transmitted bitmap is coarser than the underlying activity or margin map. The receiver uses that bitmap to synchronize payload extraction without recalculating the cover activity after lossy processing.""",
    "F4":f"""The heat map shows how recovery changes jointly with message size and JPEG quality. At quality 75, the proposed method verified {pct(sized.loc[32])} of 32-byte attempts, {pct(sized.loc[96])} of 96-byte attempts, and {pct(sized.loc[192])} of 192-byte attempts. Quality-85 recovery was at least {pct(reverse3.min())} across the tested lengths. Longer messages require more protected codewords to recover successfully, creating more opportunities for a single uncorrectable part to prevent authentication. The abrupt deterioration at lower quality settings establishes an operating boundary rather than a uniform robustness claim.""",
    "F5":"""This curve converts recovery fractions into a practical operating limit by applying a prespecified 95% target to the three tested payload sizes. At qualities 85 and 95, the proposed method meets that target at 192 bytes, the largest evaluated message length. At quality 75, even its 32-byte setting falls short. The zero entry therefore means the threshold was unmet across the tested grid. A smaller payload or a different code could behave differently, but the present design supplies no measured threshold beyond the displayed points.""",
    "F6":"""The box plots show the paired change in verified recovery for each image, calculated over five messages per cover. The median can remain near zero even when a subset of covers benefits, because improvements and declines occur on specific images. Qualities 65 and 55 produce no verified outcomes at 96 bytes for either method, so their distributions collapse at zero. At quality 75 the spread shows that placement can affect which covers succeed. The paired bootstrap in Table 13 summarizes uncertainty around the mean of this distribution.""",
    "F7":"""The two histograms condition on recovery of the control header, which is required to identify the intended payload locations. At low raw bit-error rates, error correction can deliver a complete authenticated frame. At higher rates, rejected frames become more prevalent. The categories can overlap because errors with similar average rates may affect different numbers of codewords or be distributed differently across symbols. This explains why the bit-error rate is an intermediate diagnostic and the authenticated recovery indicator is the decision variable for the proposed application.""",
    "F8":"""Each point locates a payload codeword by its number of unflagged erroneous bytes and erased bytes. Ground-truth transmitted symbols are used only to calculate this diagnostic. The line marks the Reed–Solomon correction boundary for 24 parity symbols, where an unflagged error consumes twice the correction budget of an erasure. Recompression can push a few codewords in an otherwise recoverable frame beyond that boundary. Those codewords help explain why the final frame may fail with a seemingly moderate average error rate across all its embedded bits.""",
    "F9":"""This plot compares image-level visual distortion and extraction errors for the same 96-byte covers at three JPEG qualities. PSNR is computed from two images that have both passed through the declared channel, so the horizontal coordinate reflects the incremental effect of embedding after recompression. The vertical coordinate shows the raw payload bit-error rate before correction. Across the plotted conditions, similar PSNR can coexist with different extraction errors. This supports evaluating the communication channel and visual fidelity independently when assessing whether the protected message can be recovered.""",
    "F10":"""The quartiles use the dispersion of standardized block activity across each image as a cover-content descriptor. They divide the 100 validation images into equally sized groups before outcomes are inspected. At the most severe plotted settings the total failure rate dominates any texture pattern, while the quality-75 profile leaves room for differences between quartiles. This grouping is descriptive because scene content and individual JPEG coefficient patterns also vary. It provides a follow-up diagnostic for cover dependence without attributing a causal effect to texture alone.""",
    "F11":f"""The same first-replicate payload is followed through recompression at quality 85, followed by 75 and then 65. The plot presents verification at each pass alongside the fraction verified at every stage up to that pass. Only {int(extra['85-75'])} images still verified after the second pass, and {int(extra['85-75-65'])} verified after the third. Successive quantization can shift a coefficient even when the final nominal quality also appears in a single-pass experiment. The comparison shows why the encoding history must be stated when reporting robustness under JPEG recompression.""",
    "F12":"""The operating points put predeclared JPEG quality settings on a common plot of matched post-channel PSNR and authenticated recovery. At quality 75, the proposed and fixed-raster methods have very similar mean PSNR even though their authentication fractions differ slightly. Texture-only placement has weaker recovery despite broadly similar visual fidelity. The result demonstrates that high cover similarity does not imply that the coded bits survive. An engineering operating point must satisfy both a recovery objective and an image-quality objective under the intended recompression profile.""",
    "F13":f"""Strict qualification accepted {int(qual.qualified.sum())} of {len(qual)} validation covers at 96 bytes in the first replicate, using the two development channels before transmission. The identity-check policy admitted the successfully written covers without requiring both development outcomes. The figure shows coverage alongside verified delivery over all attempted covers, so skipped images remain visible in the denominator. This matters because a conservative qualification rule can improve recovery conditional on transmission while reducing total delivered data. The principal results use the identity-check policy and report strict qualification separately.""",
    "F14":"""The runtime plot uses the two image geometries actually examined, 4,096 luminance blocks for resized DIV2K and 6,144 for native Kodak24. The ordinate adds active carrier scoring, coding, and coefficient writing from the instrumented sender path. The observations show variability within each geometry and reflect concurrent processing in the executed environment. They do not justify an asymptotic scaling law or separate the effect of geometry from image collection. A broader timing study would require several controlled resolutions derived from comparable source covers.""",
    "F15":"""The ROC curves vary the logistic detector threshold using out-of-fold scores from the paired cover and stego images. Both the pre-channel and quality-75 curves lie close to the upper-left portion of the plot, consistent with the high AUCs in Table 15. Recompression therefore did not remove the measured coefficient signature in this implementation. The result documents a security-relevant weakness that visual inspection and PSNR alone would miss. Its scope is the detector, payload size, image split, and channel included in the experiment.""",
    "F16":f"""At quality 75, the first-repeat verification fraction rose from {pct(t75.loc[0.0])} without erasure marking to {pct(t75.loc[config["threshold"]])} at the selected threshold of {qualify_word}. Raising the threshold to 0.18 reduced it to {pct(t75.loc[.18])}. The associated plot shows how more aggressive marking consumes the byte-erasure budget. The held-out sweep diagnoses sensitivity around the threshold chosen on development images and was not used to replace that choice. Under qualities 65 and 55, threshold adjustment alone produced no verified messages in this subset.""",
    }
    for identifier,value in expl.items():
        count=len(value.split())
        if count < 75 or count > 90:
            print(f"{identifier} explanation has {count} words",flush=True)
    return expl

def render(data,main,normal,expl,config,run):
    out=Path("section_4_results.html")
    primary=normal[(normal.variant=="adaptive")&(normal.q==75)]
    matched=normal[(normal.variant=="raster")&(normal.q==75)]
    ht=[
        """<!doctype html><html lang="en"><head><meta charset="utf-8">
        <meta name="viewport" content="width=device-width,initial-scale=1">
        <title>Section 4 Results and Discussion</title>
        <style>
        :root{color-scheme:light;--ink:#15283b;--muted:#526577;--edge:#dbe4e9;--accent:#006c66}
        *{box-sizing:border-box}body{margin:0;background:#f1f5f6;color:var(--ink);font:16px/1.65 system-ui,sans-serif}
        main{max-width:1120px;margin:auto;background:white;padding:clamp(14px,4vw,56px)}
        header{padding:14px 0 26px;border-bottom:3px solid var(--accent);margin-bottom:28px}
        h1{font-size:clamp(30px,5vw,49px);line-height:1.1;margin:4px 0 14px}
        h2{margin-top:42px;line-height:1.25}h3{line-height:1.25;margin:32px 0 12px}
        .eyebrow{font-weight:700;color:var(--accent);font-size:.87em;text-transform:uppercase;letter-spacing:.05em}
        .subtitle{font-size:1.18em;color:var(--muted);max-width:750px}.finding{background:#edf8f6;padding:15px 19px;border-left:4px solid var(--accent)}
        table{width:100%;border-collapse:collapse;font-size:.91em;font-variant-numeric:tabular-nums}
        thead{background:#e8f3f3;text-align:left}td,th{padding:7px 9px;border-bottom:1px solid var(--edge);vertical-align:top}
        tbody tr:nth-child(even){background:#f7f9fa}.scroll{overflow:auto}
        figure{margin:16px 0}img{max-width:100%;height:auto;display:block;margin:auto}
        nav ul{display:flex;gap:18px;flex-wrap:wrap;padding-left:20px}a{color:var(--accent)}
        .discussion{max-width:93ch}.note{color:var(--muted);font-size:.9em}
        section{scroll-margin-top:12px}footer{border-top:1px solid var(--edge);padding-top:20px;margin-top:40px}
        </style></head><body><main><header>
        <div class="eyebrow">Section 4</div><h1>Results and Discussion</h1>
        <div class="subtitle">Content-Adaptive Image Steganography with Authenticated Encryption
        for Secure Payload Recovery under JPEG Recompression</div></header>
        <nav aria-label="Section contents"><ul><li><a href="#design">Evaluation design</a></li>
        <li><a href="#tables">Tables 1–15</a></li><li><a href="#figures">Figures 2–16</a></li>
        <li><a href="#discussion">Overall discussion</a></li></ul></nav>""",
        f"""<section id="design"><h2>4.1 Evaluation design</h2>
        <p class="finding">At the primary 96-byte setting and JPEG quality 75, the proposed
        model authenticated <strong>{int(primary.success.sum())}/{len(primary)} attempts
        ({pct(arr(primary))})</strong>, compared with <strong>{pct(arr(matched))}</strong>
        for fixed raster placement. The paired image-level interval includes zero.
        The feature-based steganalysis detector separated the tested cover and stego
        pairs with near-perfect AUC.</p>
        <p>The experiments processed 24 Kodak24 photographs [21], 12 official DIV2K
        training photographs for development, and all 100 official DIV2K validation
        photographs [22]. The principal grid comprised {len(main):,} DIV2K attempts.
        The raw trial log contains {len(data):,} observations across the principal grid,
        Kodak runs, ablations, and additional recompression profiles. Five deterministic
        test-payload seeds were used for the principal grid. The ablation, profile and
        sensitivity subsets use the repetitions specified at each result.</p>
        <p>The JPEG coefficient-domain implementation uses a fixed public header, AES-GCM,
        separate byte-symbol error correction, and a decoder that releases plaintext
        only after authentication. Carrier probes update one luminance coefficient per
        nonheader block in batched 4:4:4 recompression passes. This approximates the
        isolated-slot probe in Section 3. The emitted JPEG is then tested as a complete
        image. The principal experiment requires a successful identity-channel self-test.
        Strict sender qualification is evaluated separately as a selection policy.</p>
        <p>The principal controls operationalize fixed raster and texture-only variants.
        The six journal methods cited as [11]–[16] in Section 2 motivate the model.
        This run does not claim to reproduce those six implementations or their results.
        The public code uses deterministic benchmark keys and nonces for reproducibility
        of the offline experiments. They are test fixtures.</p>
        </section><section id="tables"><h2>4.2 Result tables</h2>
        <p class="note">ARR = unconditional authenticated recovery rate. *Gross bpp gives the
        required frame budget. †BER and erased-byte rates are conditional on a readable
        header and known payload locations. Em dashes denote unavailable estimates.</p>"""
    ]
    for i,(title,headers,rows) in TABLES.items():
        cols="".join(f"<th scope='col'>{escape(str(x))}</th>" for x in headers)
        body="".join("<tr>"+"".join(f"<td>{escape(str(x))}</td>" for x in row)+"</tr>" for row in rows)
        ht.append(f"<section id='table-{i}'><h3>Table {i}. {escape(title)}</h3>"
                  f"<div class='scroll'><table><thead><tr>{cols}</tr></thead><tbody>{body}</tbody></table></div>"
                  f"<p class='discussion'>{escape(expl[f'T{i}'])}</p></section>")
    ht.append("</section><section id='figures'><h2>4.3 Result figures</h2>")
    for j,(title,picture,alt) in FIGURES.items():
        ht.append(f"<section id='figure-{j}'><h3>Figure {j}. {escape(title)}</h3>"
                  f"<figure><img src='data:image/png;base64,{picture}' alt='{escape(alt,quote=True)}'></figure>"
                  f"<p class='discussion'>{escape(expl[f'F{j}'])}</p></section>")
    ht.append("""</section><section id="discussion"><h2>4.4 Overall discussion</h2>
        <p>The principal experiment supports recovery after mild JPEG recompression and exposes
        the limits of the current coefficient lattice and code at stronger settings. At the 
        transition region near quality 75, using predicted recompression margins improves on
        texture-only placement. The advantage over fixed raster placement remains uncertain.
        Failures concentrate in payload decoding, which motivates evaluating alternative
        error-control and carrier settings in a separate development experiment.</p>
        <p>The endpoint separates exact authenticated delivery from partial extraction. Sharp
        deterioration in verification can occur even if a header is readable and the image has
        high visual fidelity. The tested detector also exposes a readily measurable statistical
        signature. The experiment therefore supports an authenticated transport proof of
        concept under specified JPEG conditions, with important limitations on robustness
        and statistical concealment. Stronger claims require further measurements.</p>
        </section><footer><strong>Dataset sources</strong><p>
        [21] <a href="https://r0k.us/graphics/kodak/">Kodak Lossless True Color Image Suite</a><br>
        [22] <a href="https://data.vision.ee.ethz.ch/cvl/DIV2K/">ETH Zürich DIV2K dataset</a>
        </p></footer></main></body></html>""")
    out.write_text("\n".join(ht),encoding="utf-8")
    print(f"{out}: {len(TABLES)} tables and {len(FIGURES)} figures",flush=True)

def main():
    data, observations=setup()
    normal=observations[observations.length==96]
    sensitivity=read("threshold")
    config=json.loads((WORK/"development.json").read_text())["chosen"]
    run=json.loads((WORK/"run_info.json").read_text())
    assert len(observations)==22500 and len(data)==30672
    detector=run_detector()
    paired,quality,ab,times=make_tables(data,observations,normal,sensitivity,detector,config,run)
    _,_,ids=make_figures(data,observations,normal,paired,quality,ab,times,sensitivity,detector,config)
    expl=explanations(data,observations,normal,paired,quality,ab,times,sensitivity,detector,config,ids)
    render(data,observations,normal,expl,config,run)

if __name__=="__main__":
    main()
