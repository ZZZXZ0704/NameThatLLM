"""36 号提交的阅读版，按 Kaggle Notebook 单元顺序导出，依赖双 T4 与对应挂载。"""

if __name__ != "__main__":
    raise ImportError("本文件仅供阅读，已阻止导入时安装依赖和训练。请在 Kaggle 使用 36-flash.ipynb。")


# %%
import os
os.environ.update(HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
from pathlib import Path
ROOT=Path('/kaggle/input')
DEST=Path('/kaggle/working')

# Install before transformers/peft inspect the available backends.
import hashlib, sys, subprocess
wheel,=ROOT.rglob('bitsandbytes-0.50.2-py3-none-manylinux_2_24_x86_64.whl')
assert hashlib.sha256(wheel.read_bytes()).hexdigest()=='55348a9a4a21bfd99cf8c7b32fe67b4030ae5c2a05738e03c1747f65fa6ec283'
site_dir=Path('/kaggle/temp/ntl35_packages')
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--no-cache-dir',
                 '--target',str(site_dir),str(wheel)],check=True)
sys.path.insert(0,str(site_dir))
import torch, bitsandbytes as bnb
assert bnb.__version__=='0.50.2'
# 团队注释｜先对小张量做四位量化与反量化，尽早暴露不兼容的 GPU 环境。
def check_nf4():
    q,state=bnb.functional.quantize_4bit(torch.linspace(-1,1,256,device='cuda',dtype=torch.float16),
                                        quant_type='nf4',compress_statistics=True)
    assert torch.isfinite(bnb.functional.dequantize_4bit(q,state)).all()
check_nf4()
print('36 | NF4 OK',bnb.__version__,torch.version.cuda,flush=True)

MODE='submission'
COMPACT=False

EXPERT_FIRST=1701
VARIANT=36
assert VARIANT in (32,33,34,35,36)
TOPIC_STRESS=False
SPLIT_SEED=42


# %%
"""Per-passage classification over four frozen encoders. No grouped test inputs."""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import pandas as pd

def standardize(a):
    return (a-a.mean(1,keepdims=True))/(a.std(1,keepdims=True)+1e-6)

import torch, numpy as np, pandas as pd
from torch.nn import functional as F
import gc
import json
import time
from pathlib import Path
from transformers import AutoModel,AutoModelForCausalLM,AutoTokenizer

def locate(root,kind):
    found=[]
    for cfg in root.rglob("config.json"):
        if not (cfg.parent/'model.safetensors').exists():continue
        d=json.loads(cfg.read_text())
        if kind in ['0.5B','1.5B']:
            if d.get('model_type')!='qwen2' or d.get('hidden_size')!={'0.5B':896,'1.5B':1536}[kind]:continue
        else:
            if d.get('model_type')!='roberta' or d.get('hidden_size')!=768:continue
            style='styledistance' in str(cfg).lower().replace('-','').replace('_','')
            if style!=(kind=='styledistance'):continue
        found.append(cfg.parent)
    if len(found)!=1:raise ValueError(f'Expected one {kind} checkpoint. Set paths explicitly. Found {found}')
    return found[0]

@torch.inference_mode()
def encode_shard(model,tok,kind,texts):
    causal=kind in ('0.5B','1.5B')
    seq=tok(list(texts),max_length=512,truncation=True)['input_ids']
    order=np.argsort(list(map(len,seq)))
    depth=model.config.num_hidden_layers
    batch_size=24 if causal else 48
    out=np.empty((len(seq),(10 if causal else 6)*model.config.hidden_size),np.float16)
    for start in range(0,len(seq),batch_size):
        ix=order[start:start+batch_size]
        inputs=tok.pad({'input_ids':[seq[i] for i in ix]},return_tensors='pt').to('cuda')
        mask=inputs.attention_mask.bool()
        def pool(x,m):
            w=m.float().unsqueeze(-1)
            return (x*w).sum(1)/w.sum(1).clamp_min(1)
        if causal:
            hs=model.model(**inputs,use_cache=False,output_hidden_states=True).hidden_states
            feats=[]
            for i in (4,depth//2,depth-4):
                v=F.normalize(hs[i].float(),dim=-1)*32
                avg=pool(v,mask)
                feats.extend([avg,(pool(v.square(),mask)-avg.square()).clamp_min(0).sqrt()])
            valid=mask[:,1:]
            h=hs[-1][:,:-1][valid]
            expected=[]
            for piece in h.split(512):
                prob=model.lm_head(piece).softmax(-1,dtype=torch.float32)
                expected.append(prob.half()@model.lm_head.weight)
            delta=torch.zeros((*valid.shape,model.config.hidden_size),device='cuda')
            delta[valid]=model.lm_head.weight[inputs.input_ids[:,1:][valid]].float()-torch.cat(expected).float()
            context=hs[-1][:,:-1].float()
            feats.extend([pool(delta,valid),pool(delta.square(),valid).sqrt(),
                          pool(delta*context,valid),pool(context,valid)])
        else:
            hs=model(**inputs,output_hidden_states=True).hidden_states
            feats=[]
            for i in (2,(depth+1)//2,depth):
                v=hs[i].float()
                avg=pool(v,mask)
                feats.extend([avg,pool((v-avg[:,None,:]).square(),mask).sqrt()])
        out[ix]=torch.cat(feats,1).half().cpu().numpy()
        if start%2400==0:print(kind,start,len(seq),flush=True)
    assert np.isfinite(out).all()
    return out

def expanded_pool(path,official):
    pool=pd.read_parquet(path,columns=['prompt_id','model','text'])
    lengths=pool.text.str.split().str.len()
    pool=pool[lengths.between(40,250) & ~pool.text.str.contains('\ufffd',regex=False)]
    pool=pool[pool.model.isin(official.model.unique())].drop_duplicates('text')
    pool=pool[~pool.text.isin(set(official.text))]
    a=pool.groupby('model',group_keys=False).sample(n=900,random_state=42)
    return pd.concat([a,pool.drop(index=a.index)],ignore_index=True)

from concurrent.futures import ThreadPoolExecutor
import copy

def encode(path,kind,texts):
    cls=AutoModelForCausalLM if kind.endswith('B') else AutoModel
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    tok.padding_side='right'
    model=cls.from_pretrained(path,local_files_only=True,torch_dtype=torch.float16).eval()
    devices=min(2,torch.cuda.device_count(),len(texts))
    if devices==1:
        return encode_shard(model.cuda(),tok,kind,texts)
    # Copy on CPU before moving either model. Each worker owns its tokenizer and activations.
    models=[model,copy.deepcopy(model)]
    def worker(i):
        with torch.cuda.device(i):
            return encode_shard(models[i].cuda(),copy.deepcopy(tok),kind,texts[i::2])
    with ThreadPoolExecutor(max_workers=2) as exe:
        a,b=exe.map(worker,range(2))
    result=np.empty((len(texts),a.shape[1]),dtype=np.float16)
    result[::2],result[1::2]=a,b
    return result
import re
import hashlib
import numpy as np
import pandas as pd
import torch

TAGS=('0.5B','1.5B','roberta-base','styledistance')

# 团队注释｜移除与官方文本共享连续片段的公开文章，降低记住原文的风险。相似题材仍可能保留。
def disjoint(pool,official):
    def spans(t):
        w=re.findall(r'\w+',t.casefold())
        return (' '.join(w[i:i+12]) for i in range(len(w)-11))
    bank={z for t in official.text for z in spans(t)}
    return np.array([not any(z in bank for z in spans(t)) for t in pool.text])

def find_one(name):
    candidates=list(ROOT.rglob(name))
    if name=='train.csv':
        # Hidden reruns only need the two CSV files. The template is not an input.
        candidates=[p for p in candidates if (p.parent/'test.csv').is_file()]
    if len(candidates)!=1:raise ValueError((name,candidates))
    return candidates[0]

from sklearn.metrics import balanced_accuracy_score
def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

"""Selection for the additional, publicly accessible Kaggle pool. Only training texts enter overlap checks."""
import hashlib,re
import numpy as np
import pandas as pd

def dataset_digest(path):
    h=hashlib.md5()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def choose_open(path,official):
    assert dataset_digest(path)=='fc15c6f32e15c2c5c19cbc8ea0b3dfa0', 'Select Kaggle version 24 of crtproduction/name-that-llm-open-pool'
    flags=['flag_kb_proxy_after_ruling','flag_gemini37_routing_risk','flag_near_train_prompt','flag_train_prompt_regen']
    d=pd.read_parquet(path,columns=['id','text','model','source_dataset','source_license']+flags)
    assert len(d)==478404
    mask=(~d[flags].fillna(True).astype(bool).any(axis=1))&d.model.isin(official.model.unique())&d.text.notna()
    d=d.loc[mask,['id','text','model','source_dataset','source_license']].drop_duplicates('text').copy()
    d=d[~d.text.isin(official.text)]
    # Deterministic stratification. Square-root weighting keeps the largest source from dominating a class.
    u=np.random.default_rng(171).random(len(d))
    counts=d.groupby(['model','source_dataset']).id.transform('count').to_numpy()
    d['key']=-np.log(np.maximum(u,1e-15))*np.sqrt(counts)
    d=d.sort_values(['model','key','id']).reset_index(drop=True)
    def spans(t):
        w=re.findall(r'\w+',t.casefold())
        return (' '.join(w[i:i+12]) for i in range(len(w)-11))
    seen={z for t in official.text for z in spans(t)}
    take=[]
    for name,block in d.groupby('model',sort=True):
        target=7000 if name in ('glm-5.3','glm-5.3-flash','claude-fable-5') else 3200
        ids=[]
        for i,t in zip(block.index,block.text):
            if not 40<=len(t.split())<=250 or '\ufffd' in t:continue
            if any(z in seen for z in spans(t)):continue
            ids.append(i)
            if len(ids)==target:break
        assert len(ids)==target,(name,len(ids))
        take.extend(ids)
    chosen=d.iloc[take].reset_index(drop=True)
    digest=hashlib.sha256('\n'.join(chosen.id.astype(str)).encode()).hexdigest()
    assert digest=='caed9744e5c4f8a25fad977a0d8bb87b8c844c4584e19ec58d6107ecbf677050', 'Different sample or ordering from the reference run'
    print('Expanded bank',len(chosen),'sources',chosen.source_dataset.nunique(),'ordered ID fingerprint',digest,flush=True)
    return chosen

"""Cross-source scoring on auxiliary data only. The official training labels are not targets for this step."""
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
import time

# 团队注释｜按同一清洗顺序合并两份语料，用已有摘要检查数据版本和顺序有没有变化。
def combined_pool(official):
    path=find_one('pool_v1.parquet')
    assert file_hash(path)=='4ae4f9b5ead5af3471e6f1e103e1b3add2af170d924a83d2c74ac7a8646489dc'
    a=expanded_pool(path,official)
    a=a[disjoint(a,official)].reset_index(drop=True)
    source=pd.read_parquet(path,columns=['text','source']).drop_duplicates('text').set_index('text').source
    a['source_dataset']=source.loc[a.text].to_numpy()
    b=choose_open(find_one('ntl_open_pool.parquet'),official)
    d=pd.concat([q[['text','model','source_dataset']] for q in (a,b)],ignore_index=True)
    d=d.drop_duplicates(['text','model']).drop_duplicates('text',keep=False).reset_index(drop=True)
    assert len(a)==38063 and len(d)==96698 and d.source_dataset.notna().all()
    signature=hashlib.sha256('\n'.join(d.source_dataset+' '+d.model+' '+d.text).encode()).hexdigest()
    print('Joint pool',len(d),d.source_dataset.nunique(),signature,flush=True)
    return d,signature
def all_prompt_folds(train):
    order=np.random.default_rng(SPLIT_SEED).permutation(sorted(train.prompt_id.unique()))
    assert len(order)==150
    steps=[]
    for group in np.array_split(order,5):
        test=train.prompt_id.isin(group).to_numpy()
        tr,va=np.flatnonzero(~test),np.flatnonzero(test)
        assert set(train.prompt_id[tr]).isdisjoint(train.prompt_id[va])
        assert train.prompt_id.iloc[tr].nunique()==120
        steps.append((tr,va))
    assert np.array_equal(np.sort(np.concatenate([va for _,va in steps])),np.arange(len(train)))
    return steps

def predictions_by_id(steps,scores,n):
    pred=np.empty((n,18),dtype=float)
    for (_,va),p in zip(steps,scores):
        assert p.shape==(len(va),18) and np.isfinite(p).all()
        pred[va]=p
    return pred

# 团队注释｜单独扩大神经分支的训练覆盖面。语言分支仍使用先前的公开样本集合。
def extra_training_rows(official,d,labels):
    # Enlarge the same union, holding the decontamination rule and model labels fixed.
    path=find_one('ntl_open_pool.parquet')
    assert dataset_digest(path)=='fc15c6f32e15c2c5c19cbc8ea0b3dfa0'
    flags=['flag_kb_proxy_after_ruling','flag_gemini37_routing_risk','flag_near_train_prompt','flag_train_prompt_regen']
    a=pd.read_parquet(path,columns=['text','model','source_dataset','source_license']+flags)
    keep=~a[flags].fillna(True).astype(bool).any(axis=1)
    keep&=a.model.isin(labels)&a.text.notna()&~a.text.isin(d.text)&~a.text.isin(official.text)
    a=a.loc[keep,['text','model','source_dataset','source_license']].drop_duplicates('text').reset_index(drop=True)
    rng=np.random.default_rng(405)
    want=[]
    for name,g in a.groupby('model',sort=True):
        ids=rng.permutation(g.index)
        enough=int(12000-(d.model==name).sum())
        order=[i for i in ids[:enough*2] if 40<=len(a.text.iat[i].split())<=250 and '\ufffd' not in a.text.iat[i]]
        block=a.iloc[order]
        want.append(block.loc[disjoint(block,official)].iloc[:enough])
    new=pd.concat(want,ignore_index=True)
    all_rows=pd.concat([d[['text','model']],new[['text','model']]],ignore_index=True)
    digest=hashlib.sha256('\n'.join(all_rows.model+' '+all_rows.text).encode()).hexdigest()
    assert all_rows.text.is_unique
    print('Broader selection',len(all_rows),digest,time.ctime(),flush=True)
    return all_rows,digest

def topic_folds(train):
    from sklearn.feature_extraction.text import TfidfVectorizer
    docs=train.groupby('prompt_id',sort=True).text.apply(' '.join)
    emb=TfidfVectorizer(stop_words='english',ngram_range=(1,2),sublinear_tf=True,min_df=1,max_df=.6).fit_transform(docs)
    sim=(emb@emb.T).toarray()
    np.fill_diagonal(sim,0.)
    remain=np.ones(len(docs),bool)
    assigned=np.full(len(docs),-1)
    # Gather related questions on the same side of each split without author labels.
    for j in range(5):
        ui=np.flatnonzero(remain)
        center=ui[sim[np.ix_(ui,ui)].max(1).argmax()]
        for _ in range(30):
            assigned[center]=j
            remain[center]=False
            if remain.any():
                profile=sim[assigned==j]
                relevance=profile.max(0)+profile.mean(0)
                center=np.where(remain,relevance,-1).argmax()
    assert (np.bincount(assigned)==30).all()
    v=assigned[docs.index.get_indexer(train.prompt_id)]
    return [(np.flatnonzero(v!=j),np.flatnonzero(v==j)) for j in range(5)]


# %%
from sklearn.feature_extraction.text import HashingVectorizer,ENGLISH_STOP_WORDS
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
import time

def surface(t,masked):
    words=re.findall(r"[^\W\d_]+|\d+|[^\w\s]|\n",t.lower())
    if masked:
        words=[w if not w.isalpha() or w in ENGLISH_STOP_WORDS else '#' for w in words]
    return ' '.join(['<s>',*words,'</s>'])

def std(a):
    return (a-a.mean(1,keepdims=True))/(1e-6+a.std(1,keepdims=True))

def sparse_view(texts,y,n,masked):
    vectorizer=HashingVectorizer(n_features=2**19,lowercase=False,tokenizer=str.split,token_pattern=None,
                                 ngram_range=(2,4) if masked else (1,2),alternate_sign=False,norm=None,dtype=np.float32)
    x=vectorizer.transform(surface(t,masked) for t in texts)
    x.data=np.log1p(x.data)
    # Temper the IDF so that frequent sentence patterns keep some influence.
    counts=np.bincount(x[n:].indices,minlength=x.shape[1])
    idf=np.sqrt(1+np.log((1+len(y))/(1+counts)))
    x.data*=idf[x.indices]
    x=normalize(x,copy=False)
    clf=SGDClassifier(loss='log_loss',alpha=7e-6,class_weight='balanced',max_iter=10,tol=None,
                      random_state=526,average=True,n_jobs=2)
    clf.fit(x[n:],y)
    print('Fitted','skeleton' if masked else 'words',time.ctime(),flush=True)
    return std(clf.decision_function(x[:n])),x[:n]

# 团队注释｜词语与句式分支保留局部写法证据，为神经分支补充短语和格式信息。
def cpu_scores(train,texts,aux,labels,steps):
    n=len(texts)
    docs=texts+list(aux.text)
    y=np.searchsorted(labels,aux.model)
    lex,w=sparse_view(docs,y,n,False)
    syntax,h=sparse_view(docs,y,n,True)
    public=.6*lex+.4*syntax
    rows={k:[] for k in ('lexical','skeleton','public','official','blended')}
    for tr,va in steps:
        ref=np.eye(18)[np.searchsorted(labels,train.model.iloc[tr])]-1/18
        def kernel(indices):
            return (.6*(w[indices]@w[tr].T)+.4*(h[indices]@h[tr].T)).toarray()
        fit=np.linalg.solve(kernel(tr)+.4*np.eye(len(tr)),ref)
        target=std(kernel(va)@fit)
        values=[lex[va],syntax[va],public[va],target,std(.65*std(public[va])+.35*target)]
        for key,value in zip(rows,values):rows[key].append(value)
    return rows


# %%
"""New classifier. Every invocation of adapt starts from a fresh copy of the public model."""
from copy import deepcopy

class TransferHead(nn.Module):
    def __init__(self,dim,deep):
        super().__init__()
        layers=[nn.Dropout(.4),nn.Linear(dim,384,bias=False),nn.LayerNorm(384),nn.GELU(),nn.Dropout(.3)]
        if deep:
            layers += [nn.Linear(384,384,bias=False),nn.LayerNorm(384),nn.GELU(),nn.Dropout(.25)]
        self.stem=nn.Sequential(*layers)
        self.w=nn.Linear(384,18,bias=False)
    def forward(self,x):
        return self.w(self.stem(x))

def adapt_official(public,z,train_idx,train_y,test_idx,seed):
    torch.manual_seed(seed)
    net=deepcopy(public)
    opt=torch.optim.AdamW([dict(params=net.stem.parameters(),lr=.00013),
                           dict(params=net.w.parameters(),lr=.0009)],weight_decay=.1)
    tr=torch.as_tensor(train_idx,device=z.device)
    y=torch.as_tensor(train_y,device=z.device)
    outputs=[]
    for epoch in range(6):
        net.train()
        for j in torch.randperm(len(tr),device=z.device).split(108):
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(z[tr[j]]),y[j],label_smoothing=.04)
            loss.backward()
            opt.step()
        if epoch in (1,3,5):
            net.eval()
            with torch.no_grad():
                preds=torch.cat([net(z[v]) for v in np.array_split(test_idx,(len(test_idx)+511)//512)])
                outputs.append(standardize(preds.cpu().numpy()))
    return standardize(np.mean(outputs,0))

def encode_training_data(docs,n):
    # Keep the 33,536 columns in host memory. Encode the largest model first.
    blocks={'0.5B':(0,8960),'1.5B':(8960,15360),'roberta-base':(24320,4608),'styledistance':(28928,4608)}
    if COMPACT:blocks={'0.5B':(0,8960),'styledistance':(8960,4608)}
    z=torch.empty((len(docs),sum(size for start,size in blocks.values())+3),device='cpu',dtype=torch.float16)
    for tag in ('1.5B','0.5B','roberta-base','styledistance'):
        if tag not in blocks:continue
        start,width=blocks[tag]
        path=locate(ROOT,tag)
        for a in range(0,len(docs),48000):
            arr=encode(path,tag,docs[a:a+48000])
            assert arr.shape==(min(48000,len(docs)-a),width)
            z[a:a+len(arr),start:start+width].copy_(torch.from_numpy(arr))
            del arr
            print('Encoded',tag,min(a+48000,len(docs)),len(docs),time.ctime(),flush=True)
        for v in z[:,start:start+width].chunk(10 if tag.endswith('B') else 6,dim=1):
            x=v.cuda().float()
            sd=x[n:].std(0)
            x.sub_(x[n:].mean(0)).div_(sd.clamp_min(.1*sd.median()+1e-7)).clamp_(-5,5)
            z[:,start:start+x.size(1)]=x.half().cpu()
            start+=x.size(1)
            del x
        assert start==sum(blocks[tag])
        del v
        gc.collect()
        torch.cuda.empty_cache()
    z[:,-3:]=0
    assert torch.isfinite(z[:n]).all()
    return z

class DiverseHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.prototypes=nn.Parameter(torch.randn(18,3,384)*.04)
    def forward(self,h):
        cosine=F.normalize(h,dim=1)@F.normalize(self.prototypes.flatten(0,1),dim=1).T
        return torch.logsumexp(22*cosine.reshape(-1,18,3),dim=-1)

class LengthHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.general=nn.Linear(384,18,bias=False)
        self.by_length=nn.Linear(384,54,bias=False)
    def forward(self,x):
        h,g=x
        extra=(self.by_length(h).reshape(-1,3,18)*g[:,:,None]).sum(1)
        return self.general(h)+extra

class WithLength(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.stem=TransferHead(dim,False).stem
        self.w=LengthHead()
    def forward(self,x):
        return self.w((self.stem(x[:,:-3]),x[:,-3:]))

def fit_specialist(z,y,seed,method):
    torch.manual_seed(seed)
    if method=='length':
        net=WithLength(z.size(1)-3).cuda()
    else:
        net=TransferHead(z.size(1),method=='deep').cuda()
        if method=='multi':net.w=DiverseHead().cuda()
    params=list(net.parameters())
    opt=torch.optim.AdamW(params,lr=.00085,weight_decay=.1)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,9,eta_min=.00012)
    count=torch.bincount(y,minlength=18).float()
    weights=count.mean()/count
    for epoch in range(9):
        for j in torch.randperm(len(y),device=y.device).split(640):
            opt.zero_grad(set_to_none=True)
            x=z[j.cpu()].cuda().float()
            logits=net(x)
            loss=F.cross_entropy(logits,y[j],reduction='none',label_smoothing=.02)
            loss=(loss*weights[y[j]]).sum()/weights[y[j]].sum()
            loss.backward()
            opt.step()
        scheduler.step()
    return net.eval()

# 团队注释｜深层、多分支和长度相关分类器各自拟合，融合时先在这一组内部平均。
def three_heads(z,df,n,docs,d,labels,steps):
    y=torch.as_tensor(np.searchsorted(labels,d.model),device='cuda')
    out={}
    for method in ('deep','multi','length'):
        if method=='length':
            length=torch.tensor([len(t.split()) for t in docs],device=z.device,dtype=torch.float32)
            center=torch.tensor([55.,105.,190.],device=z.device)
            gates=F.softmax(-.5*((length[:,None].clamp_min(1).log()-center.log())/.35)**2,dim=1)
            z[:,-3:]=gates.half()
            x=z
        else:x=z[:,:-3]
        off=x[:n].cuda().float()
        scores=[np.zeros((len(va),18)) for tr,va in steps]
        for seed in (151,152,153):
            public=fit_specialist(x[n:],y,seed,method)
            for i,(tr,va) in enumerate(steps):
                target=np.searchsorted(labels,df.iloc[tr].model)
                scores[i]+=adapt_official(public,off,tr,target,va,seed)/3
            del public
        out[method]=[standardize(v) for v in scores]
        del x,off
        torch.cuda.empty_cache()
        print('Finished',method,time.ctime(),flush=True)
    return out


# %%
def weighted_fit(z,y,weight,seed,deep=False):
    torch.manual_seed(seed)
    model=TransferHead(z.size(1),deep).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00085,weight_decay=.1)
    anneal=torch.optim.lr_scheduler.CosineAnnealingLR(opt,9,eta_min=.00012)
    w=torch.as_tensor(weight,device=y.device,dtype=torch.float32)
    freq=torch.bincount(y,weights=w,minlength=18)
    w=w*freq.mean()/freq[y]
    for epoch in range(9):
        for ids in torch.randperm(len(z),device=y.device).split(640):
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(z[ids.cpu()].cuda().float()),y[ids],reduction='none',label_smoothing=.02)
            loss=(loss*w[ids]).sum()/w[ids].sum()
            loss.backward()
            opt.step()
        anneal.step()
    return model.eval()

# 团队注释｜用有标签的训练题组织批次，使同题不同作者同场出现。测试时不推断题组。
def grouped_adapt(teacher,z,train,labels,tr,va,seed):
    torch.manual_seed(seed)
    net=deepcopy(teacher)
    opt=torch.optim.AdamW([dict(params=net.stem.parameters(),lr=.00013),
                           dict(params=net.w.parameters(),lr=.0009)],weight_decay=.1)
    rows=train.iloc[tr]
    groups=[torch.as_tensor(part.sort_values('model').index.values) for _,part in rows.groupby('prompt_id')]
    groups=nn.utils.rnn.pad_sequence(groups,batch_first=True,padding_value=-1).to(z.device)
    targets=np.full(len(z),-1,dtype=int)
    targets[tr]=np.searchsorted(labels,rows.model)
    assert (targets[va]==-1).all() and int((groups>=0).sum())==len(tr)
    targets=torch.as_tensor(targets,device=z.device)
    saved=[]
    for ep in range(6):
        net.train()
        for j in torch.randperm(len(groups),device=z.device).split(6):
            idx=groups[j].flatten()
            idx=idx[idx>=0]
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(z[idx]),targets[idx],label_smoothing=.04)
            loss.backward()
            opt.step()
        if ep in (1,3,5):
            net.eval()
            with torch.no_grad():
                logits=torch.cat([net(z[part]) for part in np.array_split(va,(len(va)+511)//512)])
                saved.append(standardize(logits.cpu().numpy()))
    return standardize(np.mean(saved,axis=0))

def grouped_scores(z,train,n,d,labels,steps):
    pub=torch.as_tensor(np.searchsorted(labels,d.model),device='cuda')
    x=z[:n].cuda().float()
    preds=[np.zeros((len(va),18)) for tr,va in steps]
    for seed in [151,152,153]:
        teacher=weighted_fit(z[n:],pub,np.ones(len(d)),seed,deep=True)
        for i,(tr,va) in enumerate(steps):
            preds[i]+=grouped_adapt(teacher,x,train,labels,tr,va,seed)/3
        del teacher
        print('Completed seed',seed,time.ctime(),flush=True)
    return {'combined':[standardize(v) for v in preds]}


# %%
from itertools import combinations
def double_holdout(train,folds):
    group=np.full(len(train),-1,dtype=np.int32)
    for k,(_,va) in enumerate(folds):
        group[va]=k
    assert group.min()>=0 and len(folds)==5
    steps=[]
    for a,b in combinations(range(5),2):
        mask=(group==a)|(group==b)
        tr,va=np.flatnonzero(~mask),np.flatnonzero(mask)
        assert train.prompt_id.iloc[tr].nunique()==90
        assert set(train.prompt_id.iloc[tr]).isdisjoint(train.prompt_id.iloc[va])
        steps.append((tr,va))
    return steps

from scipy.optimize import minimize
from scipy.special import log_softmax

from scipy.optimize import minimize
from scipy.special import log_softmax
def fold_blocks(steps,mode):
    if mode!='submission':
        both=steps[5:15]
        offset=sum(len(v) for tr,v in steps[:5])
        inner=np.concatenate([v for _,v in both])
        begin=0
        for tr,va in steps[:5]:
            keep=np.concatenate([np.isin(v,tr)&np.isin(va,v).all() for _,v in both])
            assert np.array_equal(np.sort(inner[keep]),tr)
            yield offset+np.flatnonzero(keep),np.arange(begin,begin+len(va))
            begin+=len(va)
    if mode!='validation':
        m=sum(len(v) for tr,v in steps[:-1])
        yield np.arange(sum(len(v) for tr,v in steps[:5])),np.arange(m,m+len(steps[-1][1]))
# 团队注释｜用折外预测学习不同证据的组合，避免用见过目标题目的分类器给校准样本打分。
def recalibrate(base,y,steps,mode,extras=None,lengths=None):
    # A common slope, a class-specific slope and intercept, plus optional score differences.
    features=[np.ones_like(base),base-1.5]
    if lengths is not None:
        u=np.log(np.clip(lengths[:,None],40,250)/110)
        features.append(u*np.ones_like(base))
    local=np.stack(features,2)
    if extras:
        common=[a-base for a in extras]
        if lengths is not None:
            common.extend([(a-base)*u for a in extras])
        common=np.stack(common,axis=2)
    else:common=np.empty((*base.shape,0))
    sizes=18*len(features)
    def pred(w,ii):
        a,b=w[1:1+sizes].reshape(18,-1),w[1+sizes:]
        out=(2+w[0])*base[ii]+(local[ii]*a).sum(axis=2)
        if len(b):out+=common[ii]@b
        return out
    result=[]
    for jj,kk in fold_blocks(steps,mode):
        target=y[jj]
        def cost(w):
            logp=log_softmax(pred(w,jj),axis=1)
            loss=-logp[np.arange(len(jj)),target].sum()
            e=np.exp(logp)
            e[np.arange(len(jj)),target]-=1
            g=np.r_[(e*base[jj]).sum(),np.einsum('nc,nck->ck',e,local[jj]).ravel(),np.einsum('nc,nck->k',e,common[jj])]
            penalty=np.r_[0.,np.full(sizes,12.),np.full(common.shape[-1],5.)]
            return loss+penalty@(w*w),g+2*penalty*w
        fit=minimize(cost,np.zeros(1+sizes+common.shape[-1]),method='L-BFGS-B',jac=True)
        assert fit.success and np.isfinite(fit.x).all()
        result.append(pred(fit.x,kk))
    return result


def clean_extra(train,labels):
    path=find_one('ntl_open_pool.parquet')
    assert dataset_digest(path)=='fc15c6f32e15c2c5c19cbc8ea0b3dfa0'
    flags=['flag_kb_proxy_after_ruling','flag_gemini37_routing_risk','flag_near_train_prompt','flag_train_prompt_regen']
    a=pd.read_parquet(path,columns=['model','text']+flags)
    ok=(~a[flags].fillna(True).astype(bool).any(axis=1)) & a.model.isin(labels) & a.text.notna() & ~a.text.isin(train.text)
    a=a.loc[ok,['model','text']].copy()
    a=a[a.groupby('text',sort=False).model.transform('nunique')==1].drop_duplicates('text')
    ok=a.text.map(lambda x:40<=len(x.split())<=250 and '\ufffd' not in x)
    a=a[ok].reset_index(drop=True)
    a=a[disjoint(a,train)].reset_index(drop=True)
    print('Clean external',len(a),time.ctime(),flush=True)
    return a



def row_standard(z):
    return (z-z.mean(1,keepdims=True))/(z.std(1,keepdims=True)+1e-6)

# 团队注释｜统计作者使用子词和短序列的偏好，把不同长度的搭配分别作为证据。
def subword_likelihood(a,docs,labels,reverse=True):
    tok=AutoTokenizer.from_pretrained(locate(ROOT,'roberta-base'),local_files_only=True)
    assert len(tok)+3<=65536
    def encode(texts):
        data=[]
        lengths=[]
        for start in range(0,len(texts),1000):
            tokens=tok(list(texts[start:start+1000]),add_special_tokens=False,truncation=False,verbose=False)['input_ids']
            for packet in tokens:
                if reverse:packet.reverse()
                lengths.append(len(packet)+1)
                data.extend([0,0])
                data.extend(t+3 for t in packet)
                data.append(1)
        row=np.asarray(data,dtype=np.uint64)
        ok=np.flatnonzero(row[2:]!=0)+2
        return row,ok,np.cumsum([0]+lengths[:-1])
    def grams(seq,idx,k):
        z=seq[idx]
        for j in range(1,k):
            z=z*65536+seq[idx-j]
        return z
    seq,pos,beg=encode(docs)
    # The lookup keys only restrict memory use. Repeating or splitting queries does not change counts.
    queries=[]
    for order in (1,2,3):
        keys,inv=np.unique(grams(seq,pos,order),return_inverse=True)
        table=np.zeros((len(keys),len(labels)),dtype=np.float32)
        queries.append((keys,inv,table))
    totals=[]
    for i,label in enumerate(labels):
        toks,ix,_=encode(a.loc[a.model==label,'text'])
        totals.append(len(ix))
        for k,(keys,_,table) in enumerate(queries,1):
            train_codes=grams(toks,ix,k)
            train_codes.sort()
            table[:,i]=np.searchsorted(train_codes,keys,'right')-np.searchsorted(train_codes,keys,'left')
        print('Likelihood',i+1,len(labels),time.ctime(),flush=True)
    prior=np.array(totals,dtype=float)/sum(totals)
    values=[]
    for k,(_,inv,table) in enumerate(queries):
        evidence=table[inv].astype(np.float64)
        if k==0:
            expected=prior[None,:]
        else:
            shorter=queries[k-1][2][queries[k-1][1]].astype(np.float64)
            prefix=np.roll(shorter,1,axis=0)
            prefix[beg]=0
            if k==2:prefix[(beg+1)[beg+1<len(prefix)]]=0
            expected=(prefix+45*prior)/(prefix.sum(1,keepdims=True)+45)
        post=(evidence+40*expected)/(evidence.sum(1,keepdims=True)+40)
        ratio=np.clip(np.log(post/expected),-2.,2.)
        values.append(row_standard(np.add.reduceat(ratio,beg,axis=0)))
    word,pair,triple=values
    return dict(word=word,pair=pair,triple=triple,mixed=row_standard(.5*word+.35*pair+.15*triple))
def split_scores(values,steps,mode):
    # Test articles are scored by five outer models as well as the full fit.
    out=list(values)
    if mode!='validation':
        k=len(steps[-1][1])
        assert k>0 and all(len(out[i])==len(steps[i][1])+k for i in range(5))
        out[-1]=.5*out[-1]+.5*np.mean([s[-k:] for s in out[:5]],axis=0)
        out[:5]=[s[:-k] for s in out[:5]]
    return out

def average_held_out(values,steps,n_train):
    # For each validation article, exactly four inner models also excluded its prompt.
    total=np.zeros((n_train,18))
    seen=np.zeros(n_train,dtype=int)
    for (_,va),pred in zip(steps[5:15],values[5:15]):
        total[va]+=pred
        seen[va]+=1
    assert np.all(seen==4)
    out=list(values)
    for i,(_,va) in enumerate(steps[:5]):
        out[i]=.5*values[i]+.5*total[va]/4
    return out

# 团队注释｜四个编码器的特征块先各自归一化，每块占四分之一，避免宽维特征仅因维度多而主导相似度。
def view_kernel(z,n_train):
    # Feature columns match the order in encode_training_data.
    # The four encoders contribute equal weight.
    total=0.
    start=0
    for width in (8960,15360,4608,4608):
        x=np.asarray(z[:,start:start+width],dtype=np.float32)
        x=x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-7)
        total=total+(x@x[:n_train].T)*.25
        start+=width
    return total.astype(np.float64)

# 团队注释｜只在训练行上解带正则化的线性方程。待判行使用它与训练行的相似度，标签只来自训练折。
def ridge_scores(kernel,train,labels,steps,alpha=.35):
    from scipy.linalg import solve
    y=np.searchsorted(labels,train.model)
    out=[]
    for tr,va in steps:
        assert not np.intersect1d(tr,va).size
        gram=kernel[np.ix_(tr,tr)]
        fit=solve(gram+alpha*np.eye(len(tr)),np.eye(18)[y[tr]]-1/18,assume_a='pos')
        out.append(standardize(kernel[np.ix_(va,tr)]@fit))
    return np.concatenate(out)


# %%
import io,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from scipy.special import log_softmax,softmax
READERS=('q14_gfl','q38r4')
def reader_table(train,labels,read):
    all_rows=[]
    for name in READERS:
        data=read('oof__'+name+'__stage1_on_train.npz')
        with np.load(io.BytesIO(data),allow_pickle=False) as r:
            ix=pd.Index(r['ids'])
            assert ix.is_unique and set(ix)==set(train.id)
            assert np.array_equal(r['labels'],labels)
            s=r['lp'][ix.get_indexer(train.id)].astype(np.float64)
            assert s.shape==(len(train),18) and np.isfinite(s).all()
            all_rows.append(s)
    return np.stack(all_rows,axis=1)
def fit_readers(x,target,train_idx,valid_x):
    from scipy.optimize import minimize
    tr=x[train_idx]
    y=target[train_idx]
    j=np.arange(len(y))
    def loss(p):
        weights=p[:x.shape[1]]
        bias=p[x.shape[1]:]
        out=np.einsum('ijk,j->ik',tr,weights)+bias
        lp=log_softmax(out,axis=1)
        grad=np.exp(lp)
        grad[j,y]-=1
        reg=np.r_[np.full(len(weights),4.),np.full(18,12.)]
        penalty=reg*p
        return -lp[j,y].sum()+.5*p@penalty,np.r_[np.einsum('ijk,ik->j',tr,grad),grad.sum(0)]+penalty
    result=minimize(loss,np.zeros(x.shape[1]+18),jac=True,method='L-BFGS-B',options={'ftol':1e-11,'maxiter':600})
    assert result.success
    return np.einsum('ijk,j->ik',valid_x,result.x[:-18])+result.x[-18:]

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from scipy.special import softmax

def original_evidence(tr_x,tr_y,x):
    norm=StandardScaler().fit(tr_x)
    normed=lambda v:norm.transform(v).clip(-7,7)
    lr=LogisticRegression(C=.5,tol=1e-6,max_iter=500).fit(normed(tr_x),tr_y)
    tree=HistGradientBoostingClassifier(max_iter=86,learning_rate=.075,l2_regularization=2.,
            max_leaf_nodes=9,early_stopping=False,random_state=151).fit(tr_x,tr_y)
    ll=.6*np.log(tree.predict_proba(x).clip(min=1e-8))+.4*lr.predict_log_proba(normed(x))
    return (ll[:,1:]-ll[:,0,None]+np.log(16)).clip(-12,12)

def pb_part(table,kind):
    if kind=='flash':return table[:,np.r_[0:24,54:67]]
    if kind=='glm':return table[:,np.r_[24:48,67:80]]
    assert kind=='pair'
    return table

def apply_evidence(mixed,idx,delta,cutoff=.025):
    use=softmax(mixed,axis=1)[:,idx].sum(1)>=cutoff
    result=mixed.copy()
    result[np.ix_(use,idx)]+=.8*delta[use]
    return result,use

def branch_labels(labels,y):
    idx=np.searchsorted(labels,['glm-5.3','glm-5.3-flash'])
    assert list(labels[idx])==['glm-5.3','glm-5.3-flash']
    kind=np.where(y==idx[0],1,np.where(y==idx[1],2,0))
    return idx,kind

def mixture(base,reader,version):
    return (.55*base+.45*reader) if version==24 else .50*base+.50*reader

def fit_reader_part(raw,y,tr,va_raw,version):
    nreaders=2 if version==24 else 1
    return fit_readers(raw[:,:nreaders],y,tr,va_raw[:,:nreaders])

def combine_validation(base,train,labels,steps,raw,pb,version):
    y=np.searchsorted(labels,train.model)
    idx,kind=branch_labels(labels,y)
    chosen=pb_part(pb,'pair' if version==24 else 'flash')
    outputs=[]
    for (tr,va),z in zip(steps[:5],base[:5]):
        assert not set(train.prompt_id.iloc[tr]) & set(train.prompt_id.iloc[va])
        r=fit_reader_part(raw,y,tr,raw[va],version)
        mixed=mixture(z,r,version)
        delta=glm_evidence(chosen[tr],kind[tr],chosen[va])
        pred,use=apply_evidence(mixed,idx,delta)
        outputs.append(pred)
    assert len(outputs)==5
    return outputs

def glm_evidence(tr_x,tr_y,x):
    main=original_evidence(tr_x[:,:115],tr_y,x[:,:115])
    if VARIANT!=33:return main
    assert tr_x.shape[1]==x.shape[1]==399
    tree=HistGradientBoostingClassifier(max_leaf_nodes=7,l2_regularization=1.2,learning_rate=.085,
                                        max_iter=65,early_stopping=False,random_state=174)
    lp=np.log(tree.fit(tr_x[:,115:],tr_y).predict_proba(x[:,115:]).clip(1e-8,1))
    trace=(lp[:,1:]-lp[:,0,None]+np.log(16)).clip(-10,10)
    return (.17*main+.25*trace)/.32


# %%
import numpy as np

# Each position carries realized log probability, entropy, second moment and zero-based rank.
# 团队注释｜同一正文分别交给两套 GLM。逐词概率、排名、熵与两者差异最终汇成 115 个统计量。
def pb115(text,flash,glm):
    assert flash.shape==glm.shape and flash.ndim==2 and flash.shape[1]==4
    n=len(flash)
    assert 0<n<=512
    half=max(n//2,1)
    def avg(x,mask):
        return x[mask].mean() if mask.any() else x.mean()
    def halves(x):
        return [x[:half].mean(),x[half:].mean() if n>half else x.mean()]
    def features(table):
        l,h,m,r=np.asarray(table,dtype=np.float64).T
        var=(m-h*h).clip(min=1e-9)
        z=(l+h)/np.sqrt(var)
        lr=np.log1p(r)
        def fdg(s):
            return (l[s]+h[s]).sum()/np.sqrt(var[s].sum())
        chars=max(1,len(text))
        base=np.array([n,l.mean(),l.std(),*np.quantile(l,[.05,.1,.25,.5,.75,.9]),l.min(),
                       h.mean(),h.std(),fdg(slice(None)),(-l-h).mean(),z.mean(),
                       lr.mean(),(r==0).mean(),(r<5).mean(),(r<20).mean(),(r>=100).mean(),
                       *halves(l),-l.sum()/chars/np.log(2),n/chars])
        hi=h>1.5
        extra=[l[:32].mean(),l[-32:].mean(),fdg(slice(32)),fdg(slice(-32,None)),
               *[avg(v,hi) for v in (l,z,r==0,lr)],avg(l,~hi),avg(z,~hi),*np.quantile(z,[.1,.5,.9])]
        return base,extra,l,h,r,z
    f,ef,lf,hf,rf,zf=features(flash)
    g,eg,lg,hg,rg,zg=features(glm)
    def moments(a):
        mu,sd=a.mean(),a.std()
        return mu,sd,mu*np.sqrt(n)/(sd+1e-6)
    def exclusive(k):
        a,b=(rf<k),(rg<k)
        x,y=(a&~b).mean(),(~a&b).mean()
        return [x,y,(a&b).mean(),x-y] if k==1 else [x,y,x-y]
    a=lf-lg
    b=np.log1p(rf)-np.log1p(rg)
    c=zf-zg
    d=hf-hg
    high=(hf+hg)>3.
    joint=[*moments(a),(a>0).mean(),(a>1).mean(),(a< -1).mean(),
           *np.quantile(a,[.1,.25,.5,.75,.9]),*halves(a),a[:32].mean(),a[-32:].mean(),
           *exclusive(1),*exclusive(5),*moments(b),*moments(c),(c>0).mean(),d.mean(),
           d.std(),(d>0).mean(),avg(a,high),avg(a>0,high),avg(c,high)]
    row=np.concatenate([f,g,(g-f)[[1,6,10,16,15,12]],ef,eg,joint])
    assert row.shape==(115,) and np.isfinite(row).all()
    return row

import hashlib,importlib.util,io,json,os,struct,shutil,subprocess,tempfile
from pathlib import Path

TRAIN_HASHES = {
    'oof__q14_gfl__stage1_on_train.npz':'acc30284be05a32703c9b2e56b2bd97da8ea9c497da9007bff57d6e8329042f9',
    'oof__q38r4__stage1_on_train.npz':'831662fed79145bea88f31f49237dadb5e961e2cb04a5eeaf7b5edd3185fcf29',
    'glm53_prefix_scores.npz':'8ab7991560f4289beec7a927b5e96b05873e5205755f8afdb951fe73bad5d992',
    'glm53flash_prefix_scores.npz':'40cc79d7b6510a3d9f5939993bd1380c9f7de35be82692e60d07bbbc273c383f',
    'flash_features.csv':'992734b085db164c80afcca757155e5060b87bfbf84f023193b2f847a9a9939f',
    'glm53_features.csv':'3e813e7996e37a72d41ec3bfc979986887350f5231324b24d571e956a1fa0b45',
    'paired_token_features.csv':'625f28934c5c5580b51e0305fc481ae5528c69b54e7bfcc1f65db7a42c39e954',
    'spec.json':'b88e6ee11cbb8dd6201f282e61f7468edd908267ff56f17c105dbeeee61f8077'
}

def read_checked(name,sha=None):
    if name in TRAIN_HASHES and not name.endswith('.npz'):
        paths=[p for p in ROOT.rglob(name) if p.parent.name=='pb115_L512_low']
        assert len(paths)==1,(name,paths)
        path=paths[0]
    else:
        path=find_one(name)
    b=path.read_bytes()
    assert hashlib.sha256(b).hexdigest()==(sha or TRAIN_HASHES[name]),name
    return b

def load_depth(t,read):
    spec=json.loads(read('spec.json'))
    assert spec['format']=='ntl-prefixb-115-v1'
    def block(k):
        tab=pd.read_csv(io.BytesIO(read(k+'.csv')),dtype={'id':str}).set_index('id')
        assert tab.index.is_unique and set(tab.index)==set(t.id)
        return tab.loc[t.id.tolist()]
    flash=block('flash_features')
    glm=block('glm53_features')
    extra=block('paired_token_features')
    v=np.column_stack([flash,glm,(glm-flash)[spec['diff_features']],extra[spec['features_61']]]).astype(float)
    assert v.shape==(len(t),115) and np.isfinite(v).all()
    return v

def cues(f,g):
    f,g=f.astype(float),g.astype(float)
    lp,ent,m2,rank=f.T
    l,h,m,r=g.T
    size=len(l)
    sf=(lp+ent)/np.sqrt((m2-ent**2).clip(.08))
    sg=(l+h)/np.sqrt((m-h**2).clip(.08))
    # A token is informative to the extent that the models would choose differently.
    diff=(l-lp).clip(-4,4)
    z=(sg-sf).clip(-4,4)
    change=(np.log1p(rank)-np.log1p(r)).clip(-4,4)
    entropy=h-ent
    levels=(h+ent)/2
    top=np.maximum(r,rank)
    cols=np.stack([diff,z,change,entropy,np.sign(diff),np.tanh(lp+ent),np.tanh(l+h),1.*(rank==0),1.*(r==0)],1)
    groups=[np.arange(size)>=6, (np.arange(size)>size*.5), (levels>.3)&(levels<=1.8), (levels>1.8)&(levels<=4.), levels>4., (rank==0)!=(r==0), (top<=3), (top>3)&(top<50), np.arange(size)<16,np.arange(size)>=size-16]
    v=[]
    for gs in groups:
        w=cols[gs]
        v.append(gs.mean())
        v.extend(w.sum(0)/(len(w)+3))
        v.extend(np.square(w[:,:4]).sum(0)/(len(w)+3))
    for a in [sf,sg,z,diff,change,entropy,lp+ent,l+h]:
        a=np.clip(a,-4,4)
        v.extend(np.quantile(a,[.025,.15,.4,.6,.85,.975]))
        v.extend([a.mean(),a.std(),a.sum()/np.sqrt(size)])
        for lag in [1,2,5]:
            v.extend([(a[:-lag]*a[lag:]).mean(),np.mean(abs(a[:-lag]-a[lag:]))] if len(a)>lag else [0.,0.])
        block=np.convolve(a,np.ones(8)/8,'valid')
        v.extend([block.std(),block.min(),block.max()])
    return v

def token_data(t,read,tag):
    with np.load(io.BytesIO(read(tag+'_prefix_scores.npz')),allow_pickle=False) as z:
        idx=pd.Index(z['ids'])
        assert idx.is_unique and set(idx)==set(t.id)
        score=z['scores'].astype(float)
        pos=z['offsets']
        return [score[pos[j]:pos[j+1]] for j in idx.get_indexer(t.id)]

def features_glm(s,f,g):
    base=pb115(s,f,g)
    return np.r_[base,cues(f,g)] if VARIANT==33 else base

def public_train(train,labels):
    raw=reader_table(train,labels,read_checked)
    if VARIANT!=33:return raw,load_depth(train,read_checked)
    f,g=[token_data(train,read_checked,key) for key in ('glm53flash','glm53')]
    pb=np.stack([features_glm(s,a,b) for s,a,b in zip(train.text,f,g)])
    assert pb.shape==(len(train),399) and np.isfinite(pb).all()
    return raw,pb

def release_cuda():
    gc.collect()
    torch.cuda.empty_cache()

def qwen_backbone(kind):
    hits=[]
    for f in ROOT.rglob('config.json'):
        cfg=json.loads(f.read_text())
        if cfg.get('model_type')!=kind or cfg.get('hidden_size')!=5120 or cfg.get('num_hidden_layers')!={'qwen3':40,'qwen2':48}[kind]:
            continue
        if (f.parent/'model.safetensors.index.json').exists() and 'instruct' not in str(f).lower():
            hits.append(f.parent)
    assert len(hits)==1,(kind,hits)
    return hits[0]

def prepare_27b(work):
    # Only the language backbone. Strip the wrapper names, preserve the packed NF4 numbers.
    from safetensors import safe_open
    from safetensors.torch import save_file
    markers=[f for f in ROOT.rglob('model.safetensors.index.json') if f.stat().st_size==450391
             and hashlib.sha256(f.read_bytes()).hexdigest()=='57f0dbcaf5cdff1b2b29c2d36a66a50c10f3ce22015cb0c59eabd8a1f974b531']
    assert len(markers)==1,'Attach the public 27B NF4 base from takasuh168 v1'
    source=markers[0].parent
    cfg=(source/'config.json').read_bytes()
    assert hashlib.sha256(cfg).hexdigest()=='520fd0d23659ad894485410b373e6eef2a6f40fb1c67d792a03c213d2597a4e8'
    root=json.loads(cfg)
    conf=root['text_config']
    assert conf['num_hidden_layers']==64 and conf['hidden_size']==5120 and conf['model_type']=='qwen3_5_text'
    conf.update(architectures=['Qwen3_5TextModel'],quantization_config=root['quantization_config'],use_cache=False)
    index=json.loads(markers[0].read_text())['weight_map']
    prefix='model.language_model.'
    mapping={k[len(prefix):]:v for k,v in index.items() if k.startswith(prefix)}
    assert 'norm.weight' in mapping and 'embed_tokens.weight' in mapping
    assert {int(k.split('.')[1]) for k in mapping if k.startswith('layers.')}==set(range(64))
    assert shutil.disk_usage(work).free>17*10**9,'Need 17 GB of temporary storage'
    size=0
    for fn,expected in zip(sorted(set(mapping.values())),[3967729249,3973498667,3992447057,3422465670]):
        assert Path(fn).name==fn and (source/fn).stat().st_size==expected
        with safe_open(str(source/fn),framework='pt',device='cpu') as sf:
            block={k:sf.get_tensor(prefix+k) for k,v in mapping.items() if v==fn}
            size+=sum(t.element_size()*t.numel() for t in block.values())
            save_file(block,str(work/fn),metadata={'format':'pt'})
            del block
        gc.collect()
    (work/'model.safetensors.index.json').write_text(json.dumps(dict(metadata={'total_size':size},weight_map=mapping)))
    (work/'config.json').write_text(json.dumps(conf))
    for filename in ['tokenizer.json','tokenizer_config.json']:
        shutil.copyfile(source/filename,work/filename)

def score_readers(texts,labels):
    # These adapters use dense FP16 and bitsandbytes NF4, neither needs the optional TorchAO dispatcher.
    from peft.tuners.lora import torchao as backend
    from unittest.mock import patch
    try:
        backend.is_torchao_available()
    except ImportError as e:
        if 'incompatible version of torchao' not in str(e).lower():
            raise
        print('36 | using dense and bitsandbytes LoRA dispatch only',flush=True)
        with patch.object(backend, 'is_torchao_available', return_value=False):
            return run_qwen_readers(texts,labels)
    return run_qwen_readers(texts,labels)

def run_qwen_readers(texts,labels):
    os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD']='1'
    def get_module(filename,checksum):
        read_checked(filename,checksum)
        spec=importlib.util.spec_from_file_location('external_reader',find_one(filename))
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert np.array_equal(labels,module.LABELS)
        return module
    release_cuda()
    p=get_module('infer_lora5.py','7df61f315eab7544ccf694e6e72128c2b3e2b5171d3410e4bd19fe4ee9db5124')
    cfg=json.loads(read_checked('q38r__args.json','7ec963e495fab70eb17d12c3f000981102d476c9ffb755f435425b99749b3841'))
    f=find_one('q38r__stage1.pt')
    assert f.stat().st_size==436058571 and cfg['keep']==64 and cfg['quant']=='nf4'
    Path('/kaggle/temp').mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir='/kaggle/temp') as folder:
        prepare_27b(Path(folder))
        # The public runner uses this flag only to copy files to local scratch. Already staged here.
        score27=p.run_member('q38r',folder,str(f),dict(cfg,stage=0),texts,bs=2)
    del p
    release_cuda()
    p=get_module('infer_lora.py','c72e91d34d6e6aff589430cfd9237782413f2f179802118c0130537d26cd0d40')
    cfg=json.loads(read_checked('q14_gfls1__args.json','c6bac9e950f8cf5f41bbbfe4a261b1d80410c7d02307a6c08e4da4629aed1088'))
    f=find_one('q14_gfls1__full.pt')
    # q14_gfls1 is the published stage-1 reader. The training config describes both stages.
    assert f.stat().st_size==231997924 and cfg['name']=='q14_gfl' and cfg['s1_epochs']==2 and cfg['s2_epochs']==2
    score14=p.run_member('q14_gfls1',str(qwen_backbone('qwen3')),str(f),cfg,texts,bs=4)
    del p
    release_cuda()
    scores=np.stack([score14,score27],axis=1).astype('float64')
    assert scores.shape==(len(texts),2,18) and np.isfinite(scores).all()
    return scores


# %%
# Offline scoring with the public segmented GLM runner, using Prefix B and at most 512 passage tokens.
SEGMENTS={
    "flash_iq3xxs-seg00-of-06-L0-8.gguf": 14879704352,
    "flash_iq3xxs-seg01-of-06-L8-16.gguf": 22864262976,
    "flash_iq3xxs-seg02-of-06-L16-24.gguf": 21821175680,
    "flash_iq3xxs-seg03-of-06-L24-32.gguf": 21821175680,
    "flash_iq3xxs-seg04-of-06-L32-40.gguf": 21821175680,
    "flash_iq3xxs-seg05-of-06-L40-45.gguf": 14407253632,
    "glm53_iq3xxs-seg00-of-19-L0-6.gguf": 12753355264,
    "glm53_iq3xxs-seg01-of-19-L6-10.gguf": 15651714688,
    "glm53_iq3xxs-seg02-of-19-L10-14.gguf": 14583346912,
    "glm53_iq3xxs-seg03-of-19-L14-18.gguf": 14583346912,
    "glm53_iq3xxs-seg04-of-19-L18-22.gguf": 14583346912,
    "glm53_iq3xxs-seg05-of-19-L22-26.gguf": 14583346912,
    "glm53_iq3xxs-seg06-of-19-L26-30.gguf": 14583346912,
    "glm53_iq3xxs-seg07-of-19-L30-34.gguf": 14583346912,
    "glm53_iq3xxs-seg08-of-19-L34-38.gguf": 14583346912,
    "glm53_iq3xxs-seg09-of-19-L38-42.gguf": 14583346912,
    "glm53_iq3xxs-seg10-of-19-L42-46.gguf": 14583346912,
    "glm53_iq3xxs-seg11-of-19-L46-50.gguf": 14583346912,
    "glm53_iq3xxs-seg12-of-19-L50-54.gguf": 14583346912,
    "glm53_iq3xxs-seg13-of-19-L54-58.gguf": 14583346912,
    "glm53_iq3xxs-seg14-of-19-L58-62.gguf": 14583346912,
    "glm53_iq3xxs-seg15-of-19-L62-66.gguf": 14583346912,
    "glm53_iq3xxs-seg16-of-19-L66-70.gguf": 14583346912,
    "glm53_iq3xxs-seg17-of-19-L70-74.gguf": 14583346912,
    "glm53_iq3xxs-seg18-of-19-L74-78.gguf": 16345433920
}
PREFIX_HEAD='[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>'
PREFIX_TAIL='<|assistant|><think></think>'

def read_packet(path,tag,count):
    rows=[]
    with path.open('rb') as f:
        def integer():
            return struct.unpack('<I',f.read(4))[0]
        assert f.read(4)==tag and integer()==count
        if tag==b'NTLP':assert integer()==4
        for _ in range(count):
            n=integer()
            assert 0<n<1024
            if tag==b'NTLK':
                offset=integer()
                ids=np.frombuffer(f.read(n*4),dtype='<i4')
                assert 0<offset<n==len(ids)
                rows.append((ids,offset))
            else:
                a=np.frombuffer(f.read(n*16),dtype='<f4').reshape(n,4)
                assert np.isfinite(a).all()
                rows.append(a)
        assert not f.read(1)
    return rows

def write_tokens(path,seq):
    with path.open('wb') as f:
        f.write(struct.pack('<4sI',b'NTLK',len(seq)))
        for tokens,offset in seq:
            f.write(struct.pack('<II',len(tokens),offset))
            f.write(np.asarray(tokens,dtype='<i4').tobytes())

def tokenize_prefix(texts,segment,work,run):
    source=work/'rows.bin'
    out=work/'ids.bin'
    def tokenize(lines,prefix):
        with source.open('wb') as f:
            f.write(struct.pack('<4sI',b'NTLT',len(lines)))
            for line in lines:
                b=line.encode()
                f.write(struct.pack('<I',len(b)))
                f.write(b)
        run('tokenize','--model',segment,'--texts',source,'--out',out,'--prefix',prefix,'--max-text-tokens','384' if VARIANT==33 else '512')
        return read_packet(out,b'NTLK',len(lines))
    prompts=[f'Write a single paragraph of about {len(s.split())} words, with no title or headings.' for s in texts]
    body=tokenize(texts,PREFIX_HEAD+PREFIX_TAIL)
    users=tokenize(prompts,PREFIX_HEAD)
    combined=[]
    for (ids,offset),(user,h) in zip(body,users):
        assert np.array_equal(ids[:h],user[:h]) and h<=offset and 0<len(ids)-offset<=512
        combined.append((np.r_[user,ids[h:]],offset+len(user)-h))
    for i in sorted({0,len(texts)-1}):
        ids,p=tokenize([texts[i]],PREFIX_HEAD+prompts[i]+PREFIX_TAIL)[0]
        assert p==combined[i][1] and np.array_equal(ids,combined[i][0]),'prefix alignment'
    return combined

def state_width(path):
    # GGUF metadata keys have a u64 byte count, key, u32 type and value.
    with path.open('rb') as f:header=f.read(16*1024**2)
    assert header[:4]==b'GGUF'
    def uint(key):
        pattern=struct.pack('<Q',len(key))+key.encode()+struct.pack('<I',4)
        i=header.find(pattern)
        return struct.unpack_from('<I',header,i+len(pattern))[0] if i>=0 else None
    n=uint('glm5-next.embedding_length')
    if n:return n*uint('glm5-next.hyper_connection.count')
    width=uint('glm-dsa.embedding_length')
    assert width,'could not read segment width'
    return width

# 团队注释｜按模型分段推进隐藏状态，缓解单次显存压力。磁盘容量和读写吞吐也会影响用时。
def run_segments(seq,paths,work,run):
    scores=[]
    capacity=int(.73*shutil.disk_usage(work).free/(4*state_width(paths[0])))
    left=0
    state=work/'state.bin'
    out=work/'scores.bin'
    tk=work/'rows.tk'
    while left<len(seq):
        right=left
        tokens=0
        while right<len(seq) and tokens+len(seq[right][0])<=capacity:
            tokens+=len(seq[right][0])
            right+=1
        assert right>left,'insufficient temporary disk for a segment'
        group=seq[left:right]
        write_tokens(tk,group)
        for i,path in enumerate(paths):
            print('GLM',path.name,left,right,time.ctime(),flush=True)
            extra=['--state-in',state] if i else []
            run('run','--model',path,'--tokens',tk,'--threads','4','--seq-batch','8',
                '--state-dtype','f32','--split-mid',*extra,'--out',out if i==len(paths)-1 else state)
        group_scores=read_packet(out,b'NTLP',len(group))
        assert all(len(tokens)-offset==len(a) for (tokens,offset),a in zip(group,group_scores))
        scores.extend(group_scores)
        state.unlink(missing_ok=True)
        left=right
    return scores

def score_glm(texts):
    assert texts and torch.cuda.device_count()==2
    release_cuda()
    original=find_one('ntl-segrun')
    assert hashlib.sha256(original.read_bytes()).hexdigest()=='a9e071e1529b46f2c79b11a1c0466a83e897bfd01bd0d3fc28f3a859626f25b0'
    libraries=original.parent/'lib'
    for name,size in [('libcublasLt.so.13',541607888),('libcublas.so.13',54177976),('libcudart.so.13',704288)]:
        assert (libraries/name).stat().st_size==size
    assets={p.name:p for p in ROOT.rglob('*.gguf') if p.name in SEGMENTS}
    assert len(assets)==25 and all(assets[name].stat().st_size==n for name,n in SEGMENTS.items())
    env=dict(os.environ,LD_LIBRARY_PATH=str(libraries)+':'+os.environ.get('LD_LIBRARY_PATH',''))
    Path('/kaggle/temp').mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir='/kaggle/temp') as folder:
        work=Path(folder)
        exe=work/'ntl-segrun'
        shutil.copyfile(original,exe)
        exe.chmod(0o700)
        def run(*args):
            subprocess.run([str(exe),*map(str,args)],env=env,cwd=work,check=True,stdout=subprocess.DEVNULL)
        flash,glm=[[assets[p] for p in sorted(assets) if p.startswith(m)] for m in ('flash_','glm53_')]
        assert len(flash)==6 and len(glm)==19
        pieces=tokenize_prefix(texts,flash[0],work,run)
        both=tokenize_prefix(texts,glm[0],work,run)
        assert all(i==j and np.array_equal(a,b) for (a,i),(b,j) in zip(pieces,both))
        fs,gs=[run_segments(pieces,paths,work,run) for paths in (flash,glm)]
        return np.stack([features_glm(s,f,g) for s,f,g in zip(texts,fs,gs)])


# %%
def neural_readout(raw,ig,inp,targets,steps,seed):
    inp=inp[:,:115]
    # Combine public log-probabilities with GELU interactions for the two GLM labels.
    torch.manual_seed(seed)
    out=np.zeros((len(inp),18))
    for tr,va in steps:
        stats=StandardScaler().fit(inp[tr])
        x=torch.as_tensor(stats.transform(inp).clip(-5,5),dtype=torch.float,device='cuda')
        q=torch.as_tensor((raw-raw.mean(2,keepdims=True))/3,dtype=torch.float,device='cuda')
        net=nn.Sequential(nn.Dropout(.12),nn.Linear(x.size(1)+4,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.30),nn.Linear(64,2)).cuda()
        adj=nn.Sequential(nn.Linear(36,36),nn.GELU(),nn.Dropout(.5),nn.Linear(36,18)).cuda()
        scale=nn.Parameter(torch.ones(2,device='cuda'))
        y0=torch.as_tensor(targets,device='cuda')
        scores=[]
        def predict(j):
            logit=(scale[None,:,None]*q[j]).sum(1)+adj(q[j].flatten(1))
            glm=net(torch.cat([x[j],q[j][:,:,ig].flatten(1)],dim=1))
            logit[:,ig]+=glm
            return logit
        fit=torch.tensor(tr,device='cuda')
        opt=torch.optim.AdamW(list(net.parameters())+list(adj.parameters())+[scale],lr=.005,weight_decay=.08)
        for e in range(23):
            adj.train();net.train()
            for h in torch.randperm(len(tr),device='cuda').split(144):
                j=fit[h]
                loss=F.cross_entropy(predict(j),y0[j])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if e in (11,16,22):
                adj.eval();net.eval()
                with torch.no_grad():scores.append(predict(va).cpu().numpy())
        out[va]=np.mean(scores,0)
    return out

def joint_readout(raw,idx,pb,y,steps):
    # Public scores and GLM likelihoods are inputs. Each training split is fitted independently.
    return np.mean([neural_readout(raw,idx,pb,y,steps,seed) for seed in (11,157,321,407,505)],axis=0)

def residual_oof(train,labels,steps,base,raw,pb,calibrated):
    y=np.searchsorted(labels,train.model)
    idx,_=branch_labels(labels,y)
    learned=joint_readout(raw,idx,pb,y,steps[:5])
    outputs=[]
    for j,(tr,va) in enumerate(steps[:5]):
        simple=mixture(base[j],fit_readers(raw,y,tr,raw[va]),24)
        selected=softmax(simple,axis=1)[:,idx].sum(1)>=.025
        full=mixture(base[j],learned[va],24)+.4*(calibrated[j]-simple)
        outputs.append(np.where(selected[:,None],full,simple))
    return outputs

def residual_new(raw,ext,pb,new,y,idx,selected,base,bonus):
    tr=np.arange(len(y))
    va=len(y)+np.arange(len(new))
    joined=joint_readout(np.concatenate([raw,ext[selected]]),idx,np.vstack([pb,new]),y,[(tr,va)])
    result=mixture(base[selected],joined[va],24)
    result[:,idx]+=.32*bonus
    return result

# 团队注释｜先用 55% 本地融合分数和 45% Qwen 读出分数初判，只有 GLM 两类的概率和达到 2.5% 才做逐词复核。
def score_new(train,labels,test,base,raw,pb,ext):
    y=np.searchsorted(labels,train.model)
    idx,kind=branch_labels(labels,y)
    # Only passage text is sent to the readers. The test labels and prompt IDs are never inputs.
    texts=test.text.tolist()
    assert ext.shape==(len(texts),2,18)
    votes=fit_readers(raw,y,np.arange(len(train)),ext)
    mixed=mixture(base,votes,24)
    use=softmax(mixed,axis=1)[:,idx].sum(1)>=.025
    print('GLM candidates',int(use.sum()),'/',len(use),flush=True)
    delta=np.zeros((len(test),2))
    if use.any():
        new=score_glm([text for text,flag in zip(texts,use) if flag])
        bonus=glm_evidence(pb,kind,new)
        delta[use]=bonus
        mixed[use]=residual_new(raw,ext,pb,new,y,idx,use,base,bonus)
    assert mixed.shape==(len(test),18) and np.isfinite(mixed).all()
    return mixed,(ext,use,delta)

def enhance(train,labels,steps,calibrated,mode,test,reader_scores):
    raw,pb=public_train(train,labels)
    external=None
    scores=[]
    with threadpool_limits(limits=2):
        if mode!='submission':
            simple=combine_validation(calibrated,train,labels,steps,raw,pb,24)
            scores=residual_oof(train,labels,steps,calibrated,raw,pb,simple)
        if mode!='validation':
            result,external=score_new(train,labels,test,calibrated[-1],raw,pb,reader_scores)
            scores.append(result)
    return scores,raw,pb,external

def compact_models(train,labels,official,steps,predict_steps,d,mode):
    d,digest=extra_training_rows(train,d,labels)
    assert len(d)==209787 and digest=='f9ae3a6a21bfd202a21fe6bd7e878a319ad5026a0d58b532188f1e4dab6b5185'
    n=len(official)
    z=encode_training_data(official+list(d.text),n)
    scores=grouped_scores(z[:,:-3],train,n,d,labels,predict_steps)['combined']
    by_step=split_scores(scores,steps,mode)
    idx=np.concatenate([va for tr,va in steps])
    target=np.full(n,-1,dtype=int)
    target[:len(train)]=np.searchsorted(labels,train.model)
    calibrated=[]
    for phase in ('validation','submission'):
        if mode in (phase,'verify'):
            calibrated.extend(recalibrate(np.concatenate(by_step),target[idx],steps,phase))
    return calibrated

import numpy as np
from scipy.special import log_softmax,softmax
from scipy.optimize import minimize

# 团队注释｜保留各分类器的偏好与分差，让校准器看见候选分歧，而非只看最终标签。
def class_evidence(parts,q,length,glm,ig):
    def centered(z):
        return z-z.mean(1,keepdims=True)
    first=(parts['deep']+parts['length']+parts['multi'])/3
    second=parts['combined']
    style=parts['blended']
    text=(parts['word']+parts['pair']+parts['triple'])/3
    local=.425*(first+second)+.15*style
    small=centered(q[:,0])*.50
    large=centered(q[:,1])*.50
    u=np.log(np.clip(length[:,None]/110.,.32,2.4))
    base=[first,second,style,text,small,large]
    h=np.stack(base,2)
    group=np.zeros_like(local)
    group[:,ig]=glm
    # Compensate only where the two GLM models can affect a decision.
    non=np.setdiff1d(np.arange(18),ig)
    competitor=(local+small+large)/3
    other=competitor[:,non].max(1,keepdims=True)
    diff=competitor[:,ig]-other
    centered_pair=glm-glm.mean(1,keepdims=True)
    g=[np.ones_like(glm),glm/4,centered_pair/3,diff,u*np.ones_like(glm)]
    features=base+[v*u for v in base]
    gap=h.max(1,keepdims=True)-h
    features+=[*np.moveaxis(np.tanh(gap),2,0),*np.moveaxis(softmax(h*1.8,axis=1),2,0)]
    common=np.stack(features,2)
    private=np.stack([np.ones_like(local),local-1.5,small-1.,large-1.,u*np.ones_like(local)],2)
    anchor=1.20*local+.57*small+.57*large+.32*group
    return anchor,common,private,np.stack(g,2)

def likelihood_offset(data,ig,target,tr,va):
    anchor,x,personal,addon=data
    p=x.shape[2]
    k=personal.shape[2]
    m=addon.shape[2]
    def score(v,j):
        z=anchor[j]+x[j]@v[:p]+(personal[j]*v[p:p+18*k].reshape(18,k)).sum(2)
        z[:,ig]+=addon[j]@v[-m:]
        return z
    yy=target[tr]
    reg=np.r_[np.full(p,12.),np.full(k*18,42.),np.full(m,9.)]
    def cost(v):
        lp=log_softmax(score(v,tr),axis=1)
        grad=np.exp(lp)
        grad[np.arange(len(tr)),yy]-=1
        a=np.einsum('ij,ijk->k',grad,x[tr])
        b=np.einsum('ij,ijk->jk',grad,personal[tr]).ravel()
        c=np.einsum('ij,ijk->k',grad[:,ig],addon[tr])
        return -lp[np.arange(len(tr)),yy].sum()+.5*(reg*v)@v,np.r_[a,b,c]+reg*v
    fit=minimize(cost,np.zeros(len(reg)),jac=True,method='L-BFGS-B',options={'maxiter':350,'ftol':1e-10})
    assert fit.success
    return score(fit.x,va)

# 团队注释｜仅在 GLM 候选行把校准差值的 60% 加回专项分数。差值以专项修正前的分数为参照。
def adjust_nested(train,labels,steps,mode,calibrated,parts,docs,raw,pb,external,before,enhanced):
    # The validation and submission paths use different inner holdouts.
    y=np.searchsorted(labels,train.model)
    ig,kind=branch_labels(labels,y)
    nt=len(train)
    pieces=steps[:15] if mode!='submission' else steps[:5]
    bonus=[glm_evidence(pb[t],kind[t],pb[v]) for t,v in pieces]
    lengths=np.array([len(t.split()) for t in docs])
    values=[p.copy() for p in enhanced]
    def calibrate(indices,features,reader,estimate,subset,which):
        block=class_evidence(features,reader,lengths[indices],estimate,ig)
        target=np.full(len(docs),-1,dtype=int)
        target[:nt]=y
        for i,(j,v) in enumerate(fold_blocks(steps,which)):
            slot=i if which=='validation' else -1
            if which=='validation':
                tr,va=steps[i]
                assert np.array_equal(np.sort(indices[j]),tr)
                assert np.array_equal(indices[v],va)
                first=mixture(calibrated[i],fit_readers(raw,y,tr,raw[va]),24)
                use=softmax(first,axis=1)[:,ig].sum(1)>=.025
            else:
                assert np.array_equal(np.sort(indices[j]),np.arange(nt))
                use=subset
            assert (target[indices[j]]>=0).all()
            if not use.any():continue
            fit=likelihood_offset(block,ig,target[indices],j,v[use])
            values[slot][use]+=.60*(fit-before[slot][use])
    if mode!='submission':
        idx=np.concatenate([v for _,v in steps[:15]])
        data={k:np.concatenate(average_held_out(u,steps,nt)[:15]) if k not in ('word','pair','triple') else u[idx]
              for k,u in parts.items()}
        calibrate(idx,data,raw[idx],np.concatenate(bonus),None,'validation')
    if mode!='validation':
        ext,selected,delta=external
        if selected.any():
            idx=np.concatenate([v for _,v in steps])
            data={k:np.concatenate(u) if k not in ('word','pair','triple') else u[idx] for k,u in parts.items()}
            calibrate(idx,data,np.concatenate([raw,ext])[idx],np.vstack(bonus+[delta]),selected,'submission')
    return values


# %%
def sibling_net(z,train,n,d,labels,steps,subset,seed):
    cols=np.searchsorted(labels,subset)
    assert np.array_equal(labels[cols],subset)
    keep=np.flatnonzero(d.model.isin(subset))
    yt=np.searchsorted(labels,d.model.iloc[keep])
    y=np.array([np.where(cols==k)[0][0] for k in yt])
    nc=len(subset)
    torch.manual_seed(seed)
    net=TransferHead(z.shape[1],True)
    net.w=nn.Linear(384,nc,bias=False)
    net.cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.00072,weight_decay=.12)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,12,eta_min=.0001)
    target=torch.as_tensor(y,device='cuda')
    vals=torch.as_tensor(keep+n)
    for ep in range(12):
        net.train()
        for j in torch.randperm(len(keep)).split(384):
            opt.zero_grad(set_to_none=True)
            obj=F.cross_entropy(net(z[vals[j]].cuda().float()),target[j.cuda()],label_smoothing=.06)
            obj.backward()
            opt.step()
        schedule.step()
    yfull=np.full(n,-1,dtype=int)
    for i,name in enumerate(subset):yfull[np.flatnonzero(train.model==name)]=i
    x=z[:n].cuda().float()
    output=[]
    for tr,va in steps:
        torch.manual_seed(seed+101)
        tr=tr[yfull[tr]>=0]
        net2=deepcopy(net)
        opt=torch.optim.AdamW(net2.parameters(),lr=.00016,weight_decay=.1)
        idx=torch.as_tensor(tr,device='cuda')
        lab=torch.as_tensor(yfull,device='cuda')
        bag=[]
        for ep in range(5):
            net2.train()
            for k in torch.randperm(len(tr),device='cuda').split(48):
                opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(net2(x[idx[k]]),lab[idx[k]],label_smoothing=.07)
                loss.backward()
                opt.step()
            if ep in (0,2,4):
                net2.eval()
                with torch.no_grad():
                    score=net2(x[va]).cpu().numpy()
                    bag.append(score-score.mean(1,keepdims=True))
        output.append(np.mean(bag,0))
    return output

GEMINI=['gemini-3.6-flash','gemini-3.7-flash','gemini-3.8-flash']
# 团队注释｜只训练三个 Gemini Flash 类之间的相对判别能力，以免其余类别占据大部分监督信号。
def train_specialist(z,train,n,d,labels,steps,seeds=(151,152,153)):
    sums=[np.zeros((len(va),3),dtype=np.float64) for _,va in steps]
    for seed in seeds:
        part=sibling_net(z,train,n,d,labels,steps,GEMINI,seed)
        for i,p in enumerate(part):sums[i]+=p/len(seeds)
    return sums

def adjust_gemini(logit,expert,labels):
    # Keep the total probability of the three Flash classes unchanged.
    from scipy.special import logsumexp,log_softmax
    i=np.searchsorted(labels,GEMINI)
    original=logit[:,i]
    updated=original+.28*(expert-log_softmax(original,axis=1))
    out=logit.copy()
    out[:,i]=updated+logsumexp(original,axis=1,keepdims=True)-logsumexp(updated,axis=1,keepdims=True)
    return out

def train_flash_pair(z,train,n,d,labels,steps):
    names=['gemini-3.7-flash','gemini-3.8-flash']
    predictions=[sibling_net(z,train,n,d,labels,steps,names,r) for r in (820,821,822)]
    return [np.mean(fold,axis=0) for fold in zip(*predictions)]

def refine_flash(logit,expert,labels):
    from scipy.special import logsumexp
    cols=np.searchsorted(labels,['gemini-3.7-flash','gemini-3.8-flash'])
    x=logit[:,cols]
    r=.85*x+.15*expert
    out=logit.copy()
    out[:,cols]=r+logsumexp(x,axis=1,keepdims=True)-logsumexp(r,axis=1,keepdims=True)
    return out

import re
from scipy.special import logsumexp

# 团队注释｜卷积从局部序列提取 GPT 近邻型号的差异，后续修正限制在相应类别内。
class StyleCNN(nn.Module):
    def __init__(self,k,v):
        super().__init__()
        self.tok=nn.Embedding(v,64,padding_idx=0)
        self.convs=nn.ModuleList([nn.Conv1d(64,64,w,padding=w//2) for w in [3,5,9]])
        self.output=nn.Sequential(nn.LayerNorm(384),nn.Dropout(.4),nn.Linear(384,128),nn.GELU(),nn.Dropout(.25),nn.Linear(128,k))
    def forward(self,tok):
        h=self.tok(tok).transpose(1,2)
        features=F.gelu(torch.cat([m(h) for m in self.convs],1))
        mask=(tok>0).unsqueeze(1)
        avg=(mask*features).sum(2)/mask.sum(2).clamp(min=1)
        pool=torch.amax(features.masked_fill(~mask,-20.),dim=2)
        return self.output(torch.cat([avg,pool],1))
def text_features(texts,n_off):
    from collections import Counter
    def words(s):
        return [re.sub('[0-9]+','0',w) for w in re.findall(r"[a-zA-Z]+|[0-9]+|[^\w\s]|\n",s)]
    fn=words
    freq=Counter(w for s in texts[n_off:] for w in fn(s))
    ids={w:i+2 for i,(w,c) in enumerate(freq.most_common(6500))}
    a=np.zeros((len(texts),288),np.int32)
    for j,s in enumerate(texts):
        row=[ids.get(w,1) for w in fn(s)]
        if len(row)>288:row=row[:144]+row[-144:]
        a[j,:len(row)]=row
    return torch.tensor(a,device='cuda'),len(ids)+2
def fit_public_gpt(x,y,k,v,n,seed):
    torch.manual_seed(seed)
    net=StyleCNN(k,v).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.04)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,10,eta_min=.00015)
    for ep in range(10):
        net.train()
        for j in torch.randperm(len(y)-n,device='cuda').split(256):
            j=j+n
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(x[j]),y[j],label_smoothing=.04)
            loss.backward();opt.step()
        schedule.step()
    return net
def tune_gpt(net,x,targets,tr,va):
    net=deepcopy(net)
    tr=torch.tensor(tr,device='cuda')
    tr=tr[targets[tr]>=0]
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.05)
    out=[]
    for ep in range(6):
        net.train()
        for j in tr[torch.randperm(len(tr),device='cuda')].split(64):
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(x[j]),targets[j],label_smoothing=.04)
            loss.backward();opt.step()
        if ep in (1,3,5):
            net.eval()
            with torch.no_grad():out.append(net(x[va]).cpu().numpy())
    return np.mean(out,0)


def gpt_expert(train,official,d,labels,steps):
    names=['gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra']
    cols=np.searchsorted(labels,names)
    assert np.array_equal(labels[cols],names)
    external=d[d.model.isin(names)]
    n=len(official)
    texts=official+external.text.tolist()
    authors=train.model.tolist()+[None]*(n-len(train))+external.model.tolist()
    codes=pd.Categorical(authors,categories=names).codes.astype(int)
    ty=torch.tensor(codes,device='cuda')
    x,v=text_features(texts,n)
    predictions=[np.zeros((len(va),len(names))) for _,va in steps]
    for seed in (445,602):
        net=fit_public_gpt(x,ty,len(cols),v,n,seed)
        torch.manual_seed(seed+4)
        for i,(tr,va) in enumerate(steps):
            predictions[i]+=tune_gpt(net,x,ty,tr,va)/2
        del net
    return predictions,cols

def gpt_adjust(z,expert,cols):
    original=z[:,cols]
    new=.85*original+.15*expert
    out=z.copy()
    out[:,cols]=new+logsumexp(original,axis=1,keepdims=True)-logsumexp(new,axis=1,keepdims=True)
    return out

from sklearn.linear_model import LogisticRegression
# 团队注释｜同题关系只用在公开配对语料的训练阶段。推理时无需为测试文章寻找搭档。
def paired_public(train):
    path=find_one('passages.csv')
    assert file_hash(path)=='7af8d4b2dd1ab011d10cd6a8afaa905f0ad7eb720c7164f9268f874ae3a4d652'
    pool=pd.read_csv(path,dtype=str,keep_default_na=False)
    mask=disjoint(pool,train)
    sel=pool.loc[mask & pool.pair_id.ne('')].copy()
    sel=sel.loc[sel.groupby('pair_id').model.transform('nunique')==2].reset_index(drop=True)
    assert len(sel)==6258 and sel.text.is_unique and sel.groupby('pair_id').size().eq(2).all()
    return sel

def flash_preference(x,a,b,t):
    # Fit a utility difference in the kernel K(u,v) = dot + .75 * dot^2.
    def sim(u,v):
        dot=x[u]@x[v].T
        return dot+.75*dot.square()
    k=sim(a,a)+sim(b,b)-sim(a,b)-sim(b,a)
    k.diagonal().add_(.30)
    beta=torch.linalg.solve(k,torch.ones(len(a),device=x.device))
    return ((sim(t,a)-sim(t,b))@beta).cpu().numpy()

def calibrate_pair(h,train,tr,va):
    subset=train.model.isin(['gemini-3.7-flash','gemini-3.8-flash']).to_numpy()
    j=tr[subset[tr]]
    x=(h/max(h[j].std(),1e-6)).reshape(-1,1)
    m=LogisticRegression(C=.45).fit(x[j],train.model.iloc[j]=='gemini-3.7-flash')
    v=m.decision_function(x[va])/2
    return np.c_[v,-v]

def matched_scores(train,official,steps):
    d=paired_public(train)
    n=len(official)
    table=d.assign(row=np.arange(n,n+len(d))).pivot(index='pair_id',columns='model',values='row')
    a,b=table[['gemini-3.7-flash','gemini-3.8-flash']].to_numpy().T
    z=encode_training_data(official+d.text.tolist(),n)[:,:-3]
    x=F.normalize(z.cuda().float(),dim=1)
    old=torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=True
        h=flash_preference(x,a,b,slice(0,n))
    finally:
        torch.backends.cuda.matmul.allow_tf32=old
    assert np.isfinite(h).all()
    return [calibrate_pair(h,train,tr,va) for tr,va in steps]

def paired_adjust(z,p,labels):
    cols=np.searchsorted(labels,['gemini-3.7-flash','gemini-3.8-flash'])
    src=z[:,cols]
    new=.70*src+.30*p
    out=z.copy()
    out[:,cols]=new+logsumexp(src,axis=1,keepdims=True)-logsumexp(new,axis=1,keepdims=True)
    return out

import pandas as pd
from scipy.special import logsumexp
import torch, time, numpy as np
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
import hashlib

# 团队注释｜对同一段上文保留真实下一个词元，并从冻结模型的分布抽取八个替代项。
@torch.no_grad()
def token_choices(path,docs,seed,limit=192):
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.float16,local_files_only=True).eval().cuda()
    seq=tok(docs,max_length=limit+1,truncation=True)['input_ids']
    # The random stream for an article is independent of the test batch and its row order.
    draws=np.empty((len(docs),limit,8),np.float32)
    for i,doc in enumerate(docs):
        key=int.from_bytes(hashlib.sha256(doc.encode('utf-8')).digest()[:8],'little')
        draws[i]=np.random.default_rng([seed,key]).random((limit,8),dtype=np.float32)
    draw=torch.from_numpy(draws).cuda()
    torch.manual_seed(seed)
    vocab,dim=model.lm_head.weight.shape
    P=torch.linalg.qr(torch.randn(dim,64,device='cuda')).Q
    word=F.normalize(model.lm_head.weight.float()@P,dim=1)*8.
    ids=torch.zeros(len(seq),limit,9,dtype=torch.int,device='cuda')
    probs=torch.zeros(len(seq),limit,9,dtype=torch.half,device='cuda')
    ctx=torch.zeros(len(seq),limit,64,dtype=torch.half,device='cuda')
    for j,b in enumerate(np.array_split(np.argsort(list(map(len,seq))),int(np.ceil(len(seq)/32)))):
        data=tok.pad({'input_ids':[seq[i] for i in b]},return_tensors='pt').to('cuda')
        keep=data.attention_mask[:,1:].bool()
        row,col=keep.nonzero(as_tuple=True)
        doc=torch.as_tensor(b,device='cuda')[row]
        h=model.model(**data,use_cache=False).last_hidden_state[:,:-1][keep]
        true=data.input_ids[:,1:][keep]
        ctx[doc,col]=F.normalize(h.float()@P,dim=1).mul(8.).half()
        start=0
        for hidden,actual in zip(h.split(320),true.split(320)):
            dist=model.lm_head(hidden).float().softmax(1)
            ix=slice(start,start+len(actual))
            cdf=dist.cumsum(1)
            u=draw[doc[ix],col[ix]]*cdf[:,-1:]
            alt=torch.searchsorted(cdf,u.contiguous(),right=True).clamp_max(vocab-1)
            ids[doc[ix],col[ix]]=torch.cat([actual[:,None],alt],1).int()
            probs[doc[ix],col[ix]]=1./9.
            start+=len(actual)
        if j%95==0:print('frozen',j*32,len(docs),time.ctime(),flush=True)
    assert torch.isfinite(ctx).all() and torch.isfinite(probs).all()
    print('tokens',ids.shape,time.ctime())
    return (ids,probs,ctx),word

# 团队注释｜为三个 Flash 作者分别学习用词偏好，比较真实选择与该上下文中其他可能的选择。
class TokenTilt(nn.Module):
    def __init__(self,word,k):
        super().__init__()
        self.w=nn.Embedding.from_pretrained(word,freeze=True)
        self.bias=nn.Embedding(len(word),k)
        nn.init.zeros_(self.bias.weight)
        self.word_map=nn.Linear(64,32)
        self.query=nn.Sequential(nn.Dropout(.15),nn.Linear(64,80),nn.GELU(),nn.Dropout(.15),nn.Linear(80,k*32))
        self.k=k
    def forward(self,ids,p,h):
        # Nine-way conditional noise contrast. The eight noise tokens are independent Qwen draws.
        w=self.word_map(self.w(ids))
        u=self.query(h.float()).reshape(*h.shape[:2],self.k,32)
        r=(w@u.transpose(-1,-2))*.12+self.bias(ids)*1.5
        t=2*torch.tanh(r*.5)
        p=p.float()
        p=p/p.sum(2,keepdim=True).clamp_min(1e-6)
        normalizer=(p.unsqueeze(-1)*t.float().expm1()).sum(2).log1p()
        mask=p.sum(2)>0
        ell=(t[:,:,0]-normalizer)*mask.unsqueeze(-1)
        n=mask.sum(1,keepdim=True).clamp_min(1)
        raw=ell.sum(1)
        return raw/(n/100).sqrt(),raw/n
def train_tilt(data,word,y,tr,k,seed):
    torch.manual_seed(seed)
    model=TokenTilt(word,k).cuda()
    opt=torch.optim.AdamW([dict(params=model.bias.parameters(),lr=.013),
        dict(params=list(model.query.parameters())+list(model.word_map.parameters()),lr=.0013)],weight_decay=.08)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,6,eta_min=.00008)
    for ep in range(6):
        for j in tr[torch.randperm(len(tr),device='cuda')].split(80):
            opt.zero_grad(set_to_none=True)
            _,means=model(*(x[j] for x in data))
            loss=-means.gather(1,y[j,None]).mean()*38
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        schedule.step()
        assert torch.isfinite(loss)
        print('fit',ep,round(loss.item(),4),time.ctime())
    return model.eval()
@torch.no_grad()
def read_tilt(data,model,n):
    return torch.cat([model(*(x[j] for x in data))[0] for j in torch.arange(n,device='cuda').split(96)]).cpu().numpy()
def fit_utility(scores,target,tr,va):
    from sklearn.linear_model import LogisticRegression
    j=tr[target[tr]>=0]
    xx=scores-scores.mean(1,keepdims=True)
    xx=(xx-xx[j].mean(0))/xx[j].std(0).clip(1e-5)
    mod=LogisticRegression(C=.35,max_iter=350).fit(xx[j],target[j])
    return mod.predict_log_proba(xx[va])

def flash_evidence(train,official,external,labels,seed):
    subset=['gemini-3.6-flash','gemini-3.7-flash','gemini-3.8-flash']
    cols=np.searchsorted(labels,subset)
    assert np.array_equal(labels[cols],subset)
    public=external.loc[external.model.isin(subset)].groupby('model',sort=True,group_keys=False).sample(n=3600,random_state=844)
    # Score new documents independently of the reference panel.
    docs=train.text.tolist()+public.text.tolist()
    target=pd.Categorical(train.model.tolist()+public.model.tolist(),categories=subset).codes.astype(int)
    root=locate(ROOT,'0.5B')
    data,word=token_choices(root,docs,seed)
    torch.cuda.empty_cache()
    tr=torch.arange(len(train),len(docs),device='cuda')
    net=train_tilt(data,word,torch.tensor(target,device='cuda'),tr,3,seed+1)
    score=read_tilt(data,net,len(train))
    del data,word
    if len(official)>len(train):
        extra,_=token_choices(root,official[len(train):],seed)
        score=np.concatenate([score,read_tilt(extra,net,len(official)-len(train))])
    assert np.isfinite(score).all()
    return score,target[:len(train)],cols

def flash_calibrated(score,target,steps):
    return [fit_utility(score,target,tr,va) for tr,va in steps]

# 团队注释｜先在三类分数上融合，再平移使 logsumexp 不变。其余 15 类分数和三类总概率保持不变。
def replace_flash(z,expert,cols):
    original=z[:,cols]
    new=.78*original+.22*expert
    out=z.copy()
    out[:,cols]=new+logsumexp(original,axis=1,keepdims=True)-logsumexp(new,axis=1,keepdims=True)
    return out

# 团队注释｜平均三个固定种子的选词结果，减小替代词随机抽样造成的波动。
def contrast_scores(train,official,d,labels,steps):
    votes=[]
    previous=torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=True
        for seed in (812,1925,4951):
            print('36 | Flash seed',seed,flush=True)
            score,target,cols=flash_evidence(train,official,d,labels,seed)
            votes.append(flash_calibrated(score,target,steps))
            release_cuda()
    finally:
        torch.backends.cuda.matmul.allow_tf32=previous
    return [np.mean(q,axis=0) for q in zip(*votes)],cols


# %%
# 团队注释｜从这里读主流程。训练、验证、写出测试结果由 mode 分开，提交时复核 ID、类别与行数。
def run_final(mode):
    assert not COMPACT
    assert mode in ['validation','verify','submission'] and torch.cuda.is_available()
    path=find_one('train.csv')
    train=pd.read_csv(path,dtype=str,keep_default_na=False)
    labels=np.unique(train.model)
    assert len(labels)==18 and train.id.is_unique
    d,sig=combined_pool(train)
    assert sig=='c34dfcb1285ab573e9722d5c1d2e92bd1faf4dd6b9a053d34aa6ac387dde0f92'
    if TOPIC_STRESS:assert mode=='validation'
    steps=topic_folds(train) if TOPIC_STRESS else all_prompt_folds(train)
    if mode!='submission':
        steps+=double_holdout(train,steps)
    official=list(train.text)
    if mode!='validation':
        test=pd.read_csv(path.parent/'test.csv',dtype=str,keep_default_na=False)
        assert test.id.is_unique
        steps.append((np.arange(len(train)),len(train)+np.arange(len(test))))
        official+=list(test.text)
    reader_scores=None
    if mode!='validation':
        assert torch.cuda.device_count()==2
        public_train(train,labels)
        print('36 | checked public training features. Running Qwen readers',flush=True)
        with threadpool_limits(limits=2):
            reader_scores=score_readers(test.text.tolist(),labels)
        release_cuda()
        print('36 | readers finished',reader_scores.shape,flush=True)
    n=len(official)
    predict_steps=list(steps)
    if mode!='validation':
        for i,(tr,va) in enumerate(steps[:5]):
            predict_steps[i]=(tr,np.r_[va,steps[-1][1]])
    if COMPACT:
        calibrated=compact_models(train,labels,official,steps,predict_steps,d,mode)
    else:
        with threadpool_limits(limits=2):
            surface_pred=split_scores(cpu_scores(train,official,d,labels,predict_steps)['blended'],steps,mode)
        gc.collect()
        d,digest=extra_training_rows(train,d,labels)
        assert len(d)==209787 and digest=='f9ae3a6a21bfd202a21fe6bd7e878a319ad5026a0d58b532188f1e4dab6b5185'
        docs=official+list(d.text)
        z=encode_training_data(docs,n)
        grouped=split_scores(grouped_scores(z[:,:-3],train,n,d,labels,predict_steps)['combined'],steps,mode)
        scores=three_heads(z,train,n,docs,d,labels,predict_steps)
        three=[(a+b+c)/3 for a,b,c in zip(scores['deep'],scores['multi'],scores['length'])]
        three=split_scores(three,steps,mode)
        fused=[.85*((a+b)/2)+.15*c for a,b,c in zip(three,grouped,surface_pred)]
        with threadpool_limits(limits=2):
            kernel=view_kernel(z[:n,:-3].cpu().numpy(),len(train))
            ridge=ridge_scores(kernel,train,labels,steps)
        gem_steps=steps[:5] if mode!='submission' else []
        if mode!='validation':gem_steps=gem_steps+[steps[-1]]
        experts=train_specialist(z[:,:-3],train,n,d,labels,gem_steps,range(EXPERT_FIRST,EXPERT_FIRST+3))
        if VARIANT>=31:pair_experts=train_flash_pair(z[:,:-3],train,n,d,labels,gem_steps)
        del kernel,z
        a=clean_extra(train,labels)
        assert len(a)==446085
        likelihood=subword_likelihood(a,official,labels,True)
        rows=np.concatenate([va for _,va in steps])
        target=np.full(n,-1,dtype=int)
        target[:len(train)]=np.searchsorted(labels,train.model)
        neural=[(x+y)/2 for x,y in zip(three,grouped)]
        language=[likelihood[k][rows] for k in ('word','pair','triple')]+[ridge]
        lengths=np.array([len(t.split()) for t in official])[rows]
        calibrated=[]
        if mode!='submission':
            fold_fused=average_held_out(fused,steps,len(train))
            fold_neural=average_held_out(neural,steps,len(train))
            calibrated.extend(recalibrate(np.concatenate(fold_fused),target[rows],steps,'validation',
                                          [np.concatenate(fold_neural)]+language,lengths))
        if mode!='validation':
            calibrated.extend(recalibrate(np.concatenate(fused),target[rows],steps,'submission',
                                          [np.concatenate(neural)]+language,lengths))
        if VARIANT>=35:
            pieces={k:split_scores(scores[k],steps,mode) for k in ('deep','multi','length')}
            pieces.update(combined=grouped,blended=surface_pred)
            pieces.update({k:likelihood[k] for k in ('word','pair','triple')})
        del docs,a,likelihood
    if VARIANT>=32:gpt,cols=gpt_expert(train,official,d,labels,gem_steps)
    if VARIANT==36:
        token_votes,token_cols=contrast_scores(train,official,d,labels,gem_steps)
    del d
    release_cuda()
    if VARIANT>=34:
        matched=matched_scores(train,official,gem_steps)
        release_cuda()
    enhanced,raw,pb,external=enhance(train,labels,steps,calibrated,mode,test if mode!='validation' else None,reader_scores)
    before=enhanced
    assert len(before)==len(experts)
    v30=[adjust_gemini(a,b,labels) for a,b in zip(before,experts)]
    enhanced=[refine_flash(a,b,labels) for a,b in zip(v30,pair_experts)] if VARIANT>=31 else v30
    if VARIANT>=32:enhanced=[gpt_adjust(a,b,cols) for a,b in zip(enhanced,gpt)]
    if VARIANT>=34:enhanced=[paired_adjust(a,b,labels) for a,b in zip(enhanced,matched)]
    if VARIANT>=35:
        with threadpool_limits(limits=2):
            enhanced=adjust_nested(train,labels,steps,mode,calibrated,pieces,official,raw,pb,external,before,enhanced)
    if VARIANT==36:
        assert len(enhanced)==len(token_votes)
        enhanced=[replace_flash(a,b,token_cols) for a,b in zip(enhanced,token_votes)]
        print('36 | Flash applied, calibration 0.60, word choice 0.22',flush=True)
    if mode!='submission':
        report={}
        outputs=train[['id','prompt_id','model']].copy()
        for key,series in [('base',calibrated),('before_gemini',before),('v30',v30),('enhanced',enhanced)]:
            s=predictions_by_id(steps[:5],series[:5],len(train))
            pred=labels[s.argmax(1)]
            outputs[key]=pred
            if key=='enhanced':
                np.savez_compressed(DEST/'oof_logits.npz',ids=train.id.to_numpy(str),labels=labels.astype(str),scores=s)
            report[key]=dict(correct=int((pred==train.model).sum()),balanced_accuracy=balanced_accuracy_score(train.model,pred))
        (DEST/'validation.json').write_text(json.dumps(report,indent=2))
        outputs.to_parquet(DEST/'oof.parquet',index=False)
        print(report,flush=True)
    if mode!='validation':
        answer=enhanced[-1]
        assert answer.shape==(len(test),18) and np.isfinite(answer).all()
        output=pd.DataFrame({'id':test.id,'model':labels[answer.argmax(1)]})
        dest=DEST/'submission.parquet'
        output.to_parquet(dest,index=False)
        check=pd.read_parquet(dest)
        assert list(check.columns)==['id','model'] and np.array_equal(test.id,check.id)
        assert np.array_equal(output.model,check.model) and check.model.isin(labels).all()
        print('submission.parquet',check.shape)
run_final(MODE)
