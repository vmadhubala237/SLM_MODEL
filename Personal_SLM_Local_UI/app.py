"""Local-only FastAPI backend for the user's custom Personal SLM.
Model architecture and grounded QA pipeline are adapted from SLM.ipynb.
"""
from __future__ import annotations
import json, math, re, unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
EXPORT = ROOT / "personal_slm_export"
TOKENIZER_DIR = EXPORT / "tokenizer"
RESUME_PATH = EXPORT / "resume_used_for_training.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOKEN_RE = re.compile(r"\s*\w+|\s*[^\w\s]")
UNKNOWN_MSG = "I don't know this information."
SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>", "<ctx>", "<sep>", "<q>", "<a>"]

# ---------------- Tokenizer from SLM.ipynb ----------------
def normalize_text(s):
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", s)
    return re.sub(r"\s+", " ", s).strip()
def normalize_question(q): return normalize_text(q).lower()
def basic_tokenize(text): return TOKEN_RE.findall(text)
def humanize(key):
    key = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(key))
    key = re.sub(r"[_\-\.]+", " ", key)
    return normalize_text(key).lower()
def to_text(node):
    if node is None: return ""
    if isinstance(node, (str, int, float, bool)): return normalize_text(node)
    if isinstance(node, list):
        parts = [to_text(x) for x in node]; parts = [p for p in parts if p]
        if all(isinstance(x, (str, int, float, bool)) for x in node): return ", ".join(parts)
        return " | ".join(parts)
    if isinstance(node, dict):
        parts=[]
        for k,v in node.items():
            t=to_text(v)
            if t: parts.append(f"{humanize(k)}: {t}")
        return "; ".join(parts)
    return normalize_text(node)

class ScratchTokenizer:
    def __init__(self, vocab):
        self.id_to_token=list(vocab); self.token_to_id={t:i for i,t in enumerate(self.id_to_token)}
    @classmethod
    def load(cls, folder):
        with open(folder/"vocab.json", encoding="utf-8") as f: return cls(json.load(f))
    def encode(self, text): return [self.token_to_id.get(t, self.unk_id) for t in basic_tokenize(text)]
    def decode(self, ids): return "".join(self.id_to_token[i] for i in ids if i >= len(SPECIALS)).strip()
    def __getattr__(self, name):
        ids={"pad_id":"<pad>","unk_id":"<unk>","bos_id":"<bos>","eos_id":"<eos>","ctx_id":"<ctx>","sep_id":"<sep>","q_id":"<q>","a_id":"<a>"}
        if name in ids: return self.token_to_id[ids[name]]
        raise AttributeError(name)

tok = ScratchTokenizer.load(TOKENIZER_DIR)

# ---------------- Exact Transformer architecture from SLM.ipynb ----------------
@dataclass
class SLMConfig:
    vocab_size: int
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 512
    max_len: int = 256
    dropout: float = 0.1

class MultiHeadSelfAttention(nn.Module):
    def __init__(self,cfg):
        super().__init__(); assert cfg.d_model % cfg.n_heads == 0
        self.n_heads=cfg.n_heads; self.head_dim=cfg.d_model//cfg.n_heads
        self.qkv=nn.Linear(cfg.d_model,3*cfg.d_model); self.proj=nn.Linear(cfg.d_model,cfg.d_model)
        self.attn_drop=nn.Dropout(cfg.dropout); self.resid_drop=nn.Dropout(cfg.dropout)
        causal=torch.tril(torch.ones(cfg.max_len,cfg.max_len)).view(1,1,cfg.max_len,cfg.max_len)
        self.register_buffer("causal_mask",causal,persistent=False)
    def forward(self,x):
        B,T,C=x.shape; q,k,v=self.qkv(x).split(C,dim=2)
        q=q.view(B,T,self.n_heads,self.head_dim).transpose(1,2)
        k=k.view(B,T,self.n_heads,self.head_dim).transpose(1,2)
        v=v.view(B,T,self.n_heads,self.head_dim).transpose(1,2)
        scores=(q@k.transpose(-2,-1))/math.sqrt(self.head_dim)
        scores=scores.masked_fill(self.causal_mask[:,:,:T,:T]==0,float("-inf"))
        weights=self.attn_drop(F.softmax(scores,dim=-1))
        out=(weights@v).transpose(1,2).contiguous().view(B,T,C)
        return self.resid_drop(self.proj(out))
class FeedForward(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.fc1=nn.Linear(cfg.d_model,cfg.d_ff); self.fc2=nn.Linear(cfg.d_ff,cfg.d_model); self.drop=nn.Dropout(cfg.dropout)
    def forward(self,x): return self.drop(self.fc2(F.gelu(self.fc1(x))))
class TransformerBlock(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.ln1=nn.LayerNorm(cfg.d_model); self.attn=MultiHeadSelfAttention(cfg); self.ln2=nn.LayerNorm(cfg.d_model); self.ffn=FeedForward(cfg)
    def forward(self,x): return (lambda y:y+self.ffn(self.ln2(y)))(x+self.attn(self.ln1(x)))
class SLM(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.cfg=cfg
        self.tok_emb=nn.Embedding(cfg.vocab_size,cfg.d_model); self.pos_emb=nn.Embedding(cfg.max_len,cfg.d_model); self.drop=nn.Dropout(cfg.dropout)
        self.blocks=nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f=nn.LayerNorm(cfg.d_model); self.head=nn.Linear(cfg.d_model,cfg.vocab_size,bias=False)
    def forward(self,idx):
        B,T=idx.shape
        if T>self.cfg.max_len: raise ValueError("Input exceeds model context length")
        pos=torch.arange(T,device=idx.device); x=self.drop(self.tok_emb(idx)+self.pos_emb(pos))
        for block in self.blocks: x=block(x)
        return self.head(self.ln_f(x))

with open(EXPORT/"model_config.json",encoding="utf-8") as f: cfg=SLMConfig(**json.load(f))
model=SLM(cfg).to(DEVICE)
state=torch.load(EXPORT/"model_weights.pt",map_location=DEVICE,weights_only=True)
model.load_state_dict(state); model.eval()

# ---------------- JSON-grounded retrieval pipeline from SLM.ipynb ----------------
with open(RESUME_PATH,encoding="utf-8-sig") as f: resume_data=json.load(f)
def make_record(path,text):
    key_path=tuple(p for p in path if isinstance(p,str))
    return {"path":path,"key_path":key_path,"pattern":".".join("*" if isinstance(p,int) else p for p in path),
            "label":" ".join(humanize(k) for k in key_path[-2:]),"short_label":humanize(key_path[-1]),"text":text,"depth":len(path)}
def build_records(node,path=()):
    recs=[]
    if isinstance(node,dict):
        for k,v in node.items(): recs += build_records(v,path+(str(k),))
    elif isinstance(node,list):
        for i,v in enumerate(node): recs += build_records(v,path+(i,))
    if path and isinstance(path[-1],str):
        text=to_text(node)
        if text: recs.append(make_record(path,text))
    return recs
records=build_records(resume_data); groups={}
for r in records: groups.setdefault(r["pattern"],[]).append(r)
def group_answer(g): return "; ".join(dict.fromkeys(r["text"] for r in g))
def group_line(g,max_tokens=None):
    line=f"{g[0]['label']}: {group_answer(g)}"
    return "".join(basic_tokenize(line)[:max_tokens]).strip() if max_tokens else line
STOPWORDS=set("a an the is are am was were be been i me my mine you your yours we our of in on at to for from by with and or what which who whom whose where when why how do does did have has had can could would should will please tell give show list about any some there their this that these those it its as if so than then also kindly s t ve ll d m complete completed finish finished done current currently technical".split())
THESAURUS={"college":["institution","university","school","education"],"university":["institution","college","school","education"],"school":["institution","college","education"],"institute":["institution","college"],"institution":["college","university","school","education"],"study":["education","institution","degree"],"qualification":["degree","education"],"degree":["qualification","education"],"graduation":["education","degree","year"],"skill":["technology","tool","expertise"],"technology":["skill","tool"],"tool":["skill","technology"],"company":["organization","employer"],"employer":["company","organization"],"organization":["company","employer"],"work":["experience","job","employer"],"job":["role","position","title","designation"],"role":["job","position","title"],"position":["job","role","title"],"title":["designation","role"],"intern":["internship"],"internship":["intern"],"phone":["mobile","contact","number"],"mobile":["phone","contact","number"],"contact":["phone","email","mobile"],"email":["mail","contact"],"city":["location","address"],"live":["location","address"],"location":["address","city"],"place":["location","address"],"certificate":["certification","course"],"certification":["certificate","course"],"course":["certification","certificate"],"goal":["objective","career"],"objective":["goal","career"],"aim":["objective","goal"],"hobby":["interest"],"interest":["hobby"]}
def stem(w):
    if w.endswith("ies") and len(w)>4:return w[:-3]+"y"
    for suf in ("ing","ed","al"):
        if w.endswith(suf) and len(w)-len(suf)>=4:return w[:-len(suf)]
    if w.endswith("s") and not w.endswith("ss") and len(w)>3:return w[:-1]
    return w
def words_of(t): return re.findall(r"[a-z0-9]+",t.lower())
def analyse_question(q): return [stem(w) for w in words_of(normalize_question(q)) if w not in STOPWORDS]
def term_options(o):
    opts={o:1.0}
    for syn in THESAURUS.get(o,[]): opts.setdefault(stem(syn),0.7)
    return opts
GROUP_INDEX={}
for pattern,g in groups.items():
    keys=set()
    for k in g[0]["key_path"]:
        for w in words_of(humanize(k)):
            if w not in STOPWORDS: keys.add(stem(w))
    GROUP_INDEX[pattern]={"tokens":keys,"depth":g[0]["depth"],"group":g}
_df=Counter(t for info in GROUP_INDEX.values() for t in info["tokens"])
IDF={t:math.log((len(GROUP_INDEX)+1)/(c+1))+1.0 for t,c in _df.items()}
def rank_groups(originals):
    scored=[]
    for pattern,info in GROUP_INDEX.items():
        total=0.0
        for o in originals:
            hits=[w*IDF[t] for t,w in term_options(o).items() if t in info["tokens"]]
            if hits: total+=max(hits)
        if total>0: scored.append((total-0.01*info["depth"],pattern))
    scored.sort(reverse=True); return scored
def coverage(originals,tokens):
    if not originals:return 0.0
    return sum(bool(set(term_options(o))&tokens) for o in originals)/len(originals)
def build_prompt_ids(context_lines,question,max_prompt=170):
    q_ids=tok.encode(normalize_question(question))[:30]; budget=max_prompt-(4+len(q_ids)); kept=[]; used=0
    for line in context_lines:
        li=tok.encode(line); need=len(li)+(1 if kept else 0)
        if used+need<=budget: kept.append(li); used+=need
        elif not kept: kept.append(li[:max(budget,1)]); used=budget
    ids=[tok.bos_id,tok.ctx_id]
    for i,li in enumerate(kept):
        if i>0: ids.append(tok.sep_id)
        ids+=li
    return ids+[tok.q_id]+q_ids+[tok.a_id]
SPECIAL_IDS=set(range(len(SPECIALS)))
def grounded_allowed_ids(prompt,allow_idk):
    pieces=[tok.id_to_token[i] for i in set(prompt) if i not in SPECIAL_IDS]
    if allow_idk: pieces += [tok.id_to_token[i] for i in tok.encode(UNKNOWN_MSG)]
    allowed={tok.eos_id}
    for piece in pieces:
        bare=piece.lstrip()
        for variant in (piece,bare," "+bare):
            if variant in tok.token_to_id: allowed.add(tok.token_to_id[variant])
    return allowed
@torch.inference_mode()
def slm_answer_raw(context_lines,question,max_new=70,allow_idk=False):
    prompt=build_prompt_ids(context_lines,question); budget=min(max_new,model.cfg.max_len-len(prompt)-1)
    if budget<=0:return ""
    allowed=grounded_allowed_ids(prompt,allow_idk); ids=list(prompt); gen=[]
    for _ in range(budget):
        logits=model(torch.tensor([ids],device=DEVICE))[0,-1].float()
        mask=torch.full_like(logits,float("-inf")); mask[list(allowed)]=0.0; logits=logits+mask
        n=4
        if len(gen)>=n-1:
            prefix=gen[-(n-1):]
            for i in range(len(gen)-n+1):
                if gen[i:i+n-1]==prefix: logits[gen[i+n-1]]=float("-inf")
        if torch.isinf(logits).all(): break
        nxt=int(torch.argmax(logits).item())
        if nxt==tok.eos_id:break
        gen.append(nxt); ids.append(nxt)
    return tok.decode(gen)
def ask(question):
    originals=analyse_question(question); ranked=rank_groups(originals)
    result={"question":question,"answer":UNKNOWN_MSG,"source":None,"slm_output":None,"verified":None}
    if ranked:
        pattern=ranked[0][1]; info=GROUP_INDEX[pattern]
        if coverage(originals,info["tokens"])>0.5:
            result["source"]=pattern; extractive=group_answer(info["group"])
            contexts=[group_line(GROUP_INDEX[p]["group"],72 if i==0 else 28) for i,(_,p) in enumerate(ranked[:3])]
            prompt_len=len(build_prompt_ids(contexts,question))
            if len(basic_tokenize(extractive))+1>model.cfg.max_len-prompt_len:
                result["answer"]=extractive; result["verified"]="retrieval only (answer is longer than the model's window)"
            else:
                generated=slm_answer_raw(contexts,question,allow_idk=False); result["slm_output"]=generated
                if normalize_text(generated)==normalize_text(extractive):
                    result["answer"]=generated; result["verified"]="yes — SLM output matches the resume text"
                else:
                    result["answer"]=extractive; result["verified"]="exact resume text returned because SLM output differed"
    return result

app=FastAPI(title="Personal SLM Assistant", docs_url=None, redoc_url=None)
app.mount("/static",StaticFiles(directory=ROOT/"static"),name="static")
class ChatRequest(BaseModel): question:str
@app.get("/",response_class=HTMLResponse)
def home(): return (ROOT/"static"/"index.html").read_text(encoding="utf-8")
@app.post("/api/chat")
def chat(body:ChatRequest):
    q=body.question.strip()
    if not q:return {"answer":"Please enter a question.","source":None,"verified":None}
    try:return ask(q)
    except Exception as e:return {"answer":f"Something went wrong: {e}","source":None,"verified":None}
@app.get("/api/status")
def status(): return {"status":"ready","device":str(DEVICE),"model":"Custom Transformer SLM","vocabulary":tok.token_to_id.__len__(),"fields":len(GROUP_INDEX)}
