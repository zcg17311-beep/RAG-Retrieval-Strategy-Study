"""CMRC paired retrieval study. No LLM calls."""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

OUT = Path("results")
SEED = 20261212

def load():
    docs = json.loads(Path("data/dev.json").read_text(encoding="utf-8"))
    rows = [(i,q) for i,d in enumerate(docs) for q in d["qas"]]
    return docs, rows

def grams(text):
    parts = re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+",text.lower())
    return [g for p in parts for g in ([p] if p.isascii() or len(p)==1 else
                                      [p[i:i+2] for i in range(len(p)-1)])]

def bm25(texts, questions):
    counts = [Counter(grams(t)) for t in texts]
    lengths = np.array([sum(c.values()) for c in counts])
    norm = 1.5*(0.25+0.75*lengths/lengths.mean())
    index = defaultdict(list)
    for i, counts_i in enumerate(counts):
        for term, tf in counts_i.items():
            index[term].append((i,tf*2.5/(tf+norm[i])))
    scores = np.zeros((len(questions),len(texts)))
    for j, query in enumerate(questions):
        for term in sorted(set(grams(query))):
            postings = index[term]
            idf = np.log((len(texts)+1)/(len(postings)+0.5))
            for i, weight in postings:
                scores[j,i] += idf*weight
    return scores

def dense(texts, questions):
    # In this workspace the optional global audio and accelerate stacks conflict.
    # Only apply the compatibility workaround when the isolated local hub is present.
    if Path(".localpkg/huggingface_hub").is_dir():
        import sys
        sys.path.insert(0,str(Path(".localpkg").resolve()))
        import transformers.utils.import_utils as optional
        optional._accelerate_available = optional._librosa_available = False
    import torch
    from transformers import BertModel, BertTokenizerFast
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device, torch.cuda.get_device_name() if device=="cuda" else "")
    tokenizer = BertTokenizerFast.from_pretrained("model")
    model = BertModel.from_pretrained("model").to(device).eval()

    @torch.inference_mode()
    def encode(items):
        chunks = []
        for start in range(0,len(items),32):
            batch = tokenizer(items[start:start+32],padding=True,return_tensors="pt")
            assert batch.input_ids.shape[1] <= 512
            cls = model(**batch.to(device)).last_hidden_state[:,0]
            chunks.append(torch.nn.functional.normalize(cls).cpu().numpy())
        return np.vstack(chunks)

    windows, offsets = [], []
    for t in texts:
        offsets.append(len(windows))
        for start in range(0,len(t),320):
            windows.append(t[start:start+400])
            if start+400>=len(t):
                break
    vectors = encode(windows)
    queries = encode(["为这个句子生成表示以用于检索相关文章："+q for q in questions])
    return np.maximum.reduceat(queries@vectors.T,offsets,axis=1)

def ranks(scores):
    return np.argsort(np.argsort(-scores,axis=1,kind="stable"),axis=1)+1

def run():
    OUT.mkdir(exist_ok=True)
    docs, rows = load()
    rng = random.Random(SEED)
    sample = [rng.choice(docs[i]["qas"])["query_id"]
              for i in rng.sample(range(len(docs)),200)]
    (OUT/"sample.json").write_text(json.dumps(sample,indent=2))
    texts = [d["context_text"] for d in docs]
    questions = [q["query_text"] for _,q in rows]
    gold = np.array([i for i,_ in rows])
    a,b = ranks(bm25(texts,questions)),ranks(dense(texts,questions))
    methods = {"bm25":a,"bge":b,"rrf":ranks(1/(60+a)+1/(60+b))}
    output = {q["query_id"]:{"gold":i} for i,q in rows}
    assert len(output)==len(rows)
    for name,r in methods.items():
        pos = r[np.arange(len(rows)),gold]
        print(name,[(k,int((pos<=k).sum())) for k in (1,3,5,10)],np.mean(1/pos))
        for j,record in enumerate(output.values()):
            record[name] = {"rank":int(pos[j]),"top":np.argsort(r[j])[:10].tolist()}
    (OUT/"ranking.json").write_text(json.dumps(output))

if __name__=="__main__":
    run()
