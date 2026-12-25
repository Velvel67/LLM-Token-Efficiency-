"""Python 3.12. Run python -m pip install -r requirements.txt then python benchmark.py.
Downloads ~97 MB of public weights. Writes trials.csv and summary.csv.
Local CPU inference, no paid API. Counts include EOS, exclude decoder start.
"""
from pathlib import Path
import csv, hashlib, random, time, urllib.request, statistics
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

base = "https://huggingface.co/Xenova/flan-t5-small/resolve/main/"
def asset(name, digest):
    p = Path("model") / Path(name).name
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        urllib.request.urlretrieve(base + name, p)
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected model version: {name}")
    return str(p)

options = ort.SessionOptions()
options.intra_op_num_threads = options.inter_op_num_threads = 1
def session(name, digest):
    return ort.InferenceSession(asset("onnx/"+name+"_model_quantized.onnx",digest),
                                options, providers=["CPUExecutionProvider"])

tok = Tokenizer.from_file(asset("tokenizer.json","d7af4599a1914d04aaf44839418757f40ccca4c78033edeba369484978378335"))
enc = session("encoder","968ce399b8dcdfd4c36833db51e9f78f327f7272ee9e2777fc2b3c8693208e90")
dec = session("decoder","7f090cbd1281a9c896a070b424ceb18df45da6e78d16895a14c72387708db216")

# Each row has one true and one false proposition, in that order.
pairs = [
("Does a stack follow last in, first out?", "Does a queue follow last in, first out?"),
("Is a byte eight bits?", "Is a byte four bits?"),
("Is Python a programming language?", "Is HTML a database engine?"),
("Can a binary tree node have two children?", "Can a binary tree node have three children?"),
("Is 7 a prime number?", "Is 9 a prime number?"),
("Is 12 divisible by 3?", "Is 14 divisible by 3?"),
("Is 8 times 7 equal to 56?", "Is 8 times 7 equal to 54?"),
("Is 0 an even number?", "Is 1 an even number?"),
("Is Ottawa the capital of Canada?", "Is Toronto the capital of Canada?"),
("Is Tokyo in Japan?", "Is Berlin in France?"),
("Is a whale a mammal?", "Is a shark a mammal?"),
("Does Earth orbit the Sun?", "Does the Sun orbit Earth?")]
templates = {
"Verbose": "I would like you to read the following question carefully and decide whether the correct answer is yes or no. Please respond with only the word yes or the word no, without any further explanation. {}",
"Concise": "Answer only yes or no. {}",
"Structured": "Question: {}\nAnswer (yes/no only):"}
def run(prompt):
    start = time.perf_counter()
    x = np.array([tok.encode(prompt).ids], dtype=np.int64)
    mask = np.ones_like(x)
    h = enc.run(None, {"input_ids":x,"attention_mask":mask})[0]
    ids = [0]
    for _ in range(8):
        scores = dec.run(["logits"], {"input_ids":np.array([ids],dtype=np.int64),
            "encoder_hidden_states":h,"encoder_attention_mask":mask})[0]
        ids.append(int(scores[0,-1].argmax()))
        if ids[-1] == 1:
            break
    answer = tok.decode(ids[1:])
    return answer, x.size, len(ids)-1, (time.perf_counter()-start)*1000

def save(name, rows):
    with open(name+".csv","w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

for template in templates.values():
    run(template.format("Is ice solid?"))
rng = random.Random(42)
rows = []
for repeat in range(3):
    jobs = [(2*i+j+1,q,expected,k) for i,pair in enumerate(pairs)
            for j,(q,expected) in enumerate(zip(pair,["yes","no"])) for k in templates]
    rng.shuffle(jobs)
    for number,q,expected,k in jobs:
        prompt = templates[k].format(q)
        raw,a,b,ms = run(prompt)
        answer = raw.lower().strip().rstrip(".!?")
        rows.append(dict(repeat=repeat+1,id=number,style=k,prompt=prompt,expected=expected,
                         raw=raw,answer=answer,correct=int(answer==expected),
                         input_tokens=a,output_tokens=b,total_tokens=a+b,latency_ms=ms))
save("trials",rows)
summary = []
for k in templates:
    group = [r for r in rows if r["style"]==k]
    first = [r for r in group if r["repeat"]==1]
    assert len(set((r['id'],r['raw']) for r in group))==24
    total = sum(r['total_tokens'] for r in first)
    if k=="Verbose":
        baseline=total
    stats=dict(style=k,questions=len(first),correct=sum(r['correct'] for r in first),
               yes=sum(r['answer']=='yes' for r in first),no=sum(r['answer']=='no' for r in first),
               inputs=sum(r['input_tokens'] for r in first),outputs=sum(r['output_tokens'] for r in first),
               total=total,saved_pct=round(100*(1-total/baseline),2),
               median_ms=round(statistics.median(r['latency_ms'] for r in group),2))
    summary.append(stats)
    print(stats)
save("summary",summary)
