"""Common native SSE workload, no Runtime writes. Output JSONL to stdout."""
import concurrent.futures as cf
import hashlib, json, sys, threading, time, urllib.request
from pathlib import Path

def req(port,path,data=None,timeout=150):
    assert 1024 < port < 65536 and port != 8094
    body=None if data is None else json.dumps(data).encode()
    return urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:%d/%s'%(port,path),
        data=body,headers={'Content-Type':'application/json'}),timeout=timeout)

def post(port,path,data=None):
    with req(port,path,data) as f:
        return json.load(f)

def sha(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def emit(**kw):
    print(json.dumps(kw,sort_keys=True,ensure_ascii=True),flush=True)

def user(s):
    return dict(role='user',content=s)

def chat(port,case,messages,limit,rep,slot=0,bg=False,cache=True,signal=None,endpoint='v1/chat/completions'):
    args=dict(messages=messages,chat_template_kwargs={'enable_thinking':False},id_slot=slot,
        temperature=0,seed=42,max_tokens=limit,cache_prompt=cache,cognitive_maintenance=bg,
        stream=True,stream_options={'include_usage':True})
    if endpoint=='completion':
        args.pop('messages')
        args.update(prompt=messages,n_predict=limit,ignore_eos=True,return_tokens=True)
    content=''; first=None; timings={}; usage={}; finish=None; done=False; ids=[]
    t0=time.monotonic_ns()
    if signal: signal.set()
    with req(port,endpoint,args) as f:
        for line in f:
            if not line.startswith(b'data:'): continue
            chunk=line[5:].strip()
            if chunk==b'[DONE]':
                done=True
                break
            j=json.loads(chunk)
            if 'error' in j: raise RuntimeError(j['error'])
            if j.get('timings'): timings=j['timings']
            if j.get('usage'): usage=j['usage']
            choices=j.get('choices') or [{}]
            delta=choices[0].get('delta',{}).get('content') or j.get('content','')
            if delta:
                if first is None: first=time.monotonic_ns()
                content+=delta
            if j.get('tokens'): ids.extend(j['tokens'])
            finish=choices[0].get('finish_reason') or j.get('stop_type') or finish
            if j.get('stop'): done=True
    end=time.monotonic_ns()
    if not (first and done and timings and finish):
        raise RuntimeError((case,'incomplete SSE',bool(first),done,finish,timings))
    row=dict(case=case,rep=rep,slot=slot,bg=bg,limit=limit,request=sha(args),start_ns=t0,first_ns=first,
        ttft_ms=(first-t0)/1e6,total_ms=(end-t0)/1e6,end_ns=end,content=content,digest=sha(content),
        finish=finish,usage=usage,timings=timings,ids=ids)
    emit(**row)
    return row

def notes(n,k):
    return ('Maintenance ledger %d.\n'%k+''.join(
        'Item %d: retain the original report and link the correction to its source.\n'%i
        for i in range(n))+'Summarize the shared instruction in one sentence.')

def run(port,mode='core',reps=3):
    fixed=Path('/home/j/Andrew/Andrew-runtime/benchmarks/fixed-conversation-v1.json')
    prompts=[i['prompt'] for i in json.loads(fixed.read_text())['cases']]
    props=post(port,'props')
    emit(case='metadata',binary=props['build_info'],config=props['inference_state_configuration'],
         template=sha(props['chat_template']),corpus=sha(prompts),protocol=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if mode=='core':
        for i in range(reps):
            hist=[user(prompts[0])]
            first=chat(port,'short',hist,48,i,cache=False)
            hist.extend([dict(role='assistant',content=first['content']),user(prompts[1])])
            chat(port,'followup',hist,48,i)
            for q,p in enumerate(prompts[2:]):
                chat(port,'fixed'+str(q),[user(p)],32,i,cache=False)
            base=[user(notes(64,i))]
            chat(port,'prefill',base,32,i,cache=False)
            chat(port,'warm',base,32,i)
            interrupt(port,i)
    elif mode=='interrupt':
        for i in range(reps): interrupt(port,i)
    elif mode=='large':
        chat(port,'large',[user(notes(1800,1))],48,0,cache=False)
        chat(port,'long-decode','List the prime numbers in order, one per line.\n',512,0,cache=False,endpoint='completion')
    elif mode=='tune':
        for i in range(reps):
            chat(port,'tune', [user(notes(96,i))],80,i,cache=False)
    else: raise ValueError(mode)

def interrupt(port,i):
    # Fixed offsets, separate slots. Both streams must finish.
    event=threading.Event()
    with cf.ThreadPoolExecutor(2) as pool:
        fut=pool.submit(chat,port,'compaction',[user(notes(224,i))],32,i,1,True,False,event)
        assert event.wait(3)
        time.sleep((.25,.65,1.05)[i%3])
        fg=chat(port,'interrupt',[user('Reply with just the result of 17 plus 25.')],12,i,cache=False)
        bg=fut.result()
        emit(case='overlap',rep=i,lag_ms=(fg['start_ns']-bg['start_ns'])/1e6,
             arrived_before_bg_first=fg['start_ns']<bg['first_ns'],fg_finished_first=fg['end_ns']<bg['end_ns'])

if __name__=='__main__':
    run(int(sys.argv[1]),*sys.argv[2:3],**({'reps':int(sys.argv[3])} if len(sys.argv)>3 else {}))
