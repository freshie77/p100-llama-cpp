"""Supplement to the frozen common workload. Never log actual prompt or reply text."""
import json, sys, time, struct, urllib.error
from pathlib import Path
import common, qualification

def replay(port, run):
    before=json.loads((run/'before.json').read_text())
    saved=json.loads((run/'snapshots.json').read_text())
    for key,item in saved.items():
        slot=int(key)
        path=Path(before['config']['slot_save_path'])/item['filename']
        with path.open('rb') as f:
            f.seek(12)
            magic,ver,nbytes,count,reserved=struct.unpack('<IIQII',f.read(24))
            assert magic==0x31504743 and ver==1 and not reserved
            marker,fmt,n=struct.unpack('<iII',f.read(12))
            assert marker==-1 and fmt==1 and n==item['n_saved'] and n<=65536
            ids=struct.unpack('<%di'%n,f.read(4*n))
            media=struct.unpack('<I',f.read(4))[0]
        if media or n<16 or min(ids)<0 or n>65400:
            common.emit(case='replay-skipped',slot=slot,n=n,media=media)
            continue
        # Native tokens stay in process memory and on loopback. Discard all generated content.
        req=dict(prompt=ids,n_predict=32,temperature=0,seed=42,ignore_eos=True,
                 id_slot=slot,cache_prompt=False,return_tokens=True,stream=True)
        start=time.monotonic_ns()
        first=None
        text=''
        timings=None
        with common.req(port,'completion',req) as stream:
            for line in stream:
                if not line.startswith(b'data:') or line.startswith(b'data: [DONE]'): continue
                data=json.loads(line[5:])
                if data.get('content'):
                    first=first or time.monotonic_ns()
                    text+=data['content']
                if data.get('stop'): timings=data.get('timings')
        end=time.monotonic_ns()
        assert timings and first and timings['prompt_n']==n
        common.emit(case='native-replay',slot=slot,n=n,request=common.sha(ids),digest=common.sha(text),
                    ttft_ms=(first-start)/1e6,total_ms=(end-start)/1e6,timings=timings)

def append(port):
    # Independent text-only prefix and append. No archive or active broker.
    source=common.notes(80,2026)
    ids=common.post(port,'tokenize',{'content':source})['tokens']
    seed=dict(prompt=ids,n_predict=0,id_slot=1,temperature=0,cache_prompt=False,cognitive_maintenance=True)
    r=common.post(port,'completion',seed)
    common.emit(case='append-seed',timings=r['timings'])
    tail=common.post(port,'tokenize',{'content':'\nAnswer with exactly one word. Which document must be retained?'})['tokens']
    cfg=dict(id_slot=1,n_predict=16,temperature=0,seed=42,return_tokens=True)
    a=common.post(port,'completion',dict(cfg,prompt=tail,cognitive_maintenance=True,cognitive_append=True,
                                           cognitive_expected_cached_tokens=len(ids)))
    b=common.post(port,'completion',dict(cfg,prompt=ids+tail,cache_prompt=False))
    common.emit(case='exact-append',cached=a['timings'],uncached=b['timings'],same_text=a['content']==b['content'],
                same_ids=a.get('tokens')==b.get('tokens'),prefix=len(ids),tail=len(tail))
    assert a['timings']['cache_n']==len(ids) and a['content']==b['content']

if __name__=='__main__':
    port,mode,n=int(sys.argv[1]),sys.argv[2],int(sys.argv[3])
    assert 1024<port<65536 and port!=8094
    if mode=='state':
        qualification.run(port,common,near_capacity=n>1)
    elif mode=='extended':
        replay(port,Path(sys.argv[4]))
        append(port)
    elif mode in ('capacity','decode'):
        if mode=='capacity':
            prefix=common.post(port,'tokenize',{'content':common.notes(4000,991)})['tokens'][:64000]
            suffix=common.post(port,'tokenize',{'content':'\nGive one short sentence about preserving source records.\n'})['tokens']
            assert len(prefix)==64000 and len(prefix+suffix)<65000
            row=common.chat(port,'near-capacity',prefix+suffix,32,0,cache=False,endpoint='completion')
            assert row['timings']['prompt_n']==len(prefix+suffix)
        for rep in range(n):
            row=common.chat(port,'long-decode','List the prime numbers in order, one per line.\n',
                            512,rep,cache=False,endpoint='completion')
            assert row['timings']['predicted_n']==512
    else: raise ValueError(mode)
