"""Shared state checks and synthetic prefix, near-capacity and long-decode workloads."""
import sys
import common, qualification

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
        append(port)
    elif mode=='append':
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
