"""Recompute descriptive statistics from the committed, text-free results."""
import csv, json, math, statistics as st, collections
from pathlib import Path
out=Path(__file__).resolve().parent/'measurements'
def read(p):
    return json.loads(p.read_text())
def rows(p):
    return [json.loads(line) for line in p.read_text().splitlines()]
def stats(seq):
    a=sorted(seq)
    if not a:return {}
    return {'n':len(a),'min':round(min(a),3),'median':round(st.median(a),3),
            'p95':round(a[math.ceil(.95*len(a))-1],3),'max':round(max(a),3)}
def dump(name,data):
    (out/name).write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')

samples=collections.defaultdict(list)
compared=collections.defaultdict(dict)
resources={}
clocks=read(out/'manifest.json')['clock_ticks']
for f in sorted(out.glob('*/*/results.jsonl')):
    session=f.parents[1].name
    label=f.parent.name[3:]
    data=rows(f)
    if 'mismatch' in data[0]:
        assert not sum(row['mismatch'] for row in data)
        measured=[row for row in data if row['rep']>=0]
        kernel={k:stats(r[k] for r in measured) for k in ('baseline_ms','head_ms')}
        kernel['total_logits']=sum(r['logits'] for r in measured)
        kernel['faster_pairs']=sum(r['head_ms']<r['baseline_ms'] for r in measured)
        dump('kernel.json',kernel)
        continue
    gpu=list(csv.reader((f.parent/'gpu.csv').open()))[1:]
    gpu=[[float(a.strip()) for a in row[1:]] for row in gpu if len(row)==8 and 'N/A' not in str(row)]
    host=[list(map(int,s.split())) for s in (f.parent/'host.tsv').read_text().splitlines()]
    assert gpu and len(host)>1
    start=read(f.parent/'launch.json')['load_seconds']
    # CPU time is process ticks divided by measured wall time, expressed in cores.
    h=[r for r in host if (r[0]-host[0][0])/1e9>start]
    active=gpu[math.ceil(start/.2):]
    resources[session+'/'+f.parent.name]=dict(peak_vram_MiB=max(row[2] for row in gpu),
        peak_rss_MiB=round(max(row[2] for row in host)/2**20,2),
        cores=round((h[-1][1]-h[0][1])/clocks*1e9/(h[-1][0]-h[0][0]),3) if len(h)>1 else None,
        sm_util_pct=stats(row[0] for row in active),mem_util_pct=stats(row[1] for row in active),
        watts=stats(row[5] for row in active),clock_MHz=stats(row[3] for row in active),
        max_temp_C=max(row[6] for row in gpu),load_seconds=round(start,3))
    for row in data:
        if 'ttft_ms' not in row:continue
        case=row['case']+('-'+str(row['slot']) if row['case']=='native-replay' else '')
        if label in ('prod-core','final-core') and session.startswith('pair'):
            group='matched/'+label+'/'+case
        else:group=session+'/'+label+'/'+case
        samples[group].append(row)
        if session.startswith('pair') and label in ('prod-core','final-core'):
            compared[session+'/'+case+'/'+str(row['rep'])][label]=(row['request'],row['digest'],row['finish'])
report={}
for key,rs in samples.items():
    d={k:stats(r[k] for r in rs) for k in ('ttft_ms','total_ms')}
    for k in ('predicted_per_second','prompt_per_second','prompt_n','cache_n','prompt_ms','predicted_n',
              'prompt_sampler_ms','prompt_queue_ms','prompt_sync_ms','prompt_decode_host_ms'):
        d[k]=stats(r['timings'][k] for r in rs)
    d['ttft_minus_prompt_ms']=stats(r['ttft_ms']-r['timings']['prompt_ms'] for r in rs)
    report[key]=d
dump('distributions.json',report)
dump('resources.json',resources)
mismatches=[k for k,r in compared.items() if len(r)!=2 or r['prod-core']!=r['final-core']]
dump('parity.json',dict(pairs=len(compared),mismatch=mismatches))
print('paired requests',len(compared),'differences',mismatches)
for key,r in sorted(report.items()):
    if not key.startswith('matched/') and not any(x in key for x in ('native-replay','capacity/','tune/','interrupt/interrupt','decode/')):continue
    print(key,*(r[k]['median'] for k in ('ttft_ms','total_ms','prompt_per_second','predicted_per_second','cache_n')))
    if 'interrupt' in key:print('  range',r['ttft_ms'])
print(kernel)

# Report matched workloads separately from ablations and qualification.
conversations=('short','followup','fixed0','fixed1','fixed2')
pairs={}
for name in ('prod','final'):
    subset={key.rsplit('/',1)[-1]:rs for key,rs in samples.items() if key.startswith('matched/'+name+'-core/')}
    conv=[r for case in conversations for r in subset.get(case,[])]
    total=[r for rs in subset.values() for r in rs if r['timings']['predicted_n']>=20]
    pairs[name]=dict(
        fixed_ttft_ms=stats(r['ttft_ms'] for r in conv),fixed_total_ms=stats(r['total_ms'] for r in conv),
        decode_min20_tps=stats(r['timings']['predicted_per_second'] for r in total),
        delay_by_offset_ms={str(offset):stats(r['ttft_ms'] for r in subset.get('interrupt',[]) if r['rep']==rep)
                            for rep,offset in enumerate([250,650,1050])},
        cold_short_ms=stats(r['ttft_ms'] for r in subset.get('short',[]) if r['rep']==0),
        later_short_ms=stats(r['ttft_ms'] for r in subset.get('short',[]) if r['rep']!=0))
dump('matched.json',pairs)

# Hash compact JSON arrays of generated token IDs before export. Require all
# 544 tokens, the same input and the same finish reason for the two stress tests.
stress={}
for case,n in [('near-capacity',32),('long-decode',512)]:
    control,selected=[samples[group+'/'+case][0] for group in
                      ['capacity01/prod-capacity','state02/final-capacity']]
    check=('request','digest','finish','ids_n','ids_sha256')
    assert control['ids_n']==n and all(control[k]==selected[k] for k in check)
    stress[case]={k:control[k] for k in check}
dump('stress-parity.json',stress)
assert len(compared)==54 and not mismatches

# Keep verification independent of the host and of private logs.
evidence={}
for name in ('state01','state02'):
    by_case={r['case']:r for f in sorted((out/name).glob('*/*jsonl')) for r in rows(f)}
    for case in ('hybrid-state-roundtrip','explicit-pause-resume','capacity-rejection',
                 'capacity-recovery','qualification-complete'):
        assert by_case[case]['ok']
    append=by_case['exact-append']
    assert append['same_ids'] and append['same_text']
    assert append['cached']['cache_n']==append['prefix']==1449 and append['tail']==13
    fg,bg=by_case['while-paused'],by_case['pause-background']
    assert bg['digest']==by_case['pause-reference']['digest']
    assert by_case['state-followup']['digest']==by_case['state-replayed']['digest']
    evidence[name]=dict(pause_ack_ms=by_case['explicit-pause-resume']['pause_ack_ms'],
        bg_start_to_fg_first_ms=(fg['first_ns']-bg['start_ns'])/1e6,
        bg_start_to_fg_end_ms=(fg['end_ns']-bg['start_ns'])/1e6,
        append_prompt_ms=append['cached']['prompt_ms'],full_prompt_ms=append['uncached']['prompt_ms'],
        state_restore_ms=by_case['hybrid-state-roundtrip']['restore']['timings']['restore_ms'])
for filename in sorted(out.glob('pair*/*-core/results.jsonl')):
    block=rows(filename)
    overlaps=[r for r in block if r['case']=='overlap']
    assert len(overlaps)==3 and all(r['arrived_before_bg_first'] and r['fg_finished_first'] for r in overlaps)
    scheduler=read(filename.parent/'scheduler.json')
    assert [row[-1] for row in scheduler]==['suspended','resumed']*3
    assert all(a[1:3]==b[1:3] for a,b in zip(scheduler[::2],scheduler[1::2]))
    assert block[0]['protocol']==read(out/'manifest.json')['method']['common.py']
    assert block[0]['corpus']=='4ce9534fa738bb9dd9067c85a2ee1be062e6004e2b3b25a1b953c576e2246c0e'
receipts={}
for f in sorted(out.glob('*/recovery.json')):
    p=read(f)
    assert p['before']==p['after']=='active' and p['answer_verified']
    assert p['secondary_unchanged'] and p['original_configuration']
    assert p.get('followup_verified',True)
    assert len(p['saved'])==len(p['restored'])==2
    assert [(a['id_slot'],a['n_saved'],a['n_written']) for a in p['saved']]==[
        (a['id_slot'],a['n_restored'],a['n_read']) for a in p['restored']]
    receipts[f.parent.name]=round(p['ready_s']-p['before_s'],3)
dump('qualification-summary.json',dict(state=evidence,preflight_to_ready_seconds=receipts))
print('Verified recovery receipts',len(receipts),'and matched state checks',evidence)
