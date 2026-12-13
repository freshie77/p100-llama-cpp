"""Export measurements and hashes only. Never export a slot, prompt, reply or full service log."""
import json, os, re, sys, hashlib, shutil
from pathlib import Path

here=Path(__file__).resolve().parent
root=here.parents[1]
out=here/'measurements'
out.mkdir(exist_ok=True)
def read(p):
    return json.loads(p.read_text())
def put(p,x):
    p.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
def rows(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s]
def write(p,seq):
    with p.open('w') as f:
        for row in seq: print(json.dumps(row,sort_keys=True),file=f)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def short(s):
    result={k:short(v) if isinstance(v,dict) else v for k,v in s.items()
            if k not in ('content','ids','body','config','filename')}
    if s.get('ids'):
        result['ids_n']=len(s['ids'])
        result['ids_sha256']=hashlib.sha256(json.dumps(s['ids'],separators=(',',':')).encode()).hexdigest()
    return result
inventory=(root/'inventory.json').read_text()
m=json.loads(inventory[inventory.index('{\n'):])
manifest={k:m[k] for k in ('timestamp','build','model','model_sha256','bytes','projector_sha256','template',
    'template_sha256','served_template_sha256','compiler','cuda','cmake','config','features','release','gpu')}
manifest.update(gguf=m['gguf'],clock_ticks=os.sysconf('SC_CLK_TCK'),server_source_sha256=sha(here.parent/'llama.cpp/tools/server/server-context.cpp'))
manifest['build_hashes']={p.name:sha(p) for p in (root/'build-final/bin').glob('*') if p.is_file() and not p.is_symlink()}
manifest['method']={name:sha(here/name) for name in ('common.py','qualification.py','extra.py')}
put(out/'manifest.json',manifest)
write(out/'passive.jsonl',m['timings'])
for name in ['check-0.jsonl','check-1.jsonl','check-base.jsonl','verified-0.jsonl','verified-1.jsonl','kcompile.log','token-test.log','token-final.log']:
    shutil.copyfile(root/name,out/name)
for key in sys.argv[1:]:
    directory=root/'runs'/key
    target=out/key
    target.mkdir(exist_ok=True)
    before=read(directory/'before.json')
    restored=read(directory/'restored.json')
    saved=read(directory/'snapshots.json')
    recovery=dict(boot_pid=before['state']['MainPID'],restored_pid=restored['state']['MainPID'],
        before=before['state']['ActiveState'],after=restored['state']['ActiveState'],
        before_s=before['time'],ready_s=restored['time'],secondary_unchanged=restored['secondary_unchanged'],
        original_configuration=before['config']==restored['config'],answer_verified='42' in restored['reply'],
        saved=[short(v) for v in saved.values()],restored=[short(v) for v in restored['snapshots']])
    if 'followup' in restored:
        recovery['followup_verified']=restored['followup'].strip()=='41'
        assert recovery['followup_verified']
    assert recovery['answer_verified'] and recovery['secondary_unchanged'] and recovery['original_configuration']
    assert len(saved)==len(recovery['restored'])==2
    for v in recovery['restored']:
        source=saved[str(v['id_slot'])]
        assert (v['n_read'],v['n_restored'])==(source['n_written'],source['n_saved'])
    put(target/'recovery.json',recovery)
    for block in sorted(directory.glob('[0-9][0-9]-*')):
        dst=target/block.name
        dst.mkdir(exist_ok=True)
        data=rows(block/'results.jsonl')
        assert data
        write(dst/'results.jsonl',map(short,data))
        if 'mismatch' in data[0]:continue
        launch=read(block/'launch.json')
        ready=read(block/'ready.json')
        launch['args']=[Path(a).name if a.startswith('/') else a for a in launch['args']]
        launch['flags'].pop('CUDA_CACHE_PATH',None)
        put(dst/'launch.json',dict(launch=launch,revision=ready['revision'],load_seconds=ready['seconds']))
        for name in ['gpu.csv','host.tsv']:
            shutil.copyfile(block/name,dst/name)
        ev=[]
        errors=[]
        for line in (block/'server.log').read_text(errors='replace').splitlines():
            match=re.search(r'^([\d.]+).*?id\s+(\d+) \| task (\d+) \| cognitive scheduler (suspended|resumed)',line)
            if match:ev.append(match.groups())
            if 'CUDA error: an illegal memory access was encountered' in line:
                errors.append('CUDA illegal memory access')
            if 'fused Gated Delta Net (chunked) not supported' in line:
                errors.append('Chunked fused Gated Delta Net disabled')
        if errors:
            put(dst/'diagnostics.json',dict(events=errors,completed_responses=sum('ttft_ms' in r for r in data)))
        put(dst/'scheduler.json',ev)
        print(key,block.name,len(data),'rows',len(ev),'scheduler transitions')
