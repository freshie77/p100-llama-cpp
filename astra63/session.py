"""One supervised P100 lease. Only session.sh may invoke this module."""
import json, os, time, sys, socket, subprocess as sp, signal, threading, urllib.request
from pathlib import Path
from inventory import sha, cmd
from common import post

UNIT='andrew-qwen35-9b-only.service'
UUID='GPU-84d9e89a-352f-b30b-a38e-b82ba39c74ab'
PORT=18963
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
RUN=ROOT/'runs'/sys.argv[1]
BASE=ROOT.parent.parent/'unified-p100-resident-e9fcc42'
LIVE='http://127.0.0.1:8094/'
GPU=['nvidia-smi','-i',UUID]
def save(path,obj):
    path.write_text(json.dumps(obj,indent=2)+'\n')
def live(path,body=None):
    data=None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(LIVE+path,data=data,
                     headers={'Content-Type':'application/json'}),timeout=12) as f: return json.load(f)
def service():
    return dict(i.split('=',1) for i in cmd('systemctl','show',UNIT,
        '--property=ActiveState,SubState,MainPID,ExecMainStartTimestamp,NRestarts,FragmentPath,DropInPaths,BoundBy,ConsistsOf').splitlines())
def ctl(op):
    sp.run(['sudo','-n','systemctl',op,UNIT],check=True,timeout=85)
def clients():
    return cmd(*GPU,'--query-compute-apps=pid','--format=csv,noheader').splitlines()
def secondary():
    return sorted(cmd('nvidia-smi','-i','00000000:03:00.0','--query-compute-apps=pid,process_name','--format=csv,noheader').splitlines())
def wait_health(port,proc=None):
    for _ in range(720):
        if proc and proc.poll() is not None: raise RuntimeError('benchmark child exited')
        try:
            with urllib.request.urlopen('http://127.0.0.1:%d/health'%port,timeout=1) as resp:
                if json.load(resp).get('status')=='ok':return
        except OSError: pass
        time.sleep(.25)
    raise RuntimeError('health timeout')
def sample(pid,done,out):
    start=time.monotonic()
    with open(out,'w') as file:
        while not done.is_set():
            try:
                stat=Path('/proc/%d/stat'%pid).read_text().split()
                mem=Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]
                print(time.monotonic_ns(),int(stat[13])+int(stat[14]),int(stat[23])*os.sysconf('SC_PAGE_SIZE'),mem,
                      file=file,flush=True)
            except (OSError,IndexError): return
            done.wait(.2)
def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try: proc.wait(20)
        except sp.TimeoutExpired:
            proc.kill();proc.wait(8)
def block(ix,spec):
    label,mode,count=spec.split(':')
    directory=RUN/('%02d-'%ix+label+'-'+mode)
    directory.mkdir()
    states=directory/'states'
    states.mkdir()
    args=list(argv)
    args[0]=str(BASE/'bin/llama-server' if label=='prod' else ROOT/'build-final/bin/llama-server')
    args[args.index('--port')+1]=str(PORT)
    args[args.index('--slot-save-path')+1]=str(states)
    env=dict(os.environ,**options)
    env['LD_LIBRARY_PATH']=str(Path(args[0]).parent)
    env['CUDA_CACHE_PATH']=str(ROOT/'cuda-cache')
    if label=='kernel':
        from inventory import metadata
        path=args[args.index('--model')+1]
        info=metadata(path)
        dims,t,off=info['tensors']['output.weight']
        assert dims==[4096,248320] and t==30 and not clients()
        with open(directory/'results.jsonl','w') as result:
            sp.run([str(ROOT/'head-check'),path,str(info['data_offset']+off)],env=env,stdout=result,check=True,timeout=60)
        return
    if label in ('head','final','fast'): env['ANDREW_GP100_HEAD']='1'
    if label in ('memo','final','fast'): env['ANDREW_QWEN_MEMO']='1'
    if label in ('fence','final'): env['ANDREW_MAINTENANCE_FENCE']='1'
    if label in ('fa256','plain256'): args[args.index('--ubatch-size')+1]='256'
    if label=='plain256': args[args.index('--flash-attn')+1]='off'
    if label=='small':
        args[args.index('--batch-size')+1]='2048'
        args[args.index('--ubatch-size')+1]='1024'
    if label=='cpw1': env['GP100_GDN_CPW']='1'
    if label=='one-cpu': args[args.index('--n-gpu-layers')+1]='32'
    if label=='threads': args+=['--threads','8','--threads-batch','8']
    if label=='cpw2': env['GP100_GDN_CPW']='2'
    assert not clients()
    save(directory/'launch.json',dict(args=args,flags={k:v for k,v in env.items() if k.startswith(('ANDREW_','GP100_','GGML_','LLAMA_','CUDA_'))}))
    print('begin',spec,time.time(),flush=True)
    t0=time.monotonic()
    with open(directory/'server.log','w') as log,open(directory/'gpu.csv','w') as gpu:
        mon=sp.Popen(GPU+['--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu','--format=csv,nounits','-lms','200'],stdout=gpu)
        try:
            proc=sp.Popen(args,env=env,stdout=log,stderr=log,cwd=directory)
            done=threading.Event()
            try:
                th=threading.Thread(target=sample,args=(proc.pid,done,directory/'host.tsv'),daemon=True)
                th.start()
                wait_health(PORT,proc)
                props=post(PORT,'props')
                pc=props['inference_state_configuration']
                assert props['model_path']==before['model_path'] and props['chat_template']==before['chat_template']
                assert all(pc[k]==v for k,v in before['inference_state_configuration'].items()
                           if k not in ('slot_save_path','batch','microbatch'))
                assert clients()==[str(proc.pid)]
                save(directory/'ready.json',dict(seconds=time.monotonic()-t0,config=pc,revision=props['inference_backend_revision'],pid=proc.pid))
                with open(directory/'results.jsonl','w') as result:
                    sp.run([sys.executable,'-u',str(HERE/('extra.py' if mode in ('state','append','capacity','decode') else 'common.py')),
                        str(PORT),mode,count],check=True,stdout=result,timeout=245)
            finally:
                done.set()
                stop(proc)
        finally:
            stop(mon)
    print('end',spec,time.time(),flush=True)

if __name__=='__main__':
    assert ('astra63-p100-'+sys.argv[1]+'.service') in Path('/proc/self/cgroup').read_text()
    assert cmd('hostname','-s')=='rescue2'
    state=service()
    pid=state['MainPID']
    assert state['ActiveState']=='active' and state['SubState']=='running' and clients()==[pid]
    assert cmd('systemctl','show','andrew-memory3-dual06b-primary.service','-p','ActiveState','--value')=='inactive'
    assert cmd(*GPU,'--query-gpu=pci.bus_id','--format=csv,noheader').endswith('04:00.0')
    proc=Path('/proc')/pid
    assert (proc/'exe').resolve()==BASE/'bin/llama-server'
    argv=(proc/'cmdline').read_bytes().decode().split('\0')[:-1]
    assert argv[0]==str(BASE/'bin/llama-server') and '--api-key' not in argv
    options=dict(s.split('=',1) for s in (proc/'environ').read_bytes().decode().split('\0')
        if s.startswith(('CUDA_VISIBLE_DEVICES=','CUDA_DEVICE_ORDER=','LLAMA_ARG_CTX_CHECKPOINTS=','LLAMA_ARG_MMPROJ=',
         'LLAMA_ARG_MMPROJ_OFFLOAD=','LLAMA_ARG_COGNITIVE_SCHEDULER=','LLAMA_ARG_CACHE_IDLE_SLOTS=','LLAMA_ARG_CACHE_RAM=','GGML_CUDA_ALLREDUCE=')))
    assert options['CUDA_VISIBLE_DEVICES']==UUID
    manifest=json.loads((BASE/'build-manifest.json').read_text())
    assert all(sha(BASE/f)==h for f,h in manifest['files_sha256'].items())
    before=live('props')
    assert manifest['server_context_sha256']==before['inference_backend_revision']
    for spec in sys.argv[2:]:
        label,mode,count=spec.split(':')
        assert label in ('kernel','prod','head','memo','final','fast','fence','fa256','plain256','small','cpw1','cpw2','threads','one-cpu')
        assert mode in ('test','core','state','append','tune','large','interrupt','capacity','decode')
        assert (label=='kernel') == (mode=='test') and 1<=int(count)<=10
        if label!='prod':
            binary=ROOT/('head-check' if label=='kernel' else 'build-final/bin/llama-server')
            assert os.access(binary,os.X_OK)
    assert sha(HERE/'common.py')=='5dffbac97f3cb17f3d8bb1fc4092d7b0a6dabec906f64a5d6ab22a648bd36742'
    assert sha(HERE/'qualification.py')=='29dd544c33a2dc02636620413b3924686af6a32eb190f72c8b4079c900e5d28a'
    assert sha('/home/j/Andrew/Andrew-runtime/benchmarks/fixed-conversation-v1.json')=='0c296399a238c2ef778d55ddcf08ed134f07749deec7752ac7b3b3e5028c0a4b'
    peers=secondary()
    with socket.socket() as test:
        test.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        test.bind(('127.0.0.1',PORT))
        test.listen(1)
    for _ in range(3):
        slots=live('slots')
        if any(x['is_processing'] for x in slots): raise RuntimeError('active conversation; defer')
        time.sleep(.5)
    save(RUN/'before.json',dict(state=state,argv=argv,options=options,secondary=peers,
        config=before['inference_state_configuration'],revision=before['inference_backend_revision'],
        gpu=cmd(*GPU,'--query-gpu=name,uuid,pci.bus_id,memory.free,utilization.gpu,clocks.sm,power.limit','--format=csv'),
        idle=[not s['is_processing'] for s in slots],time=time.time()))
    assert not any(s['is_processing'] for s in live('slots'))
    scratch=Path(before['inference_state_configuration']['slot_save_path'])
    snapshots={}
    for item in slots:
        i=item['id']
        name='astra63-'+os.urandom(12).hex()+'.bin'
        assert not (scratch/name).exists()
        saved=live('slots/%d?action=save'%i,dict(filename=name))
        snapshots[i]=saved
        save(RUN/'snapshots.json',snapshots)
        assert saved['n_written']>0 and saved['n_written']==(scratch/name).stat().st_size
    initial=[(s.get('id_task'),s.get('n_prompt_tokens'),False) for s in slots]
    assert initial==[(s.get('id_task'),s.get('n_prompt_tokens'),s['is_processing']) for s in live('slots')]
    try:
        ctl('stop')
        assert service()['ActiveState']=='inactive'
        for i,spec in enumerate(sys.argv[2:]):
            block(i,spec)
    finally:
        ctl('start')
        wait_health(8094)
        after=live('props')
        st=service()
        assert st['ActiveState']=='active' and st['MainPID'] in clients()
        assert after['inference_backend_revision']==before['inference_backend_revision']
        assert after['inference_state_configuration']==before['inference_state_configuration']
        assert (Path('/proc')/st['MainPID']/'cmdline').read_bytes().decode().split('\0')[:-1]==argv
        proof=dict(state=st,secondary=secondary(),config=after['inference_state_configuration'],time=time.time())
        save(RUN/'restored.json',proof)
        # Use the native conversation path only. No archive, broker or Runtime message is created.
        question='What is the sum of twenty and twenty two? Reply with only the number.'
        blank=live('slots')
        assert not any(s['is_processing'] or 'id_task' in s for s in blank)
        res=live('v1/chat/completions',dict(messages=[dict(role='user',content=question)],max_tokens=16,
             id_slot=1,temperature=0,cache_prompt=False,chat_template_kwargs={'enable_thinking':False}))
        proof.update(question=question,reply=res['choices'][0]['message']['content'],usage=res.get('usage'),
                     secondary_unchanged=proof['secondary']==peers)
        save(RUN/'restored.json',proof)
        if not any(s['is_processing'] for s in live('slots')):
            follow=dict(messages=[dict(role='user',content=question),
                        dict(role='assistant',content=proof['reply']),
                        dict(role='user',content='Subtract one from your previous answer. Reply with only the number.')],
                        max_tokens=16,id_slot=1,temperature=0,cache_prompt=True,
                        chat_template_kwargs={'enable_thinking':False})
            try:
                next_turn=live('v1/chat/completions',follow)
                proof.update(followup=next_turn['choices'][0]['message']['content'],followup_usage=next_turn.get('usage'))
            except (OSError,ValueError,KeyError) as err:
                proof['followup_error']=type(err).__name__
        proof['snapshots']=[]
        for i,saved in snapshots.items():
            s=live('slots')[i]
            if s['is_processing'] or (i==0 and 'id_task' in s) or (i==1 and s.get('n_prompt_tokens',999)>128):
                print('newer active state retained in',i)
                continue
            name=saved['filename']
            restored=live('slots/%d?action=restore'%i,dict(filename=name))
            proof['snapshots'].append(restored)
            save(RUN/'restored.json',proof)
            assert restored['n_restored']==saved['n_saved'] and restored['n_read']==saved['n_written']
            (scratch/name).unlink()
        print('restored',st['MainPID'],repr(proof['reply']),proof['secondary_unchanged'])
        assert '42' in proof['reply'] and proof['secondary_unchanged']
        assert '41' in proof.get('followup','')
