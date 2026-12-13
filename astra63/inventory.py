"""Read-only baseline. Write metadata and aggregate timings, never conversation text."""
import collections, datetime, hashlib, json, os, pathlib, re, struct, subprocess, sys, urllib.request
from pathlib import Path

def cmd(*args):
    return subprocess.check_output(args, text=True).strip()

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()

def get(route):
    return urllib.request.urlopen('http://127.0.0.1:8094/'+route, timeout=5).read().decode()

def metadata(path):
    with open(path,'rb') as f:
        def scalar(fmt):
            return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
        def string():
            return f.read(scalar('Q')).decode(errors='replace')
        def value(t):
            if t == 8:
                return string()
            if t == 9:
                typ, count = scalar('I'), scalar('Q')
                start = f.tell()
                if count < 128:
                    return [value(typ) for _ in range(count)]
                for _ in range(count):
                    value(typ)
                n = f.tell() - start
                f.seek(start)
                return dict(count=count, sha256=hashlib.sha256(f.read(n)).hexdigest())
            return scalar("BbHhIif?xxQqd"[t])
        assert f.read(4) == b'GGUF' and scalar('I') == 3
        nt, nk = scalar('Q'), scalar('Q')
        kv = {}
        for _ in range(nk):
            key = string()
            data = value(scalar('I'))
            if key.startswith(('qwen35.', 'tokenizer.', 'general.architecture','general.file_type')):
                kv[key] = hashlib.sha256(data.encode()).hexdigest() if isinstance(data,str) and len(data)>250 else data
        tensors = {}
        for _ in range(nt):
            name = string()
            dims = [scalar('Q') for _ in range(scalar('I'))]
            tensors[name] = [dims,scalar('I'),scalar('Q')]
        return dict(data_offset=(f.tell()+31)//32*32,kv=kv,tensors=tensors,types=collections.Counter(t[1] for t in tensors.values()))

if __name__ == '__main__':
    pid = cmd('systemctl','show','-p','MainPID','--value','andrew-qwen35-9b-only.service')
    proc = Path('/proc') / pid
    argv = (proc/'cmdline').read_bytes().decode().split('\0')[:-1]
    exe = (proc/'exe').resolve()
    root = exe.parent.parent
    release = json.loads((root/'build-manifest.json').read_text())
    assert all(sha(root / k) == v for k,v in release['files_sha256'].items())
    props = json.loads(get('props'))
    assert props['inference_backend_revision'] == release['server_context_sha256']
    model = Path(props['model_path'])
    template = Path(argv[argv.index('--chat-template-file')+1])
    cfg = props['inference_state_configuration']
    profile = dict(pid=pid, timestamp=datetime.datetime.now().astimezone().isoformat(),
        release=release, config=cfg, build=props['build_info'], features=props['inference_state_features'],
        metrics=get('metrics').splitlines(), model=model.name, bytes=model.stat().st_size,
        gguf=metadata(model), template=template.name, template_sha256=sha(template),
        served_template_sha256=hashlib.sha256(props['chat_template'].encode()).hexdigest(),
        gpu=cmd('nvidia-smi','--query-gpu=name,uuid,pci.bus_id,driver_version,memory.total,memory.free,power.limit,clocks.sm,clocks.mem','--format=csv'),
        clients=cmd('nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv'),
        cpu=cmd('lscpu').splitlines()[:20], compiler=cmd('g++-11','--version').splitlines()[0],
        cmake=cmd('cmake','--version').splitlines()[0], cuda=cmd('/usr/local/cuda-12.9/bin/nvcc','--version'))
    rows = {}
    pattern = r'print_timing: id\s+(\d+) \| task (\d+) \|\s+(prompt eval|eval|total) time =\s+([\d.]+) ms /\s+(\d+) tokens(?: .*?([\d.]+) tokens per second)?'
    for m in re.finditer(pattern,cmd('journalctl','-b','_PID='+pid,'-o','cat','--no-pager')):
        slot,task,kind,ms,n,tps=m.groups()
        rows.setdefault(task,dict(slot=int(slot),task=int(task)))[kind]=[float(ms),int(n),float(tps or 0)]
    profile.update(model_sha256=sha(model), projector_sha256=sha(cfg['vision_projector_on_gpu'] and cfg['vision_projector']), timings=list(rows.values()))
    print(json.dumps(profile,indent=2))
