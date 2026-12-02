"""Install a compatible, pinned environment; CUDA 12.4 when NVIDIA is present."""
import sys, subprocess, importlib.metadata as md, pathlib, os
ROOT=pathlib.Path(__file__).resolve().parent
os.chdir(ROOT)
def call(*args): subprocess.check_call([sys.executable,*args])
if sys.version_info[:2] not in [(3,10),(3,11),(3,12)]:
    sys.exit('Use Python 3.10, 3.11 or 3.12 (64-bit); Python 3.12 recommended.')
reqs=[x.strip().split('==') for x in (ROOT/'requirements.txt').read_text().splitlines() if x.strip()]
def version(name):
    try: return md.version(name)
    except md.PackageNotFoundError: return ''
if any(version(n)!=v for n,v in reqs): call('-m','pip','install','-r','requirements.txt')
if version('torch').split('+')[0]!='2.6.0':
    try:
        gpu=subprocess.run(['nvidia-smi','-L'],capture_output=True,timeout=10).returncode==0
    except (OSError,subprocess.TimeoutExpired): gpu=False
    if os.getenv('AEROSENSE_CPU')=='1': gpu=False
    idx='cu124' if gpu else 'cpu'
    try: call('-m','pip','install','torch==2.6.0','--index-url',f'https://download.pytorch.org/whl/{idx}')
    except subprocess.CalledProcessError:
        if not gpu: raise
        print('CUDA wheel installation failed; using CPU wheel.',flush=True)
        call('-m','pip','install','torch==2.6.0','--index-url','https://download.pytorch.org/whl/cpu')
import torch
print('Environment ready:',sys.version.split()[0], 'torch',torch.__version__, 'CUDA available',torch.cuda.is_available())
