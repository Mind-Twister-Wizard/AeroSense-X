"""Verify the bundled snapshot without downloading data or training models."""
from pathlib import Path
import hashlib,json,csv,math
root=Path(__file__).resolve().parents[1]
results=root/'results'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=json.loads((results/'provenance.json').read_text())
for n,h in p['reference_checkpoint_sha256'].items(): assert sha(root/'reference/checkpoints'/n)==h,n
for n,h in p['current_code_sha256'].items(): assert sha(root/(n if n=='run_v11.py' else 'aerosense/'+n))==h,n
for n,h in p['snapshot_sha256'].items(): assert sha(results/n)==h,n
m=json.loads((results/'COMPLETE.json').read_text()); a=json.loads((results/'audit.json').read_text())
assert m['complete'] and a['complete'] and a['profile']=='real'
assert a['completed_cases']==123 and a['policy_window_records']==2435796 and a['budget_violations']==0
with (results/'tables/03_primary.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
by={r['family']:r for r in rows}; assert math.isclose(float(by['full']['mae_mean']),23.410454,abs_tol=0.000002)
assert float(by['full']['mae_mean'])<float(by['random']['mae_mean'])
print('Snapshot verified: 27 reference checkpoints, code hashes, recorded result files and primary metrics.')
