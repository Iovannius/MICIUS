"""Verify the sealed source distribution; ignore documented local outputs."""
from pathlib import Path
import hashlib,json
MANIFEST=Path(__file__).resolve().parents[1]/'RELEASE-MANIFEST.json'
def verify():
 root=MANIFEST.parent
 if not MANIFEST.exists():raise SystemExit('Missing release source manifest')
 data=json.loads(MANIFEST.read_text('utf-8'))
 excluded={'build','sdk','results','development','models','.git','.agents','.codex','__pycache__','logs','micius_cli','micius_cli-f64','.micius-cache'}
 actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=MANIFEST and
         not any(part in excluded for part in p.relative_to(root).parts)}
 if actual!=set(data['files']):raise SystemExit('Candidate source inventory changed')
 for name,digest in data['files'].items():
  payload=(root/name).read_bytes()
  if not name.endswith('.zlib'):payload=payload.replace(b'\r\n',b'\n')
  if hashlib.sha256(payload).hexdigest()!=digest:raise SystemExit('Source changed: '+name)
 print('v0.7.5 source check passed',len(data['files']),'files',flush=True)
 return data
if __name__=='__main__':verify()
