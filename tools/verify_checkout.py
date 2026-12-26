"""Report the actual tracked-file digest, commit and cleanliness of a checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

def git(root,*args):
    return subprocess.check_output(['git','-C',str(root),*args]).decode().strip()

def report(root):
    root=Path(git(root,'rev-parse','--show-toplevel'))
    names=subprocess.check_output(['git','-C',str(root),'ls-files','-z']).decode().split('\0')
    rows=[]
    for name in sorted(n for n in names if n):
        path=root/name
        if path.is_symlink():content=os.readlink(path).encode();kind='symlink'
        else:content=path.read_bytes();kind='executable' if path.stat().st_mode&0o111 else 'file'
        rows.append(f'{name}\0{kind}\0{hashlib.sha256(content).hexdigest()}\n')
    clean=subprocess.run(['git','-C',str(root),'diff','--quiet','HEAD','--']).returncode==0
    untracked=git(root,'ls-files','--others','--exclude-standard')
    return {'root':str(root),'commit':git(root,'rev-parse','HEAD'),'branch':git(root,'branch','--show-current'),
            'git_tree':git(root,'rev-parse','HEAD^{tree}'),'tracked_files':len(rows),
            'tracked_content_sha256':hashlib.sha256(''.join(rows).encode()).hexdigest(),
            'tracked_clean':clean,'untracked_source_files':len(untracked.splitlines()) if untracked else 0}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',nargs='?',default='.');args=parser.parse_args()
    result=report(args.root);print(json.dumps(result,indent=2))
    if not result['tracked_clean'] or result['untracked_source_files']:raise SystemExit(1)
