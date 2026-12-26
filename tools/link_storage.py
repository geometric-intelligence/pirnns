"""Link a clone to a private companion tree and a large execution data disk.

Never replaces an existing path or links over a Git-tracked file/directory.
The private tree is populated separately by an authorized rsync operation.
"""
import argparse
import os
from pathlib import Path
import subprocess

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workspace',type=Path,default=Path.cwd())
    parser.add_argument('--data-root',type=Path,required=True)
    args=parser.parse_args();root=args.workspace.resolve();data=args.data_root.resolve()
    if not (root/'.git').exists():raise SystemExit('Expected a Git checkout at --workspace')
    tracked=set(subprocess.check_output(['git','-C',str(root),'ls-files','-z']).decode().strip('\0').split('\0'))
    prefixes={part for name in tracked for part in [str(parent) for parent in Path(name).parents if str(parent)!='.']}
    linked=[]
    def link(source,destination):
        source=source.resolve();destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.is_symlink() and destination.resolve()==source:return
        if destination.exists() or destination.is_symlink():raise RuntimeError(f'Refusing to replace {destination}')
        destination.symlink_to(source,target_is_directory=source.is_dir());linked.append(str(destination.relative_to(root)))
    def walk(source,relative):
        name=relative.as_posix()
        if name == 'code/timescales/timescales/logs':return
        if name in tracked:return
        if name in prefixes:
            (root/relative).mkdir(parents=True,exist_ok=True)
            for child in source.iterdir():walk(child,relative/child.name)
        else:link(source,root/relative)
    companions=data/'companions/workspace'
    for source in companions.iterdir():
        if source.name in ['.git','.project_state','archives']:continue
        if source.is_symlink() and not source.exists():continue
        walk(source,Path(source.name))
    runtime=data/'runtime';runtime.mkdir(parents=True,exist_ok=True)
    (runtime/'experiments').mkdir(exist_ok=True)
    logs=root/'code/timescales/timescales/logs'
    # Logs are execution artifacts even if the private snapshot contains old logs.
    if not logs.exists() and not logs.is_symlink():link(runtime,logs)
    archives=data/'archives';archives.mkdir(exist_ok=True)
    if not (root/'archives').exists():link(archives,root/'archives')
    print(f'Linked {len(linked)} private/runtime paths under {root}')

if __name__=='__main__':main()
