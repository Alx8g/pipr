#!/usr/bin/env python3
import json
from pathlib import Path
RUN=Path('/tmp/p138-parcimpl-work/measurements')
CHUNKS=[1<<20,2<<20,4<<20]
INPUTS=['lean10m','enwik10m']

def entries():
    out=[]
    if (RUN/'journal.jsonl').exists():
        for line in open(RUN/'journal.jsonl'):
            try: e=json.loads(line)
            except Exception: continue
            if e.get('status')=='done': out.append(e)
    return out

def latest(es):
    d={}
    for e in es: d[(e.get('key'),e.get('phase'))]=e
    return d

def f(x,n=2):
    return '' if x is None else f'{x:.{n}f}'

def mib(x):
    return '' if x is None else f'{x/1048576:.1f}'

def rowcore(d,inp,chunk,phase,workers=4):
    ce=d.get((f'{inp}-canonical',phase))
    pe=d.get((f'{inp}-parc-c{chunk}-w{workers}',phase))
    if not ce or not pe: return None
    cpay=d.get((f'{inp}-canonical','encode'),{}).get('codec_fields',{}).get('payload')
    ppay=d.get((f'{inp}-parc-c{chunk}-w{workers}','encode'),{}).get('codec_fields',{}).get('payload')
    infl=''; inflb=''
    if cpay and ppay:
        inflb=str(ppay-cpay); infl=f(100*(ppay/cpay-1),3)
    speed=ce.get('wall_seconds',0)/pe.get('wall_seconds',1) if pe.get('wall_seconds') else None
    iratio=pe.get('instructions',0)/ce.get('instructions',1) if ce.get('instructions') and pe.get('instructions') else None
    return [inp,str(chunk//1048576),str(workers),f(ce.get('wall_seconds')),f(pe.get('wall_seconds')),f(speed),f(ce.get('user_seconds')),f(pe.get('user_seconds')),f(iratio,4),mib(ce.get('max_rss_bytes')),mib(pe.get('max_rss_bytes')),inflb,infl]

def main():
    es=entries(); d=latest(es)
    lines=[]
    a=d.get(('anchor-lean1m-canonical','encode'))
    if a:
        lines += ['## Anchor','',f"lean1m canonical encode: {a.get('output_bytes')} B sha256 `{a.get('output_sha256')}`; expected match={a.get('expected_sha256_match')} wall={f(a.get('wall_seconds'))}s user={f(a.get('user_seconds'))}s rss={mib(a.get('max_rss_bytes'))}MiB",'']
    for phase,title in [('encode','Encode core matrix'),('decode','Decode core matrix')]:
        lines += ['## '+title,'', '| input | chunk MiB | workers | canonical wall s | PARC wall s | wall speedup | canonical user s | PARC user s | instr ratio | canonical RSS MiB | PARC RSS MiB | payload inflation B | inflation % |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for inp in INPUTS:
            for c in CHUNKS:
                r=rowcore(d,inp,c,phase,4)
                if r: lines.append('| '+' | '.join(r)+' |')
        lines.append('')
    lines += ['## Worker scaling, lean1m with four 256 KiB chunks','', '| input | phase | workers | wall s | user s | instructions | RSS MiB | cmp |','|---|---:|---:|---:|---:|---:|---:|---|']
    scale_chunk=256*1024
    for phase in ['encode','decode']:
        vals=[]
        for w in [1,2,4]:
            e=d.get((f'lean1m-scale-c{scale_chunk}-w{w}',phase))
            if e:
                vals.append((w,e))
        for w,e in vals:
            lines.append('| '+' | '.join(['lean1m',phase,str(w),f(e.get('wall_seconds')),f(e.get('user_seconds')),str(e.get('instructions','')),mib(e.get('max_rss_bytes')),str(e.get('cmp_exact',''))])+' |')
    lines.append('')
    lines+=['## Completed phases','', '| key | phase | wall | user | RSS MiB | bytes | cmp |','|---|---:|---:|---:|---:|---:|---|']
    for (key,phase),e in sorted(d.items()):
        lines.append('| '+' | '.join([key,phase,f(e.get('wall_seconds')),f(e.get('user_seconds')),mib(e.get('max_rss_bytes')),str(e.get('output_bytes','')),str(e.get('cmp_exact',''))])+' |')
    (RUN/'analysis.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:120]))

if __name__=='__main__': main()
