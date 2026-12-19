"""Dependency-free SVG summaries; underlying CSVs remain authoritative."""
from collections import defaultdict
from xml.sax.saxutils import escape
from pathlib import Path
import math
import numpy as np
COLORS=['#525c6b','#b46d19','#2866a6','#a43d63','#19836b','#7566b3']

def line_chart(path,title,ylab,series):
    nvals=sorted({n for v in series.values() for n,y in v});ys=[y for v in series.values() for n,y in v]
    if not nvals or not ys:return
    lo=min(0,min(ys));hi=max(0,max(ys));hi=hi if hi>lo else lo+1;pad=.08*(hi-lo);lo-=pad;hi+=pad
    W,H=880,480;L,R,T,B=85,650,65,390
    def px(n):return L+(R-L)*(math.log(n)-math.log(nvals[0]))/max(1e-12,math.log(nvals[-1])-math.log(nvals[0])) if len(nvals)>1 else (L+R)/2
    def py(y):return B-(B-T)*(y-lo)/(hi-lo)
    a=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="white"/>',f'<text x="{L}" y="30" font-family="Arial" font-size="19" font-weight="bold">{escape(title)}</text>']
    for i in range(6):
        y=lo+(hi-lo)*i/5;v=py(y);a.append(f'<line x1="{L}" x2="{R}" y1="{v}" y2="{v}" stroke="#e1e4e9"/><text x="{L-9}" y="{v+4}" font-family="Arial" font-size="12" text-anchor="end">{y:.3g}</text>')
    for n in nvals:
        x=px(n);a.append(f'<line x1="{x}" x2="{x}" y1="{T}" y2="{B}" stroke="#eff1f4"/><text x="{x}" y="{B+19}" font-family="Arial" font-size="12" text-anchor="middle">{n}</text>')
    a.append(f'<path d="M{L},{T} V{B} H{R}" stroke="#334155" fill="none"/><text x="{(L+R)/2}" y="{B+45}" font-family="Arial" font-size="14" text-anchor="middle">Banks (log scale)</text><text transform="translate(20,{(T+B)/2}) rotate(-90)" font-family="Arial" font-size="14" text-anchor="middle">{escape(ylab)}</text>')
    for k,(label,vals) in enumerate(sorted(series.items())):
        vals=sorted(vals);color=COLORS[k%len(COLORS)];pts=' '.join(f'{px(n):.2f},{py(y):.2f}' for n,y in vals);a.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.3"/>')
        for n,y in vals:a.append(f'<circle cx="{px(n)}" cy="{py(y)}" r="3.5" fill="{color}"/>')
        y=T+20+k*24;a.append(f'<line x1="675" x2="700" y1="{y}" y2="{y}" stroke="{color}" stroke-width="2.5"/><text x="708" y="{y+4}" font-family="Arial" font-size="12">{escape(label)}</text>')
    a.append('</svg>');Path(path).write_text('\n'.join(a),encoding='utf-8')

def figures(rpt,core):
    p=rpt/'figures';p.mkdir(exist_ok=True)
    for reg,items in sorted(core.items()):
        by=defaultdict(list)
        for (n,m),vals in items.items():
            v=np.mean(vals,axis=0);by[m].append((n,v))
        for idx,key,title,ylab in [(0,'gain','Held-out net objective gain','Gain vs no pooling (bp)'),(1,'activity','Coalition formation','Fraction of cases with coalition'),(2,'cpu','Search CPU cost','Process CPU seconds')]:
            line_chart(p/f'{reg}_{key}.svg',f'{reg}: {title}',ylab,{m:[(n,float(v[idx])) for n,v in vals] for m,vals in by.items()})
