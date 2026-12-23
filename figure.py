"""Section 7. TikZ coordinates of the physical zero and the two time plots."""
from fold import trace,companion,ball,newton,refine,Q,A
from pathlib import Path
time,space=trace()
other=companion()
def sample(records,a,b,chart,n):
    out=[]
    i=0
    for j in range(n+1):
        p=Q(a)+(Q(b)-Q(a))*j/n
        while p>records[i][1]: i+=1
        lo,hi,box=records[i]
        assert lo<=p<=hi
        u=ball(p)
        w=newton(u,[v.mid() for v in box(u)],chart)
        out.append((float(w[0]),-float(p)) if chart else (float(p),float(w[0])))
    return out
early=sample(time,'.69','.714',0,80)
late=sample(space,'.045','.055959487',1,60)
returning=sample(space,'.055959488','.061',1,40)
around=sample(other,'.69','.725',0,24)
curve=early+[v for v in late if v[0]>.714]
def coords(data,zoom=False):
    return ''.join(('\n' if i%5==0 else '')+'(%.5f,%.5f)'%(((t-.714)/.002*6.4,(x+.062)/.018*3.1)
              if zoom else ((t-.69)/.035*6.4,(x+.065)/.075*3.1)) for i,(t,x) in enumerate(data))
d={'main':coords(curve),'comp':coords(around),'back':coords(returning),
   'detail':coords(late,True),'partner':coords(returning,True)}
Path('coordinates.tex').write_text(''.join('\\def\\points'+k+'{'+v+'}\n' for k,v in d.items()))
print('Fold on graphs',coords(late[-1:]),coords(late[-1:],True))
print('Other end',returning[-1])

# Positions in the plane from the negative fold to the positive fold.
# Refine each point starting from the certified chart, then check its rounding.
def point(records, parameter, chart):
    p=Q(parameter)
    u=ball(p)
    box=next(b for lo,hi,b in records if lo<=p<=hi)
    v,y=refine(u,box(u),chart)
    if chart:
        assert v>A('.714') and p<=Q('.055959487')
        return (-u,y)
    return (v,y)

def rounded(v):
    r='%.6f'%float(v.mid())
    assert abs(A(r)-v)<A('5e-7')
    return '0.000000' if r=='-0.000000' else r

times='.2 .3 .4 .45 .5 .55 .58 .6 .62 .64 .65 .66 .67 .68 .69 .70 .705 .71 .714'
points=[point(time,t,0) for t in times.split()]
points.extend(point(space,s,1) for s in ('.049','.053'))
# The enclosure of the fold in trace() implies the rounded endpoint below.
points.append((A('-.0559594875','5e-10'),A('.048841195','5e-9')))
points=[(-x,y) for x,y in reversed(points)]+[(A(0),A(0))]+points
pairs=['('+rounded(x)+','+rounded(y)+')' for x,y in points]
Path('trajectory.tex').write_text('\\def\\pointsphysical{\n'+'\n'.join(''.join(pairs[j:j+5])
    for j in range(0,len(pairs),5))+'}\n')
print('Physical trajectory:',len(points),'points between the two folds.')
