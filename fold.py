"""Section 7. Rigorous continuation for the third near miss. Run without -O.
The time chart gives z(t); the second chart gives (t,y) in terms of s=-x.
Floating point values serve only for step selection, guesses and plotting.
"""
from certify import A, test, Mat, norm, ctx
from fractions import Fraction as Q
ctx.prec=256
if not __debug__: raise RuntimeError("Run with assertions enabled")
def ball(x): return A(x.numerator)/x.denominator
def hull(x,y): return x.union(y)
def plusminus(r): return A(0, r)
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def sub(a,b): return [x-y for x,y in zip(a,b)]
def col(a): return Mat([[v] for v in a])
def vec(a): return [a[i,0] for i in range(2)]
def horner(a,t):
    v=a[-1]
    for x in a[-2::-1]: v=x+v*t
    return v
R=range(3)
D=range(2)
_,h,_,k,M,_,vx,_,a,b,_,_=test(3,"1.543868302","0.4652942935","1.653144082","-0.41704209","0.34471533","0.54997506",False)
m=[M,A(1),A(1)]
initial=[[A(0),h],[A(1),-k],[A(-1),-k]],[[vx,A(0)],[a,b],[a,-b]]
pairs=[(0,1),(0,2),(1,2)]

# Taylor coefficients at one initial state or over a whole box of states.
def series(x,v,degree):
    X=[x,v]
    records={p:([],[],[]) for p in pairs}
    for n in range(degree-1):
        acc=[[A(0),A(0)] for i in R]
        for i,j in pairs:
            Y,B,W=records[i,j]
            Y.append(sub(X[n][i], X[n][j]))
            B.append(sum(dot(Y[l],Y[n-l]) for l in range(n+1)))
            assert B[0]>0
            W.append(1/(B[0]*B[0].sqrt()) if n==0 else
                     -sum((2*n+l)*B[l]*W[n-l] for l in range(1,n+1))/(2*n*B[0]))
            for d in D:
                f=sum(Y[l][d]*W[n-l] for l in range(n+1))
                acc[i][d]-=m[j]*f
                acc[j][d]+=m[i]*f
        X.append([[v/((n+1)*(n+2)) for v in row] for row in acc])
    return X

step=A(1)/64
order=16
class Flow:
    def __init__(self,x,v):
        # A first-exit argument encloses the trajectory for |dt|<=1/32.
        rad=A(1)/8
        wide=[[[z+plusminus(rad) for z in row] for row in w] for w in (x,v)]
        rest=series(*wide,order+2)
        assert all(abs(z)*2*step < rad for row in wide[1] for z in row)
        assert all(abs(z)*4*step < rad for row in rest[2] for z in row)
        X=series(x,v,order+1)
        self.poly=[]
        for l in range(3):
            # positions, velocities, accelerations. Last coefficient is the
            # Taylor remainder coefficient on the enclosing box of states.
            self.poly.append([[] for i in R])
            for i in R:
                for d in D:
                    self.poly[l][i].append([(X if n < order+2 else rest)[n][i][d]*
                       (1 if l==0 else n if l==1 else n*(n-1))
                       for n in range(l,order+3)])
    def at(self,t,n=2):
        assert abs(t)<2*step
        return [[[horner(self.poly[l][i][d],t) for d in D] for i in R] for l in range(n)]

flow=[]
state=initial
for j in range(47):
    flow.append(Flow(*state))
    state=flow[-1].at(step)
def state_at(t,n=2):
    k=min(len(flow)-1,max(0,round(float(t.mid())*64)))
    return flow[k].at(t-k*step,n)

# F(t,z) = sum m_i h(x_i-z). Return F and its two space and one time partials.
def geom(t,x,y,extra=False):
    st=state_at(t,3 if extra else 2)
    F=[A(0),A(0)]
    J=[[A(0) for _ in range(3)] for _ in D]
    aux=[]
    for i in R:
        d=sub(st[0][i],[x,y])
        r2=dot(d,d)
        assert r2>0
        mu=m[i]/(r2*r2.sqrt())
        for l in D:
            F[l]+=mu*d[l]
            for j in D:
                h=mu*(int(l==j)-3*d[l]*d[j]/r2)
                J[l][j]-=h
                J[l][2]+=h*st[1][i][j]
        if extra: aux.append((d,r2,mu,st[1][i],st[2][i]))
    return F,J,aux

# A chart solves F(p,z)=0: p=t, z=(x,y) or p=s=-x, z=(t,y).
def data(p,z,chart,extra=False):
    F,J,aux=geom(z[0],-p,z[1],extra) if chart else geom(p,*z,extra)
    M=Mat([[j[2 if chart else 0],j[1]] for j in J])
    B=col([-j[0] if chart else j[2] for j in J])
    return col(F),M,B,aux

def newton(p,z,chart):
    for _ in range(12):
        F,M,_,_=data(p,z,chart)
        step=M.solve(F)
        z=vec((col(z)-step).mid())
        if norm(step)<A("1e-22"):break
    return z

ident=Mat([[1,0],[0,1]])
def tube(lo,hi,guess,chart):
    # Predict a center that is affine in the parameter.
    mid=ball((lo+hi)/2)
    P=hull(ball(lo),ball(hi))
    z=newton(mid,guess,chart)
    F,M,B,_=data(mid,z,chart)
    A0=M.inv().mid()
    v=-(A0*B).mid()
    def pred(p): return vec(col(z)+v*(p-mid))
    _,M,B,_=data(P,pred(P),chart)
    # Mean value bound for F along the affine predictor.
    err=norm(A0*(F+(M*v+B)*(P-mid)))
    r=(3*err+A("1e-18")).abs_upper()
    def box(p):return [u+plusminus(r) for u in pred(p)]
    _,M,_,_=data(P,box(P),chart)
    if not norm(ident-A0*M)<A(1)/2:return None
    return box

def unique(p,z,z1,chart):
    # At panel boundaries, the combined box has at most one solution.
    _,M,_,_=data(p,[hull(a,b) for a,b in zip(z,z1)],chart)
    return norm(ident-M.mid().inv()*M)<A(1)/2

def refine(p,z,chart):
    # The known root in z stays inside each new enclosure.
    for _ in range(4):
        c=[x.mid() for x in z]
        F,_,_,_=data(p,c,chart)
        M=data(p,z,chart)[1]
        z=vec(col(c)-M.solve(F))
    return z

def derivatives(p,z):
    # Along s=-x, G_s + G_(t,y)*(t',y')=0. Differentiate once more.
    _,M,B,aux=data(p,z,1,True)
    dt,dy=vec(M.solve(-B))
    H=[A(0),A(0)]
    for d,r2,mu,v,acc in aux:
        w=[v[0]*dt+1,v[1]*dt-dy]
        dw=dot(d,w)
        for l in D:
            H[l]+=mu*((acc[l]-3*d[l]*dot(d,acc)/r2)*dt*dt+
                (15*dw**2/r2-3*dot(w,w))*d[l]/r2-6*dw*w[l]/r2)
    return dt, M.solve(-col(H))[0,0]

def advance(lo,hi,left,chart,records,depth=0):
    assert depth<32, (lo,hi,chart)
    try:
        box=tube(lo,hi,[z.mid() for z in left],chart)
        if box and unique(ball(lo),left,box(ball(lo)),chart):
            P=hull(ball(lo),ball(hi))
            if chart:
                dt,ddt=derivatives(P,box(P))
                if not ddt<0: raise ValueError()
            records.append((lo,hi,box))
            return box(ball(hi))
    except (ValueError,ZeroDivisionError,AssertionError):
        pass
    mid=(lo+hi)/2
    z=advance(lo,mid,left,chart,records,depth+1)
    return advance(mid,hi,z,chart,records,depth+1)

def trace():
    time,space=[],[]
    z=[A(0),A(0)]
    # At zero the exact field vanishes by the certificate in certify.py.
    for lo,hi in [(Q(0),Q(7,10)),(Q(7,10),Q(357,500))]:
        for i in range(64):
            z=advance(lo+(hi-lo)*i/64,lo+(hi-lo)*(i+1)/64,z,0,time)
        z=refine(ball(hi),z,0)
        print("t =",hi,"z =",*[v.str(14) for v in z])
        if hi==Q(7,10): assert dot(z,z)>A('0.03')**2
    print("Time panels:",len(time))
    sw=-z[0]
    # Continue with s=-x and certify the overlap at t=0.714.
    left=newton(A('0.045'),[A('.714'),A('.041')],1)
    # The first seed need not be a known root in this second chart.
    # Trace the entire chart and verify the connection below.
    ends=[Q('.045'),Q('.055959487'),Q('.055959488'),Q('.061')]
    join=False
    for lo,hi in zip(ends,ends[1:]):
        left=advance(lo,hi,left,1,space)
        left=refine(ball(hi),left,1)
        dt,ddt=derivatives(ball(hi),left)
        if hi==ends[1]:assert dt>0
        if hi==ends[2]:assert dt<0
    for a,b,B in space:
        if sw>ball(a) and sw<ball(b):
            join=unique(sw,[ball(Q('.714')),z[1]],B(sw),1)
        if ends[1]<=a and b<=ends[2]:
            # Enclose the maximum and the two leading Puiseux coefficients.
            S=hull(ball(a),ball(b))
            Z=B(S)
            t,y=Z
            _,ddt=derivatives(S,Z)
            _,M,H,_=data(S,Z,1)
            dy=M.solve(-H)[1,0]
            alpha=(-2/ddt).sqrt()
            assert A('.26709')<alpha and alpha<A('.26711')
            assert A('.70169')<dy and dy<A('.70170')
            assert A('.7157717217')<t and t<A('.7157717219')
            assert A('.04884119')<y and y<A('.04884120')
    assert join and sw<ball(ends[1])
    print("Space panels:",len(space))
    print("Matched charts. Strict concavity on the second chart.")
    print("Fold: .7157717217 < t < .7157717219")
    print("     -.055959488 < x < -.055959487, .04884119 < y < .04884120")
    print('Square root: .26709 < alpha < .26711, .70169 < dy/ds < .70170')
    return time,space
def companion():
    # A different real zero exists both before and after the fold.
    records=[]
    start,end=Q('.69'),Q('.725')
    seed=newton(ball(start),[A('.0036'),A('-.0046')],0)
    left=seed
    for lo,hi in [(start,Q('.70')),(Q('.70'),Q('.72')),(Q('.72'),end)]:
        left=advance(lo,hi,left,0,records)
        left=refine(ball(hi),left,0)
        print("Other zero at t =",hi,":",*[a.str(14) for a in left])
        if hi==Q('.72'):
            assert abs(left[0]-A('.00289590'))<A('1e-8')
            assert abs(left[1]+A('.00364588'))<A('1e-8')
    for lo,hi,B in records:
        x,y=B(hull(ball(lo),ball(hi)))
        assert x>0 and y<0
    return records
if __name__=="__main__":
    trace()
    companion()
