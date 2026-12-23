"""Section 6. Escape along a line, exactly. The limiting velocities are beta=(-1,p,q), with the masses of the collinear family, 0<p<1<q,
normalized such that K beta=beta, with K gamma=lambda gamma. In the variable tau the positions along and across the line are
beta+tau b' g+..., tau (a beta+b g)+..., with g=gamma-const orthogonal to w. The balance of order 2 leaves the cases
(1) b=0, b'=2 kappa/3, and (2) b'=-kappa/6, b^2=5 kappa^2/18. The script computes the balance of order 3 as a rational function
of p,q, and shows with resultants and Sturm sequences that it fails for all 0<p<1. Needs python-flint."""
from flint import fmpz_mpoly_ctx, Ordering, fmpz_poly, fmpq, arb, ctx as fctx
R=fmpz_mpoly_ctx.get(('p','q'),Ordering.lex); P,Q_=R.gens()
class F:                      # rational functions in p,q
    def __init__(s,n,d=None):
        n=n if hasattr(n,'degrees') else R.constant(int(n)); d=R.constant(1) if d is None else d
        g=n.gcd(d) if n!=0 else d; s.n,s.d=n//g,d//g
    def __add__(s,o): o=fr(o); return F(s.n*o.d+o.n*s.d,s.d*o.d)
    __radd__=__add__
    def __neg__(s): return F(-s.n,s.d)
    def __sub__(s,o): return s+(-fr(o))
    def __rsub__(s,o): return fr(o)-s
    def __mul__(s,o): o=fr(o); return F(s.n*o.n,s.d*o.d)
    __rmul__=__mul__
    def __truediv__(s,o): o=fr(o); return F(s.n*o.d,s.d*o.n)
    def __rtruediv__(s,o): return fr(o)/s
    def __pow__(s,k): return F(s.n**k,s.d**k) if k>=0 else F(s.d**-k,s.n**-k)
def fr(x): return x if isinstance(x,F) else F(x)
p,q=F(P),F(Q_); half=F(1)/2; R3=range(3)
be=[F(-1),p,q]; r=[F(1),p,q]; m2=q-1/q**2; m3=1/p**2-p; m1=p*m2+q*m3; lam=m2/(1+p)**2+m3/(1+q)**2
m=[x/lam for x in (m1,m2,m3)]; dist={(0,1):1+p,(0,2):1+q,(1,2):q-p}
ga=[(be[1]-be[2])/m[0],(be[2]-be[0])/m[1],(be[0]-be[1])/m[2]]; w=[1/x**3 for x in r]
W=lambda f: sum((m[i]*w[i]*f[i] for i in R3),F(0)); T=lambda f,h: sum((m[i]*be[i]/r[i]**5*f[i]*h[i] for i in R3),F(0))
U=lambda f,h,k: sum((m[i]/r[i]**5*f[i]*h[i]*k[i] for i in R3),F(0))
c=-W(ga)/W([F(1)]*3); g=[x+c for x in ga]; L=sum(((m[i]+m[j])/dist[i,j]**3 for i,j in dist),F(0))-1; kap=W(ga)*L/T(g,g)
def order3(a,b,B):            # balance of order 3, along and across the line
    dl=[B*x for x in g]; dt=[a*x+b*y for x,y in zip(be,g)]; el=[B*(g[i]+2*L*ga[i])*half for i in R3]; et=[b*(g[i]-L*ga[i])*half for i in R3]
    Fl=Ft=F(0)
    for (i,j),x in dist.items():
        D=lambda f: f[i]-f[j]; k=m[i]*m[j]*(w[i]-w[j])
        Fl+=k*(-2*D(el)/x**3-3*D(dl)**2/x**4+3*half*D(dt)**2/x**4); Ft+=k*(D(et)/x**3+3*D(dt)*D(dl)/x**4)
    return Fl/3+6*T(dl,el)-3*T(dt,et)-4*U(dl,dl,dl)+6*U(dl,dt,dt), -Ft/6-3*T(dt,el)-3*T(et,dl)+6*U(dt,dl,dl)-3*half*U(dt,dt,dt)
curve=(1+P)**2*(1+Q_)**2+P*(1+P)**2*(Q_-P)**2-Q_*(Q_-P)**2*(1+Q_)**2
def uni(f,var):               # polynomial in one variable
    out={}
    for e,co in f.to_dict().items(): assert e[1-var]==0; out[e[var]]=int(co)
    return fmpz_poly([out.get(i,0) for i in range(max(out,default=0)+1)])
def sturm(f,x,y):             # number of different real roots in ]x,y], rational x,y
    from flint import fmpq_poly
    f=fmpq_poly(f); f=f//f.gcd(f.derivative()); S=[f,f.derivative()]
    while S[-1]!=0: S.append(-(S[-2]%S[-1]))
    def v(t): s=[z for z in (h(t) for h in S[:-1]) if z!=0]; return sum((s[i]>0)!=(s[i+1]>0) for i in range(len(s)-1))
    return v(x)-v(y)

def divisible(x): return divmod(x.n,curve)[1]==0
def coefficients(B):
    """order 3 as a polynomial in a,b: along = c0+c1 a^2+c2 ab+c3 b^2, across = e1 a+e2 b+e3 a^3+e4 a^2 b+e5 a b^2+e6 b^3"""
    O=lambda a,b: order3(F(a),F(b),B); o={k:O(*k) for k in ((0,0),(1,0),(0,1),(1,1),(2,0),(0,2),(1,-1))}
    c0=o[0,0][0]; c1=o[1,0][0]-c0; c3=o[0,1][0]-c0; c2=o[1,1][0]-c0-c1-c3
    e3=(o[2,0][1]-2*o[1,0][1])/6; e1=o[1,0][1]-e3; e6=(o[0,2][1]-2*o[0,1][1])/6; e2=o[0,1][1]-e6
    s,d=o[1,1][1],o[1,-1][1]; e5=(s+d)/2-e1-e3; e4=(s-d)/2-e2-e6
    return (c0,c1,c2,c3),(e1,e2,e3,e4,e5,e6)
def positive_check(name,x):
    """x has no zeros and no poles on the curve, for 0<p<1"""
    deg=[]
    for f,_ in list(x.n.factor()[1])+list(x.d.factor()[1]):
        u=uni(f.resultant(curve,'q'),0); assert u!=0; n=sturm(u,fmpq(0),fmpq(1))-(1 if u(1)==0 else 0); assert n==0,(name,f.degrees()); deg.append(int(u.degree()))
    print(name,"has no zeros and no poles for 0<p<1, degrees of the resultants in p:",deg)
if __name__=="__main__":
    assert divisible(sum((m[i]*be[i]*w[i] for i in R3),F(0))) and divisible(sum((m[i]*be[i] for i in R3),F(0))); print("the limit shape has center of mass and field zero at the origin")
    positive_check("<w,gamma>",W(ga)); positive_check("lambda",L); positive_check("T(g,g)",T(g,g))
    c,e=coefficients(2*kap/3); assert divisible(c[1]); print("case 1: along the line there is no a^2 term"); positive_check("case 1, along the line",c[0])
    c,e=coefficients(-kap/6); b2=5*kap*kap/18; assert divisible(c[1]) and divisible(e[2]) and divisible(e[3]); print("case 2: both balances are linear in a")
    # c0+c3 b^2+c2 ab=0 and a(e1+e5 b^2)+b(e2+e6 b^2)=0: elimination of a
    N=(c[0]+c[3]*b2)*(e[0]+e[4]*b2)-c[2]*b2*(e[1]+e[5]*b2); positive_check("case 2, after elimination of a",N)
