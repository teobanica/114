"""Sections 2-4. Algebraic identities, rational bounds and plot coordinates.
Only the optional drawings use floating point. Run with assertions enabled.
"""
from fractions import Fraction as Q
import math
from pathlib import Path
import sympy as sp

if not __debug__:
    raise RuntimeError("Run without -O")

def shape(u):
    v=u**3*(u*u+3*u+3)
    return (1-u**3)*(1+u)**2/v, (1+3*u+3*u*u)/v

def ratio(p,q):
    return p*p*(q**3-1)/((q-p)*(p+q+p*p*q*q))

def L(p,q):
    return (p*p+p*q+q*q)/(p+q+p*p*q*q)

def mass(p,q):
    h=L(p,q)
    return h/(1+h)

def slope(u):
    # q = (1+u)(1+p)-1 with A = 1/(1+p) = n/d.
    d=u**4+2*u**3+u**2+2*u+1
    n=u**3*(u*u+3*u+3)
    return 1+u-n*d/((5*u**4+12*u**3+9*u*u)*d-n*(4*u**3+6*u*u+2*u+2))

def critical(u):
    p,q=shape(u)
    return q*(2*p+q)*(1-p**3)*slope(u)-p*(p+2*q)*(q**3-1)

def identities():
    p,q,u=sp.symbols('p q u')
    def zero(expr):
        assert sp.factor(expr)==0
    a,b=q-q**-2,p**-2-p
    r=ratio(p,q)
    h=L(p,q)
    zero(r-a/(a+b))
    zero(h-p*r-q*(1-r))
    zero(h/r-p-(p**-2-p)/(1-q**-3))
    zero(h/(1-r)-q-p*(q-q**-2)/(p**-2-p))
    D=lambda x:x+1/(1+x)
    G=p+q+p*q+1/p+1/q+(1/p+1/q)**2
    v=(q-p)/(1+p)
    zero((h-1)/(r*(1-r))-v**2/(1+v)*G/(D(p)*D(q)))
    zero(G/D(q)-1-p*(1+q)/D(q)-(1/p+(1/p+1/q)**2+1/(q*(1+q)))/D(q))
    k=(p+q+p*p*q*q)**2
    zero(k*h.diff(p)+p*(p+2*q)*(q**3-1))
    zero(k*h.diff(q)-q*(2*p+q)*(1-p**3))
    x,y=shape(u)
    d=u**4+2*u**3+u**2+2*u+1
    A=u**3*(u*u+3*u+3)/d
    zero(A*(1+x)-1)
    zero(slope(u)*x.diff(u)-y.diff(u))
    T=9*u**6+45*u**5+112*u**4+151*u**3+112*u**2+45*u+9
    zero(d**3*A.diff(u,2)-2*u*(1-u)*T)
    # Section 3, squared sides a,b,c. Compute the antisymmetric part
    # directly using the Gram matrix and the relation between the masses.
    a,b,c,A,B,C,m,n,l=sp.symbols('a b c A B C m n l')
    gram=sp.Matrix([[1,1-c/2,1-b/2],[1-c/2,1,1-a/2],[1-b/2,1-a/2,1]])
    v1,v2,v3=sp.eye(3).columnspace()
    B1=n*C*(v1-v2)+l*B*(v1-v3)
    B2=m*C*(v2-v1)+l*A*(v2-v3)
    z=2*((gram*B2)[0]-(gram*B1)[1])
    zero(z.subs(m,n+l*(b-a)/c)-l*((b-c)*A+(c-a)*B+(a-b)*C))
    # Section 3, ratio of the squared frequencies.
    mu=sp.symbols('mu', positive=True)
    F=(mu+2/(2-mu)**sp.Rational(3,2))/(2+mu)
    zero((2+mu)**2*F.diff(mu)-2-(2+5*mu)/(2-mu)**sp.Rational(5,2))
    print("Mass identities, slope, convexity, triangle and frequency checks passed.")

def bisect(func,a,b,n=75):
    assert func(a)<0<func(b)
    for _ in range(n):
        c=(a+b)/2
        if func(c)<0: a=c
        else: b=c
    return a,b

def bounds():
    a,b=Q('0.82073369671'),Q('0.82073369672')
    assert critical(a)<0<critical(b)
    p,q=shape(a)
    x,y=shape(b)
    assert 0<x<p<1<y<q
    assert Q('0.5789877737')<mass(p,y)<mass(x,q)<Q('0.5789877739')
    print("Maximum mass fraction between 0.5789877737 and 0.5789877739.")
    # All comparisons below use rational arithmetic before printing.
    for title,func in (("Crossing",lambda u:1-2*ratio(*shape(u))),("Maximum",critical)):
        a,b=bisect(func,Q('0.70'),Q('0.99'))
        p,q=shape(a)
        x,y=shape(b)
        assert mass(x,q)-mass(p,y)<Q(1,10**18)
        if title=="Crossing":
            assert Q('0.56350447')<mass(p,y)<mass(x,q)<Q('0.56350448')
            assert Q('2.58194845')<x+y<p+q<Q('2.58194846')
            print("Exceptional ratio between 2.58194845 and 2.58194846.")
        vals=(a,p,q,ratio(p,q),mass(p,q))
        print(title,"u,p,q,r,M:",*(f"{float(z):.12f}" for z in vals))

def completions():
    # Keep a=1 at 0 and b=2 at 1. 'order' reads from the heavy end.
    def values(order,u):
        p,q=shape(u)
        r=ratio(p,q)
        h=L(p,q)
        m=dict(zip(order,(h,r,1-r)))
        x=dict(zip(order,(-1,p,q)))
        d=x['b']-x['a']
        return (m['b']/m['a'],m['c']/m['a'],(x['c']-x['a'])/d,-x['a']/d)
    print("Four completions for the pair 1, 2 (c, x_c, zero):")
    for order,rs in [('bca',('0.47277','0.442787','0.636188')),
                     ('bac',('0.62236','-0.747199','0.423750')),
                     ('cba',('3.61575','2.350715','1.587061')),
                     ('cab',('4.06382','-1.262204','-0.443014'))]:
        sign=1 if order in ('cab','bac') else -1
        a,b=bisect(lambda u:sign*(values(order,u)[0]-2),Q('0.72'),Q('0.82'))
        for u in (a,b):
            vals=values(order,u)
            for x,y,n in zip(vals[1:],rs,(5,6,6)):
                assert abs(x-Q(y))<Q(1,2*10**n)
        print(order,*(f"{float(z):.10f}" for z in vals[1:]))


def coords(name,points):
    return '\\def\\'+name+'{\n'+''.join(
        ('\n' if i>0 and i%5==0 else '')+'(%.5f,%.5f)'%(x,y) for i,(x,y) in enumerate(points))+'}\n'

def plot():
    # r is the fraction of the smaller pair carried by the middle body.
    u0=sum(bisect(lambda u:1-shape(u)[0],Q(2,3),Q(3,4)))/2
    samples=[]
    for j in range(101):
        u=1-(1-u0)*j/100
        x,y=shape(u)
        samples.append((float(ratio(x,y)),float(mass(x,y))))
    samples[-1]=(1.,.5)
    v=math.sqrt(3)/2
    graph=[(11*r,44*(z-0.5)) for r,z in samples]
    # Coordinates relative to the center of the simplex.
    arc=[((1-2*r)*(1-z)/2,v*(z-1/3)) for r,z in samples]
    out=coords('massgraph',graph)+coords('massarc',arc)
    # Axis projections of the motion in the two orthogonal planes.
    for n,rho,turns in [('closed',1.5,2),('dense',math.sqrt(2),10)]:
        def sq(mu):
            return (mu+2/(2-mu)**1.5)/(2+mu)
        a,b=0.,1.99
        for _ in range(54):
            m=(a+b)/2
            if sq(m)<rho**2: a=m
            else: b=m
        print(n,"mu = %.12f, rho = %.12f"%(m,rho))
        count=48*turns
        out+=coords(n+'curve',[(math.cos(t),math.cos(rho*t+math.pi/5))
              for t in (2*math.pi*j/48 for j in range(count+1))])
    Path('massplots.tex').write_text(out)

if __name__=="__main__":
    identities()
    bounds()
    completions()
    plot()
