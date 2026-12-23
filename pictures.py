"""Section 2, collinear family. Section 7, the three moving bodies.
The gravitational zeros are traced separately in fold.py and figure.py.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
def q(p): return brentq(lambda q: 1/(q-p)**2+p/(1+q)**2-q/(1+p)**2,1,4)
print("curve q(p):"," ".join("(%.3f,%.3f)"%(p,q(p)) for p in np.linspace(.001,.999,21)))
for p in (.1,.3,.5,.7,.9): z=q(p); m2=z-z**-2; m3=p**-2-p; m1=p*m2+z*m3; s=m1+m2+m3; print("p %.1f q %.4f masses divided by their sum %.4f %.4f %.4f"%(p,z,m1/s,m2/s,m3/s))
from nearmisses import eq, data, findroot
x,v,m=[np.array(z,dtype=float) for z in data(*findroot(eq,(1.5438683,.46529429,.34471533)))]
def f(t,y):
    x=y[:6].reshape(3,2); d=x[:,None]-x[None]; r=np.linalg.norm(d,axis=2)+np.eye(3); return np.r_[y[6:],-((m[None,:]/r**3)[...,None]*d).sum(1).ravel()]
T=3.; s1=solve_ivp(f,(0,T),np.r_[x.ravel(),v.ravel()],rtol=1e-12,atol=1e-13,dense_output=True); R=np.array([-1,1])
def pos(t):                                   # the motion is symmetric: time reversal is the reflection in the vertical axis
    if t>=0: return s1.sol(t)[:6].reshape(3,2)
    y=pos(-t); return np.array([y[0]*R,y[2]*R,y[1]*R])
tt=np.linspace(-T,T,61)
for i in range(3): print("body %d"%(i+1)," ".join("(%.2f,%.2f)"%tuple(pos(t)[i]) for t in tt))
print("center of mass (%.4f,%.4f)"%tuple(m@x/m.sum()))

# Section 7. Demonstrate the numerical jump, never used to plot the path.
# Starting each time with the previous root can switch branches at a fold.
def iterate(z, bodies):
    for _ in range(30):
        d = bodies-z
        r = np.linalg.norm(d,axis=1)
        g = (d*(m/r**3)[:,None]).sum(0)
        J = -(m/r**3).sum()*np.eye(2)+3*np.einsum('n,ni,nj->ij',m/r**5,d,d)
        z = z-np.linalg.solve(J,g)
    return z
z = np.zeros(2)
print("Diagnostic only. Newton iterates below do not describe one continuous branch.")
for t in np.linspace(0,T,301)[1:73]:
    z = iterate(z,pos(t))
    if t >= 0.699:
        print("t %.2f   (% .8f,% .8f)"%(t,*z))
