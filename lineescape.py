"""Section 6. Escape along a line, numerical check of lineproof.py. The limit shape is (-1,p,q) from Section 2. In the variable
tau = R'-1 the positions are y = v+tau d+tau^2 e+..., with d = (C' + b' gamma, C'' + a beta + b gamma) and H_1 = 0. We look for
common solutions (a,b,b') of H_2 = H_3 = 0 with (b,b') nonzero, for 0<p<1. Here C'=C''=0 only when b=b'=0."""
import numpy as np
from scipy.optimize import brentq, fsolve
def shape(p):
    q=brentq(lambda q: 1/(q-p)**2+p/(1+q)**2-q/(1+p)**2,1,60 if p>.99 else 10); m2=q-q**-2; m3=p**-2-p; m=np.array([p*m2+q*m3,m2,m3]); lam=m2/(1+p)**2+m3/(1+q)**2
    return np.array([-1,p,q]),m/lam
def series(a,b,b1,be,m,K):
    ga=np.array([be[1]-be[2],be[2]-be[0],be[0]-be[1]])/m; w=1/np.abs(be)**3; M=m.sum(); r=-(m*w*ga).sum()/(m*w).sum()
    Y=[np.c_[be,0*be],np.c_[r*b1+b1*ga,r*b+a*be+b*ga]]; I=[0,0,1]; J=[1,2,2]; D=[];Q=[];W=[];g=[];gQ=[];gW=[]
    cub=lambda P,n,Q,W: (Q.append(sum((P[j]*P[n-j]).sum(1) for j in range(n+1))),W.append(Q[0]**-1.5 if n==0 else -sum((2*n+j)*Q[j]*W[n-j] for j in range(1,n+1))/(2*n*Q[0])))
    for n in range(K+1):
        D.append(Y[n][I]-Y[n][J]); cub(D,n,Q,W); cub(Y,n,gQ,gW); g.append(sum((m[:,None]*Y[j]*gW[n-j][:,None]).sum(0) for j in range(n+1)))
        f=sum(D[j]*W[n-j][:,None] for j in range(n+1)); F=np.zeros((3,2))
        for k in range(3): F[I[k]]+=m[J[k]]*f[k]; F[J[k]]-=m[I[k]]*f[k]
        if n==0: assert np.abs(F-Y[0]).max()<1e-9
        if n>=1 and n<K: Y.append((Y[n]*(1-n*(n-1)/2)-F)/(n*(n+1)))
    return np.array(g),r
if __name__=="__main__":
    be,m=shape(.5); print("check, homographic motions (b=b'=0) have zero field:",np.abs(series(.7,0,0,be,m,5)[0]).max(), " H_1 for random data:",np.abs(series(.3,.2,-.4,be,m,3)[0][1]).max())
    g=np.random.default_rng(0); worst=9
    for p in np.r_[.02,.05,np.arange(.1,1,.05),.98]:
        be,m=shape(p); S=[]
        def f(u): h=series(u[0],u[1],u[2],be,m,3)[0]; return np.array([h[2][0],h[2][1],h[3][1]])
        for _ in range(400):
            u0=g.normal(size=3)*10**g.uniform(-1.5,1.5,3); s,info,ok,_=fsolve(f,u0,full_output=True,xtol=1e-13)
            if ok==1 and np.abs(f(s)).max()<1e-9*(1+np.abs(s).max()**3) and np.hypot(s[1],s[2])>1e-5 and not any(np.abs(s-t).max()<1e-5*(1+np.abs(s).max()) for t in S): S.append(s)
        o=[(np.round(s,3).tolist(),float('%.3g'%series(*s,be,m,3)[0][3][0])) for s in S if s[1]>=0]
        print("p %.2f q %.3f"%(p,be[2]),"solutions (a,b,b') of 3 equations and the 4th one:",o[:6],flush=True)
