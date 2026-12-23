"""Section 6. Test of the identity h b'' = -h b (K_nn + 3 psi'^2) + 2 L psi' on random planar motions of 3 bodies, with center of mass at (C,0).
Across the axis the positions are h e, along the axis C+a e+b n, with e,n orthonormal for the masses, e' = psi' n."""
import numpy as np
from scipy.integrate import solve_ivp
def run(seed):
    g=np.random.default_rng(seed); m=g.uniform(.5,2,3); M=m.sum(); C=.3; x=g.normal(size=(3,2)); v=g.normal(size=(3,2))*.5
    x+=np.array([C,0])-(m[:,None]*x).sum(0)/M; v-=(m[:,None]*v).sum(0)/M
    def K(x):
        k=np.zeros((3,3))
        for i in range(3):
            for j in range(3):
                if i!=j: s=np.linalg.norm(x[i]-x[j])**-3; k[i,i]+=m[j]*s; k[i,j]-=m[j]*s
        return k
    f=lambda t,y: np.r_[y[6:],(-K(y[:6].reshape(3,2))@y[:6].reshape(3,2)).ravel()]
    d=2e-3; T=np.arange(-3,4)*d+.05; s=solve_ivp(f,(0,.1),np.r_[x.ravel(),v.ravel()],rtol=1e-13,atol=1e-14,dense_output=True); ip=lambda f,g: (m*f*g).sum()
    B=[];PS=[];H=[]
    f1=np.array([1.,-1,0]); f1-=ip(f1,np.ones(3))/M; f1/=np.sqrt(ip(f1,f1)); f2=np.array([0,0,1.]); f2-=ip(f2,np.ones(3))/M; f2-=ip(f2,f1)*f1; f2/=np.sqrt(ip(f2,f2))
    for t in T:
        y=s.sol(t); X=y[:6].reshape(3,2); c1,c2=ip(X[:,1],f1),ip(X[:,1],f2); h=np.hypot(c1,c2); e=(c1*f1+c2*f2)/h; n=(-c2*f1+c1*f2)/h
        B.append(ip(X[:,0],n)); PS.append(np.arctan2(c2,c1)); H.append(h)
        if t==T[3]: k=K(X); Knn=ip(n,k@n); V=y[6:].reshape(3,2); L=ip(X[:,0],V[:,1])-ip(X[:,1],V[:,0])
    PS=np.unwrap(PS); B=np.array(B); d2=(2*B[0]-27*B[1]+270*B[2]-490*B[3]+270*B[4]-27*B[5]+2*B[6])/(180*d*d); p1=(-PS[0]+9*PS[1]-45*PS[2]+45*PS[4]-9*PS[5]+PS[6])/(60*d); h,b=H[3],B[3]
    return h*d2,-h*b*(Knn+3*p1**2)+2*L*p1
for s in range(6): print(*("%.7f"%z for z in run(s)))
