"""Section 7. Search for inertial zeros of 3 bodies which are not the center of mass, by Newton's method (Levenberg-Marquardt)
from random starts. The zero is at the origin. Unknowns: 2 angles, 2 ratios of distances, and free velocities, with the masses given
by the balance and the other velocities by its first derivative. Equations: the next Taylor coefficients of the field.
python3 search.py plane|space|rest seed rounds
plane: all the planar motions, 8 unknowns, orders 2 to 5. space: 10 unknowns, orders 2 to 5.
rest:  planar motions, zero at rest with respect to the center of mass, 6 unknowns, orders 2 to 4."""
import sys, numpy as np, jax, jax.numpy as jnp
from functools import partial
jax.config.update("jax_enable_x64",True)
mode=sys.argv[1]; d=3 if mode=="space" else 2; free={"plane":4,"space":6,"rest":2}[mode]; top=4 if mode=="rest" else 5
def series(x0,v0,m,K):                          # Taylor coefficients of the field at the origin, along the motion
    X=[x0,v0]; I=jnp.array([0,0,1]); J=jnp.array([1,2,2]); D=[]; Q=[]; W=[]; P=[]; V=[]; g=[]
    def cube(Y,n,Q,W):
        Q.append(sum((Y[j]*Y[n-j]).sum(-1) for j in range(n+1)))
        W.append(Q[0]**-1.5 if n==0 else -sum((2*n+j)*Q[j]*W[n-j] for j in range(1,n+1))/(2*n*Q[0]))
    for n in range(K+1):
        D.append(X[n][I]-X[n][J]); cube(D,n,Q,W); cube(X,n,P,V)
        g.append(sum((m[:,None]*X[j]*V[n-j][:,None]).sum(0) for j in range(n+1)))
        f=sum(D[j]*W[n-j][:,None] for j in range(n+1)); a=jnp.zeros((3,d)).at[I].add(-m[J][:,None]*f).at[J].add(m[I][:,None]*f)
        if len(X)<n+3: X.append(a/((n+1)*(n+2)))
    return jnp.stack(g)
def Dh(x): r=jnp.linalg.norm(x); return (jnp.eye(d)-3*jnp.outer(x,x)/r**2)/r**3
def data(u):
    t2,t3,l2,l3=u[:4]; t=jnp.array([0.,t2,t3]); r=jnp.exp(jnp.array([0.,l2,l3])); r=r/jnp.max(r); e=jnp.stack([jnp.cos(t),jnp.sin(t),0*t][:d],1)
    P=jnp.array([jnp.sin(t3-t2),-jnp.sin(t3),jnp.sin(t2)]); m=P*jnp.sign(P.sum())*r**2; m=m/m.sum(); x=r[:,None]*e
    if mode=="rest":
        v1=u[4:]; A=jnp.block([[m[1]*jnp.eye(2),m[2]*jnp.eye(2)],[m[1]*Dh(x[1]),m[2]*Dh(x[2])]])
        w=-jnp.linalg.solve(A,jnp.concatenate([m[0]*v1,m[0]*Dh(x[0])@v1])); return x,jnp.stack([v1,w[:2],w[2:]]),m
    v=u[4:].reshape(2,d); v3=-jnp.linalg.solve(m[2]*Dh(x[2]),m[0]*Dh(x[0])@v[0]+m[1]*Dh(x[1])@v[1]); return x,jnp.concatenate([v,v3[None]]),m
res=lambda u,K: series(*data(u),K)[2:].reshape(-1)
RS=jax.jit(jax.vmap(partial(res,K=top))); JC=jax.jit(jax.vmap(jax.jacfwd(partial(res,K=top)))); R6=jax.jit(jax.vmap(partial(res,K=6))); info=jax.jit(jax.vmap(data))
g=np.random.default_rng(int(sys.argv[2])); N=4000; found=[]; starts=0
for rd in range(int(sys.argv[3])):
    t=np.sort(g.uniform(0,2*np.pi,(40*N,2)),1); t=t[(t[:,0]<np.pi)&(t[:,1]>np.pi)&(t[:,1]-t[:,0]<np.pi)][:N]; n=len(t); starts+=n
    u=np.c_[t,g.normal(size=(n,2))*.7,g.normal(size=(n,free))]; lam=np.full(n,1e-2); r=np.asarray(RS(u)); c=(r**2).sum(1)
    for it in range(150):
        J=np.asarray(JC(u)); A=np.einsum('nki,nkj->nij',J,J); b=np.einsum('nki,nk->ni',J,r); A=A+(lam[:,None]*(np.einsum('nii->ni',A)+1e-12))[:,:,None]*np.eye(4+free)
        s=np.clip(np.nan_to_num(np.linalg.solve(A,b[...,None])[...,0]),-.5,.5); nu=u-s; nr=np.asarray(RS(nu)); nc=(nr**2).sum(1); m=np.asarray(info(nu)[2])
        ok=(nc<c)&np.isfinite(nc)&(m.min(1)>0); u[ok]=nu[ok]; r=np.where(ok[:,None],nr,r); c=np.where(ok,nc,c); lam=np.where(ok,lam/5,lam*4).clip(1e-14,1e8)
    k=np.where(c<1e-20)[0]; x,v,m=map(np.asarray,info(u)); f=np.asarray(R6(u))
    for i in k: found.append([np.linalg.norm(m[i]@x[i]),np.linalg.norm(m[i]@v[i]),np.abs(f[i][3*d:4*d]).max(),np.abs(f[i][4*d:]).max(),*np.round(np.sort(m[i]),4),*np.round(np.sort(np.linalg.norm(x[i],axis=1)),4)])
F=np.array(found); far=F[F[:,0]>1e-3]; print(mode,"starts",starts,"solutions of the equations of orders 2 to",top,":",len(F),", center of mass at distance more than 0.001 from the zero:",len(far),", largest distance for the others %.1e"%F[F[:,0]<=1e-3][:,0].max())
key=2 if mode=="rest" else 3
print("smallest value among these %d of the coefficients of order%s of the field: %.1e"%(len(far),"s 5,6" if mode=="rest" else " 6",(np.maximum(far[:,2],far[:,3]) if mode=="rest" else far[:,3]).min()))
if mode=="rest":
    S={}
    for z in far: S.setdefault(tuple(np.round(z[4:7],3)),[]).append(z)
    for q,z in sorted(S.items(),key=lambda y: y[1][0][0]): print("masses",*q,"distances to the zero",*np.round(z[0][7:],3),"distance of the center of mass %.5f"%z[0][0],"found",len(z),"times, order 5: %.1e, order 6: %.1e"%(z[0][2],z[0][3]))
