"""Section 7. The 3 near misses: 3 bodies in a plane, zero at the origin at rest with respect to the center of mass, field at the origin with
zero derivatives up to order 4. All of them have a symmetric triangle, with velocities reversed by the symmetry.
Bodies (0,h) of mass M, (1,-k) and (-1,-k) of mass 1, with velocities (u,0), (a,b), (a,-b). High precision, G=1."""
from mpmath import mp, mpf, sqrt, findroot, nstr
mp.dps=40
def taylor(x0,v0,m,K):
    X=[[list(map(mpf,p)) for p in x0],[list(map(mpf,p)) for p in v0]]; d=len(x0[0]); pr=[(0,1),(0,2),(1,2)]
    def cube(P,n,W,Q):
        Q.append(sum(sum(P[j][k]*P[n-j][k] for k in range(d)) for j in range(n+1)))
        W.append(Q[0]**mpf(-1.5) if n==0 else -sum((2*n+j)*Q[j]*W[n-j] for j in range(1,n+1))/(2*n*Q[0]))
    D={p:[] for p in pr}; WQ={p:([],[]) for p in pr}; w=[([],[]) for _ in range(3)]; g=[]
    for n in range(K+1):
        for (i,j) in pr: D[i,j].append([X[n][i][k]-X[n][j][k] for k in range(d)]); cube(D[i,j],n,*WQ[i,j])
        for i in range(3): cube([X[l][i] for l in range(n+1)],n,*w[i])
        g.append([sum(m[i]*X[l][i][k]*w[i][0][n-l] for i in range(3) for l in range(n+1)) for k in range(d)])
        a=[[mpf(0)]*d for _ in range(3)]
        for (i,j) in pr:
            f=[sum(D[i,j][l][k]*WQ[i,j][0][n-l] for l in range(n+1)) for k in range(d)]
            for k in range(d): a[i][k]-=m[j]*f[k]; a[j][k]+=m[i]*f[k]
        if len(X)<n+3: X.append([[c/((n+1)*(n+2)) for c in p] for p in a])
    return g
def data(h,k,a):
    r=sqrt(1+k*k); M=2*k*h*h/r**3; u=-2*a/M       # center of mass at rest
    # first derivative of the field, component across the axis: M u/h^3 + 2 (a-3(a-k b)/r^2)/r^3 = 0
    b=(a-3*a/r**2+M*u/h**3*r**3/2)/(-3*k/r**2); return [[0,h],[1,-k],[-1,-k]],[[u,0],[a,b],[a,-b]],[M,mpf(1),mpf(1)]
def eq(h,k,a): g=taylor(*data(h,k,a),4); return g[2][1],g[3][0]/a,g[4][1]
def eq0(h,k): g=taylor(*data(h,k,mpf(0)),4); return g[2][1],g[4][1]
def show(h,k,a):
    x,v,m=data(h,k,a); g=taylor(x,v,m,6); T=sum(m); S=sum(m[i]*(v[i][0]**2+v[i][1]**2) for i in range(3))/2; r=sqrt(1+k*k)
    U=2*m[0]/sqrt(1+(h+k)**2)+mpf(1)/2; L=sum(m[i]*(x[i][0]*v[i][1]-x[i][1]*v[i][0]) for i in range(3))
    print("h %s k %s M %s"%tuple(nstr(z,10) for z in (h,k,m[0])),"velocities u %s a %s b %s"%tuple(nstr(z,8) for z in (v[0][0],v[1][0],v[1][1])),"center of mass %s"%nstr((m[0]*h-2*k)/T,8),"energy %s angular momentum %s"%(nstr(S-U,6),nstr(L,6)))
    print("   field, orders 0..6:",[(nstr(c[0],4),nstr(c[1],4)) for c in g])
if __name__=="__main__":
    h,k=findroot(eq0,(1.13,.62)); show(h,k,mpf(0))
    import random; random.seed(1); S=[]
    for _ in range(300):
        s=(random.uniform(.5,2),random.uniform(.2,1.5),random.uniform(.05,1))
        try: h,k,a=findroot(eq,s,tol=1e-25,maxsteps=40)
        except Exception: continue
        if 0<h<20 and 0<k<20 and abs(a)>1e-6 and abs(data(h,k,a)[2][0]*h-2*k)>1e-6 and all(abs(h-z[0])+abs(k-z[1])>1e-8 for z in S): S.append((h,k,a)); show(h,k,abs(a))
