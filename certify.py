"""Section 7. Rigorous local certificates for the three planar examples.
Requires Python 3 and python-flint. Run without -O.
All 12 parameters in the certified boxes vary independently.
"""
from flint import arb as A, arb_mat as Mat, ctx
ctx.prec = 256
N = 12
if not __debug__:
    raise RuntimeError("Run with assertions enabled")
eye = [[A(int(i==j)) for j in range(N)] for i in range(N)]
I = Mat(eye)

class Dual:
    """Arb interval with first partial derivatives in the 12 parameters."""
    def __init__(self, value, gradient=None):
        self.x = A(value)
        self.d = [A(0)]*N if gradient is None else gradient
    def __neg__(self):
        return Dual(-self.x, [-a for a in self.d])
    def __add__(self, b):
        if not isinstance(b,Dual):
            return Dual(self.x+b, self.d)
        return Dual(self.x+b.x, [v+w for v,w in zip(self.d,b.d)])
    __radd__=__add__
    def __sub__(self,b):
        return self+(-b)
    def __rsub__(self,b):
        return (-self)+b
    def __mul__(self,b):
        if not isinstance(b,Dual):
            return Dual(self.x*b, [v*b for v in self.d])
        return Dual(self.x*b.x, [v*b.x+self.x*w for v,w in zip(self.d,b.d)])
    __rmul__=__mul__
    def __truediv__(self,b):
        if not isinstance(b,Dual):
            return Dual(self.x/b,[v/b for v in self.d])
        assert not b.x.contains(0)
        t=self.x/b.x
        return Dual(t,[(v-t*w)/b.x for v,w in zip(self.d,b.d)])
    def sqrt(self):
        assert self.x>0
        r=self.x.sqrt()
        return Dual(r,[v/(2*r) for v in self.d])

def field(p, top=4, rest=False):
    # Unit of distance: half the base. Axis parallel to the base.
    # Take the mean of the base masses as the mass unit.
    d,h,u,k,M,r,vx,vy,a,b,c,e = [Dual(y,eye[i]) for i,y in enumerate(p)]
    m=[M,1+r,1-r]
    X=[[[d,h],[1+u,-k],[u-1,-k]],[[vx,vy],[a,b],[c,e]]]
    eq=[sum(m[i]*X[1][i][l] for i in range(3)) for l in range(2)]
    # For each ordered difference Y keep Q=Y.Y, W=Q^(-3/2).
    # Index -1 denotes the origin. 2Q W' + 3Q' W = 0.
    series={}
    def coeff(i,j,n):
        Y,Q,W=series.setdefault((i,j),([],[],[]))
        Y.append([X[n][i][l]-(X[n][j][l] if j>=0 else 0) for l in range(2)])
        Q.append(sum(Y[a][l]*Y[n-a][l] for a in range(n+1) for l in range(2)))
        W.append(Dual(1)/(Q[0]*Q[0].sqrt()) if n==0 else
                 -sum((2*n+a)*Q[a]*W[n-a] for a in range(1,n+1))/(2*n*Q[0]))
        return [sum(Y[a][l]*W[n-a] for a in range(n+1)) for l in range(2)]
    for n in range(top+1):
        H=[coeff(i,-1,n) for i in range(3)]
        eq.extend(sum(m[i]*H[i][l] for i in range(3)) for l in range(2))
        if n>top-2: continue
        acc=[[Dual(0),Dual(0)] for i in range(3)]
        for i,j in [(0,1),(0,2),(1,2)]:
            f=coeff(i,j,n)
            for l in range(2):
                acc[i][l]-=m[j]*f[l]
                acc[j][l]+=m[i]*f[l]
        X.append([[z/((n+1)*(n+2)) for z in row] for row in acc])
    C_y=(M*h-2*k)/(M+2)
    if rest:
        # g_{3,y} is singular in the direction of a time shift. Replace it
        # with the first body's vertical velocity for the implicit chart.
        eq[9]=vy
        if top==6:
            assert not X[2][0][1].x.contains(0)  # initial vertical acceleration
    return Mat([[z.x] for z in eq[:N]]),Mat([z.d for z in eq[:N]]),[z.x for z in eq[N:]],C_y.x

def norm(B):
    assert all(v.is_finite() for v in B.entries())
    return max(sum(v.abs_upper() for v in row).abs_upper() for row in B.tolist())

def test(number,h,k,M,vx,a,b,verbose=True):
    # Each decimal is merely an initial guess.
    p=[A(z).mid() for z in (0,h,0,k,M,0,vx,0,a,b,a,'-'+b)]
    for _ in range(7):
        f,D,_,_=field(p,rest=number==1)
        step=D.solve(f)
        p=[(x-step[i,0]).mid() for i,x in enumerate(p)]
        # Choose a dyadic center invariant under reflection + time reversal.
        p[0]=p[2]=p[5]=p[7]=A(0)
        p[10]=p[8]
        p[11]=-p[9]
        if number==1:
            p[6:]=[A(0)]*6
    f,D,_,_=field(p,rest=number==1)
    B=D.inv().mid()
    radius=A(2)**(-92)
    box=[x+A(0,radius) for x in p]
    _,DB,tails,cy=field(box,6,rest=number==1)
    defect=norm(B*f)
    slope=norm(I-B*DB)
    assert defect < radius/4 and slope < A(1)/4
    assert box[1]>0 and box[3]>0
    assert box[4]>0 and abs(box[5])<1 and not cy.contains(0)
    # The Newton map y -> y - B F(y) contracts the closed box into itself.
    # The exact root is unique and the derivative is nonsingular there.
    # Symmetry of this box forces the exact symmetry of the root.
    if number==1:
        # The box is invariant also under pure time reversal, so v=0 exactly.
        assert all(x==0 for x in p[6:])
        lead=tails[3]   # t^6, y-component
    else:
        lead=tails[0]   # t^5, x-component
    assert lead.is_finite() and not lead.contains(0)
    # The physical zero is simple at the initial time.
    h,k,M = [box[i] for i in [1,3,4]]
    r2 = 1+k*k
    Jx = -M/h**3+2*(3/r2-1)/(r2*r2.sqrt())
    Jy = 2*M/h**3+2*(3*k*k/r2-1)/(r2*r2.sqrt())
    assert not (Jx*Jy).contains(0)
    if not verbose: return box
    print("Example",number)
    print("  h,k,M,vx,a,b (boxes):",*[box[i].str(22) for i in [1,3,4,6,8,9]])
    print("  correction / radius:",(defect/radius).str(5))
    print("  Lipschitz bound:",slope.str(5))
    print("  determinant of the field Jacobian at t=0:",(Jx*Jy).str(14))
    print("  center of mass, y:",cy.str(15))
    print("  field coefficient", "y6" if number==1 else "x5", lead.str(14))

if __name__=="__main__":
    test(1,"1.140540496","0.6205053736","0.9903977408","0","0","0")
    test(2,"1.108519011","0.8366756852","0.9276625235","-0.19010005","0.088174345","0.1428458")
    test(3,"1.543868302","0.4652942935","1.653144082","-0.41704209","0.34471533","0.54997506")
