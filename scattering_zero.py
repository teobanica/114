"""Section 5. Exact Taylor identities for an inertial zero of a scattering Newtonian triple.
Run with Python 3 and SymPy. All calculations are symbolic over the reals.
The independent variable is tau = R' - 1, for R'' = -1/R^2 and R'^2=1+2/R.
We write y=x/R = v + d*tau + e*tau^2 + f*tau^3 + o(tau^3).
The force unit is Gm=sqrt(3), with |v_i|=1 at the vertices of a regular triangle.
"""
import sympy as s

p,q,w,a,b,L,alpha,beta,r = s.symbols('p q w a b L alpha beta r',real=True)
v = s.Matrix([[1,0,0],[-s.Rational(1,2),s.sqrt(3)/2,0],
              [-s.Rational(1,2),-s.sqrt(3)/2,0]]).T
A = s.Matrix([[alpha,beta-w],[beta+w,-alpha],[a,b]])
d = s.Matrix([p,q,r])*s.ones(1,3) + A*v[:2,:]

def tidy(M):
    return M.applyfunc(s.expand)

def invcube_force_coeff(x):
    """Coefficient of tau^n in x/(x.x)^(3/2), n=len(x)-1.
    For Q=x.x and W=Q^(-3/2), the recurrence uses 2Q W' + 3Q' W = 0.
    """
    n = len(x)-1
    Q = [s.expand(sum(x[j].dot(x[i-j]) for j in range(i+1))) for i in range(n+1)]
    W = [Q[0]**s.Rational(-3,2)]
    for i in range(1,n+1):
        W.append(s.expand(-sum((2*i+j)*Q[j]*W[i-j] for j in range(1,i+1))/(2*i*Q[0])))
    return tidy(sum((W[n-j]*x[j] for j in range(n+1)),s.zeros(3,1)))

def force(Y):
    F = s.zeros(3,3)
    for i,j in [(0,1),(0,2),(1,2)]:
        u = s.sqrt(3)*invcube_force_coeff([X[:,i]-X[:,j] for X in Y])
        F[:,i] += u
        F[:,j] -= u
    return tidy(F)

def field(Y):
    return tidy(sum((invcube_force_coeff([X[:,i] for X in Y]) for i in range(3)),s.zeros(3,1)))

def zero(expr):
    assert s.expand(expr)==0, s.factor(expr)

assert force([v])==v
assert field([v])==s.zeros(3,1)
H1=field([v,d])
linear=s.solve(list(H1),(alpha,beta,r),dict=True)[0]
assert linear == {alpha:-p/3,beta:q/3,r:0}
print('H1=0 gives',linear)
d=d.subs(linear)
# (tau+tau^2/2)y''=y-F(y)
e=tidy((d-force([v,d]))/2)
f=tidy(-force([v,d,e])/6)
H2=field([v,d,e])
H3=field([v,d,e,f])
zero(H2[2]+3*(a*p+b*q))
print('H2 normal = -3*(a*p+b*q)')

# Under the temporary assumption c=p+iq != 0 the normal relation gives
# (a,b) = L*(-q,p).  Use the complex plane only to abbreviate two real equations.
def planar(H):
    return H[0]+s.I*H[1]
c=p+s.I*q
R2=p*p+q*q
D=40+9*L**2
sub={a:-L*q,b:L*p}
eq2=D*s.conjugate(c)**2+(3+24*s.I*w)*c
eq3z=L*((32+9*L**2)*s.im(s.expand(c**3))-48*w*R2)
eq3=((128+72*L**2)*R2+288*w*w-9-216*s.I*w)*c-(
    453+27*L**2+s.I*(1536+108*L**2)*w)*s.conjugate(c)**2
zero(8*planar(H2).subs(sub)-eq2)
zero(-8*H3[2].subs(sub)-eq3z)
zero(-96*planar(H3).subs(sub)-eq3)
print('Verified the planar H2, normal H3 and planar H3 formulas.')

# By eq2, Im(c^3)=24*w*R2/D. The normal H3 equation implies L*w=0.
zero((32+9*L**2)*24 - 48*D + 24*(48+9*L**2))
# By eq2, D*conj(c)^2/c=-(3+24*i*w).  Apply this to D*eq3/c.
P=(128+72*L**2)*R2+288*w*w-9-216*s.I*w
B=453+27*L**2+s.I*(1536+108*L**2)*w
reduced=s.expand(D*P+B*(3+24*s.I*w))
zero(s.im(reduced).subs(L,0)-40*171*w)
zero(reduced.subs(w,0)-D*(128+72*L**2)*R2-999)
print('L*w=0. If L=0 then Im(eq3/c)=171*w, hence w=0 in every case.')
print('At w=0, D*eq3/c=D*(128+72*L^2)*|c|^2+999>0. Necessarily c=0.')
