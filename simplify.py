"""Section 6. Exact univariate certificate for collinear escape.
Run python simplify.py with python-flint installed and assertions enabled.
All arithmetic is in Q(u). The final checks include the two substitutions
in the cubic field identities, evaluated directly on the three pairs.
"""
from flint import fmpz_poly as Poly
from itertools import combinations
from math import comb
if not __debug__: raise RuntimeError('Run without -O')

class F:
    """A reduced quotient of two integer polynomials."""
    def __init__(self, n, d=1):
        n, d = Poly(n), Poly(d)
        assert d != 0
        g = n.gcd(d)
        if d.leading_coefficient() < 0:
            g = -g
        self.n, self.d = n//g, d//g

    def __neg__(s): return F(-s.n, s.d)
    def __add__(s, t):
        t = rat(t)
        return F(s.n*t.d+s.d*t.n, s.d*t.d)
    __radd__ = __add__
    def __sub__(s, t): return s+(-rat(t))
    def __rsub__(s, t): return rat(t)-s
    def __mul__(s, t):
        t = rat(t)
        return F(s.n*t.n, s.d*t.d)
    __rmul__ = __mul__
    def __truediv__(s, t):
        t = rat(t)
        return F(s.n*t.d, s.d*t.n)
    def __rtruediv__(s, t): return rat(t)/s
    def __pow__(s, k): return F(s.n**k, s.d**k)

def rat(t): return t if isinstance(t, F) else F(t)

u = F([0,1])
p = (1/u**2-u)/(1+u-1/(1+u)**2)
q = u+(1+u)*p
assert (1/(q-p)**2+p/(1+q)**2-q/(1+p)**2).n == 0
I = range(3)
pairs = list(combinations(I, 2))
x, r = [F(-1), p, q], [F(1), p, q]
m2, m3 = q-1/q**2, 1/p**2-p
scale = m2/(1+p)**2+m3/(1+q)**2
m = [z/scale for z in (p*m2+q*m3, m2, m3)]
w = [1/z**3 for z in r]
g = [(x[(i+1)%3]-x[(i+2)%3])/m[i] for i in I]   # gamma
def W(y): return sum(m[i]*w[i]*y[i] for i in I)
def T(y,z): return sum(m[i]*w[i]*y[i]*z[i]/x[i] for i in I)
def U(y,z,v): return sum(m[i]*y[i]*z[i]*v[i]/r[i]**5 for i in I)
k = [z-W(g)/W([1]*3) for z in g]
L = sum((m[i]+m[j])/(x[j]-x[i])**3 for i,j in pairs)-1
for y, eigen in [(x,1),(g,L)]:
    for i in I:
        Ky = sum(m[j]*(y[i]-y[j])/(x[max(i,j)]-x[min(i,j)])**3
                 for j in I if i != j)
        assert (Ky-eigen*y[i]).n == 0
assert W(x).n == W(k).n == 0
A, D, E = T(k,k), T(k,g), U(k,k,k)
H = sum(m[i]*m[j]*(w[i]-w[j])*(g[i]-g[j])**2/(x[j]-x[i])**4
        for i,j in pairs)
kap = L*W(g)/A
X = (30-12*L)*A-12*H+72*L*D-32*kap*E
Y = (51*L-465)*A+51*H+369*L*D-89*kap*E

def cubic(a,b,c):
    """The two third-order field coefficients divided by kappa^2.
    Inputs are the paper's a,b,c divided by kappa.
    """
    a,b,c = a*kap,b*kap,c*kap
    d = [a*z for z in k]
    v = [b*k[i]+c*x[i] for i in I]
    f = [a*(k[i]+2*L*g[i])/2 for i in I]
    h = [b*(k[i]-L*g[i])/2 for i in I]
    J = K = F(0)
    for i,j in pairs:
        t = x[j]-x[i]
        delta = lambda y: y[i]-y[j]
        z = m[i]*m[j]*(w[i]-w[j])
        J += z*(-2*delta(f)/t**3+(-3*delta(d)**2+3*delta(v)**2/2)/t**4)
        K += z*(delta(h)/t**3+3*delta(d)*delta(v)/t**4)
    return ((J/3+6*T(d,f)-3*T(v,h)-4*U(d,d,d)+6*U(d,v,v))/kap**2,
            (-K/6-3*T(d,h)-3*T(v,f)+6*U(d,d,v)-3*U(v,v,v)/2)/kap**2)

# A polynomial of degree at most 3 in normalized c is fixed by four values.
for c in range(4):
    assert (27*cubic(F(2,3),0,c)[0]-X).n == 0
    def test(b):
        phi, psi = cubic(F(-1,6),b,c)
        return 864*b*phi-540*psi-b*Y
    # In b, test has degree at most 3. Its even part and its odd part
    # divided by b are affine in b^2. Interpolate each at b^2=5/18.
    v = {i: test(i) for i in (-2,-1,1,2)}
    for sign in (-1,1):
        w1 = v[1]+sign*v[-1]
        w4 = (v[2]+sign*v[-2])/(2 if sign == -1 else 1)
        assert (67*w1-13*w4).n == 0   # (4-5/18), (5/18-1)
print("Both third-order reductions verified.")

def positive(f):
    """All coefficients of (1+t)^degree f(t/(1+t)), up to common sign."""
    n = f.degree()
    co = [sum(f[j]*comb(n-j,i-j) for j in range(i+1)) for i in range(n+1)]
    assert all(v*co[0] > 0 for v in co)
    return n, co[0]

for name,z in [('X/A',X/A),('Y/A',Y/A)]:
    n,a = positive(z.n)
    d,b = positive(z.d)
    assert a*b > 0 and (n,d) == (36,34)
    print(name, "positive on (0,1), degrees", n, d, "constant terms", a, b)
