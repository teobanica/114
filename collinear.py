"""Section 1 contact of order four and Section 2 collinear example."""
from fractions import Fraction
import sympy as sp

# The monotone function determining q is positive at 1 and negative at 2.
p = Fraction(1, 2)
lo, hi = Fraction(1), Fraction(2)

def phi(q):
    return 1/(q-p)**2 + p/(1+q)**2 - q/(1+p)**2

assert phi(lo) > 0 > phi(hi)
for _ in range(120):
    q = (lo+hi)/2
    if phi(q) > 0:
        lo = q
    else:
        hi = q
q = (lo+hi)/2
m2 = q - 1/q**2
m3 = p**-2 - p
m1 = p*m2 + q*m3
lam = m2/(1+p)**2 + m3/(1+q)**2
assert m1 == m2/p**2 + m3/q**2
assert m1 > m3 > m2 > 0
assert abs(-m1/(1+p)**2 + m3/(q-p)**2 + p*lam) < Fraction(1, 10**32)
assert abs(-m1/(1+q)**2 - m2/(q-p)**2 + q*lam) < Fraction(1, 10**32)
print("Section 2. Example at p=1/2, k=1")
for label, value in zip(['q','m1','m2','m3','lambda'],[q,m1,m2,m3,lam]):
    print(label, f'{float(value):.13f}')

# Direct expansion in physical time of the example in Section 1.
# The particles stay in the same order locally.
m = [sp.Integer(i) for i in (18, 1, 9)]
x0 = [sp.Integer(i) for i in (-3,1,3)]
dx = [i/sp.sqrt(104) for i in (-38,17,25)]
x = [[xi,vi] for xi,vi in zip(x0,dx)]

def inverse_square(y, n):
    # Taylor coefficient at degree n of 1/y(t)^2.
    a = [sum(y[j]*y[i-j] for j in range(i+1)) for i in range(n+1)]
    b = [1/a[0]]
    for i in range(1,n+1):
        b.append(sp.simplify(-sum(a[j]*b[i-j] for j in range(1,i+1))/a[0]))
    return b[n]

for n in range(3):
    for i in range(3):
        acc = sum(m[j]*sp.sign(j-i)*inverse_square(
            [x[j][k]-x[i][k] for k in range(n+1)],n)
            for j in range(3) if j!=i)
        x[i].append(sp.simplify(acc/((n+1)*(n+2))))
field = [sp.simplify(sum(sp.sign(x0[i])*m[i]*inverse_square(x[i],j)
                        for i in range(3))) for j in range(5)]
assert field[:4] == [0,0,0,0] and field[4] != 0
print("Section 1. Example with masses",m)
print("Positions",x0)
print("Velocities",dx)
print("Taylor coefficients of g through degree 4",field)
print("Fourth derivative",24*field[4])
assert field[4] == sp.Rational(54775,82944)
slope = 2*sum(mass/abs(z)**3 for mass,z in zip(m,x0))
assert slope == 4
assert -field[4]/slope == -sp.Rational(54775,331776)
print("Leading coefficient of the true zero path", -field[4]/slope)
