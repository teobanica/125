"""Computer proof: for 3 states and Q=(1,q,8), with c=1, we have v_2>v_3 for q=3.5 and v_2<v_3 for q=5. So the 2 speeds are equal somewhere between.
The special functions and the linear solver only propose rational numbers. Every test which counts for the proof is done with integers.

The kernels are a_1 between neighboring levels, -a_2 on the spin levels, 0 otherwise. The intervals are divided into pieces of length 1/4, with 28 points each.
(1) On [-1,1] the rule integrates the monomials up to the degree 55 with an error below 10^-30. The total mass of the weights is below 42.
(2) Let y be the values at the points, b the source, which is 1 or 2x on the first level, and F=b+(sum with the kernels and with y).
    We verify |y|<=10 and |F-y|<10^-27 at the points, with rational bounds for pi.
(3) In the complex disc of radius 2/5 around the center of a piece the kernels are below 4, so |F|<=3+4*42*10, and F times a kernel is below 10^4.
    By Taylor's formula, with the ratio r=(1/8)/(2/5)=5/16, the error of the quadrature for TF is at most 112*10^4*(10^-30+5*r^56)/(8*(1-r))<10^-22.
    So |F-b-TF|<=42*10^-27+10^-22<10^-21 for all real x.
(4) We have ||(1-T)^-1||<=9, because 1-T=L*L with ||L^-1||<=3. So the solution f satisfies ||f-F||<=9*sqrt(28)*10^-21 in L^2.
    One more use of the equation, with kernels below 1 on the real line, gives |f-F|<=253*10^-21 everywhere on the intervals.
    We use intervals of radius 10^-18 for the values at the edges, which covers also the rounding, and we divide them outwards."""
import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
from fractions import Fraction as Fr
from functools import lru_cache
import mpmath as mp
import numpy as np
from scipy.linalg import lu_factor, lu_solve

D = 10**35
B = 8*D
N = 28


def check(ok):
    if not ok:
        raise ArithmeticError("certificate check failed")


def atan_recip_bounds(n):
    v = sum(Fr((-1)**k, (2*k+1)*n**(2*k+1)) for k in range(32))
    return v, v + Fr(1,65*n**65)


a,b = atan_recip_bounds(5)
c,d = atan_recip_bounds(239)
PI = int(B*(16*a-4*d))
check(3*B < PI and B*(16*b-4*c) < PI+1)   # Machin's formula
r = Fr(5,16)
check(112*10000*(Fr(1,10**30)+5*r**56)/(8*(1-r)) < Fr(1,10**22))


def nodes():
    mp.mp.dps = 60
    X,W = mp.gauss_quadrature(N,'legendre')
    x,w = [int(mp.nint(z*D)) for z in X], [int(mp.nint(z*D)) for z in W]
    check(len(x)==len(w)==N)
    check(all(-D < z < D for z in x) and min(w)>0 and sum(w)<3*D)
    for k in range(2*N):
        v = sum(t*z**k for z,t in zip(x,w))
        den = D**(k+1)
        check(abs((k+1)*v-(1+(-1)**k)*den)*10**30 < (k+1)*den)
    return x,w


X,W = nodes()


@lru_cache(maxsize=160000)
def cauchy(s,t):
    # For exact real argument t/B the output divided by B is within
    # 2/B of (s/2)/(pi*((s/2)^2+(t/B)^2)), by PI <= B*pi < PI+1.
    A = s*B//2
    return (B**3*A)//(PI*(A*A+t*t))


def block(rows, cols, s, parity):
    if s == 0:
        return np.zeros((len(rows),len(cols)),dtype=object)
    m = abs(s)
    sign = 1 if s>0 else -1
    return np.array([[sign*(cauchy(m,abs(i-j))+parity*cauchy(m,i+j))
                      for j in cols] for i in rows],dtype=object)


def edge_interval(z):
    # z represents F evaluated with the approximate kernel, in units B^-3.
    y = int(z)//(B*B)
    return y-B//10**18, y+B//10**18


def endpoints(panels, parity):
    # Quadrature on the positive half. Negative nodes are exact reflections.
    xs = [[(2*j+1)*D+x for j in range(p) for x in X] for p in panels]
    ws = np.array(W*sum(panels),dtype=object)
    xs_edge = [[2*p*D] for p in panels]
    def matrix(rows):
        S = [[0,1,0],[1,-2,1],[0,1,-2]]
        return np.block([[block(y,x,S[i][j],parity) for j,x in enumerate(xs)]
                         for i,y in enumerate(rows)])
    def source(rows):
        return np.array([B if parity==1 else 2*x for x in rows[0]]
                        +[0]*(len(rows[1])+len(rows[2])), dtype=object)
    A = matrix(xs)
    b = source(xs)
    M = np.eye(len(b))-(A.astype(float)/float(B))*(ws.astype(float)/float(B))
    lu = lu_factor(M)
    y = np.array([0]*len(b),dtype=object)
    # Integer residuals drive the iterative refinement.
    for _ in range(5):
        err = (b-y)*(B*B) + A@(ws*y)
        if max(map(abs,err))*10**28 < B**3:
            break
        delta = lu_solve(lu,err.astype(float)/float(B*B))
        y += np.array([int(t) for t in delta],dtype=object)
    check(all(type(z) is int for z in y))
    check(max(map(abs,y)) <= 10*B)
    err = (b-y)*(B*B) + A@(ws*y)
    # Actual residual is within 2*42*10/B of represented residual.
    check(max(map(abs,err))*10**28 < B**3)
    check(840*10**28 < B)
    top = source(xs_edge)*(B*B) + matrix(xs_edge)@(ws*y)
    return [edge_interval(z) for z in top]


def decimal(z, n):
    return str(z//10**n)+'.'+str(z%10**n).zfill(n)


def certify(q):
    panels = [4,q,32]
    print('Q = (1, %g, 8)'%(q/4),flush=True)
    xi = endpoints(panels,1)
    eta = endpoints(panels,-1)
    speeds = []
    for i,((a,b),(c,d)) in enumerate(zip(xi,eta),1):
        check(min(a,c)>0)
        v = c*10**8//b, (d*10**8+a-1)//a
        speeds.append(v)
        print('v%d in [%s, %s]'%(i,decimal(v[0],8),decimal(v[1],8)),flush=True)
    return speeds


if __name__ == '__main__':
    lo = certify(14)
    hi = certify(20)
    check(lo[1][0]>lo[2][1] and hi[1][1]<hi[2][0])
    print('Certified opposite signs of v2-v3.')
