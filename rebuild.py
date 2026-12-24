"""The energy determines the sounds. Here we forget the integral equations, and we keep only the values of the function E(M_1,...,M_K), with M_1=n.
Each function S=Q_j solves F(M,grad S)=2(M.grad S)(e_1.adj(H)grad S)-det(H)=0, where H is the matrix of the second derivatives of E.
On the face M_K=0 it is known from the gas with K-1 states, and we integrate the characteristics starting from there. The last function S=Q_K
comes from the orthogonality. The speeds are v_j=2 M.grad S. At the end we compare with the speeds given by the edges. Units hbar=2m=1, c=1."""
import numpy as np, itertools
from numpy.polynomial import chebyshev as C
from scipy.integrate import solve_ivp
from scipy.optimize import root
from nested import find
BOX={2:((.575,1.14),(0.,.282)),3:((.8,1.2),(.2,.36),(0.,.08))}; DEG={2:(16,22),3:(9,10,10)}
def adj(H):
    K=len(H)
    if K==1: return np.ones((1,1))
    if K==2: return np.array([[H[1,1],-H[0,1]],[-H[1,0],H[0,0]]])
    return np.array([np.cross(H[1],H[2]),np.cross(H[2],H[0]),np.cross(H[0],H[1])]).T
class Energy:
    """polynomial through the values of E in a box, with its derivatives of the orders 2 and 3"""
    def __init__(s,K):
        s.K=K; s.box=BOX[K]; N=DEG[K]; t=[np.cos(np.pi*(np.arange(k)+.5)/k) for k in N]; V=np.zeros(N); Q=None
        for i in itertools.product(*[range(k) for k in N]):
            V[i]=find([l+(h-l)*(1+t[a][i[a]])/2 for a,(l,h) in enumerate(s.box)],None,1e-13,1.3).E
        for a in range(K): V=np.moveaxis(np.tensordot(np.linalg.inv(C.chebvander(t[a],N[a]-1)),V,(1,a)),0,a)
        s.c={}
        for o in (2,3):
            for i in itertools.combinations_with_replacement(range(K),o):
                d=V
                for a in i: d=C.chebder(d,axis=a)*2/(s.box[a][1]-s.box[a][0])
                s.c[i]=d
    def at(s,i,M):
        d=s.c[tuple(sorted(i))]
        for a in range(s.K): l,h=s.box[a]; d=np.tensordot(C.chebvander((2*M[a]-l-h)/(h-l),d.shape[0]-1)[0],d,(0,0))
        return float(d)
    def H(s,M): return np.array([[s.at((a,b),M) for b in range(s.K)] for a in range(s.K)])
    def T(s,M): return np.array([[[s.at((a,b,d),M) for d in range(s.K)] for b in range(s.K)] for a in range(s.K)])
TAB={}
def energy(K):
    if K not in TAB: TAB[K]=Energy(K)
    return TAB[K]
def grad(j,K,M):
    """gradient of Q_j (j=1..K) for the gas with K states at the point M, from the energy only"""
    M=np.array(M,float)
    if K==1: return np.array([np.sqrt(energy(2).at((0,0),(M[0],0.))/2/M[0])])
    e=energy(K)
    if j==K:
        H=e.H(M); G=np.array([grad(i,K,M) for i in range(1,K)]); r=np.linalg.svd(G@np.linalg.inv(H))[2][-1]
        r=r*np.sign(M@r); return r*np.sqrt(np.linalg.det(H)/(2*(M@r)*(adj(H)[0]@r)))
    def rhs(t,y):
        x,p=y[:K].copy(),y[K:]; x[-1]=t; H,T=e.H(x),e.T(x); A=adj(H); m=x@p; q=A[0]@p; Fp=2*x*q+2*m*A[0]
        FM=np.array([2*p[a]*q+m*((adj(H+T[a])-adj(H-T[a]))[0]@p)-np.sum(A*T[a]) for a in range(K)]); return np.concatenate([Fp,-FM])/Fp[-1]
    def shoot(x0):
        A=adj(e.H(np.append(x0,0.))); p=grad(j,K-1,x0); u=A[:-1,-1]/A[-1,-1]; y=np.concatenate([x0,[0.],p,[-u@p]])
        r=solve_ivp(rhs,(0,M[-1]),y,rtol=1e-9,atol=1e-10,method='DOP853'); assert r.success; return r.y
    s=root(lambda x0:shoot(x0)[:K-1,-1]-M[:-1],M[:-1]-(1.1 if K==2 else .9)*M[-1],tol=1e-9,options=dict(eps=1e-5)); y=shoot(s.x)
    assert abs(y[:K-1,-1]-M[:-1]).max()<1e-8                                                            # the characteristic ends at the point M
    for a,(l,h) in enumerate(e.box): assert l-1e-12<=y[a].min() and y[a].max()<=h+1e-12                  # and it stays in the box of the polynomial
    return y[K:,-1]
if __name__=='__main__':
    for M in ((1.,.1),(1.,.25),(.9,.2)):
        v=[2*np.dot(M,grad(j,2,M)) for j in (1,2)]; g=find(M,None,1e-13,1.5); print('2 states, n=%g, M_2=%g: speeds from the energy'%M,np.array(v),'from the edges',g.v,'difference %.1e'%abs(np.array(v)-g.v).max())
    for M in ((1.,.3,.03),(1.,.28,.06)):
        G=[grad(j,3,M) for j in (1,2,3)]; v=[2*np.dot(M,p) for p in G]; g=find(M,None,1e-13,1.5); print('3 states, n=%g, M_2=%g, M_3=%g: speeds from the energy'%M,np.array(v),'from the edges',g.v,'difference %.1e'%abs(np.array(v)-g.v).max())
