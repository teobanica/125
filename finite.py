"""Independent test: the equations of Sutherland for a finite number of atoms on a ring of length L, with K spin states and different populations.
(1) finite size: E(L) = L e - (pi/6L) sum_j v_j, so the energies give the sum of the K speeds;
(2) twisted boundary conditions: E(phi)-E(0) = (1/2L) sum_ab D_ab phi_a phi_b, which gives the matrix D of the flows."""
import numpy as np
from nested import find
th=lambda x,s:2*np.arctan(2*x/s); dth=lambda x,s:4/s/(1+4*x*x/s/s)
def ground(M,L,phi=None):
    K=len(M); phi=np.zeros(K) if phi is None else np.array(phi,float)
    I=[np.arange(m)-(m-1)/2 for m in M]; lev=np.repeat(np.arange(K),M); J=np.concatenate(I); n=len(lev); x=np.concatenate([2*np.pi*i/L*(1 if j==0 else 1.) for j,i in enumerate(I)])
    dl=abs(lev[:,None]-lev); near=dl==1; same=(dl==0)&(lev>0)&~np.eye(n,dtype=bool); s0=lev==0; tw=phi[lev]
    sg=np.where(s0,1.,-1.)
    def F(x):
        d=x[:,None]-x; A=(near*th(d,1.)).sum(1); B=(same*th(d,2.)).sum(1)
        f=np.where(s0,x*L+A,A-B)-2*np.pi*J-tw; dA=near*dth(d,1.); dB=same*dth(d,2.)
        G=np.where(s0[:,None],dA,dA-dB); Jm=-G+np.diag(G.sum(1)); Jm[s0,s0]+=L; return f,Jm
    for it in range(200):
        f,Jm=F(x)
        if abs(f).max()<1e-11: break
        d=np.linalg.solve(Jm,-f); x=x+d*min(1,.5/abs(d).max())
    else: raise ArithmeticError('no convergence')
    return (x[s0]**2).sum()
if __name__=='__main__':
    for M0,n in (((8,3),1.),((10,3),.3),((15,8,3),1.),((25,16,9,4,1),1.5)):    # numbers of atoms in the levels; the populations are odd, so the ground state is symmetric
        M0=np.array(M0); L0=M0[0]/n; g=find(M0/L0,None,1e-13,1.7); r=[]
        for k in (1,3,5):                      # odd multiples keep the populations odd
            E=ground(M0*k,L0*k); r.append(-(E-L0*k*g.E)*6*L0*k/np.pi)
        x=[(25*r[2]-9*r[1])/16]; K=len(M0); k=5; L=L0*k; D=np.zeros((K,K)); E0=ground(M0*k,L)
        t=.4; e=lambda p:ground(M0*k,L,p)-E0
        for a in range(K):
            for b in range(K):
                ea,eb=np.eye(K)[a]*t,np.eye(K)[b]*t; D[a,b]=(e(ea+eb)-e(ea-eb)-e(-ea+eb)+e(-ea-eb))*2*L/8/t/t*1
        print('populations',tuple(int(i) for i in M0-np.append(M0[1:],0)),'n=%g: sum of the speeds %.6f, from the energies of %d, %d, %d atoms: %s, extrapolated %.6f'%(n,g.v.sum(),M0[0],3*M0[0],5*M0[0],np.round(r,5),x[0])); print('    D from the twist and from the dressed charges, largest difference %.6f of %.3f'%(abs(D-g.D).max(),abs(g.D).max()))
