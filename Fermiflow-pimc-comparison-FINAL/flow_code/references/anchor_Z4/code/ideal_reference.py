"""Positive canonical HO partition DP and one-body radial reference; no alternating cancellation."""
from pathlib import Path
import json
import math
import numpy as np
from scipy.special import eval_hermite, gammaln

CASE=Path(__file__).resolve().parents[1]


def partition(weights,n=6):
    p=np.zeros(n+1);p[0]=1.
    for w in weights:
        p[1:]=p[1:]+w*p[:-1]
    return p


def canonical(shell=16,n=6,beta=6.):
    orbitals=np.array([(nx,s-nx) for s in range(shell+1) for nx in range(s+1)],int)
    energies=orbitals.sum(1)+1
    weights=np.exp(-beta*energies)
    p=partition(weights,n)
    occ=np.array([w*partition(np.delete(weights,i),n-1)[n-1]/p[n] for i,w in enumerate(weights)])
    np.testing.assert_allclose(occ.sum(),n,rtol=1e-13,atol=1e-13)
    E=float(occ@energies);logZ=float(np.log(p[n]));F=-logZ/beta
    return dict(orbitals=orbitals,occupations=occ,energies=energies,partition=p[n],
                E=E,F=F,S=beta*(E-F),logZ=logZ)


def radial(r,reference):
    r=np.asarray(r); angles=np.arange(80)*2*np.pi/80
    x=r[:,None]*np.cos(angles);y=r[:,None]*np.sin(angles)
    density=np.zeros_like(x)
    for (nx,ny),occupation in zip(reference["orbitals"],reference["occupations"]):
        norm=np.exp(-np.log(np.pi)-(nx+ny)*np.log(2)-gammaln(nx+1)-gammaln(ny+1))
        density+=occupation*norm*eval_hermite(nx,x)**2*eval_hermite(ny,y)**2*np.exp(-r[:,None]**2)
    return 2*np.pi*r*density.mean(1)


def integrate_bins(edges,reference):
    nodes,weights=np.polynomial.legendre.leggauss(24)
    center=(edges[1:]+edges[:-1])/2;half=np.diff(edges)/2
    rr=(center[:,None]+half[:,None]*nodes).reshape(-1)
    return half*(radial(rr,reference).reshape(len(center),-1)@weights)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=CASE/"analysis")
    args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    ref=canonical();check=canonical(12)
    np.testing.assert_allclose([ref[k] for k in ("E","F","S")],[check[k] for k in ("E","F","S")],rtol=1e-12,atol=1e-12)
    edges=np.linspace(0,6,81); counts=integrate_bins(edges,ref)
    shell=float(integrate_bins(np.array([1.,2.]),ref)[0])
    summary={k:ref[k] for k in ("E","F","S","logZ")}
    summary.update(N=6,beta=6.,Z=0,one_body_shell_cutoff=16,
        cutoff_12_vs_16_max_difference=max(abs(ref[k]-check[k]) for k in ("E","F","S")),
        shell_N_1_2=shell,trap=ref["E"]/2,total_radius_squared=ref["E"],
        method="positive canonical elementary-symmetric-polynomial DP over normalized 2D HO orbitals; shell 12/16 convergence check")
    np.savez_compressed(out/"ideal_reference.npz",radial_edges=edges,radial_counts=counts,
        orbitals=ref["orbitals"],occupations=ref["occupations"],**{k:ref[k] for k in ("E","F","S")})
    (out/"ideal_reference.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
