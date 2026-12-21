"""Actual linear tetrahedral elasticity and steady conduction, sparse assembly.

Units: geometry mm, mechanics N/MPa; thermal conductivity W/(m K), power W.
No plasticity, large deformation, contact, fatigue, radiation or transient terms.
"""
from __future__ import annotations
import math,subprocess,sys,tempfile,os
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from . import cad
from .advanced_ops import finite,vector


def tetra_data(nodes,elements):
    nodes=np.asarray(nodes,float);raw=np.asarray(elements)
    if nodes.ndim!=2 or nodes.shape[1]!=3 or not 4<=len(nodes)<=15000 or not np.isfinite(nodes).all():raise cad.CadError('4..15000 finite XYZ nodes required')
    if raw.ndim!=2 or raw.shape[1]!=4 or not 1<=len(raw)<=80000 or raw.dtype.kind not in 'iu':raise cad.CadError('1..80000 integer 4-node tetrahedra required')
    elements=raw.astype(int)
    if elements.min()<0 or elements.max()>=len(nodes) or len(np.unique(elements))!=len(nodes):raise cad.CadError('Invalid connectivity or unused nodes')
    if len(np.unique(np.sort(elements,axis=1),axis=0))!=len(elements):raise cad.CadError('Duplicate tetrahedra')
    x=nodes[elements];j=np.stack([x[:,1]-x[:,0],x[:,2]-x[:,0],x[:,3]-x[:,0]],axis=2)
    determinant=np.linalg.det(j);scale=np.max(np.linalg.norm(j,axis=1),axis=1)
    if np.any(abs(determinant)<np.maximum(1e-15,scale**3*1e-10)):raise cad.CadError('Degenerate/sliver tetrahedron')
    gradients=np.zeros((len(elements),4,3));gradients[:,1:,:]=np.linalg.inv(j);gradients[:,0,:]=-gradients[:,1:,:].sum(axis=1)
    return nodes,elements,abs(determinant)/6,gradients


def assemble(element_matrices,dofs,size):
    nd=dofs.shape[1]
    rows=np.repeat(dofs,nd,axis=1).ravel();cols=np.tile(dofs,(1,nd)).ravel()
    return coo_matrix((element_matrices.ravel(),(rows,cols)),shape=(size,size)).tocsc()


def index_list(indices,count):
    if not indices or len(indices)!=len(set(indices)) or any(type(i) is not int or not 0<=i<count for i in indices):raise cad.CadError('Unique nonempty valid node indices required')
    return np.asarray(indices,dtype=int)


def prescribed(bc,dof,value):
    finite(value)
    if dof in bc and abs(bc[dof]-value)>1e-10:raise cad.CadError('Conflicting prescribed values')
    bc[dof]=float(value)


def linear_solve(k,load,bc):
    if not bc:raise cad.CadError('No prescribed constraints; singular system')
    fixed=np.array(sorted(bc),dtype=int);free=np.setdiff1d(np.arange(len(load)),fixed);u=np.zeros(len(load));u[fixed]=[bc[i] for i in fixed]
    if len(free):
        reduced=k[free][:,free];rhs=load[free]-k[free][:,fixed]@u[fixed]
        try:factor=splu(reduced)
        except RuntimeError as e:raise cad.CadError('Singular constraints or disconnected free component') from e
        pivots=abs(factor.U.diagonal())
        if pivots.min()<pivots.max()*1e-12:raise cad.CadError('Ill-conditioned/singular constrained system; add physically appropriate constraints')
        u[free]=factor.solve(rhs)
        if not np.isfinite(u).all():raise cad.CadError('Nonfinite solution')
        residual=k@u-load;reference=max(float(np.max(abs(load))),float(np.max(abs(k@u))),1.)
        if np.max(abs(residual[free]))>reference*1e-7:raise cad.CadError('Equilibrium residual exceeded tolerance')
    reaction=k@u-load
    return u,reaction,free


def strain_matrix(grad):
    b=np.zeros((len(grad),6,12))
    for a in range(4):
        gx,gy,gz=grad[:,a,:].T;i=3*a
        b[:,0,i]=gx;b[:,1,i+1]=gy;b[:,2,i+2]=gz
        b[:,3,i]=gy;b[:,3,i+1]=gx
        b[:,4,i+1]=gz;b[:,4,i+2]=gy
        b[:,5,i]=gz;b[:,5,i+2]=gx
    return b


class SimulationMixin:
    def _mesh(self,name):
        if name not in getattr(self,'meshes',{}):raise cad.CadError('Unknown mesh')
        return self.meshes[name]

    def _store_mesh(self,nodes,elements,source=None):
        n,e,v,g=tetra_data(nodes,elements)
        if not hasattr(self,'meshes'):self.meshes={}
        name=f'M{len(self.meshes)+1}';self.meshes[name]={'nodes':n.copy(),'elements':e.copy(),'volumes':v,'gradients':g,'source':source}
        return {'mesh':name,'node_count':len(n),'tetrahedra':len(e),'volume_mm3':float(v.sum()),'bbox_min':n.min(axis=0).tolist(),'bbox_max':n.max(axis=0).tolist()}

    def tetrahedralize_body(self,body,size):
        if finite(size)<=0:raise cad.CadError('Positive mesh size in mm required')
        shape=self._body(body);volume=cad.volume(shape)
        if volume/size**3>40000:raise cad.CadError('Estimated mesh too large; increase size')
        with tempfile.TemporaryDirectory(prefix='cad-mesh-') as tmp:
            src=Path(tmp)/'shape.step';dest=Path(tmp)/'mesh.npz';cad.save_step(shape,src)
            env=os.environ.copy()
            libs=[str(Path(__file__).resolve().parents[1]/'.tools/gmsh-libs/root/usr/lib/x86_64-linux-gnu')]
            env['LD_LIBRARY_PATH']=':'.join(libs+[env.get('LD_LIBRARY_PATH','')])
            try:r=subprocess.run([sys.executable,str(Path(__file__).with_name('mesh_worker.py')),str(src),str(dest),str(size)],capture_output=True,text=True,timeout=180,env=env)
            except subprocess.TimeoutExpired as e:raise cad.CadError('Meshing exceeded 180 seconds') from e
            if r.returncode or not dest.exists():raise cad.CadError('Meshing failed: '+r.stderr[-1200:])
            with np.load(dest) as data:nodes=data['nodes'].copy();elements=data['elements'].copy()
        n,e,vol,g=tetra_data(nodes,elements);error=abs(vol.sum()-volume)/max(volume,1e-9)
        if error>.02:raise cad.CadError(f'Mesh volume error {error:.3%}>2%; refine size')
        if np.max(abs(np.array(cad.bbox(shape))-np.array([n.min(axis=0),n.max(axis=0)])))>max(size,.001):raise cad.CadError('Mesh units/bounds mismatch')
        return {**self._store_mesh(n,e,body),'relative_volume_error':float(error),'element_type':'linear tetrahedron','size_mm':size}

    def define_tetra_mesh(self,nodes,elements):
        return self._store_mesh(nodes,elements)

    def select_mesh_nodes(self,mesh,minimum,maximum):
        n=self._mesh(mesh)['nodes'];a=vector(minimum);b=vector(maximum)
        if np.any(b<a):raise cad.CadError('Invalid selection box')
        ids=np.flatnonzero(np.all((n>=a)&(n<=b),axis=1))
        if not len(ids):raise cad.CadError('No nodes selected')
        return {'mesh':mesh,'indices':ids.tolist(),'count':len(ids)}

    def _store_simulation(self,result,summary):
        if not hasattr(self,'simulations'):self.simulations={}
        name=f'V{len(self.simulations)+1}';self.simulations[name]=result
        return {'simulation':name,**summary}

    def linear_elasticity(self,mesh,young_modulus,poisson_ratio,constraints,loads):
        m=self._mesh(mesh);n=m['nodes'];e=m['elements'];v=m['volumes'];g=m['gradients']
        if finite(young_modulus)<=0 or not -1<finite(poisson_ratio)<.49:raise cad.CadError('Young modulus >0 MPa; -1<Poisson ratio<.49 (near-incompressible locking unsupported)')
        E,nu=young_modulus,poisson_ratio;mu=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu))
        c=np.zeros((6,6));c[:3,:3]=lam;np.fill_diagonal(c[:3,:3],lam+2*mu);c[3:,3:]=np.eye(3)*mu
        b=strain_matrix(g);ke=np.einsum('eji,jk,ekl,e->eil',b,c,b,v)
        dofs=(e[:,:,None]*3+np.arange(3)).reshape(-1,12);k=assemble(ke,dofs,len(n)*3);f=np.zeros(len(n)*3);bc={}
        for group in constraints:
            ids=index_list(group['nodes'],len(n));axes=group['axes'];values=group['values']
            if not axes or len(axes)!=len(values) or len(set(axes))!=len(axes) or any(type(a) is not int or a not in (0,1,2) for a in axes):raise cad.CadError('Constraint axes/values mismatch')
            for node in ids:
                for axis,value in zip(axes,values):prescribed(bc,int(node*3+axis),value)
        for group in loads:
            ids=index_list(group['nodes'],len(n));total=vector(group['total_force_N'])
            for node in ids:f[3*node:3*node+3]+=total/len(ids)
        u,reaction,free=linear_solve(k,f,bc);strain=np.einsum('eij,ej->ei',b,u[dofs]);stress=strain@c.T
        sx,sy,sz,txy,tyz,txz=stress.T;vm=np.sqrt(.5*((sx-sy)**2+(sy-sz)**2+(sz-sx)**2)+3*(txy*txy+tyz*tyz+txz*txz))
        displacement=u.reshape(-1,3);reactions=reaction.reshape(-1,3)
        return self._store_simulation({'kind':'linear_elasticity','mesh':mesh,'displacement_mm':displacement,'stress_MPa':stress,'von_mises_MPa':vm,'strain':strain,'reaction_N':reactions},
            {'kind':'linear_elasticity','mesh':mesh,'max_displacement_mm':float(np.linalg.norm(displacement,axis=1).max()),'max_von_mises_MPa':float(vm.max()),
             'strain_energy_N_mm':float(u@(k@u)/2),'total_applied_force_N':f.reshape(-1,3).sum(axis=0).tolist(),'total_reaction_N':reactions.sum(axis=0).tolist(),
             'free_equilibrium_residual_N':float(max(abs(reaction[free]),default=0.)),'max_abs_strain':float(abs(strain).max()),
             'scope':'linear static isotropic small-strain tetrahedra; no contact/plasticity/fatigue; mesh convergence not automatically certified'})

    def steady_heat(self,mesh,conductivity,temperatures,heat_loads):
        m=self._mesh(mesh);n=m['nodes'];e=m['elements'];v=m['volumes'];g=m['gradients']
        if finite(conductivity)<=0:raise cad.CadError('Positive conductivity in W/(m K) required')
        ke=conductivity*1e-3*np.einsum('eik,ejk,e->eij',g,g,v);k=assemble(ke,e,len(n));f=np.zeros(len(n));bc={}
        for group in temperatures:
            for node in index_list(group['nodes'],len(n)):prescribed(bc,int(node),group['temperature_C'])
        for group in heat_loads:
            ids=index_list(group['nodes'],len(n));power=finite(group['total_power_W']);f[ids]+=power/len(ids)
        temp,reaction,free=linear_solve(k,f,bc);gradient=np.einsum('eik,ei->ek',g,temp[e])*1000;flux=-conductivity*gradient
        return self._store_simulation({'kind':'steady_heat','mesh':mesh,'temperature_C':temp,'heat_flux_W_m2':flux,'reaction_W':reaction},
            {'kind':'steady_heat','mesh':mesh,'min_temperature_C':float(temp.min()),'max_temperature_C':float(temp.max()),
             'max_heat_flux_W_m2':float(np.linalg.norm(flux,axis=1).max()),'total_input_W':float(f.sum()),'total_reaction_W':float(reaction.sum()),
             'free_equilibrium_residual_W':float(max(abs(reaction[free]),default=0.)),
             'scope':'steady isotropic conduction with nodal heat loads/Dirichlet temperatures; unspecified boundary is insulated; no convection/radiation/transient'})

    def simulation_values(self,simulation,location,indices):
        if simulation not in getattr(self,'simulations',{}):raise cad.CadError('Unknown simulation')
        if location not in ('nodes','elements') or not 1<=len(indices)<=200:raise cad.CadError('location nodes/elements and 1..200 indices required')
        r=self.simulations[simulation];mesh=self._mesh(r['mesh']);ids=index_list(indices,len(mesh[location]))
        fields=({'linear_elasticity':['displacement_mm','reaction_N'],'steady_heat':['temperature_C','reaction_W']} if location=='nodes' else
                {'linear_elasticity':['stress_MPa','von_mises_MPa','strain'],'steady_heat':['heat_flux_W_m2']})[r['kind']]
        return {'simulation':simulation,'location':location,'indices':indices,**{name:r[name][ids].tolist() for name in fields}}
