"""Isolated Gmsh process: avoids loading two OCCT versions in one interpreter."""
import sys
import numpy as np
import gmsh


def main():
    source,target,size=sys.argv[1],sys.argv[2],float(sys.argv[3])
    gmsh.initialize();gmsh.option.setNumber('General.Terminal',0)
    try:
        gmsh.option.setString('Geometry.OCCTargetUnit','MM')
        gmsh.model.occ.importShapes(source);gmsh.model.occ.synchronize()
        for name,value in [('Mesh.MeshSizeMin',size),('Mesh.MeshSizeMax',size),('Mesh.MeshSizeFromCurvature',0),('Mesh.MeshSizeExtendFromBoundary',0),('Mesh.ElementOrder',1),('General.NumThreads',2)]:gmsh.option.setNumber(name,value)
        gmsh.model.mesh.generate(3);gmsh.model.mesh.optimize('Netgen')
        tags,coords,_=gmsh.model.mesh.getNodes();types,_,connectivity=gmsh.model.mesh.getElements(3)
        if len(types)!=1 or types[0]!=4:raise RuntimeError('Expected linear tetrahedra only')
        if len(tags)>15000 or len(connectivity[0])//4>80000:raise RuntimeError('Mesh exceeds 15000-node/80000-tetra bound; increase size')
        index={int(t):i for i,t in enumerate(tags)}
        elements=np.array([index[int(t)] for t in connectivity[0]],dtype=np.int64).reshape(-1,4)
        np.savez_compressed(target,nodes=np.array(coords).reshape(-1,3),elements=elements)
    finally:gmsh.finalize()

if __name__=='__main__':main()
