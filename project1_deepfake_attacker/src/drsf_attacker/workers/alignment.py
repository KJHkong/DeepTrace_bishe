import numpy as np

def alignment_matrices(quad,alignment_size=1024):
    quad=np.asarray(quad,dtype=np.float64)
    if quad.shape!=(4,2) or not np.isfinite(quad).all() or not 1<=alignment_size<=2048:
        raise ValueError('Invalid recorded alignment geometry')
    target=quad+.5
    aligned=np.array([[0,0],[0,alignment_size],[alignment_size,alignment_size],[alignment_size,0]],dtype=np.float64)
    rows=[];values=[]
    for (x,y),(u,v) in zip(target,aligned):
        rows.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]])
        values.extend([u,v])
    try:
        forward=np.r_[np.linalg.solve(np.asarray(rows),values),1.].reshape(3,3)
        inverse=np.linalg.inv(forward)
    except np.linalg.LinAlgError as exc:raise ValueError('Singular recorded alignment geometry') from exc
    if not np.isfinite(inverse).all() or abs(inverse[2,2])<1e-12:
        raise ValueError('Invalid inverse alignment')
    inverse/=inverse[2,2]
    projected=(forward@np.column_stack([target,np.ones(4)]).T).T
    if not np.allclose(projected[:,:2]/projected[:,2:],aligned,atol=1e-6):raise ValueError('Alignment corner roundtrip failed')
    return forward,inverse
