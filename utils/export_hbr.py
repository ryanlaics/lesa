"""Export an HBR tree for cpp/hbr_lookup.hpp."""
import numpy as np
DT=np.dtype([('slope','<f8'),('intercept','<f8'),('child','<i4'),('lo','<u4'),('hi','<u4'),('pad','<u4')])

def export_hbr(model, path):
    if model.num_bits != 32 or model.prefix_bits != 10:
        raise ValueError("The C++ lookup layout uses 32-bit keys and stride 10.")
    entries=[];shifts=[]
    def visit(node,base):
        ni=len(entries);a=np.zeros(1024,dtype=DT);entries.append(a);shifts.append(32-node.bit_offset-10)
        a['slope']=node.slopes;a['intercept']=node.intercepts;a['child']=-1
        counts=node.bucket_counts.astype(np.uint32)
        a['lo']=base+np.concatenate(([0],np.cumsum(counts[:-1])))
        a['hi']=a['lo']+counts
        for bi,child in node.children.items():a['child'][bi]=visit(child,int(a['lo'][bi]))
        return ni
    visit(model,0)
    a=np.concatenate(entries);s=np.asarray(shifts,dtype=np.uint32)
    a.tofile(str(path)+'.entries.bin');s.tofile(str(path)+'.shifts.bin')
    return a,s
