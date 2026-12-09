"""Read-only URDF FK for the base → calibrated fixed jaw-center TCP chain."""
import xml.etree.ElementTree as ET
import numpy as np


def rotation(axis, a):
    x,y,z=axis; cross=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(a)*cross+(1-np.cos(a))*(cross@cross)


def vector(txt):
    v=np.array(list(map(float,txt.split())))
    if v.shape!=(3,) or not np.isfinite(v).all(): raise ValueError('bad URDF vector')
    return v


def urdf_fk(path,base,tcp,joint_names):
    tree=ET.parse(path).getroot(); parents={}
    for j in tree.findall('joint'):
        child=j.find('child').attrib['link']
        if child in parents: raise ValueError('ambiguous URDF parent')
        parents[child]=j
    steps=[]; names=[]; seen=set(); cur=tcp
    while cur!=base:
        if cur in seen or cur not in parents: raise ValueError('no unique chain to base')
        seen.add(cur); j=parents[cur]; cur=j.find('parent').attrib['link']; kind=j.attrib['type']
        if kind not in ('fixed','continuous','revolute') or j.find('mimic') is not None: raise ValueError('unsupported TCP chain')
        o=j.find('origin'); attrs={} if o is None else o.attrib; rr,pp,yy=vector(attrs.get('rpy','0 0 0')); H=np.eye(4)
        H[:3,:3]=rotation([0,0,1],yy)@rotation([0,1,0],pp)@rotation([1,0,0],rr); H[:3,3]=vector(attrs.get('xyz','0 0 0')); axis=None
        if kind!='fixed':
            aa=j.find('axis');axis=vector(aa.get('xyz','1 0 0') if aa is not None else '1 0 0'); norm=np.linalg.norm(axis)
            if norm<=1e-10: raise ValueError('invalid joint axis')
            axis/=norm; names.append(j.attrib['name'])
        steps.append((H,axis))
    if len(joint_names)!=7 or names[::-1]!=list(joint_names): raise ValueError('URDF path does not match seven ordered measured joints')
    def fk(q):
        if np.shape(q)!=(7,) or not np.isfinite(q).all(): raise ValueError('invalid joint angles')
        values=iter(q); out=np.eye(4)
        for H,axis in reversed(steps):
            out=out@H
            if axis is not None: out[:3,:3]=out[:3,:3]@rotation(axis,next(values))
        return out[:3,3].copy()
    return fk
