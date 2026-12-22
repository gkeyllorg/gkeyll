"""Read numerical segments for comparison, following core/zero/gkyl_array_rio_format_desc.h.

Metadata is intentionally excluded. Field grid/range headers and dynvec time arrays
are compared separately, including any concatenated dynvec records.
"""
import struct
import numpy as np

def segments(path):
    data=path.read_bytes();offset=0;headers=[];arrays=[]
    def integer():
        nonlocal offset
        result=struct.unpack_from('<Q',data,offset)[0];offset+=8;return result
    def values(count):
        nonlocal offset
        result=np.frombuffer(data,dtype='<f8',count=count,offset=offset);offset+=8*count;return result
    while offset<len(data):
        assert data[offset:offset+5]==b'gkyl0';offset+=5
        version=integer();kind=integer();meta=integer();assert version==1
        offset+=meta
        if kind in [4,5]:
            headers.append((kind,));continue
        dtype=integer();assert dtype==2,(path,dtype)
        if kind==2:
            cellbytes=integer();count=integer();headers.append((kind,cellbytes,count))
            arrays.extend([values(count),values(count*cellbytes//8)])
        else:
            assert kind in [1,3],(path,kind)
            ndim=integer();cells=tuple(integer() for _ in range(ndim))
            bounds=tuple(values(2*ndim));cellbytes=integer();count=integer()
            headers.append((kind,ndim,cells,bounds,cellbytes,count))
            if kind==1:arrays.append(values(count*cellbytes//8))
            else:
                ranges=integer();headers.append(ranges)
                for _ in range(ranges):
                    indices=tuple(integer() for _ in range(2*ndim));n=integer()
                    headers.append((indices,n));arrays.append(values(n*cellbytes//8))
        assert offset<=len(data)
    return headers,arrays

def compare(a,b):
    ha,aa=segments(a);hb,bb=segments(b)
    assert ha==hb and len(aa)==len(bb),(a,'grid/range/size mismatch')
    relative=absolute=0.0
    for x,y in zip(aa,bb):
        assert np.array_equal(np.isnan(x),np.isnan(y)),(a,'NaN mask differs')
        assert np.array_equal(np.isposinf(x),np.isposinf(y)) and np.array_equal(np.isneginf(x),np.isneginf(y)),(a,'infinity mask differs')
        finite=np.isfinite(x);error=float(np.max(np.abs(x[finite]-y[finite]),initial=0))
        scale=float(np.max(np.abs(x[finite]),initial=0))
        absolute=max(absolute,error);relative=max(relative,error/max(scale,1e-300))
    return dict(max_absolute=absolute,max_relative=relative)
