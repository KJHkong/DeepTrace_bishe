"""Small independent artifact helpers; no external project dependency."""
import io
from .io import write_bytes,jsonout,bind

json_out=jsonout

def npy_out(path,array):
    import numpy as np
    buf=io.BytesIO();np.save(buf,array,allow_pickle=False);write_bytes(path,buf.getvalue());return bind(path)

def png_out(path,array):
    from PIL import Image
    buf=io.BytesIO();Image.fromarray(array).save(buf,format='PNG',compress_level=3);write_bytes(path,buf.getvalue());return bind(path)

def verify_checkpoint_coverage(expected,actual):
    if set(expected)!=set(actual) or any(tuple(expected[k])!=tuple(actual[k]) for k in expected):
        raise ValueError('Checkpoint key/shape coverage mismatch; no partial active weights')
