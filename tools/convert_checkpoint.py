"""Convert a NeDO PyTorch checkpoint (.pt) into the flat binary three-drape loads.

Usage: python3 tools/convert_checkpoint.py path/to/checkpoint.pt public/nedo-weights.bin

Layout: b"NEDO" | u32 json_length | json (padded with spaces to 4 bytes) | float32 little-endian data.
The json holds {"config": {...}, "tensors": {name: {"shape": [...], "offset": <float index>}}}.

Needs no PyTorch: a .pt file is a zip of a pickle and raw tensor data. Nothing in the pickle is
executed; only tensor rebuilds and plain containers are accepted.
"""
import collections, io, json, pickle, struct, sys, zipfile
import array

class Storage:
    def __init__(self, key, kind): self.key, self.kind = key, kind
class Kind:
    def __init__(self, name): self.name = name
def rebuild(storage, offset, size, stride, *rest):
    return {'storage': storage, 'offset': offset, 'shape': list(size), 'stride': list(stride)}
ALLOWED = {('collections', 'OrderedDict'): collections.OrderedDict, ('torch._utils', '_rebuild_tensor_v2'): rebuild}
class Safe(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED: return ALLOWED[(module, name)]
        if module == 'torch' and name.endswith('Storage'): return Kind(name)
        raise pickle.UnpicklingError(f'refused {module}.{name}')
    def persistent_load(self, pid):
        assert pid[0] == 'storage', pid
        return Storage(pid[2], pid[1].name)

def main(source, target):
    z = zipfile.ZipFile(source)
    names = z.namelist()
    root = names[0].split('/')[0]
    ck = Safe(io.BytesIO(z.read(f'{root}/data.pkl'))).load()
    tensors, chunks, offset = {}, [], 0
    for name, t in ck['network'].items():
        st = t['storage']
        code, width = {'FloatStorage': ('f', 4), 'HalfStorage': ('e', 2), 'DoubleStorage': ('d', 8)}[st.kind]
        raw = z.read(f'{root}/data/{st.key}')
        count = 1
        for d in t['shape']: count *= d
        expect = [1] * len(t['shape'])
        for i in range(len(t['shape']) - 2, -1, -1): expect[i] = expect[i + 1] * t['shape'][i + 1]
        assert t['stride'] == expect, (name, t)
        values = struct.unpack_from(f'<{count}{code}', raw, t['offset'] * width)
        tensors[name] = {'shape': t['shape'], 'offset': offset}
        chunks.append(struct.pack(f'<{count}f', *values))
        offset += count
    header = json.dumps({'config': ck['config']['network'], 'tensors': tensors}).encode()
    header += b' ' * (-len(header) % 4)
    with open(target, 'wb') as h:
        h.write(b'NEDO' + struct.pack('<I', len(header)) + header + b''.join(chunks))
    print(f'wrote {target}: {offset} floats, {len(tensors)} tensors')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
