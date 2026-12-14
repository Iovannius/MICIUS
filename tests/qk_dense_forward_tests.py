"""Independent scalar full-forward checks for the experimental QK contracts.

Logical fixture weights are dyadic. Quantization uses Python's ties-to-even
round and integer sums, not the production decoder or AVX2 kernel.
"""
from pathlib import Path
import json,math,struct,subprocess,sys,tempfile
from reference.qk_fixture import fixture,forward,f32

def projector(weights,tensors,mode):
    def project(name,x):
        kind=tensors[name][1]
        if kind not in (12,14) or mode==0:
            return [f32(sum(a*b for a,b in zip(row,x))) for row in weights[name]]
        acts=[]
        for b in range(0,len(x),32):
            s=max(abs(v) for v in x[b:b+32])/127.
            acts.append((s,[max(-127,min(127,round(v/s))) if s else 0 for v in x[b:b+32]]))
        out=[]
        for row in weights[name]:
            total=0.
            for b,(sa,a) in enumerate(acts):
                w=row[b*32:(b+1)*32]
                if mode==2:
                    sw=f32(max(abs(v) for v in w)/127.)
                    q=[max(-127,min(127,round(v/sw))) if sw else 0 for v in w]
                    total+=(sum(u*v for u,v in zip(q,a))*sw)*sa
                elif kind==12:
                    # Fixture affine weights and products are exact dyadics.
                    total+=sum(u*v for u,v in zip(w,a))*sa
                else:
                    total+=sum(u*v for u,v in zip(w[:16],a[:16]))*sa
                    total+=sum(u*v for u,v in zip(w[16:],a[16:]))*sa
            out.append(f32(total))
        return out
    return project

def main():
    probe=Path(sys.argv[1]).resolve();mode=int(sys.argv[2]);assert mode in (1,2)
    observations=[]
    with tempfile.TemporaryDirectory(dir=Path.cwd(),prefix='qk-dense-contract-') as tmp:
        root=Path(tmp);tokens=[3,21,7,11,2,17];seq=root/'seq.u32';seq.write_bytes(struct.pack('<6I',*tokens))
        for arch,mixed,tied,rope in [('qwen3',True,False,True),('llama',True,False,True),('qwen2',True,True,False),('qwen3',False,False,True)]:
            path=root/f'{arch}-{mixed}.gguf';_,tensors,weights,shape=fixture(path,arch,mixed,tied,rope)
            out=root/'logits.f32'
            r=subprocess.run([str(probe),str(path),str(root/'cache'),str(seq),str(out)],capture_output=True,text=True)
            assert r.returncode==0,r.stdout+r.stderr
            actual=struct.unpack('<'+'f'*(out.stat().st_size//4),out.read_bytes())
            expected=forward(weights,shape,tokens,arch,projector=projector(weights,tensors,mode))
            assert len(actual)==len(expected)
            error=max(abs(a-b) for a,b in zip(actual,expected))
            assert error<3e-4,(arch,mixed,mode,error)
            observations.append(dict(architecture=arch,mixed=mixed,mode=mode,max_abs_error=error))
    print(json.dumps(dict(status='QK_DENSE_ORACLE_PASS',cases=observations)))
if __name__=='__main__':main()
