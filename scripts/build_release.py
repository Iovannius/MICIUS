"""Build/test/install MICIUS on Windows CLANG64 or Linux GCC/Clang.

Native Python entry; Bash wrappers are optional. Existing outputs are preserved.
No model download, real-model sampling, Git operation or shell evaluation.
"""
import argparse,hashlib,json,os,platform,re,shutil,subprocess,sys
from pathlib import Path
from verify_release import MANIFEST,verify
ROOT=MANIFEST.parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):
    Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')

def run(args,log,cwd=ROOT,env=None):
    print('RUNNING',log.name,flush=True)
    with log.open('wb') as stream:
        child=subprocess.Popen([str(x) for x in args],cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT)
        try:code=child.wait()
        except BaseException:
            child.terminate();child.wait();raise
    if code:
        raise RuntimeError('Command failed; '+str(log)+'\n'+log.read_bytes()[-4000:].decode('utf-8',errors='replace'))

def requirements(compiler):
    print('Requirements: Python >= 3.10; CMake >= 3.24; Ninja; C/C++20 compiler; pkg-config; PCRE2-8 development files.',flush=True)
    print('Windows: native x64 Clang/LLVM + LLD, MinGW-w64/UCRT/libc++ (validated MSYS2 CLANG64).',flush=True)
    print('Linux x86_64: GCC or Clang/LLD, OpenSSL Crypto development files. Inference requires AVX2/FMA.',flush=True)
    print('Validated compilers: Windows Clang 22.1.8; Debian GCC 14.2.0 / Clang 19.1.7. Older versions are unqualified.',flush=True)
    print('Terminal: native Python in PowerShell/CMD/Linux shells; optional .sh wrappers require Bash >= 3.2.',flush=True)
    if sys.version_info<(3,10):raise RuntimeError('Python 3.10 or newer is required')
    if platform.system() not in ('Windows','Linux') or platform.machine().lower() not in ('amd64','x86_64'):
        raise RuntimeError('Qualified scope is Windows/Linux x86_64')
    if os.name=='nt' and compiler!='clang':raise RuntimeError('Windows GCC/MSVC are not qualified; use CLANG64')
    names=['cmake','ctest','ninja','pkg-config','clang' if compiler=='clang' else 'gcc','clang++' if compiler=='clang' else 'g++']
    if compiler=='clang':names+=['ld.lld']
    if os.name=='nt':names+=['llvm-objdump']
    tools={n:shutil.which(n) for n in names}
    missing=[n for n,p in tools.items() if not p]
    if missing:raise RuntimeError('Missing tools on PATH: '+', '.join(missing))
    version=subprocess.check_output([tools['cmake'],'--version'],text=True).splitlines()[0]
    if tuple(map(int,re.search(r'(\d+)\.(\d+)',version).groups()))<(3,24):raise RuntimeError(version+'; need >= 3.24')
    cxx=tools['clang++' if compiler=='clang' else 'g++']
    triple=subprocess.check_output([cxx,'-dumpmachine'],text=True).strip()
    if os.name=='nt' and not re.fullmatch(r'x86_64-(?:[^-]+-windows-gnu|w64-mingw32)',triple):
        raise RuntimeError('Expected native Windows x64 GNU-target Clang; got '+triple)
    versions={n:subprocess.check_output([tools[n],'--version'],text=True).splitlines()[0] for n in ('cmake','ninja')}
    versions.update(python=sys.version.split()[0],compiler=subprocess.check_output([cxx,'--version'],text=True).splitlines()[0],target=triple,
                    pcre2=subprocess.check_output([tools['pkg-config'],'--modversion','libpcre2-8'],text=True).strip())
    if os.name!='nt':versions['openssl']=subprocess.check_output([tools['pkg-config'],'--modversion','openssl'],text=True).strip()
    print('Detected:',json.dumps(versions),flush=True)
    return tools,versions

def windows_runtime(exe,compiler_bin,inspect):
    system={'kernel32.dll','user32.dll','advapi32.dll','shell32.dll','ole32.dll','oleaut32.dll','bcrypt.dll',
            'ntdll.dll','ws2_32.dll','ucrtbase.dll','msvcrt.dll','gdi32.dll'}
    files={exe.name:exe};queue=[exe];imports={}
    while queue:
        item=queue.pop()
        deps=re.findall(r'DLL Name:\s*(\S+)',subprocess.check_output([inspect,'-p',str(item)],text=True))
        if not deps:raise RuntimeError('No PE imports found for '+str(item))
        imports[item.name]=deps
        for name in deps:
            key=name.lower()
            if key in system or key.startswith(('api-ms-win-','ext-ms-win-')) or key in {x.lower() for x in files}:continue
            if key!='libpcre2-8-0.dll':raise RuntimeError('Unreviewed runtime DLL dependency: '+name)
            dep=compiler_bin/name
            if not dep.is_file():raise RuntimeError('Missing runtime DLL '+str(dep))
            files[name]=dep;queue.append(dep)
    licence=compiler_bin.parent/'share/licenses/pcre2/LICENCE.md'
    if not licence.is_file():raise RuntimeError('Missing PCRE2 distribution licence: '+str(licence))
    files['PCRE2-LICENCE.md']=licence
    return files,imports

def build_one(args,backend,tools,versions):
    arch=args.arch or ('x86-64-v3' if os.name=='nt' else 'x86-64')
    key=platform.system().lower()+'-'+args.compiler+'-'+backend.lower()
    folder=args.build_root/key;prefix=args.prefix/backend
    cli=args.cli_root/('micius_cli' if backend=='INT8' else 'micius_cli-f64')
    for p in (folder,prefix,cli):
        if p.exists() or p.is_symlink():raise RuntimeError('Preserve or rename existing output: '+str(p))
    folder.mkdir(parents=True);logs=folder/'logs';logs.mkdir()
    cxx=tools['clang++' if args.compiler=='clang' else 'g++'];cc=tools['clang' if args.compiler=='clang' else 'gcc']
    launch=Path(sys.executable).as_posix()+';'+(ROOT/'scripts/compiler_relative.py').as_posix()
    configure=[tools['cmake'],'-S',ROOT,'-B',folder,'-G','Ninja',
       '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CXX_COMPILER='+cxx,'-DCMAKE_C_COMPILER='+cc,
       '-DCMAKE_CXX_COMPILER_LAUNCHER='+launch,'-DCMAKE_C_COMPILER_LAUNCHER='+launch,
       '-DCMAKE_INSTALL_LIBDIR=lib','-DPython3_EXECUTABLE='+sys.executable,'-DARCH='+arch,
       '-DBUILD_TESTING=ON','-DMICIUS_BUILD_SANDBOX=OFF','-DMICIUS_BACKEND='+backend,
       '-DMICIUS_QK_BACKEND='+('DIRECT' if backend=='INT8' else 'REFERENCE'),
       '-DMICIUS_ENABLE_FAST_MATH=OFF','-DMICIUS_ENABLE_LTO=ON','-DMICIUS_DEBUG_METADATA=OFF',
       '-DMICIUS_USE_LLD='+('ON' if args.compiler=='clang' else 'OFF'),
       '-DMICIUS_STATIC_RUNTIME='+('ON' if os.name=='nt' else 'OFF')]
    run(configure,logs/'configure.log')
    features=dict(line.split('=',1) for line in (folder/'micius-build-features.txt').read_text().splitlines())
    if features['backend']!=backend or features['architecture']!=arch or features['ipo'].upper() not in ('YES','TRUE','ON','1'):
        raise RuntimeError('Requested backend/architecture/LTO was not configured: '+repr(features))
    if args.compiler=='clang' and features['lld']!='TRUE':raise RuntimeError('Requested LLD was not configured')
    commands=json.loads((folder/'compile_commands.json').read_bytes())
    runtime=[r['command'] for r in commands if any(x in r['command'] for x in ('micius_core.dir','micius_quant.dir'))]
    if not runtime or not all('-march='+arch in c and '-flto' in c and '-ffast-math' not in c for c in runtime):
        raise RuntimeError('Runtime compile flags did not match the qualified configuration')
    states=set(re.findall(r'MICIUS_STATE_CONTRACT_ID[^ ]*?([0-9a-f]{64})','\n'.join(runtime)))
    if len(states)!=1:raise RuntimeError('Missing/ambiguous numerical state identity')
    run([tools['cmake'],'--build',folder,'--parallel',args.jobs],logs/'build.log')
    run([tools['ctest'],'--test-dir',folder,'--output-on-failure','--no-tests=error','-j','1'],logs/'ctest.log')
    return publish(folder,prefix,cli,backend,arch,versions,states,tools,cxx,features)

def publish(folder,prefix,cli,backend,arch,versions,states,tools,cxx,features):
    logs=folder/'logs'
    m=re.search(r'100% tests passed(?:, 0 tests failed)? out of (\d+)',(logs/'ctest.log').read_text('utf-8',errors='replace'))
    if not m:raise RuntimeError('Incomplete CTest result')
    verify()
    run([tools['cmake'],'--install',folder,'--prefix',prefix],logs/'install.log')
    exe=prefix/'bin'/('micius_cli.exe' if os.name=='nt' else 'micius_cli')
    files={exe.name:exe,'LICENSE':ROOT/'LICENSE'};imports={}
    if os.name=='nt':
        deps,imports=windows_runtime(exe,Path(cxx).parent,tools['llvm-objdump']);files.update(deps)
        for name,p in deps.items():
            if name!=exe.name:shutil.copy2(p,prefix/'bin'/name)
    cli.mkdir(parents=True)
    for name,p in files.items():shutil.copy2(p,cli/name)
    env=dict(os.environ)
    if os.name=='nt':env['PATH']=str(Path(os.environ['SystemRoot'])/'System32')
    run([cli/exe.name,'--version'],logs/'standalone-version.log',cwd=cli,env=env)
    if (logs/'standalone-version.log').read_text().strip()!='MICIUS 0.7.5':raise RuntimeError('Wrong CLI version')
    receipt={'release':'0.7.5','status':'BUILD_AND_CTEST_PASS','platform':platform.platform(),
       'backend':backend,'architecture':arch,'toolchain':versions,'features':features,'ctest':int(m[1]),
       'state_contract':states.pop(),'runtime_abi':'0x00060003',
       'source_manifest_sha256':sha(MANIFEST),'PE_imports':imports,
       'files':{p.relative_to(prefix).as_posix():sha(p) for p in sorted(prefix.rglob('*')) if p.is_file()}}
    save(prefix/'BUILD-RECEIPT.json',receipt)
    save(cli/'BUILD-RECEIPT.json',{**receipt,'files':{n:sha(cli/n) for n in sorted(files)}})
    save(folder/'BUILD-RECEIPT.json',receipt)
    print('BUILD / TEST / INSTALL PASS',backend,'CTEST',m[1],flush=True)
    print('SDK:',prefix,'CLI:',cli/exe.name,flush=True)
    return receipt

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--backend',choices=('INT8','F64','both'),default='INT8')
    ap.add_argument('--compiler',choices=('clang','gcc'),default='clang' if os.name=='nt' else 'gcc')
    ap.add_argument('--toolchain-bin',type=Path,help='Optional native toolchain bin prepended to PATH')
    ap.add_argument('--arch',help='Default: Windows x86-64-v3; Linux x86-64 with explicit AVX2/FMA')
    ap.add_argument('--build-root',type=Path,default=ROOT/'build')
    ap.add_argument('--prefix',type=Path,default=ROOT/'sdk')
    ap.add_argument('--cli-root',type=Path,default=ROOT)
    ap.add_argument('--jobs',type=int,default=4,help='Parallel compilation only; inference stays single-threaded')
    args=ap.parse_args()
    if args.jobs<1:ap.error('--jobs must be positive')
    for key in ('build_root','prefix','cli_root'):setattr(args,key,getattr(args,key).resolve())
    if args.toolchain_bin:os.environ['PATH']=str(args.toolchain_bin.resolve())+os.pathsep+os.environ.get('PATH','')
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
    tools,versions=requirements(args.compiler);verify()
    for mode in ('INT8','F64') if args.backend=='both' else (args.backend,):build_one(args,mode,tools,versions)

if __name__=='__main__':
    try:main()
    except (Exception,KeyboardInterrupt) as exc:
        print('BUILD STOPPED:',exc,file=sys.stderr);sys.exit(1)
